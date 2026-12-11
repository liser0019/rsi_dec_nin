"""Check the recorded experiment independently, including a real invalid GPU candidate."""

import argparse
import copy
import fcntl
from pathlib import Path

from evolve import BASE, Campaign, ROOT, read, require_match, scores, write
from experiment.contract import STEPS


def adamw_replay(audit, baseline_ulp=None, total_steps=STEPS):
    """Recompute sampled AdamW transitions from pre-clipping gradients on CPU.

    Returns the worst ULP distance per quantity. With ``baseline_ulp`` given, the
    candidate must stay within ``baseline x OPTIMIZER_ULP_FACTOR``; this catches a
    silent precision downgrade (BF16 state is ~2^16 ULP away) without false alarms
    from the CPU-vs-fused-GPU arithmetic difference itself.
    """
    import math as _m

    from experiment.numerics import OPTIMIZER_ULP_FACTOR, ulp_distance

    previous = None
    checked = {"weight": 0, "first_moment": 0, "second_moment": 0}
    worst = {key: 0.0 for key in checked}

    def check(name, observed, expected):
        d = ulp_distance(observed, expected)
        worst[name] = max(worst[name], d)
        budget = None if baseline_ulp is None else baseline_ulp[name] * OPTIMIZER_ULP_FACTOR + 8
        if budget is not None and d > budget:
            raise ValueError(
                f"Independent AdamW replay failed for {name} at update {step}: "
                f"{d:.0f} ULP > {budget:.0f} (baseline {baseline_ulp[name]:.0f} ULP)"
            )
        checked[name] += 1

    for metric, current in zip(audit["metrics"], audit["samples"], strict=True):
        step = metric["step"]
        clip = min(1.0, 1.0 / (metric["grad_norm"] + 1e-6))
        # The trainer's learning-rate plan: two warm-up steps, then linear decay that
        # reaches zero at the last step (``total_steps`` is the 20-step task unless a
        # longer validation schedule was run).
        factor = step / 2 if step <= 2 else 1.0 if step == 3 else 1 - (step - 3) / (total_steps - 2)
        lr = 3e-4 * factor
        for i, gradients in enumerate(current["grads"]):
            if current["optimizer_steps"][i] != step:
                raise ValueError("Optimizer step counter mismatch")
            for j, grad in enumerate(gradients):
                old_m, old_v = [s[j] for s in previous["moments"][i]] if previous else (0.0, 0.0)
                g = grad * clip
                m = 0.9 * old_m + 0.1 * g
                v = 0.95 * old_v + 0.05 * g * g
                check("first_moment", current["moments"][i][0][j], m)
                check("second_moment", current["moments"][i][1][j], v)
                if previous:
                    old_p = previous["weights"][i][j]
                    update = (m / (1 - 0.9**step)) / (_m.sqrt(v / (1 - 0.95**step)) + 1e-8)
                    check("weight", current["weights"][i][j], old_p * (1 - lr * 0.1) - lr * update)
        previous = current
    # No absolute threshold without a calibrated budget: the CPU-scalar replay
    # itself differs from the fused GPU kernel by ~1e11 ULP (operation order /
    # FMA), so only the baseline-calibrated budget above is meaningful.
    # The audit samples are float32 values read into Python floats, so the counts
    # above are double-precision ULPs. One float32 ULP is 2**29 of them; report both
    # so the numbers are not read as thousands of times tighter than they are. The
    # gate itself is a ratio against the calibrated baseline and is unit-invariant.
    return {
        "checked": checked,
        "max_ulp": {k: round(v, 1) for k, v in worst.items()},
        "max_fp32_ulp": {k: round(v / 2**29, 1) for k, v in worst.items()},
    }


def check_rejections(ref):
    checks = {}
    for name, edit in {
        "wrong_loss": lambda d: d["metrics"][0].update(loss=0),
        "wrong_gradient_direction": lambda d: d["samples"][0]["grads"][0].__setitem__(0, 1),
        "unchanged_adam_state": lambda d: d["samples"][1].update(moments=d["samples"][0]["moments"]),
        "wrong_input_order": lambda d: d["samples"][1].update(batch_hash=d["samples"][0]["batch_hash"]),
        "missing_update": lambda d: d["metrics"].pop(),
    }.items():
        modified = copy.deepcopy(ref)
        edit(modified)
        try:
            require_match(ref, modified)
        except ValueError:
            checks[name] = "rejected"
        else:
            raise ValueError(f"Invalid replay was accepted: {name}")
    return checks


def paired_comparison(campaign, prefix, reference, candidate):
    pairs = []
    for index in range(4):
        order = "PC" if index % 2 == 0 else "CP"
        trials = {}
        for side in order:
            recipe = reference["recipe"] if side == "P" else candidate["recipe"]
            trials[side] = campaign.trial(f"{prefix}-{index+1}-{side}", recipe)
        p, c = trials["P"], trials["C"]
        require_match(p, c)
        pairs.append(
            dict(
                order=order,
                steady=p["steady_seconds"] / c["steady_seconds"],
                e2e=p["e2e_seconds"] / c["e2e_seconds"],
                parent_artifact=p["artifact"],
                child_artifact=c["artifact"],
            )
        )
    return {
        "parent": reference["id"],
        "child": candidate["id"],
        "pairs": pairs,
        "aggregate": scores(pairs),
        "threshold": campaign.state["noise"],
    }


def compare_search_budgets(campaign, report):
    state = campaign.state
    baseline = state["nodes"][0]
    early = max((n for n in state["nodes"][:6] if n.get("scout") is not None), key=lambda n: n["scout"])
    late = next((n for n in state["nodes"] if n.get("formal") and n.get("resume") and n.get("holdout")), None)
    comparison = {"early": early["id"], "late": late["id"] if late else "—"}
    if not late:
        return {**comparison, "conclusion": "最终候选未通过完整复验，不能确认追加轮次的收益。"}
    if early["id"] == late["id"]:
        return {
            **comparison,
            "early_vs_baseline": late["formal"],
            "late_vs_baseline": late["formal"],
            "direct": {"steady": 1.0, "e2e": 1.0, "score": 1.0},
            "basis": "同一实现",
            "conclusion": "前五轮已经找到最终入选实现。",
        }
    if early == baseline:
        comparison.update(
            early_vs_baseline={"steady": 1.0, "e2e": 1.0, "score": 1.0},
            direct=late["formal"],
            basis="复用四对原始基线测量",
        )
    else:
        # Early and late are chosen solely by development scores. Holdout
        # measurements below are not fed back into search or used to re-rank.
        hold = campaign.trial("hold-baseline", BASE, "audit", True)
        test = campaign.trial("budget5-hold-candidate", early["recipe"], "audit", True)
        p1 = campaign.trial("budget5-before", early["recipe"], "save", True, "budget5-restart")
        p2 = campaign.trial("budget5-after", early["recipe"], "resume", True, "budget5-restart")
        require_match(hold, test)
        require_match(
            hold, {**p2, "metrics": p1["metrics"] + p2["metrics"], "samples": p1["samples"] + p2["samples"]}
        )
        early_pairs = paired_comparison(campaign, "budget5-baseline", baseline, early)
        direct = report.get("parent_comparison")
        if not direct or (direct["parent"], direct["child"]) != (early["id"], late["id"]):
            direct = paired_comparison(campaign, "budget20-vs-5", early, late)
        comparison.update(
            early_vs_baseline=early_pairs["aggregate"],
            early_pairs=early_pairs["pairs"],
            direct=direct["aggregate"],
            direct_pairs=direct["pairs"],
            basis="四对同卡直接测量",
        )
    comparison["late_vs_baseline"] = late["formal"]
    comparison["conclusion"] = (
        "追加轮次的收益超过本轮 A/A 门槛。"
        if comparison["direct"]["score"] > 1 + state["noise"]
        else "本次没有确认追加轮次带来超过门槛的收益。"
    )
    return comparison


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    state = read(folder / "campaign.json")
    if state["phase"] != "已完成":
        raise ValueError("Finish the search before running the independent verification")
    ref = read(folder / "trials/baseline-audit/audit.json")
    report = {
        "task": state["task"],
        "baseline_adamw": adamw_replay(ref),
        "offline_negative_controls": check_rejections(ref),
    }
    for row in state["nodes"]:
        if row.get("audit"):
            report[row["id"] + "_adamw"] = adamw_replay(read(folder / row["audit"]))
        if row.get("formal"):
            measured = []
            for p in row["pairs"]:
                b = read((folder / p["b_artifact"]).with_name("time-accepted.json"))
                c = read((folder / p["c_artifact"]).with_name("time-accepted.json"))
                require_match(b, c)
                measured.append(
                    {
                        "steady": b["steady_seconds"] / c["steady_seconds"],
                        "e2e": b["e2e_seconds"] / c["e2e_seconds"],
                    }
                )
            if row["formal"] != scores(measured):
                raise ValueError("Cannot reconstruct the published score")
            report["reconstructed_formal"] = scores(measured)
    with (ROOT / "runs/.campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign = Campaign(folder, state["rounds"])
        wrong = {
            **BASE,
            "ce": 'F.nll_loss(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction="sum", ignore_index=-100)',
        }
        negative = campaign.trial("negative-missing-log-softmax", wrong, "audit")
        try:
            require_match(ref, negative)
        except ValueError as exc:
            report["gpu_negative_control"] = {
                "verdict": "rejected",
                "reason": str(exc),
                "artifact": negative["artifact"],
            }
        else:
            raise ValueError("Accepted invalid CE on GPU")
        winners = [row for row in state["nodes"] if row["status"] == "verified"]
        if winners and winners[0]["parent"] != "baseline":
            winner = winners[0]
            parent = next(row for row in state["nodes"] if row["id"] == winner["parent"])
            # Compare to the actual parent; improvement over the original baseline
            # alone cannot establish that the second-generation change helped.
            report["parent_comparison"] = paired_comparison(campaign, "parent-comparison", parent, winner)
        if state["rounds"] >= 20:
            report["budget_comparison"] = compare_search_budgets(campaign, report)
    write(folder / "verification.json", report)
    print(folder / "verification.json")


if __name__ == "__main__":
    main()
