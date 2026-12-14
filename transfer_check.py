"""Does a skill still pay off on another training workload? Measured without the model.

Run before any search on a new workload, and before its result is shown to the model:

  1. Calibrate the numerical bounds on THIS workload, exactly as a stage would:
     three known-correct PyTorch optimizers under the incumbent plan. The bounds
     are computed and printed before the candidate is run, and never changed.
  2. Add the skill's implementation, unchanged, to the incumbent plan.
  3. Check it: the audit against the calibrated bounds, the independent optimizer
     replay, and four alternating timing pairs against the incumbent.

A skill counts as effective only if every numerical check passes and the median
speed-up clears the noise threshold. Either way the outcome is recorded, so a
workload where the skill does not pay off is not searched again for its sake.

    python3 transfer_check.py --shape 1x512 [--skill fused-clip-adamw]
"""

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiment import numerics  # noqa: E402
from experiment.experience import load_skills  # noqa: E402
from verify import adamw_replay  # noqa: E402

OUT = ROOT / "evidence" / "validation" / "skill-transfers.json"
MEMBERS = ("fused", "foreach", "for-loop")
NOISE = 0.02
INCUMBENT = ROOT / "evidence" / "implementations" / "n93.json"
FREE = {"hypothesis": "基线：不安装任何 hook", "claim": "当前最优配置", "hooks": {}}


def verdict(reference, candidate, bounds):
    try:
        numerics.compare_trajectory(reference, candidate, bounds)
        return "accepted"
    except ValueError as exc:
        return f"rejected: {exc}"


def run(shape, skill):
    from validate_long_run import worker

    model = "1.7B"
    work = Path("/tmp/opencode/transfer") / f"{shape}-{skill['id']}"
    incumbent = json.loads(INCUMBENT.read_text())["recipe"]
    workloads = {"model": model, "batch": int(shape.split("x")[0]), "seq": int(shape.split("x")[1])}

    # 1. calibration on this workload, before the candidate exists
    audits, timing = {}, {}
    for member in MEMBERS:
        recipe = {**incumbent, "optimizer_impl": "fused" if member == "for-loop" else member}
        audits[member] = worker(
            work / f"calibration-{member}-audit",
            recipe,
            {},
            "audit",
            model=model,
            shape=shape,
            impl="2",
            optimizer=member,
        )[0]
        timing[member] = worker(
            work / f"calibration-{member}-time",
            recipe,
            {},
            "time",
            model=model,
            shape=shape,
            impl="2",
            optimizer=member,
        )[0]
    measured = numerics.measure_envelope(timing)
    bounds = numerics.bounds_from_measured(measured)
    baseline = {
        quantity: max(adamw_replay(audit)["max_ulp"][quantity] for audit in audits.values())
        for quantity in ("weight", "first_moment", "second_moment")
    }
    incumbent_audit = audits["fused"]
    # What the measurement is bound to: the exact implementation and the exact
    # incumbent plan. A later change to either makes this record not apply.
    report = {
        "skill": skill["id"],
        "workload": workloads,
        "device": incumbent_audit["device"],
        "torch": incumbent_audit["torch"],
        "measured_against": "the incumbent plan of the 1.7B task",
        "calibration": {"members": list(MEMBERS), "measured": measured, "bounds": bounds},
    }
    print(
        "bounds frozen before the candidate ran:",
        {key: float(f"{value:.4g}") for key, value in bounds.items()},
        flush=True,
    )

    # 2. the skill, unchanged, on top of the incumbent plan
    candidate = {
        "hypothesis": f"技能 {skill['id']}",
        "claim": "原样复用",
        "hooks": {skill["hook"]: skill["implementation"]},
    }

    from experiment.hooks_contract import code_identity

    report["implementation_sha256"] = code_identity(candidate)
    report["base_plan_sha256"] = hashlib.sha256(json.dumps(incumbent, sort_keys=True).encode()).hexdigest()

    # 3. correctness
    candidate_audit = worker(
        work / "candidate-audit", candidate, incumbent, "audit", model=model, shape=shape
    )[0]
    audit_check = verdict(incumbent_audit, candidate_audit, bounds)
    try:
        replay = {
            "verdict": "accepted",
            "max_fp32_ulp": adamw_replay(candidate_audit, baseline)["max_fp32_ulp"],
        }
    except ValueError as exc:
        replay = {"verdict": f"rejected: {str(exc)[:160]}"}
    report["numerics"] = {"audit_6_updates": audit_check, "optimizer_replay": replay}

    # 4. four alternating timing pairs. The side that runs first alternates; the
    #    ratio is always incumbent over candidate.
    runs = {}
    for name in PAIR_RUNS:
        recipe = FREE if name.startswith("b") else candidate
        runs[name] = worker(work / f"time-{name}", recipe, incumbent, "time", model=model, shape=shape)[0]
    return finish(shape, skill, report, audits, bounds, baseline, candidate_audit, runs)


PAIR_RUNS = ("b1", "c1", "c2", "b2", "b3", "c3", "c4", "b4")
PAIRS = (("b1", "c1", "BC"), ("b2", "c2", "CB"), ("b3", "c3", "BC"), ("b4", "c4", "CB"))


def finish(shape, skill, report, audits, bounds, baseline, candidate_audit, runs):
    """Judge the candidate from finished runs (also used to re-read an earlier run)."""
    incumbent_audit = audits["fused"]
    pairs, checks, archived = [], [], []
    for incumbent_run, candidate_run, order in PAIRS:
        pairs.append(round(runs[incumbent_run]["steady_seconds"] / runs[candidate_run]["steady_seconds"], 4))
        checks.append(verdict(runs[incumbent_run], runs[candidate_run], bounds))
        # The bounds calibrated on these workloads are loose (the known-correct
        # members themselves drift far), so also report the decision under the
        # bounds archived for the original 2x512 task.
        archived.append(verdict(runs[incumbent_run], runs[candidate_run], None))
    median = round(statistics.median(pairs), 4)
    report["speed"] = {
        "pairs": pairs,
        "orders": [order for _, _, order in PAIRS],
        "median": median,
        "noise_threshold": 1 + NOISE,
        "incumbent_seconds": [
            round(runs[name]["steady_seconds"], 3) for name in PAIR_RUNS if name.startswith("b")
        ],
        "candidate_seconds": [
            round(runs[name]["steady_seconds"], 3) for name in PAIR_RUNS if name.startswith("c")
        ],
    }
    report["numerics"]["timing_pairs_20_updates"] = checks
    report["numerics"]["audit_6_updates_under_the_archived_bounds"] = verdict(
        incumbent_audit, candidate_audit, None
    )
    report["numerics"]["timing_pairs_under_the_archived_bounds"] = archived
    numerically_ok = (
        report["numerics"]["audit_6_updates"] == "accepted"
        and report["numerics"]["optimizer_replay"]["verdict"] == "accepted"
        and all(check == "accepted" for check in checks)
    )
    report["outcome"] = (
        "effective"
        if numerically_ok and median > 1 + NOISE
        else "no gain" if numerically_ok else "rejected by the numerical checks"
    )
    return report


def reread(shape, skill):
    """Recompute the judgement from an earlier run directory, without the GPU."""
    work = Path("/tmp/opencode/transfer") / f"{shape}-{skill['id']}"
    load = lambda name: json.loads(
        (work / name / ("audit.json" if "audit" in name else "time.json")).read_text()
    )
    audits = {member: load(f"calibration-{member}-audit") for member in MEMBERS}
    timing = {member: load(f"calibration-{member}-time") for member in MEMBERS}
    measured = numerics.measure_envelope(timing)
    bounds = numerics.bounds_from_measured(measured)
    baseline = {
        quantity: max(adamw_replay(audit)["max_ulp"][quantity] for audit in audits.values())
        for quantity in ("weight", "first_moment", "second_moment")
    }
    candidate_audit = load("candidate-audit")
    report = {
        "skill": skill["id"],
        "workload": {"model": "1.7B", "batch": int(shape.split("x")[0]), "seq": int(shape.split("x")[1])},
        "device": audits["fused"]["device"],
        "torch": audits["fused"]["torch"],
        "measured_against": "the incumbent plan of the 1.7B task",
        "calibration": {"members": list(MEMBERS), "measured": measured, "bounds": bounds},
        "numerics": {
            "audit_6_updates": verdict(audits["fused"], candidate_audit, bounds),
            "optimizer_replay": None,
        },
    }
    try:
        replay = {
            "verdict": "accepted",
            "max_fp32_ulp": adamw_replay(candidate_audit, baseline)["max_fp32_ulp"],
        }
    except ValueError as exc:
        replay = {"verdict": f"rejected: {str(exc)[:160]}"}
    report["numerics"]["optimizer_replay"] = replay
    return finish(
        shape,
        skill,
        report,
        audits,
        bounds,
        baseline,
        candidate_audit,
        {name: load(f"time-{name}") for name in PAIR_RUNS},
    )


def confirm(shape, skill):
    """Complete the confirmation a stage would require, still without the model.

    The timing pairs and the audit already exist (they are what `run` measured). What
    a promoted candidate additionally needs: fresh data, an interrupted restart, the
    optimizer replay, and the advisory source review. Only the review calls a model,
    and it reviews code; no code is generated.
    """
    from validate_long_run import worker

    work = Path("/tmp/opencode/transfer") / f"{shape}-{skill['id']}"
    incumbent = json.loads(INCUMBENT.read_text())["recipe"]
    candidate = {
        "hypothesis": f"技能 {skill['id']}",
        "claim": "原样复用",
        "hooks": {skill["hook"]: skill["implementation"]},
    }
    entries = [
        e
        for e in json.loads(OUT.read_text())
        if e["skill"] == skill["id"] and f"{e['workload']['batch']}x{e['workload']['seq']}" == shape
    ]
    if not entries:
        sys.exit("no transfer measurement for this workload; run the check first")
    report = entries[0]
    bounds = report["calibration"]["bounds"]
    kw = {"model": report["workload"]["model"], "shape": shape}
    gold = worker(work / "confirm-hold-base", FREE, incumbent, "audit", holdout=True, **kw)[0]
    actual = worker(work / "confirm-hold-candidate", candidate, incumbent, "audit", holdout=True, **kw)[0]
    holdout = verdict(gold, actual, bounds)
    first = worker(work / "confirm-restart", candidate, incumbent, "save", holdout=True, **kw)[0]
    second = worker(work / "confirm-restart", candidate, incumbent, "resume", holdout=True, **kw)[0]
    restart = verdict(
        gold,
        {
            **second,
            "metrics": first["metrics"] + second["metrics"],
            "samples": first["samples"] + second["samples"],
        },
        bounds,
    )
    audits = {m: json.loads((work / f"calibration-{m}-audit" / "audit.json").read_text()) for m in MEMBERS}
    baseline = {
        q: max(adamw_replay(a)["max_ulp"][q] for a in audits.values())
        for q in ("weight", "first_moment", "second_moment")
    }
    candidate_audit = json.loads((work / "candidate-audit" / "audit.json").read_text())
    try:
        replay = {
            "verdict": "accepted",
            "max_fp32_ulp": adamw_replay(candidate_audit, baseline)["max_fp32_ulp"],
        }
    except ValueError as exc:
        replay = {"verdict": f"rejected: {str(exc)[:160]}"}
    config = ROOT / "我的ai信息.md"
    config = config if config.is_file() else ROOT.parent / "我的ai信息.md"
    agent = json.loads((ROOT / "runs/t01-stage-dd48a12b3a4e-r115/campaign.json").read_text())["agent"]["id"]
    packet = {
        "plan": candidate,
        "diff": "",
        "numerical": {
            "audit_6_updates": report["numerics"]["audit_6_updates"],
            "holdout_data": holdout,
            "interrupted_restart": restart,
            "optimizer_replay": replay,
        },
        "timing": {"steady_speedup_over_four_pairs": report["speed"]["median"]},
    }
    command = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=512m",
        "-v",
        f"{ROOT / 'experiment'}:/lab:ro",
        "-v",
        f"{config}:/run/secrets/model_config:ro",
        agent,
        "python",
        "/lab/source_review.py",
    ]
    reply = subprocess.run(
        command, input=json.dumps(packet, ensure_ascii=False), text=True, capture_output=True, timeout=300
    )
    review = json.loads(reply.stdout.strip().splitlines()[-1])
    report["full_confirmation"] = {
        "holdout_data": holdout,
        "interrupted_restart": restart,
        "optimizer_replay": replay,
        "source_review": {"verdict": review.get("verdict"), "notes": str(review.get("notes", ""))[:300]},
        "confirmed": holdout == "accepted"
        and restart == "accepted"
        and replay["verdict"] == "accepted"
        and review.get("verdict") == "accept",
        "note": "the same checks a stage requires for promotion; the only model call is the advisory review of the code",
    }
    return report


def record(report):
    entries = json.loads(OUT.read_text()) if OUT.is_file() else []
    key = (report["skill"], report["workload"]["batch"], report["workload"]["seq"])
    entries = [e for e in entries if (e["skill"], e["workload"]["batch"], e["workload"]["seq"]) != key]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(entries + [report], indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", required=True, help="BATCHxSEQ, for example 1x512")
    parser.add_argument("--skill", default="fused-clip-adamw")
    parser.add_argument("--reread", action="store_true", help="judge an earlier run again, no GPU")
    parser.add_argument(
        "--confirm", action="store_true", help="complete the full confirmation of an earlier transfer"
    )
    args = parser.parse_args()
    chosen = next((skill for skill in load_skills() if skill["id"] == args.skill and skill.get("hook")), None)
    if chosen is None:
        sys.exit(f"no reusable skill named {args.skill!r}")
    result = (
        confirm(args.shape, chosen)
        if args.confirm
        else reread(args.shape, chosen) if args.reread else run(args.shape, chosen)
    )
    record(result)
    print(
        json.dumps(
            {key: result[key] for key in ("skill", "workload", "outcome", "speed", "numerics")},
            indent=2,
            ensure_ascii=False,
        )
    )
