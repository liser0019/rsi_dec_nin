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


def start_plan(shape, skill, base_plan=None):
    """The plan every measurement of this run is against.

    By default the incumbent plan of the 1.7B 2x512 task (the earlier use of this
    tool). With `base_plan`, a file holding that plan under "recipe" or at the top
    level: for a new workload, its common starting configuration.
    """
    if base_plan is None:
        return json.loads(INCUMBENT.read_text())["recipe"]
    plan = json.loads(Path(base_plan).read_text())
    return plan.get("recipe", plan)


def adopted_calibration(tolerance_from, shape):
    """The bounds and replay budget a stage froze for this workload, if it is this one."""
    if not tolerance_from:
        return None
    stage = json.loads((Path(tolerance_from) / "campaign.json").read_text())
    if f"{stage.get('batch')}x{stage.get('seq')}" != shape:
        sys.exit("the calibration to adopt was measured on another workload")
    profile = stage["stage"]["tolerance_profile"]
    return {
        "members": profile["members"],
        "measured": profile.get("measured"),
        "bounds": profile["bounds"],
        "optimizer_baseline_ulp": profile["optimizer_baseline_ulp"],
        "adopted_from": Path(tolerance_from).name,
        "rule": "the calibration the first stage on this workload froze before its first candidate",
    }


def run(shape, skill, base_plan=None, tolerance_from=None):
    """Measure the unchanged skill on one workload against `incumbent`, without the model.

    Either calibrate here (three known-correct optimizers) or, with `tolerance_from`,
    use the bounds a stage already froze for this workload.
    """
    from validate_long_run import worker

    model = "1.7B"
    work = Path("/tmp/opencode/transfer") / f"{shape}-{skill['id']}"
    incumbent = start_plan(shape, skill, base_plan)
    workloads = {"model": model, "batch": int(shape.split("x")[0]), "seq": int(shape.split("x")[1])}
    spent = [0.0]

    def measured(*args, **kwargs):
        result, seconds = worker(*args, **kwargs)
        spent[0] += seconds
        return result

    # 1. calibration on this workload, before the candidate exists
    adopted = adopted_calibration(tolerance_from, shape)
    audits = {}
    if adopted:
        bounds, baseline = adopted["bounds"], adopted["optimizer_baseline_ulp"]
        calibration = adopted
    else:
        timing = {}
        for member in MEMBERS:
            recipe = {**incumbent, "optimizer_impl": "fused" if member == "for-loop" else member}
            audits[member] = measured(
                work / f"calibration-{member}-audit",
                recipe,
                {},
                "audit",
                model=model,
                shape=shape,
                impl="2",
                optimizer=member,
            )
            timing[member] = measured(
                work / f"calibration-{member}-time",
                recipe,
                {},
                "time",
                model=model,
                shape=shape,
                impl="2",
                optimizer=member,
            )
        measured_envelope = numerics.measure_envelope(timing)
        bounds = numerics.bounds_from_measured(measured_envelope)
        baseline = {
            quantity: max(adamw_replay(audit)["max_ulp"][quantity] for audit in audits.values())
            for quantity in ("weight", "first_moment", "second_moment")
        }
        calibration = {"members": list(MEMBERS), "measured": measured_envelope, "bounds": bounds}
    # The plan everything is compared with, audited once on this workload.
    reference = measured(work / "baseline-audit", FREE, incumbent, "audit", model=model, shape=shape)
    report = {
        "skill": skill["id"],
        "implementation_sha256": None,  # filled below
        "workload": workloads,
        "device": reference["device"],
        "torch": reference["torch"],
        "measured_against": "the plan in base_plan" if base_plan else "the incumbent plan of the 1.7B task",
        "base_plan": incumbent,
        "calibration": calibration,
    }
    print(
        "bounds in force before the candidate ran:",
        {key: float(f"{value:.4g}") for key, value in bounds.items()},
        flush=True,
    )

    # 2. the skill, unchanged, on top of the plan
    candidate = {
        "hypothesis": f"技能 {skill['id']}",
        "claim": "原样复用",
        "hooks": {skill["hook"]: skill["implementation"]},
    }
    from experiment.hooks_contract import code_identity

    report["implementation_sha256"] = code_identity(candidate)
    report["base_plan_sha256"] = hashlib.sha256(json.dumps(incumbent, sort_keys=True).encode()).hexdigest()

    # 3. correctness
    candidate_audit = measured(
        work / "candidate-audit", candidate, incumbent, "audit", model=model, shape=shape
    )
    audit_check = verdict(reference, candidate_audit, bounds)
    try:
        replay = {
            "verdict": "accepted",
            "max_fp32_ulp": adamw_replay(candidate_audit, baseline)["max_fp32_ulp"],
        }
    except ValueError as exc:
        replay = {"verdict": f"rejected: {str(exc)[:160]}"}
    report["numerics"] = {
        "audit_6_updates": audit_check,
        "optimizer_replay": replay,
        "audit_drift": numerics.compare_trajectory(reference, candidate_audit, bounds),
    }

    # 4. four alternating timing pairs. The side that runs first alternates; the
    #    ratio is always plan over candidate.
    runs = {}
    for name in PAIR_RUNS:
        runs[name] = measured(
            work / f"time-{name}",
            FREE if name.startswith("b") else candidate,
            incumbent,
            "time",
            model=model,
            shape=shape,
        )
    report = finish(shape, skill, report, {"plan": reference}, bounds, baseline, candidate_audit, runs)
    report["gpu_seconds"] = round(spent[0])
    return report


PAIR_RUNS = ("b1", "c1", "c2", "b2", "b3", "c3", "c4", "b4")
PAIRS = (("b1", "c1", "BC"), ("b2", "c2", "CB"), ("b3", "c3", "BC"), ("b4", "c4", "CB"))


def finish(shape, skill, report, audits, bounds, baseline, candidate_audit, runs):
    """Judge the candidate from finished runs (also used to re-read an earlier run)."""
    incumbent_audit = audits.get("fused") or audits["plan"]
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


def confirm(shape, skill, base_plan=None, tolerance_from=None, stage_dir=None):
    """Complete the confirmation a stage requires, still without generating code.

    The timing pairs and the audit already exist (they are what `run` measured). What
    a promoted candidate additionally needs: the operator-level check on identical
    inputs, fresh data, an interrupted restart, the optimizer replay, and the advisory
    source review. Only the review calls a model, and it reviews code.
    `stage_dir` is a stage of this workload: it supplies the evaluator image and the
    evaluator copy used for the operator-level check.
    """
    from validate_long_run import worker

    work = Path("/tmp/opencode/transfer") / f"{shape}-{skill['id']}"
    incumbent = start_plan(shape, skill, base_plan)
    candidate = {
        "hypothesis": f"技能 {skill['id']}",
        "claim": "原样复用",
        "hooks": {skill["hook"]: skill["implementation"]},
    }
    entries = [
        e for e in json.loads(OUT.read_text()) if e["skill"] == skill["id"] and e.get("workload_key") == shape
    ]
    if not entries:
        sys.exit("no transfer measurement for this workload; run the check first")
    report = entries[-1]
    bounds = report["calibration"]["bounds"]
    kw = {"model": report["workload"]["model"], "shape": shape}
    spent = [0.0]

    def measured(*args, **kwargs):
        result, seconds = worker(*args, **kwargs)
        spent[0] += seconds
        return result

    gold = measured(work / "confirm-hold-base", FREE, incumbent, "audit", holdout=True, **kw)
    actual = measured(work / "confirm-hold-candidate", candidate, incumbent, "audit", holdout=True, **kw)
    holdout = verdict(gold, actual, bounds)
    first = measured(work / "confirm-restart", candidate, incumbent, "save", holdout=True, **kw)
    second = measured(work / "confirm-restart", candidate, incumbent, "resume", holdout=True, **kw)
    restart = verdict(
        gold,
        {
            **second,
            "metrics": first["metrics"] + second["metrics"],
            "samples": first["samples"] + second["samples"],
        },
        bounds,
    )
    baseline = report["calibration"]["optimizer_baseline_ulp"]
    candidate_audit = json.loads((work / "candidate-audit" / "audit.json").read_text())
    replay = report["numerics"]["optimizer_replay"]
    if replay.get("verdict") == "accepted":
        try:
            replay = {
                "verdict": "accepted",
                "max_fp32_ulp": adamw_replay(candidate_audit, baseline)["max_fp32_ulp"],
            }
        except ValueError as exc:
            replay = {"verdict": f"rejected: {str(exc)[:160]}"}

    # The program's own check of an optimizer kernel comes before any opinion.
    operator = None
    if stage_dir:
        operator = operator_check(stage_dir, work / "operator", candidate, skill["hook"])
        spent[0] += operator.pop("seconds", 0.0)

    config = ROOT / "我的ai信息.md"
    config = config if config.is_file() else ROOT.parent / "我的ai信息.md"
    agent = json.loads(
        (Path(stage_dir or ROOT / "runs/t01-stage-dd48a12b3a4e-r115") / "campaign.json").read_text()
    )["agent"]["id"]
    packet = {
        "plan": candidate,
        "base_plan": incumbent,
        "task": report["workload"],
        "diff": "",
        "numerical": {
            "audit_drift": report["numerics"].get("audit_drift"),
            "optimizer_replay_max_fp32_ulp": replay.get("max_fp32_ulp"),
            "holdout_data": "accepted" if holdout == "accepted" else holdout,
            "interrupted_restart": "accepted" if restart == "accepted" else restart,
            "timing_pairs_above_noise": report["speed"]["median"] > 1 + NOISE,
            **({"operator_level_check": operator} if operator is not None else {}),
        },
        "timing": {
            "pairs": report["speed"]["pairs"],
            "aggregate": {"steady": report["speed"]["median"]},
        },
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
    blocked = operator is not None and operator.get("within_bounds") is not True
    # The measurement's own numerical checks (audit, replay, every timing pair) are
    # part of the confirmation: a candidate they rejected is not confirmed by
    # passing the later steps.
    measured_ok = report["outcome"] != "rejected by the numerical checks"
    report["full_confirmation"] = {
        "holdout_data": holdout,
        "interrupted_restart": restart,
        "optimizer_replay": replay,
        "operator_level_check": operator,
        "promotion_blocked_by": "operator_level_check" if blocked else None,
        "source_review": {
            "verdict": review.get("verdict"),
            "notes": str(review.get("notes", ""))[:300],
            "api_tokens": review.get("api_tokens"),
        },
        "measured_checks_passed": measured_ok,
        "confirmed": (
            measured_ok
            and holdout == "accepted"
            and restart == "accepted"
            and replay["verdict"] == "accepted"
            and not blocked
            and review.get("verdict") == "accept"
        ),
        "note": "the same checks a stage requires for promotion; the only model call is the advisory review of the code",
    }
    report["gpu_seconds"] = report.get("gpu_seconds", 0) + round(spent[0])
    return report


def operator_check(stage_dir, out, candidate, hook):
    """experiment/operator_check.py as a stage runs it, with that stage's evaluator copy."""
    import time

    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(candidate, ensure_ascii=False))
    stage = json.loads((Path(stage_dir) / "campaign.json").read_text())
    command = [
        "docker",
        "run",
        "--rm",
        "--network",
        "none",
        "--read-only",
        "--device",
        "nvidia.com/gpu=0",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--shm-size",
        "1g",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,nodev,mode=1777,size=2g",
        "-e",
        "TRITON_CACHE_DIR=/tmp/triton",
        "-e",
        "HOME=/tmp",
        "-v",
        f"{Path(stage_dir).resolve() / 'code'}:/lab:ro",
        "-v",
        f"{out.resolve()}:/out",
        stage["evaluator"]["id"],
        "python",
        "/lab/operator_check.py",
        "/out/plan.json",
        hook,
    ]
    then = time.monotonic()
    try:
        with (out / "operator.log").open("w") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=240).returncode
        text = (out / "operator.log").read_text(errors="replace")
        line = next((item for item in text.splitlines() if item.startswith("RESULT ")), "{}")
        result = json.loads(line[len("RESULT ") :]) if code == 0 else {"error": "operator check did not run"}
    except (subprocess.SubprocessError, ValueError, OSError) as exc:
        result = {"error": f"operator check failed: {type(exc).__name__}"}
    return {**result, "seconds": time.monotonic() - then}


def record(report, out=None):
    out = Path(out) if out else OUT  # evaluated at call time: --out may redirect it
    report["workload_key"] = f"{report['workload']['batch']}x{report['workload']['seq']}"
    entries = json.loads(out.read_text()) if out.is_file() else []
    key = (report["skill"], report["workload_key"])
    entries = [e for e in entries if (e.get("skill"), e.get("workload_key")) != key]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entries + [report], indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shape", required=True, help="BATCHxSEQ, for example 1x512")
    parser.add_argument("--skill", default="fused-clip-adamw")
    parser.add_argument("--reread", action="store_true", help="judge an earlier run again, no GPU")
    parser.add_argument(
        "--confirm", action="store_true", help="complete the full confirmation of an earlier transfer"
    )
    parser.add_argument("--base-plan", help="JSON file holding the plan to measure against")
    parser.add_argument("--tolerance-from", help="stage directory whose frozen calibration applies")
    parser.add_argument("--stage-dir", help="stage directory supplying the evaluator for the operator check")
    parser.add_argument("--out", help="where to record (default: the repository's transfer record)")
    args = parser.parse_args()
    if args.out:
        OUT = Path(args.out)
    chosen = next((skill for skill in load_skills() if skill["id"] == args.skill and skill.get("hook")), None)
    if chosen is None:
        sys.exit(f"no reusable skill named {args.skill!r}")
    options = {"base_plan": args.base_plan, "tolerance_from": args.tolerance_from}
    if args.confirm:
        result = confirm(args.shape, chosen, stage_dir=args.stage_dir, **options)
    elif args.reread:
        result = reread(args.shape, chosen)
    else:
        result = run(args.shape, chosen, **options)
    record(result)
    print(
        json.dumps(
            {
                key: result.get(key)
                for key in (
                    "skill",
                    "workload",
                    "outcome",
                    "speed",
                    "numerics",
                    "gpu_seconds",
                    "full_confirmation",
                )
            },
            indent=2,
            ensure_ascii=False,
        )
    )
