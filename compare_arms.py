"""Compare research arms run on the same workload: what did each way of working cost?

Reads finished stages and reports, per arm, what the search cost and what it found.
The final speed-up is only one of the numbers; the others say how much research it
took to get there.

    python3 compare_arms.py <stage> [<stage> ...] [--baseline SHAPE]

A stage is one arm. The direct reuse of a skill without any model call, when it was
measured on the same workload, is listed beside the arms as the baseline.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiment.hooks_contract import code_identity  # noqa: E402


def arm_report(folder):
    state = json.loads((folder / "campaign.json").read_text())
    stage = state["stage"]
    ledger = json.loads((folder / "gpu-ledger.json").read_text())
    rows = stage["arms"]["extension"]
    checks = stage["checks"].get("extension", {})
    verified = [row for row in rows if checks.get(row["id"], {}).get("verified")]
    first = verified[0] if verified else None
    # A proposal repeats earlier work when its code is identical to a proposal this
    # arm (or its control arms) already had rejected, or when every hook it changed
    # was already recorded as not recommended for this workload.
    seen, repeats = {}, 0
    for row in rows:
        hooks = (row.get("recipe") or {}).get("hooks") or {}
        if not hooks:
            continue
        digest = code_identity(row["recipe"])
        if digest in seen and seen[digest]:
            repeats += 1
        seen.setdefault(digest, row.get("scout") is None)
    snapshot_skills = {
        skill["id"]: skill for skill in ((stage.get("experience_snapshot") or {}).get("skills") or [])
    }
    against_record = 0
    for row in rows:
        changed = row.get("changed_hooks") or []
        reused = row.get("reused_skill")
        if reused and str(snapshot_skills.get(reused, {}).get("applicability", "")).startswith(
            "not_recommended"
        ):
            against_record += 1
        elif not reused and any(
            str(skill.get("applicability", "")).startswith("not_recommended") and skill.get("hook") in changed
            for skill in snapshot_skills.values()
        ):
            against_record += 1
    gpu = lambda arm: round(sum(job["seconds"] for job in ledger.values() if job["arm"] == arm))
    # What the arm worked on: the hooks each proposal changed (inherited hooks excluded).
    attempts = {}
    for row in rows:
        hooks = (row.get("recipe") or {}).get("hooks") or {}
        for hook in row.get("changed_hooks") or hooks:
            attempts[hook] = attempts.get(hook, 0) + 1
    return {
        "stage": folder.name,
        "experience": stage.get("experience") or "none",
        "workload": {"model": state.get("model_size"), "batch": state.get("batch"), "seq": state.get("seq")},
        "tolerance_bounds": (stage.get("tolerance_profile") or {}).get("bounds"),
        "experience_snapshot_sha256": (stage.get("experience_snapshot_sha256") or "")[:12],
        "proposals": len(rows),
        "numerically_correct": sum(1 for row in rows if row.get("scout") is not None),
        "confirmed_improvement": bool(verified),
        "best_confirmed_speedup": max(
            (checks[row["id"]]["aggregate"]["score"] for row in verified), default=None
        ),
        "round_of_first_confirmed_improvement": rows.index(first) + 1 if first else None,
        "gpu_seconds_to_first_confirmation": (
            checks[first["id"]].get("gpu_seconds_at_decision") if first else None
        ),
        "gpu_seconds_search": gpu("extension"),
        "gpu_seconds_total_including_controls_and_calibration": round(
            sum(job["seconds"] for job in ledger.values())
        ),
        "model_tokens": sum(row.get("api_tokens") or 0 for row in rows),
        "proposals_identical_to_an_earlier_rejected_one": repeats,
        "proposals_against_a_recorded_negative_result": against_record,
        "skill_reuse_attempts": sum(1 for row in rows if row.get("reused_skill")),
        "attempts_on_each_hook": attempts,
    }


def baseline(shape):
    path = ROOT / "evidence" / "validation" / "skill-transfers.json"
    if not path.is_file():
        return []
    batch, seq = (int(part) for part in shape.split("x"))
    return [
        {
            "skill": item["skill"],
            "speedup": item["speed"]["median"],
            "pairs": item["speed"]["pairs"],
            "outcome": item["outcome"],
        }
        for item in json.loads(path.read_text())
        if (item["workload"]["batch"], item["workload"]["seq"]) == (batch, seq)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", type=Path)
    parser.add_argument("--baseline", help="BATCHxSEQ of the workload")
    args = parser.parse_args()
    reports = [arm_report(folder.resolve()) for folder in args.stages]
    # Arms are comparable only when they share the workload, bounds and snapshot.
    shared = {
        "workload": {json.dumps(r["workload"], sort_keys=True) for r in reports},
        "bounds": {
            json.dumps(r["tolerance_bounds"], sort_keys=True) for r in reports if r["tolerance_bounds"]
        },
        "snapshot": {r["experience_snapshot_sha256"] for r in reports if r["experience_snapshot_sha256"]},
    }
    output = {"arms": reports, "shared": {key: sorted(value) for key, value in shared.items()}}
    if args.baseline:
        output["direct_reuse_without_the_model"] = baseline(args.baseline)
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if any(len(value) != 1 for value in shared.values()):
        print("WARNING: the arms do not share a workload, bounds or experience snapshot", file=sys.stderr)
