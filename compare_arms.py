"""Compare research arms run on the same workload: what did each way of working cost?

Reads finished stages and reports, per arm, what the search cost and what it found.
The final speed-up is only one of the numbers; the others say how much research it
took to get there. With several runs of the same arm, each value is listed with its
median and range, so one lucky or unlucky run shows up as such.

    python3 compare_arms.py <stage> [<stage> ...] [--baseline BxS]

A stage is one run of one arm. The direct reuse of a skill without any model call,
when it was measured on the same workload, is listed beside the arms as a baseline.
"""

import argparse
import json
from collections import defaultdict
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiment import numerics  # noqa: E402
from experiment.hooks_contract import code_identity  # noqa: E402

COMPARED = (
    "numerically_correct",
    "round_of_first_confirmed_improvement",
    "gpu_seconds_to_first_confirmation",
    "gpu_seconds_search",
    "gpu_seconds_full_confirmation",
    "gpu_seconds_shared_stage_cost",
    "gpu_seconds_total_including_controls_and_calibration",
    "model_tokens_proposals",
    "model_tokens_review",
    "best_confirmed_speedup",
    "round_of_first_measured_improvement",
    "gpu_seconds_to_first_measured_improvement",
    "best_measured_steady_speedup",
    "confirmed_improvements_also_within_the_archived_bounds",
    "proposals_identical_to_an_earlier_rejected_one",
    "proposals_against_a_recorded_negative_result",
    "skill_reuse_attempts",
)


def strategies(reports):
    """Per way of working, summed over the runs given (adaptive stages only)."""
    summary = {}
    for report in reports:
        for name, values in report["by_strategy"].items():
            total = summary.setdefault(name, defaultdict(int))
            for key, value in values.items():
                if isinstance(value, (int, float)) and value is not None:
                    total[key] += value
    return {name: dict(values) for name, values in summary.items()}


def within_archived_bounds(folder, pairs):
    """Would the timing pairs of a confirmed candidate also pass the bounds archived
    for the original 2x512 task, which are tighter than what some workloads calibrate?"""
    for pair in pairs:
        try:
            runs = [
                json.loads((folder / pair[key]).with_name("time-accepted.json").read_text())
                for key in ("b_artifact", "c_artifact")
            ]
            numerics.compare_trajectory(*runs)
        except (ValueError, KeyError, OSError):
            return False
    return True


def arm_report(folder):
    state = json.loads((folder / "campaign.json").read_text())
    stage = state["stage"]
    ledger = json.loads((folder / "gpu-ledger.json").read_text())
    rows = stage["arms"]["extension"]
    checks = stage["checks"].get("extension", {})
    verified = [row for row in rows if checks.get(row["id"], {}).get("verified")]
    first = verified[0] if verified else None
    # Everything a promotion needs except the advisory review: the four timing pairs
    # above the noise threshold, fresh data and an interrupted restart. The review is
    # a separate model session and its verdict varies between runs, so the two are
    # reported apart.
    measured = [
        row for row in rows if (checks.get(row["id"], {}).get("holdout") and checks[row["id"]].get("resume"))
    ]
    first_measured = measured[0] if measured else None
    # A proposal repeats earlier work when its code is identical to a proposal this
    # arm already had rejected.
    seen, repeats = {}, 0
    for row in rows:
        if not ((row.get("recipe") or {}).get("hooks") or {}):
            continue
        digest = code_identity(row["recipe"])
        if seen.get(digest):
            repeats += 1
        seen.setdefault(digest, row.get("scout") is None)
    # Working against the record: reusing a skill that is not recommended here, or
    # rewriting a hook for which the record holds a negative result on this workload.
    skills = (stage.get("experience_snapshot") or {}).get("skills") or []
    against_record = 0
    for row in rows:
        changed = row.get("changed_hooks") or []
        reused = row.get("reused_skill")
        not_recommended = [
            skill for skill in skills if str(skill.get("applicability", "")).startswith("not_recommended")
        ]
        if reused and any(skill["id"] == reused for skill in not_recommended):
            against_record += 1
        elif not reused and any(skill.get("hook") in changed for skill in not_recommended):
            against_record += 1
    attempts = {}
    for row in rows:
        hooks = (row.get("recipe") or {}).get("hooks") or {}
        for hook in row.get("changed_hooks") or hooks:
            attempts[hook] = attempts.get(hook, 0) + 1

    def seconds_in(arm, buckets):
        return round(
            sum(job["seconds"] for job in ledger.values() if job["arm"] == arm and job["bucket"] in buckets)
        )

    # Model tokens, by what they were spent on. A proposal's tokens are on its row;
    # a review's are on its check (a second review after a rejection is recorded
    # as `first_review.api_tokens`). Stages that predate the recording show None.
    review_tokens = []
    for check in checks.values():
        review = check.get("source_review") or {}
        if check.get("review_reused"):
            # An acceptance taken from the cache cost its review earlier, not in this stage.
            continue
        if review.get("api_tokens") is not None:
            review_tokens.append(review["api_tokens"])
        if (review.get("first_review") or {}).get("api_tokens") is not None:
            review_tokens.append(review["first_review"]["api_tokens"])
    reviews_run = sum(1 for check in checks.values() if not check.get("review_reused"))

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
        "best_confirmed_steady_speedup": max(
            (checks[row["id"]]["aggregate"]["steady"] for row in verified), default=None
        ),
        "confirmed_improvements_also_within_the_archived_bounds": sum(
            within_archived_bounds(folder, checks[row["id"]]["pairs"]) for row in verified
        ),
        "round_of_first_measured_improvement": rows.index(first_measured) + 1 if first_measured else None,
        "gpu_seconds_to_first_measured_improvement": (
            checks[first_measured["id"]].get("gpu_seconds_at_decision") if first_measured else None
        ),
        "best_measured_steady_speedup": max(
            (checks[row["id"]]["aggregate"]["steady"] for row in measured), default=None
        ),
        "round_of_first_confirmed_improvement": rows.index(first) + 1 if first else None,
        "gpu_seconds_to_first_confirmation": (
            checks[first["id"]].get("gpu_seconds_at_decision") if first else None
        ),
        # GPU time of the extension arm by what it bought: trying proposals (a
        # short audit and one timing pair each) and the full confirmation of a
        # candidate that passed (four pairs, fresh data, an interrupted restart).
        "gpu_seconds_search": seconds_in("extension", {"search"}),
        "gpu_seconds_full_confirmation": seconds_in("extension", {"confirmation"}),
        # What every arm of the stage shares: numerical calibration, the noise
        # measurement, the incumbent's profile and the final pairs against the
        # original configuration. Not attributable to one proposal.
        "gpu_seconds_shared_stage_cost": seconds_in("shared", {"setup", "final"}),
        "gpu_seconds_by_arm_and_bucket": {
            f"{arm}/{bucket}": round(
                sum(
                    job["seconds"] for job in ledger.values() if job["arm"] == arm and job["bucket"] == bucket
                )
            )
            for arm, bucket in sorted({(job["arm"], job["bucket"]) for job in ledger.values()})
        },
        "gpu_seconds_total_including_controls_and_calibration": round(
            sum(job["seconds"] for job in ledger.values())
        ),
        "model_tokens_proposals": sum(row.get("api_tokens") or 0 for row in rows),
        "model_tokens_review": sum(review_tokens) if len(review_tokens) >= reviews_run else None,
        "reviews_whose_tokens_are_recorded": f"{len(review_tokens)} of {reviews_run}",
        "model_tokens": sum(row.get("api_tokens") or 0 for row in rows)
        + (sum(review_tokens) if len(review_tokens) >= reviews_run else 0),
        "proposals_identical_to_an_earlier_rejected_one": repeats,
        "proposals_against_a_recorded_negative_result": against_record,
        "skill_reuse_attempts": sum(1 for row in rows if row.get("reused_skill")),
        "attempts_on_each_hook": attempts,
        "by_strategy": by_strategy(folder),
    }


def by_strategy(folder):
    """Cost and outcome per way of obtaining a proposal, inside one stage.

    reuse   -- the controller submitted a skill's code unchanged; no model call
    adapt   -- the model worked with reference code
    explore -- the model worked from text experience only
    Stages that predate the adaptive controller are labelled by their experience form.
    """
    state = json.loads((folder / "campaign.json").read_text())
    stage = state["stage"]
    ledger = json.loads((folder / "gpu-ledger.json").read_text())
    checks = stage["checks"].get("extension", {})
    rows = stage["arms"]["extension"]
    groups = {}
    for row in rows:
        name = row.get("strategy") or stage.get("experience") or "none"
        groups.setdefault(name, []).append(row)
    summary = {}
    for name, members in groups.items():
        seconds = 0.0
        for key, job in ledger.items():
            if any(key == f"{row['id']}-audit" or key.startswith(f"{row['id']}-scout") for row in members):
                seconds += job["seconds"]
        measured = [row for row in members if checks.get(row["id"], {}).get("holdout")]
        summary[name] = {
            "proposals": len(members),
            "numerically_correct": sum(1 for row in members if row.get("scout") is not None),
            "measured_improvements": len(measured),
            "promoted": sum(1 for row in measured if checks[row["id"]].get("verified")),
            "best_measured_steady_speedup": max(
                (checks[row["id"]]["aggregate"]["steady"] for row in measured), default=None
            ),
            "model_tokens": sum(row.get("api_tokens") or 0 for row in members),
            "gpu_seconds_audit_and_first_timing": round(seconds),
        }
    return summary


def by_form(reports):
    groups = {}
    for report in reports:
        groups.setdefault(report["experience"], []).append(report)
    summary = {}
    for form, runs in groups.items():
        values = {}
        for key in COMPARED:
            found = [run[key] for run in runs if run[key] is not None]
            values[key] = {
                "values": found,
                "median": statistics.median(found) if found else None,
                "range": [min(found), max(found)] if found else None,
            }
        summary[form] = {
            "runs": len(runs),
            "proposals_per_run": sorted({run["proposals"] for run in runs}),
            "runs_with_a_confirmed_improvement": sum(1 for run in runs if run["confirmed_improvement"]),
            "runs_with_a_measured_improvement": sum(
                1 for run in runs if run["round_of_first_measured_improvement"]
            ),
            **values,
        }
    return summary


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
            "full_confirmation": item.get("full_confirmation"),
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
    output = {
        "arms": reports,
        "by_form": by_form(reports),
        "by_strategy": strategies(reports),
        "shared": {key: sorted(value) for key, value in shared.items()},
    }
    if args.baseline:
        output["direct_reuse_without_the_model"] = baseline(args.baseline)
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if any(len(value) != 1 for value in shared.values()):
        print("WARNING: the arms do not share a workload, bounds or experience snapshot", file=sys.stderr)
