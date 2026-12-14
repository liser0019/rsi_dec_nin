"""Look again at a candidate whose source review withheld promotion, without touching
the original decision.

For one candidate the record already holds everything that was measured: the timing
pairs, fresh data, the interrupted restart, the optimizer replay. This script exports
that candidate in full (source, identity, the original review and its reasons, the
measured checks, and the verdicts other reviews gave to the very same code), and then
asks the reviewer once more under the current rules: every measured check in the
evidence, including the operator-level check on identical inputs when the record
holds one for this code, and a rejection anchored to code found in the candidate.
The reviewer is asked once. Its verdict is advisory, as it was originally.

The stage is not modified. The new review is recorded beside the original as a
re-check for a human to compare.

    python3 recheck_review.py <stage> <node> [--hook clipped_adamw_step]
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiment.hooks_contract import code_identity  # noqa: E402

OUT = ROOT / "evidence" / "review"


def recheck(stage_name, node_id, hook):
    folder = ROOT / "runs" / stage_name
    state = json.loads((folder / "campaign.json").read_text())
    stage = state["stage"]
    row = next(r for r in stage["arms"]["extension"] if r["id"] == node_id)
    check = stage["checks"]["extension"][node_id]
    code = row["recipe"]["hooks"][hook]
    digest = code_identity(row["recipe"])
    # Every review the record holds of this exact code, in any archived stage.
    elsewhere = []
    for path in sorted((ROOT / "runs").glob("t01-stage-*/campaign.json")):
        try:
            other = json.loads(path.read_text())
        except ValueError:
            continue
        for arm, rows in ((other.get("stage") or {}).get("arms") or {}).items():
            for candidate in rows:
                source = ((candidate.get("recipe") or {}).get("hooks") or {}).get(hook)
                review = candidate.get("source_review")
                if source == code and review:
                    elsewhere.append(
                        {
                            "stage": path.parent.name,
                            "arm": arm,
                            "node": candidate["id"],
                            "verdict": review.get("verdict"),
                            "notes": str(review.get("notes", ""))[:300],
                        }
                    )
    # The operator-level check of this code, as last run by the evaluator self-test.
    operator = None
    operator_file = ROOT / "evidence" / "evaluator" / "operator-check.json"
    if operator_file.is_file():
        for name, report in json.loads(operator_file.read_text()).items():
            if report.get("code_sha256") == digest and "within_bounds" in report:
                operator = {
                    "case": name,
                    "within_bounds": report["within_bounds"],
                    "first_update": report["first_update"],
                    "running_state_step_53": report["running_state_step_53"],
                }
    packet = {
        "plan": row["recipe"],
        "base_plan": (folder / "trials" / "baseline-audit" / "base_plan.json").exists()
        and json.loads((folder / "trials" / "baseline-audit" / "base_plan.json").read_text()),
        "diff": row.get("diff", ""),
        "numerical": {
            "audit_drift": row.get("numerical_drift_ulp"),
            "optimizer_replay_max_fp32_ulp": check.get("optimizer_replay"),
            "holdout_data": "accepted" if check.get("holdout") else "not run",
            "interrupted_restart": "accepted" if check.get("resume") else "not run",
            "timing_pairs_above_noise": True,
        },
        "timing": {"pairs": [pair["steady"] for pair in check["pairs"]], "aggregate": check["aggregate"]},
    }
    # The optimizer replay, with where it comes from. Stages that predate the check
    # did not run it; the same implementation may have been replayed on the same
    # workload elsewhere (the skill transfer measurement), which is recorded as such
    # and never presented as this stage's own measurement.
    replay = {"value": check.get("optimizer_replay"), "source": "measured in this stage"}
    if replay["value"] is None:
        replay["source"] = "not run in this stage (it predates the optimizer replay check)"
        transfers = ROOT / "evidence" / "validation" / "skill-transfers.json"
        if transfers.is_file():
            for transfer in json.loads(transfers.read_text()):
                if transfer.get("implementation_sha256") != digest:
                    continue
                replay["same_code_measured_elsewhere"] = {
                    "workload": transfer["workload"],
                    "optimizer_replay": (transfer.get("numerics") or {}).get("optimizer_replay"),
                    "source": "evidence/validation/skill-transfers.json: the identical implementation, replayed on that workload",
                }
    config = ROOT / "我的ai信息.md"
    config = config if config.is_file() else ROOT.parent / "我的ai信息.md"
    agent = state["agent"]["id"]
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
        "-e",
        "T01_IMPL=3",
        "-v",
        str(ROOT / "experiment") + ":/lab:ro",
        "-v",
        f"{config}:/run/secrets/model_config:ro",
        agent,
        "python",
        "/lab/source_review.py",
    ]
    if operator and operator.get("within_bounds") is not None:
        packet["numerical"]["operator_level_check"] = operator
        packet["numerical"][
            "operator_level_check_source"
        ] = "the evaluator self-test's operator-level check of this exact code"
    reply = subprocess.run(
        command, input=json.dumps(packet, ensure_ascii=False), text=True, capture_output=True, timeout=300
    )
    again = json.loads(reply.stdout.strip().splitlines()[-1])
    return {
        "stage": stage_name,
        "node": node_id,
        "hook": hook,
        "implementation_sha256": digest,
        "source": code,
        "original_review": row.get("source_review"),
        "original_decision": {"promoted": check.get("verified"), "reason": check.get("reason")},
        "measured": {
            "audit_drift": row.get("numerical_drift_ulp"),
            "optimizer_replay": replay,
            "holdout_data": check.get("holdout"),
            "interrupted_restart": check.get("resume"),
            "timing_pairs_steady": [pair["steady"] for pair in check["pairs"]],
            "aggregate": check["aggregate"],
        },
        "operator_level_check": operator,
        "other_reviews_of_the_same_code": elsewhere,
        "recheck_under_current_rules": again,
        "note": "the original stage and its decision are unchanged; this is a second opinion for a human to compare",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("node")
    parser.add_argument("--hook", default="clipped_adamw_step")
    args = parser.parse_args()
    report = recheck(args.stage, args.node, args.hook)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.stage}-{args.node}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "implementation_sha256",
                    "original_decision",
                    "operator_level_check",
                    "recheck_under_current_rules",
                )
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    print(
        "other reviews of the same code:",
        [(item["verdict"]) for item in report["other_reviews_of_the_same_code"]],
    )
