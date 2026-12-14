"""The GPU budget of one batch of runs, read from the ledgers the runs themselves keep.

    python3 batch_budget.py experiments/skills-increment/preregistration.json [--add <run dir> ...]

The registration lists the run directories (or name prefixes) that belong to the batch
and the budget in GPU seconds. Every run records each container's wall time in its
`gpu-ledger.json`; this only adds them up, so the number cannot drift from the record.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def seconds(folder):
    ledger = folder / "gpu-ledger.json"
    if not ledger.is_file():
        return None, None
    jobs = json.loads(ledger.read_text())
    return round(sum(job["seconds"] for job in jobs.values())), len(jobs)


def report(registration, extra=()):
    names = list(registration["runs"]) + list(extra)
    rows, total, pending = [], 0, []
    for name in names:
        matches = (
            sorted(p for p in (ROOT / "runs").glob(name) if p.is_dir())
            if not name.startswith("runs/")
            else [ROOT / name]
        )
        matches = [p for p in matches if not p.name.startswith("discarded")]
        if not matches:
            pending.append(name)
            continue
        for folder in matches:
            used, jobs = seconds(folder)
            if used is None:
                pending.append(folder.name)
                continue
            total += used
            rows.append({"run": folder.name, "gpu_seconds": used, "jobs": jobs})
    budget = registration["gpu_budget_seconds"]
    return {
        "budget_gpu_seconds": budget,
        "used_gpu_seconds": total,
        "used_hours": round(total / 3600, 2),
        "remaining_gpu_seconds": budget - total,
        "runs": rows,
        "registered_but_not_started": pending,
        "rule": registration["budget_rule"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("registration", type=Path)
    parser.add_argument(
        "--add", nargs="*", default=[], help="run directories of this batch not yet in the registration"
    )
    args = parser.parse_args()
    registration = json.loads(args.registration.read_text())
    print(json.dumps(report(registration, args.add), indent=2, ensure_ascii=False))
    sys.exit(0)
