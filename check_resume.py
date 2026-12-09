"""Smoke check for the trusted baseline image, not a candidate evaluator."""

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path

import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = ("loss_metrics/global_avg_loss", "grad_norm")


def run_training(root: Path, name: str, trajectory: str, steps: int, *options: str) -> None:
    command = [
        "./run_train.sh",
        "--dump-folder",
        str(root / trajectory),
        "--training.steps",
        str(steps),
        "--training.local-batch-size",
        "1",
        "--training.seq-len",
        "128",
        "--lr-scheduler.total-steps",
        "6",
        "--debug.seed",
        "42",
        "--debug.deterministic",
        "--metrics.enable-tensorboard",
        "--metrics.log-freq",
        "1",
        "--checkpoint.enable",
        "--checkpoint.interval",
        "3",
        *options,
    ]
    log_path = root / f"{name}.log"
    with log_path.open("w") as output:
        print(f"{name}: {log_path}", flush=True)
        subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=True)


def collect(trajectory: Path) -> dict:
    values = {tag: {} for tag in TAGS}
    for path in (trajectory / "tb").rglob("events.out.tfevents.*"):
        events = EventAccumulator(str(path))
        events.Reload()
        for tag in TAGS:
            for point in events.Scalars(tag):
                if point.step in values[tag] or not math.isfinite(point.value):
                    raise ValueError(f"Invalid point at {path}: {tag}, step {point.step}")
                values[tag][point.step] = point.value
    for tag, points in values.items():
        if sorted(points) != list(range(1, 7)):
            raise ValueError(f"Incomplete {trajectory.name} trajectory for {tag}")
    return values


def main() -> None:
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The baseline requires exactly one visible GPU")
    root = Path(tempfile.mkdtemp(prefix="resume-", dir=os.getenv("RESULTS_DIR", "/results")))
    print(f"GPU: {torch.cuda.get_device_name(0)}; artifacts: {root}", flush=True)
    run_training(root, "continuous", "continuous", 6)
    run_training(root, "before_restart", "split", 3)
    run_training(root, "after_restart", "split", 6, "--checkpoint.load-step", "3")
    full = collect(root / "continuous")
    if full != collect(root / "split"):
        raise ValueError("Resumed loss or gradient norm differs from the continuous run")
    result = {
        "status": "ok",
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "metrics": full,
    }
    (root / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"PASS: all six loss and gradient norm values match; {root}/result.json")


if __name__ == "__main__":
    main()
