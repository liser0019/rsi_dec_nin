"""Validation beyond the 20-step search task: a longer schedule, and start-up cost.

These runs are NOT part of the search contract and never feed a promotion. They
answer two questions about a retained implementation:

  * does it stay numerically close to the original configuration, and fast, over a
    longer schedule (default 100 updates)?
  * how much of the end-to-end time is fixed start-up, and does kernel compilation
    add to it (a cold Triton cache versus a warm one)?

    python3 validate_long_run.py --candidate <hooks.json> --base-plan <plan.json>
    python3 validate_long_run.py --summarize <output directory>   # no GPU needed

The optimizer replay is judged twice: against the budget calibrated on the 6-step
audit (the search task's rule) and against a budget calibrated at the same length
(the original implementation's own deviation over the same 100 updates). More
samples give a larger maximum, so only the second is a like-for-like comparison.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiment import numerics  # noqa: E402
from experiment.impl_contract import BASELINE  # noqa: E402
from verify import adamw_replay  # noqa: E402

OUT = ROOT / "evidence" / "validation"
ORIGINAL_RECIPE = {"hypothesis": "基线：最初原版", "claim": "最初原版", "hooks": {}}


def worker(
    folder,
    recipe,
    base_plan,
    mode,
    steps=None,
    cache=None,
    impl="3",
    model="1.7B",
    shape="2x512",
    optimizer=None,
    holdout=False,
):
    """One evaluator run; returns the worker's result and the container's wall time."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "recipe.json").write_text(json.dumps(recipe))
    (folder / "base_plan.json").write_text(json.dumps(base_plan))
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
        "/tmp:rw,exec,nosuid,nodev,mode=1777,size=3g",
    ]
    if cache is not None:
        command += ["-v", f"{cache}:/cache", "-e", "TRITON_CACHE_DIR=/cache"]
    else:
        command += ["-e", "TRITON_CACHE_DIR=/tmp/triton"]
    if steps:
        command += ["-e", f"T01_VALIDATION_STEPS={steps}"]
    if optimizer:
        # A known-correct optimizer run as a calibration member.
        command += ["-e", f"T01_VALIDATION_OPTIMIZER={optimizer}"]
    command += [
        "-e",
        "HOME=/tmp",
        "-e",
        f"T01_MODEL={model}",
        "-e",
        f"T01_IMPL={impl}",
        "-e",
        f"T01_SHAPE={shape}",
        "-v",
        f"{ROOT / 'experiment'}:/lab:ro",
        "-v",
        f"{ROOT / 'assets/qwen3-tokenizer'}:/tokenizer:ro",
        "-v",
        f"{folder}:/out",
        "pretrain-infra/evaluator:local",
        "python",
        "/lab/worker.py",
        "--mode",
        mode,
    ] + (["--holdout"] if holdout else [])

    started = time.monotonic()
    with (folder / f"{mode}.log").open("w") as log:
        code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=1200).returncode
    wall = time.monotonic() - started
    if code:
        raise SystemExit(f"{folder.name} failed; see {folder / (mode + '.log')}")
    result = json.loads((folder / f"{mode}.json").read_text())
    return result, wall


def run(candidate, base_plan, steps, work):
    original_plan = BASELINE
    results = {}
    for side, recipe, plan in (
        ("original", ORIGINAL_RECIPE, original_plan),
        ("candidate", candidate, base_plan),
    ):
        results[f"audit-{side}"] = worker(work / f"audit-{steps}-{side}", recipe, plan, "audit", steps)[0]
    for name, recipe, plan in (
        ("b1", ORIGINAL_RECIPE, original_plan),
        ("c1", candidate, base_plan),
        ("c2", candidate, base_plan),
        ("b2", ORIGINAL_RECIPE, original_plan),
    ):
        results[f"time-{name}"] = worker(work / f"time-{steps}-{name}", recipe, plan, "time", steps)
    cache = work / "triton-cache"
    cache.mkdir(exist_ok=True)
    cache.chmod(0o777)  # the sandbox runs as another uid
    results["start-original"] = worker(work / "start-original", ORIGINAL_RECIPE, original_plan, "time")
    results["start-cold"] = worker(work / "start-cold", candidate, base_plan, "time", cache=cache)
    results["start-warm"] = worker(work / "start-warm", candidate, base_plan, "time", cache=cache)
    return results


def load(work, steps):
    """Read back a finished run directory (the layout `run` writes, or the equivalent
    names used by an earlier manual run). Container wall times are taken from
    `walls.json` when the directory has it."""
    walls = json.loads((work / "walls.json").read_text()) if (work / "walls.json").is_file() else {}
    results = {}
    for folder in sorted(path for path in work.iterdir() if path.is_dir()):
        for mode in ("audit", "time"):
            if not (folder / f"{mode}.json").is_file():
                continue
            name = folder.name
            if mode == "audit":
                key = "audit-original" if "original" in name else "audit-candidate"
            elif any(word in name for word in ("original", "cold", "warm")):
                part = next(word for word in ("original", "cold", "warm") if word in name)
                key = "start-" + part
            else:
                key = "time-" + name.rsplit("-", 1)[-1]
            entry = (json.loads((folder / f"{mode}.json").read_text()), walls.get(name))
            if key not in results or entry[1] is not None:
                results[key] = entry
    return results


def summarize(results, steps):
    original, candidate = results["audit-original"][0], results["audit-candidate"][0]
    losses = [
        abs(b["loss"] - a["loss"]) / abs(a["loss"]) for a, b in zip(original["metrics"], candidate["metrics"])
    ]
    norms = [
        abs(b["grad_norm"] - a["grad_norm"]) / abs(a["grad_norm"])
        for a, b in zip(original["metrics"], candidate["metrics"])
    ]
    try:
        numerics.compare_trajectory(original, candidate)
        trajectory = "within the search task's bounds"
    except ValueError as exc:
        trajectory = f"outside the search task's bounds: {exc}"
    calibrated_on_6_steps = next(
        (
            json.loads(path.read_text())["stage"]["tolerance"]["optimizer_baseline_ulp"]
            for path in sorted((ROOT / "runs").glob("t01-stage-*/campaign.json"))
            if "optimizer_baseline_ulp" in json.loads(path.read_text()).get("stage", {}).get("tolerance", {})
        ),
        None,
    )
    verdicts = {}
    for side, audit in (("original", original), ("candidate", candidate)):
        own = adamw_replay(audit, None, total_steps=steps)["max_fp32_ulp"]
        try:
            adamw_replay(audit, calibrated_on_6_steps, total_steps=steps)
            at_task_budget = "pass"
        except ValueError as exc:
            at_task_budget = f"fail: {str(exc)[:120]}"
        verdicts[side] = {"max_fp32_ulp": own, "against_the_6_step_budget": at_task_budget}
    same_length = {k: v * 2**29 for k, v in verdicts["original"]["max_fp32_ulp"].items()}
    try:
        adamw_replay(candidate, same_length, total_steps=steps)
        verdicts["candidate"]["against_a_budget_calibrated_at_the_same_length"] = "pass"
    except ValueError as exc:
        verdicts["candidate"]["against_a_budget_calibrated_at_the_same_length"] = f"fail: {str(exc)[:120]}"
    ratios = []
    for b, c in (("b1", "c1"), ("b2", "c2")):
        ratios.append(results[f"time-{b}"][0]["steady_seconds"] / results[f"time-{c}"][0]["steady_seconds"])
    startup = {}
    for key in ("start-original", "start-cold", "start-warm"):
        result, wall = results[key]
        startup[key] = {
            "container_wall_seconds": round(wall, 1) if wall else None,
            "steady_seconds_20_steps": round(result["steady_seconds"], 2),
            "seconds_outside_the_timed_window": round(wall - result["steady_seconds"], 1) if wall else None,
        }
    return {
        "schedule": {"updates": steps, "note": "validation only; not the 20-step search task"},
        "speed": {
            "pairs_original_over_candidate": [round(r, 4) for r in ratios],
            "median": round(statistics.median(ratios), 4),
        },
        "loss_relative_difference": {
            "max_over_all_updates": round(max(losses), 6),
            "at_updates": {str(s): round(losses[s - 1], 6) for s in (6, 20, 50, 100) if s <= steps},
        },
        "gradient_norm_relative_difference_max": round(max(norms), 3),
        "trajectory_check": trajectory,
        "optimizer_replay": verdicts,
        "start_up": startup,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--base-plan", type=Path)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--work", type=Path, default=Path("/tmp/opencode/long-run"))
    parser.add_argument("--summarize", type=Path, help="summarise an existing run directory, no GPU needed")
    args = parser.parse_args()
    if args.summarize:
        summary = summarize(load(args.summarize, args.steps), args.steps)
    else:
        summary = summarize(
            run(
                json.loads(args.candidate.read_text()),
                json.loads(args.base_plan.read_text()),
                args.steps,
                args.work,
            ),
            args.steps,
        )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "long-run-and-start-up.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
