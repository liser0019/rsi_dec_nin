"""Measure how far two KNOWN-CORRECT implementations drift from each other.

The numerical gate allows for legal rounding. Its size cannot be guessed: it has to
be measured between implementations that are both correct. This script runs such
pairs and records their drift, so a candidate's drift can be read against an envelope
rather than against an assumed exactness.

  * two of PyTorch's own AdamW kernels (fused and foreach) under the same plan,
    on each model size;
  * the same pair over a longer schedule (100 updates), where a chaotic cascade has
    longer to amplify rounding.

    python3 calibrate_numerics.py             # needs the GPU (about 8 minutes)
    python3 calibrate_numerics.py --summarize DIR   # read back an earlier run

A candidate is then judged by comparing its drift with the drift of these pairs.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiment.impl_contract import BASELINE  # noqa: E402
from verify import adamw_replay  # noqa: E402

OUT = ROOT / "evidence" / "validation"
REFERENCE_CE = BASELINE["ce"]


def drift(reference, candidate):
    """(worst relative loss difference, worst relative gradient-norm difference)."""
    losses = [
        abs(b["loss"] - a["loss"]) / abs(a["loss"])
        for a, b in zip(reference["metrics"], candidate["metrics"])
    ]
    norms = [
        abs(b["grad_norm"] - a["grad_norm"]) / abs(a["grad_norm"])
        for a, b in zip(reference["metrics"], candidate["metrics"])
    ]
    return {"loss": max(losses), "grad_norm": max(norms)}


def worker(folder, recipe, base_plan, mode, model, impl, steps=None):
    """One evaluator run with an explicit contract and model size."""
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
        "-e",
        "TRITON_CACHE_DIR=/tmp/triton",
        "-e",
        "HOME=/tmp",
        "-e",
        f"T01_MODEL={model}",
        "-e",
        f"T01_IMPL={impl}",
    ]
    if steps:
        command += ["-e", f"T01_VALIDATION_STEPS={steps}"]
    command += [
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
    ]
    with (folder / f"{mode}.log").open("w") as log:
        if subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=1500).returncode:
            raise SystemExit(f"{folder.name} failed; see {folder / (mode + '.log')}")
    return json.loads((folder / f"{mode}.json").read_text())


def pair(name, model, plan, steps=None):
    """Fused against foreach AdamW under `plan` (a T02 plan in both cases)."""
    work = Path("/tmp/opencode/calibration")
    audits = {
        key: worker(work / f"{name}-{key}", {**plan, "optimizer_impl": key}, {}, "audit", model, "2", steps)
        for key in ("fused", "foreach")
    }
    return {
        "model": model,
        "updates": len(audits["fused"]["metrics"]),
        "compared": "PyTorch fused AdamW against PyTorch foreach AdamW, same plan",
        "drift": drift(audits["fused"], audits["foreach"]),
        "optimizer_replay_max_fp32_ulp": {
            key: adamw_replay(audit, None, total_steps=len(audit["metrics"]))["max_fp32_ulp"]
            for key, audit in audits.items()
        },
    }


def run():
    incumbent = json.loads((ROOT / "runs/t01-stage-da5c3d99f806-r9/best/recipe.json").read_text())
    original = {
        **BASELINE,
        "activation_checkpoint": "selective",
        "fsdp_reshard_after_forward": "default",
        "grad_reduce_impl": "fsdp",
    }
    return {
        "note": "both members of every pair are known-correct implementations; a candidate's drift is read against these",
        "pairs": [
            pair("qwen3-0.6b-6-updates", "0.6B", incumbent),
            pair("qwen3-1.7b-6-updates", "1.7B", original),
            pair("qwen3-1.7b-100-updates", "1.7B", original, steps=100),
        ],
    }


def summarize(directory):
    directory = Path(directory)
    plan = json.loads((directory / "base06.json").read_text())
    plan["optimizer_impl"] = "fused"
    short = {
        "model": "0.6B",
        "updates": 6,
        "compared": "PyTorch fused AdamW against PyTorch foreach AdamW, under the 0.6B incumbent plan",
        "drift": drift(
            json.loads((directory / "cal06-fused/audit.json").read_text()),
            json.loads((directory / "cal06-foreach/audit.json").read_text()),
        ),
        "optimizer_replay_max_fp32_ulp": {
            key: adamw_replay(json.loads((directory / f"cal06-{key}/audit.json").read_text()))["max_fp32_ulp"]
            for key in ("fused", "foreach")
        },
    }
    long = {
        "model": "1.7B",
        "updates": 100,
        "compared": "PyTorch fused AdamW against PyTorch foreach AdamW, under the original plan",
        "drift": drift(
            json.loads((directory / "cal17-fused/audit.json").read_text()),
            json.loads((directory / "cal17-foreach/audit.json").read_text()),
        ),
        "optimizer_replay_max_fp32_ulp": {
            key: adamw_replay(
                json.loads((directory / f"cal17-{key}/audit.json").read_text()), None, total_steps=100
            )["max_fp32_ulp"]
            for key in ("fused", "foreach")
        },
    }
    fused_kernel = {
        "model": "0.6B",
        "updates": 6,
        "compared": "the fused clipping-and-AdamW kernel verified on 1.7B (n111) against the 0.6B incumbent plan",
        "drift": drift(
            json.loads((directory / "mig-audit-base/audit.json").read_text()),
            json.loads((directory / "mig-audit-hook/audit.json").read_text()),
        ),
        "optimizer_replay_max_fp32_ulp": {
            "incumbent": adamw_replay(json.loads((directory / "mig-audit-base/audit.json").read_text()))[
                "max_fp32_ulp"
            ],
            "fused_kernel": adamw_replay(json.loads((directory / "mig-audit-hook/audit.json").read_text()))[
                "max_fp32_ulp"
            ],
        },
    }
    report = {
        "note": "both members of every pair are known-correct implementations; a candidate's drift is read against these",
        "pairs": [short, long],
        "candidate": fused_kernel,
    }
    if all((directory / f"cal20-{key}/time.json").is_file() for key in ("fused", "foreach")):
        # The same known-correct pair over the 20-update schedule the search task uses.
        load = lambda name: json.loads((directory / name / "time.json").read_text())
        twenty = load("cal20-fused")
        report["pairs"].insert(
            1,
            {
                "model": "0.6B",
                "updates": len(twenty["metrics"]),
                "compared": "PyTorch fused AdamW against PyTorch foreach AdamW, under the 0.6B incumbent plan",
                "drift": drift(twenty, load("cal20-foreach")),
            },
        )
        kernels = {}
        for label, name in (
            ("the human-written reference fused kernel", "m3-ref"),
            ("the fused kernel verified on 1.7B (n111)", "m2-c1"),
        ):
            if (directory / name / "time.json").is_file():
                run = load(name)
                kernels[label] = {
                    "drift": drift(twenty, run),
                    "grad_norm_at_the_spike": {
                        "step": 7,
                        "native": round(twenty["metrics"][6]["grad_norm"], 3),
                        "kernel": round(run["metrics"][6]["grad_norm"], 3),
                    },
                }
        if kernels:
            report["candidate"]["over_20_updates_against_the_native_path"] = kernels
    if all(
        (directory / f"m2-{name}/time.json").is_file()
        for name in ("b1", "b2", "b3", "b4", "c1", "c2", "c3", "c4")
    ):
        # The same candidate transferred without any model call, timed in four
        # alternating pairs against the incumbent it was added to.
        import statistics

        def seconds(name):
            return json.loads((directory / f"m2-{name}/time.json").read_text())["steady_seconds"]

        ratios = [
            seconds(b) / seconds(c) for b, c in (("b1", "c1"), ("c2", "b2"), ("b3", "c3"), ("c4", "b4"))
        ]
        report["candidate"]["speed_against_the_incumbent"] = {
            "pairs": [round(ratio, 4) for ratio in ratios],
            "median": round(statistics.median(ratios), 4),
            "how": "the kernel verified on 1.7B, unchanged, added to the 0.6B incumbent; no model call",
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize", type=Path)
    args = parser.parse_args()
    report = summarize(args.summarize) if args.summarize else run()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "known-correct-envelopes.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
