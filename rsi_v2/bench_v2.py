"""P0/P2 Dual-NPU Real-Hardware Benchmark & Verification Suite for rsi_v2.

Runs inside a single `npu-run submit 2` lease (resident torchrun process reusing initial weights):
- --mode l2-suite  : Native vs L1-best vs L2 fused ops (FA2, RMSNorm, SwiGLU, chunk_ce, NPU AdamW)
                     at fixed batch=1 (4,096 tok/step) with full L1/L2 tiered verification.
- --mode batch-sol : Real-corpus multi-batch / grad-accum MFU & SOL ceiling exploration
                     (batch=2, batch=2+GA=2, batch=4 with chunk_ce + selective recompute).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from evolve import read, write
from rsi_v2.controller import evaluate_run_v2
from rsi_v2.space import NATIVE_V2, classify_tier, compact_summary, validate_v2

L1_BEST = validate_v2(
    dict(NATIVE_V2, f=[3, 2, 2], b=[2, 2, 3], retain=2, opt="bulk", chunks=1, sum=True, rms=False)
)

L2_SUITE_CANDIDATES: list[tuple[str, dict[str, Any]]] = [
    ("native", dict(NATIVE_V2)),
    ("l1best", dict(L1_BEST)),
    ("l2fa2rms", validate_v2(dict(L1_BEST, attn="fa2", rms=True))),
    ("l2swigluce", validate_v2(dict(L1_BEST, attn="fa2", rms=True, swiglu=True, chunk_ce=512))),
    ("l2fusedopt", validate_v2(dict(L1_BEST, attn="fa2", rms=True, swiglu=True, chunk_ce=512, opt="npu_fused", chunks=1))),
    ("l2foreach", validate_v2(dict(L1_BEST, attn="fa2", rms=True, swiglu=True, chunk_ce=512, opt="foreach", chunks=1))),
]


def run_queue(
    out_dir: Path,
    initial_pt: Path,
    jobs: list[tuple[str, dict[str, Any]]],
    *,
    seed: int = 7123,
    batch: int = 1,
    grad_accum: int = 1,
    windows: int = 2,
    steps: int = 10,
    warmup: int = 2,
    dataset: str = "synthetic",
    corpus: Path | None = None,
) -> list[dict[str, Any]]:
    """Launch resident dual-NPU rsi_v2.worker for a list of (name, program) jobs and evaluate."""
    out_dir.mkdir(parents=True, exist_ok=True)
    queue_dir = out_dir / "queue"
    queue_dir.mkdir(exist_ok=True)
    for f in queue_dir.glob("*.json"):
        f.unlink()

    env = dict(os.environ, OMP_NUM_THREADS="6", PYTORCH_NPU_ALLOC_CONF="expandable_segments:True")
    env.pop("OPENMLE_LLM_API_KEY", None)

    cmd = [
        "torchrun", "--standalone", "--nproc-per-node=2",
        "-m", "rsi_v2.worker",
        "--out", str(out_dir),
        "--program-queue", str(queue_dir),
        "--initial", str(initial_pt),
        "--seed", str(seed),
        "--batch", str(batch),
        "--grad-accum", str(grad_accum),
        "--windows", str(windows),
        "--steps", str(steps),
        "--warmup", str(warmup),
        "--dataset", dataset,
    ]
    if corpus is not None:
        cmd.extend(["--corpus", str(corpus)])

    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL)
    results: list[dict[str, Any]] = []
    ref_eval: dict[str, Any] | None = None
    ref_prefix: list[dict[str, Any]] | None = None

    try:
        for idx, (name, prog) in enumerate(jobs):
            payload: dict[str, Any] = {"name": name, "program": prog}
            if ref_prefix is not None and name != "native":
                payload["prefix"] = ref_prefix
            write(queue_dir / f"job{idx}.json", payload)

            done_path = queue_dir / f"done{idx}.json"
            t0 = time.monotonic()
            while not done_path.is_file():
                if proc.poll() is not None:
                    raise RuntimeError(f"worker exited prematurely (rc={proc.returncode}) during job {name}")
                if time.monotonic() - t0 > 420:
                    raise TimeoutError(f"job {name} timed out")
                time.sleep(0.3)
            elapsed = round(time.monotonic() - t0, 2)

            jdir = out_dir / name
            verdict_path = jdir / "verdict.json"
            if verdict_path.is_file() and read(verdict_path).get("stop"):
                v = read(verdict_path)
                results.append({
                    "name": name,
                    "tier": classify_tier(prog),
                    "cfg": compact_summary(prog),
                    "status": "early_stopped",
                    "reason": v.get("reason"),
                    "elapsed_s": elapsed,
                })
                continue

            try:
                ev = evaluate_run_v2(jdir, prog, reference=ref_eval)
                if ref_eval is None:
                    ref_eval = ev
                    ref_prefix = [r for r in ev["rows"] if r["step"] <= 3]
                gain_pct = round(100.0 * (ref_eval["metrics"]["step_ms"] / ev["metrics"]["step_ms"] - 1.0), 3)
                results.append({
                    "name": name,
                    "tier": ev["tier"],
                    "cfg": compact_summary(prog),
                    "status": "passed",
                    "gain_pct": gain_pct,
                    "metrics": ev["metrics"],
                    "sol": ev["sol"],
                    "verdicts": ev["verdicts"],
                    "elapsed_s": elapsed,
                })
            except Exception as exc:
                results.append({
                    "name": name,
                    "tier": classify_tier(prog),
                    "cfg": compact_summary(prog),
                    "status": "verify_failed",
                    "reason": str(exc),
                    "elapsed_s": elapsed,
                })
        write(queue_dir / f"job{len(jobs)}.json", None)
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    write(out_dir / "summary_v2.json", {"batch": batch, "grad_accum": grad_accum, "dataset": dataset, "results": results})
    return results


def render_markdown(title: str, results: list[dict[str, Any]]) -> str:
    lines = [
        f"# {title}",
        "",
        "| 方案 | 层级 | 状态 | 吞吐增幅 | 吞吐 tok/s | MFU % | 步时 ms | P95 ms | 峰值 GiB | 说明 / 配置 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in results:
        if r["status"] == "passed":
            m = r["metrics"]
            lines.append(
                f"| {r['name']} | {r['tier']} | PASS | {r['gain_pct']:+.2f}% | {m['tokens_s']:.1f} | "
                f"{m['mfu_pct']:.2f}% | {m['step_ms']:.2f} | {m['p95_ms']:.2f} | {m['peak_gib']:.2f} | `{r['cfg']}` |"
            )
        else:
            lines.append(
                f"| {r['name']} | {r['tier']} | {r['status']} | — | — | — | — | — | — | {r.get('reason', '')[:90]} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["l2-suite", "batch-sol"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7123)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--dataset", choices=["synthetic", "corpus"], default="synthetic")
    parser.add_argument("--corpus", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "l2-suite":
        res = run_queue(
            args.out, args.initial, L2_SUITE_CANDIDATES,
            seed=args.seed, batch=args.batch, grad_accum=args.grad_accum,
            windows=args.windows, dataset=args.dataset, corpus=args.corpus,
        )
        md = render_markdown(f"Ascend RSI v2 L1/L2 Suite (batch={args.batch}, ga={args.grad_accum}, {args.dataset})", res)
    else:
        # Multi-batch / grad-accum / recompute MFU ceiling exploration on fixed global workload
        base_opt = validate_v2(dict(L1_BEST, attn="fa2", rms=True, swiglu=True, chunk_ce=512, opt="npu_fused", chunks=1))
        if args.batch == 1:
            jobs = [
                ("native", dict(NATIVE_V2)),
                ("l1best", dict(L1_BEST)),
                ("l2fusedopt", base_opt),
                ("l2rec18", validate_v2(dict(base_opt, recompute=18))),
            ]
        elif args.batch == 2:
            # batch=2 needs chunk_ce + selective recompute to stay under 64-72 GiB HBM
            jobs = [
                ("brefrec18", validate_v2(dict(NATIVE_V2, chunk_ce=512, recompute=18))),
                ("l2rec18", validate_v2(dict(base_opt, recompute=18))),
                ("l2rec9", validate_v2(dict(base_opt, recompute=9))),
                ("l2rec36", validate_v2(dict(base_opt, recompute=36))),
            ]
        else:
            jobs = [
                ("brefrec36", validate_v2(dict(NATIVE_V2, chunk_ce=512, recompute=36))),
                ("l2rec36", validate_v2(dict(base_opt, recompute=36))),
                ("l2rec27", validate_v2(dict(base_opt, recompute=27))),
            ]
        res = run_queue(
            args.out, args.initial, jobs,
            seed=args.seed, batch=args.batch, grad_accum=args.grad_accum,
            windows=args.windows, dataset=args.dataset, corpus=args.corpus,
        )
        md = render_markdown(f"Ascend RSI v2 Multi-Batch SOL Ceiling (batch={args.batch}, ga={args.grad_accum}, {args.dataset})", res)

    (args.out / "report_v2.md").write_text(md, encoding="utf-8")
    print(md, flush=True)


if __name__ == "__main__":
    main()
