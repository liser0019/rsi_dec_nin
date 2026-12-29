"""Production CLI entry point for Ascend RSI v2.

Unifies:
- Dual-NPU resident worker execution (L1/L2 tiered verification + step-3 early stopping)
- Risk-aware Bayesian UCB + censored peak-memory surrogate + unified parent selection
- Compact prompt builder with live profiler bottleneck injection
- Model tiering (default fast model: volcengine/deepseek-v4.1-flash; optional strong model)
- CPU async proposal prefetch overlapping active dual-NPU execution
- Hardware/workload-scoped experience bank with RSI-Drift guard
- Both synthetic and deterministic real-corpus datasets
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from evolve import read, write
from infra8.model import calibration, failure
from rsi_v2.controller import (
    RSIConfig,
    UnifiedRSIController,
    evaluate_run_v2,
)
from rsi_v2.llm import DEFAULT_MODEL, chat_completion
from rsi_v2.memory import ScopeKey, ScopedExperienceBank
from rsi_v2.sol import parse_profiler_dir
from rsi_v2.space import NATIVE_V2, classify_tier, compact_summary, validate_v2


def _detect_cann_version() -> str:
    home = os.environ.get("ASCEND_TOOLKIT_HOME", "")
    return Path(home).name if home else "unknown"


def _base_program(batch: int) -> dict[str, Any]:
    """Minimal runnable baseline (NATIVE_V2 for batch=1; minimal OOM-free anchor for batch>=2)."""
    if batch >= 2:
        return validate_v2(dict(NATIVE_V2, chunk_ce=512, recompute=18))
    return dict(NATIVE_V2)


def run_holdout_confirm(
    out_dir: Path,
    *,
    initial_holdout: Path,
    base_prog: dict[str, Any],
    best_prog: dict[str, Any],
    seed: int = 8123,
    batch: int = 1,
    grad_accum: int = 1,
    windows: int = 2,
    steps: int = 10,
    warmup: int = 2,
    dataset: str = "corpus",
    corpus: Path | None = None,
) -> dict[str, Any]:
    """Independent holdout AB/BA confirmation on a fresh seed (never fed back to the LLM)."""
    hdir = out_dir / "holdout"
    hdir.mkdir(parents=True, exist_ok=True)
    qdir = hdir / "queue"
    qdir.mkdir(exist_ok=True)
    for f in qdir.glob("*.json"):
        f.unlink()

    env = dict(os.environ, OMP_NUM_THREADS="6", PYTORCH_NPU_ALLOC_CONF="expandable_segments:True")
    env.pop("OPENMLE_LLM_API_KEY", None)
    cmd = [
        "torchrun", "--standalone", "--nproc-per-node=2",
        "-m", "rsi_v2.worker",
        "--out", str(hdir),
        "--program-queue", str(qdir),
        "--initial", str(initial_holdout),
        "--seed", str(seed),
        "--batch", str(batch),
        "--grad-accum", str(grad_accum),
        "--windows", str(windows),
        "--steps", str(steps),
        "--warmup", str(warmup),
        "--dataset", dataset,
    ]
    if corpus:
        cmd.extend(["--corpus", str(corpus)])

    jobs = [("base1", base_prog), ("cand1", best_prog), ("cand2", best_prog), ("base2", base_prog)]
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL)
    try:
        for idx, (name, prog) in enumerate(jobs):
            write(qdir / f"job{idx}.json", {"name": name, "program": prog})
            done = qdir / f"done{idx}.json"
            t0 = time.monotonic()
            while not done.is_file():
                if proc.poll() is not None:
                    raise RuntimeError(f"holdout worker exited (rc={proc.returncode}) on {name}")
                if time.monotonic() - t0 > 420:
                    raise TimeoutError(f"holdout {name} timed out")
                time.sleep(0.3)
        write(qdir / f"job{len(jobs)}.json", None)
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    b1 = evaluate_run_v2(hdir / "base1", base_prog)
    c1 = evaluate_run_v2(hdir / "cand1", best_prog, reference=b1)
    c2 = evaluate_run_v2(hdir / "cand2", best_prog, reference=b1)
    b2 = evaluate_run_v2(hdir / "base2", base_prog, reference=b1)

    fwd_gain = 100.0 * (b1["metrics"]["step_ms"] / c1["metrics"]["step_ms"] - 1.0)
    rev_gain = 100.0 * (b2["metrics"]["step_ms"] / c2["metrics"]["step_ms"] - 1.0)
    base_ms = 0.5 * (b1["metrics"]["step_ms"] + b2["metrics"]["step_ms"])
    cand_ms = 0.5 * (c1["metrics"]["step_ms"] + c2["metrics"]["step_ms"])
    combined_gain = 100.0 * (base_ms / cand_ms - 1.0)
    base_p95 = max(b1["metrics"]["p95_ms"], b2["metrics"]["p95_ms"])
    cand_p95 = max(c1["metrics"]["p95_ms"], c2["metrics"]["p95_ms"])
    confirmed = fwd_gain > 0.0 and rev_gain > 0.0 and cand_p95 <= base_p95 * 1.05

    confirm = {
        "seed": seed,
        "confirmed": confirmed,
        "forward_gain_pct": round(fwd_gain, 3),
        "reverse_gain_pct": round(rev_gain, 3),
        "combined_gain_pct": round(combined_gain, 3),
        "base_step_ms": round(base_ms, 3),
        "cand_step_ms": round(cand_ms, 3),
        "base_tokens_s": round(0.5 * (b1["metrics"]["tokens_s"] + b2["metrics"]["tokens_s"]), 2),
        "cand_tokens_s": round(0.5 * (c1["metrics"]["tokens_s"] + c2["metrics"]["tokens_s"]), 2),
        "base_mfu_pct": round(0.5 * (b1["metrics"]["mfu_pct"] + b2["metrics"]["mfu_pct"]), 3),
        "cand_mfu_pct": round(0.5 * (c1["metrics"]["mfu_pct"] + c2["metrics"]["mfu_pct"]), 3),
        "base_p95_ms": round(base_p95, 3),
        "cand_p95_ms": round(cand_p95, 3),
        "cand_peak_gib": round(max(c1["metrics"]["peak_gib"], c2["metrics"]["peak_gib"]), 3),
        "cand_cfg": compact_summary(best_prog),
        "cand_tier": c1["tier"],
    }
    write(hdir / "confirmation.json", confirm)
    return confirm


def run_online_campaign(args: argparse.Namespace) -> dict[str, Any]:
    """Run an end-to-end dual-NPU RSI v2 optimization campaign inside an active npu-run lease."""
    if not os.getenv("NPU_POOL_LEASE"):
        raise RuntimeError("run_online_campaign must execute inside `npu-run submit 2` or `npu-run run`")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    queue_dir = out_dir / "queue"
    queue_dir.mkdir(exist_ok=True)
    for f in queue_dir.glob("*.json"):
        f.unlink()

    profile_summary = None
    if args.profile_dir and Path(args.profile_dir).is_dir():
        try:
            profile_summary = parse_profiler_dir(Path(args.profile_dir))
        except Exception:
            profile_summary = None

    env = dict(os.environ, OMP_NUM_THREADS="6", PYTORCH_NPU_ALLOC_CONF="expandable_segments:True")
    env.pop("OPENMLE_LLM_API_KEY", None)

    worker_cmd = [
        "torchrun", "--standalone", "--nproc-per-node=2",
        "-m", "rsi_v2.worker",
        "--out", str(out_dir),
        "--program-queue", str(queue_dir),
        "--initial", str(args.initial),
        "--seed", str(args.seed),
        "--batch", str(args.batch),
        "--grad-accum", str(args.grad_accum),
        "--windows", str(args.windows),
        "--steps", str(args.steps),
        "--warmup", str(args.warmup),
        "--dataset", args.dataset,
    ]
    if args.corpus:
        worker_cmd.extend(["--corpus", str(args.corpus)])

    proc = subprocess.Popen(worker_cmd, env=env, stdin=subprocess.DEVNULL)
    job_counter = {"n": 0}

    def dispatch(name: str, prog: dict[str, Any], prefix: list[dict[str, Any]] | None = None) -> float:
        idx = job_counter["n"]
        job_counter["n"] += 1
        payload: dict[str, Any] = {"name": name, "program": prog}
        if prefix is not None:
            payload["prefix"] = prefix
        write(queue_dir / f"job{idx}.json", payload)
        done = queue_dir / f"done{idx}.json"
        t0 = time.monotonic()
        while not done.is_file():
            if proc.poll() is not None:
                raise RuntimeError(f"worker died (rc={proc.returncode}) during {name}")
            if time.monotonic() - t0 > 420:
                raise TimeoutError(f"job {name} timed out")
            time.sleep(0.3)
        return round(time.monotonic() - t0, 2)

    try:
        # 1. Calibrate baseline twice (A/A) for noise sigma & reference states
        base_prog = _base_program(args.batch)
        dispatch("native0", base_prog)
        dispatch("native1", base_prog)
        ev0 = evaluate_run_v2(out_dir / "native0", base_prog)
        ev1 = evaluate_run_v2(out_dir / "native1", base_prog, reference=ev0)
        noise = calibration(ev0, ev1)
        native_ms = 0.5 * (ev0["metrics"]["step_ms"] + ev1["metrics"]["step_ms"])
        ref_prefix = [r for r in ev0["rows"] if r["step"] <= 3]
        mem_limit = round(ev0["info"]["memory_bytes"] / (2**30), 2)

        init_rows = [
            {
                "id": "native",
                "program": base_prog,
                "score": 1.0,
                "ok": True,
                "feedback": "baseline",
                "metrics": ev0["metrics"],
            }
        ]

        bank = ScopedExperienceBank(Path(args.bank)) if args.bank else None
        scope = ScopeKey(
            device=str(ev0["info"]["device"]),
            cube_cores=int(ev0["info"]["cube_cores"]),
            cann_version=_detect_cann_version(),
            torch_version=str(ev0["info"]["torch"]),
            fsdp_commit="dafb3d2",
            model_shape="Qwen3-8B",
            workload_tokens=2 * args.batch * args.grad_accum * 2048,
            tier="L2" if args.allow_l2 else "L1",
        )

        cfg = RSIConfig(
            rounds=args.rounds,
            allow_l2=args.allow_l2,
            early_stop=args.early_stop,
            adaptive_schedule=args.adaptive,
            async_prefetch=args.async_prefetch,
            fast_model=args.fast_model,
            strong_model=args.strong_model,
            memory_limit_gib=mem_limit,
            batch=args.batch,
            grad_accum=args.grad_accum,
            dataset=args.dataset,
        )

        ctrl = UnifiedRSIController(
            cfg,
            noise=noise,
            workload=ev0["work"],
            llm_call=lambda msgs, mdl: chat_completion(msgs, model=mdl),
            profile_summary=profile_summary,
            experience_bank=bank,
            scope_key=scope,
        )

        def exec_round(r_idx: int, proposal: dict[str, Any]) -> dict[str, Any]:
            name = f"r{r_idx:02d}"
            prog = validate_v2(proposal["program"], allow_l2=args.allow_l2)
            elapsed = dispatch(name, prog, prefix=ref_prefix if args.early_stop else None)
            jdir = out_dir / name
            vpath = jdir / "verdict.json"
            if vpath.is_file() and read(vpath).get("stop"):
                reason = read(vpath).get("reason", "early_stop")
                return {
                    "id": name,
                    "score": None,
                    "ok": False,
                    "feedback": "numeric_failure",
                    "elapsed_s": elapsed,
                    "failure": failure(reason, prog, init_rows),
                }
            try:
                ev = evaluate_run_v2(jdir, prog, reference=ev0)
                score = native_ms / ev["metrics"]["step_ms"]
                p95_ok = ev["metrics"]["p95_ms"] <= ev0["metrics"]["p95_ms"] * cfg.p95_ratio_limit
                return {
                    "id": name,
                    "tier": ev["tier"],
                    "score": round(score, 6),
                    "ok": p95_ok,
                    "feedback": "passed" if p95_ok else "p95_regression",
                    "metrics": ev["metrics"],
                    "sol": ev["sol"],
                    "elapsed_s": elapsed,
                }
            except Exception as exc:
                return {
                    "id": name,
                    "score": None,
                    "ok": False,
                    "feedback": "verify_failed",
                    "elapsed_s": elapsed,
                    "failure": failure(str(exc), prog, init_rows),
                }

        result = ctrl.run_campaign(init_rows, exec_round, native_step_ms=native_ms)
        write(queue_dir / f"job{job_counter['n']}.json", None)
        proc.wait(timeout=120)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    write(out_dir / "campaign_v2.json", result)

    # Optional independent holdout AB/BA confirmation on fresh seed (8123)
    if args.holdout_initial and Path(args.holdout_initial).is_file():
        valid = [r for r in result["history"] if r["id"] != "native" and r.get("score") is not None and r.get("ok", True)]
        if valid:
            best = max(valid, key=lambda r: float(r["score"]))
            confirm = run_holdout_confirm(
                out_dir,
                initial_holdout=Path(args.holdout_initial),
                base_prog=_base_program(args.batch),
                best_prog=best["program"],
                seed=args.holdout_seed,
                batch=args.batch,
                grad_accum=args.grad_accum,
                windows=args.windows,
                steps=args.steps,
                warmup=args.warmup,
                dataset=args.dataset,
                corpus=args.corpus,
            )
            result["holdout_confirmation"] = confirm
            write(out_dir / "campaign_v2.json", result)

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend RSI v2 Unified Controller CLI")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7123)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--dataset", choices=["synthetic", "corpus"], default="corpus")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--fast-model", type=str, default=os.environ.get("RSI_FAST_MODEL", DEFAULT_MODEL))
    parser.add_argument("--strong-model", type=str, default=os.environ.get("RSI_STRONG_MODEL"))
    parser.add_argument("--l1-only", action="store_true")
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--no-adaptive", action="store_true")
    parser.add_argument("--no-async", action="store_true")
    parser.add_argument("--holdout-initial", type=Path, default=None)
    parser.add_argument("--holdout-seed", type=int, default=8123)
    args = parser.parse_args()
    args.allow_l2 = not args.l1_only
    args.early_stop = not args.no_early_stop
    args.adaptive = not args.no_adaptive
    args.async_prefetch = not args.no_async

    res = run_online_campaign(args)
    valid = [r for r in res["history"] if r.get("score") is not None and r.get("ok", True)]
    best = max(valid, key=lambda r: float(r["score"]))
    print(
        f"RSI_V2_DONE rounds={args.rounds} best={best['id']} score={best['score']:.4f} "
        f"mfu={best['metrics']['mfu_pct']:.2f}% cfg={compact_summary(best['program'])} "
        f"prefetch={res['prefetch_stats']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
