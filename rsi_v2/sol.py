"""P0-1 Analytical Speed-of-Light (SOL) Roofline Estimator & NPU Profiler Summary Extractor.

Computes theoretical Qwen3-8B FLOPs/token, Ascend 950DT BF16 peak utilization (MFU),
and parses torch_npu profiler outputs (step_trace_time.csv & op_statistic.csv) into compact
bottleneck cards injected directly into the RSI proposer prompt.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean
from typing import Any

from ascend.metrics import BF16_CUBE_TFLOPS, _model_cost
from ascend.task import EIGHT, EIGHT_PARAMS

# Ascend 950DT hardware reference (exact match with ascend/metrics.py)
ASCEND_950DT_BF16_TFLOPS_PER_CARD = float(BF16_CUBE_TFLOPS)
QWEN3_8B_PARAMS = EIGHT_PARAMS


def qwen3_flops_per_token(
    *,
    work: dict[str, Any] | None = None,
    nparams: int = QWEN3_8B_PARAMS,
) -> float:
    """Exact causal BF16 Qwen3 FLOPs/token identical to ascend/metrics.py (47,221,407,744 for 8B@2048).

    Useful FLOPs intentionally excludes activation recompute so recompute never inflates MFU.
    """
    w = dict(EIGHT)
    if work:
        w.update({k: work[k] for k in work if k in w})
    linear, attn = _model_cost(w, nparams)
    return float(linear + attn)


def compute_mfu_and_sol(
    *,
    step_ms: float,
    global_tokens_per_step: int,
    world_size: int = 2,
    peak_tflops_per_card: float = ASCEND_950DT_BF16_TFLOPS_PER_CARD,
    flops_per_token: float | None = None,
) -> dict[str, float]:
    """Compute throughput, MFU, and analytical step-time targets for 30%/40%/50% MFU."""
    if step_ms <= 0 or global_tokens_per_step <= 0:
        raise ValueError("step_ms and global_tokens_per_step must be positive")
    fpt = flops_per_token or qwen3_flops_per_token()
    tokens_s = global_tokens_per_step * 1000.0 / step_ms
    achieved_tflops_total = tokens_s * fpt / 1e12
    cluster_peak_tflops = world_size * peak_tflops_per_card
    mfu_pct = 100.0 * achieved_tflops_total / cluster_peak_tflops

    # Theoretical 100% SOL compute-only floor (zero comm, zero memory stall, zero host overhead)
    sol_100_ms = (global_tokens_per_step * fpt) / (cluster_peak_tflops * 1e9)
    return {
        "tokens_s": round(tokens_s, 2),
        "step_ms": round(step_ms, 3),
        "mfu_pct": round(mfu_pct, 3),
        "achieved_tflops_total": round(achieved_tflops_total, 2),
        "sol_100_ms": round(sol_100_ms, 3),
        "target_30_mfu_ms": round(sol_100_ms / 0.30, 3),
        "target_40_mfu_ms": round(sol_100_ms / 0.40, 3),
        "target_50_mfu_ms": round(sol_100_ms / 0.50, 3),
    }


def parse_profiler_dir(trace_arm_dir: Path, top_k_ops: int = 8) -> dict[str, Any]:
    """Parse rank0/rank1 exported op_statistic.csv & step_trace_time.csv into compact bottleneck JSON."""
    trace_arm_dir = Path(trace_arm_dir)
    step_cols = ("Computing", "Communication", "Communication(Not Overlapped)", "Free")
    rank_traces = {}
    op_totals: dict[str, list[float]] = {}

    for r in (0, 1):
        rdir = trace_arm_dir / f"rank{r}"
        step_csv = rdir / "step_trace_time.csv"
        op_csv = rdir / "op_statistic.csv"
        if not step_csv.is_file() or not op_csv.is_file():
            continue
        with step_csv.open(encoding="utf-8-sig", newline="") as f:
            srows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
        active = max(1, len(srows))
        step_means = {}
        for col in step_cols:
            vals = [float(row[col]) / 1000.0 for row in srows if col in row and row[col] != ""]
            if vals:
                step_means[col] = round(mean(vals), 3)
        rank_traces[f"rank{r}"] = step_means

        with op_csv.open(encoding="utf-8-sig", newline="") as f:
            orows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
        per_rank_ops: dict[str, float] = {}
        for row in orows:
            op_type = row.get("OP Type", "").strip()
            t_us = float(row.get("Total Time(us)", 0.0))
            if op_type and math.isfinite(t_us):
                per_rank_ops[op_type] = per_rank_ops.get(op_type, 0.0) + (t_us / active) / 1000.0
        for op_type, ms in per_rank_ops.items():
            op_totals.setdefault(op_type, []).append(ms)

    if not rank_traces:
        raise ValueError(f"no rank profiler CSVs found in {trace_arm_dir}")

    avg_steps = {}
    for col in step_cols:
        vals = [d[col] for d in rank_traces.values() if col in d]
        if vals:
            avg_steps[col] = round(mean(vals), 3)

    # Identify dominant wall-time breakdown shares (Computing + Unoverlapped Comm + Free)
    comp = avg_steps.get("Computing", 0.0)
    comm_exposed = avg_steps.get("Communication(Not Overlapped)", 0.0)
    free_ms = avg_steps.get("Free", 0.0)
    denom = max(comp + comm_exposed + free_ms, 1e-6)
    shares = {
        "computing_pct": round(100.0 * comp / denom, 2),
        "unoverlapped_comm_pct": round(100.0 * comm_exposed / denom, 2),
        "free_host_bubble_pct": round(100.0 * free_ms / denom, 2),
    }

    all_ops = sorted(
        [(op, round(mean(vals), 3)) for op, vals in op_totals.items()],
        key=lambda item: -item[1],
    )
    top_ops = all_ops[:top_k_ops]
    top_non_matmul = [
        {"op": op, "ms": ms}
        for op, ms in all_ops
        if "matmul" not in op.lower() and "gemm" not in op.lower()
    ][:top_k_ops]
    comm_ops = [
        {"op": op, "ms": ms}
        for op, ms in all_ops
        if any(tok in op.lower() for tok in ("hcom", "hccl", "allgather", "reducescatter", "allreduce"))
    ][:6]

    return {
        "step_trace_ms": avg_steps,
        "wall_shares_pct": shares,
        "top_ops_ms": [{"op": op, "ms": ms} for op, ms in top_ops],
        "top_non_matmul_ops_ms": top_non_matmul,
        "comm_ops_ms": comm_ops,
    }
