"""Analytical Roofline / MFU estimator and NPU Profiler CSV parser for standalone RSI v3."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean
from typing import Any

# Default Ascend 950DT hardware reference (overridden by TaskSpec / detected device properties)
ASCEND_950DT_BF16_TFLOPS_PER_CARD = 432.0
QWEN3_8B_PARAMS = 8_190_735_360

DEFAULT_QWEN3_8B_WORK = {
    "layers": 36,
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "vocab_size": 151936,
    "heads": 32,
    "kv_heads": 8,
    "head_dim": 128,
    "seq": 2048,
    "tied": False,
}


def model_flops_per_token(
    *,
    work: dict[str, Any] | None = None,
    nparams: int | None = None,
) -> float:
    """Exact causal BF16 Transformer training FLOPs/token (6 * non_embed_params + 6 * L * H * D * S).

    Intentionally excludes activation recomputation so recompute never inflates MFU.
    Matches the exact formula in ascend/metrics.py (47,221,407,744 FLOPs/token for Qwen3-8B @ seq=2048).
    """
    w = dict(DEFAULT_QWEN3_8B_WORK)
    if work:
        for k in DEFAULT_QWEN3_8B_WORK:
            if k in work and work[k] is not None:
                w[k] = work[k]
    total_params = int(nparams) if nparams else QWEN3_8B_PARAMS
    embed_params = int(w["vocab_size"]) * int(w["hidden_size"])
    non_embed = max(0, total_params - embed_params)
    linear_flops = 6.0 * non_embed
    # Causal self-attention: forward 2 * L * H * D * S, backward 4 * L * H * D * S -> 6 * L * H * D * S
    attn_flops = 6.0 * int(w["layers"]) * int(w["heads"]) * int(w["head_dim"]) * int(w["seq"])
    return float(linear_flops + attn_flops)


# Backward-compatible alias
qwen3_flops_per_token = model_flops_per_token


def compute_mfu_and_sol(
    *,
    step_ms: float,
    global_tokens_per_step: int,
    world_size: int = 2,
    peak_tflops_per_card: float = ASCEND_950DT_BF16_TFLOPS_PER_CARD,
    flops_per_token: float | None = None,
) -> dict[str, float]:
    """Compute throughput, hardware MFU, and analytical SOL step-time targets."""
    if step_ms <= 0 or global_tokens_per_step <= 0:
        raise ValueError("step_ms and global_tokens_per_step must be positive")
    fpt = flops_per_token or model_flops_per_token()
    tokens_s = global_tokens_per_step * 1000.0 / step_ms
    achieved_tflops_total = tokens_s * fpt / 1e12
    cluster_peak_tflops = world_size * peak_tflops_per_card
    mfu_pct = 100.0 * achieved_tflops_total / cluster_peak_tflops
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


def parse_profiler_dir(trace_arm_dir: Path, top_k_ops: int = 10, *, world_size: int | None = None) -> dict[str, Any]:
    """Parse rank*/{step_trace_time.csv,op_statistic.csv} into compact bottleneck JSON."""
    trace_arm_dir = Path(trace_arm_dir)
    step_cols = ("Computing", "Communication", "Communication(Not Overlapped)", "Free")
    rank_traces: dict[str, dict[str, float]] = {}
    op_totals: dict[str, list[float]] = {}

    rank_dirs = sorted(
        p for p in trace_arm_dir.glob("rank*")
        if p.is_dir() and (p / "step_trace_time.csv").is_file() and (p / "op_statistic.csv").is_file()
    )
    if world_size is not None:
        rank_dirs = rank_dirs[:world_size]

    for rdir in rank_dirs:
        step_csv = rdir / "step_trace_time.csv"
        op_csv = rdir / "op_statistic.csv"
        with step_csv.open(encoding="utf-8-sig", newline="") as f:
            srows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
        active = max(1, len(srows))
        step_means: dict[str, float] = {}
        for col in step_cols:
            vals = [float(row[col]) / 1000.0 for row in srows if col in row and row[col] != ""]
            if vals:
                step_means[col] = round(mean(vals), 3)
        rank_traces[rdir.name] = step_means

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

    avg_steps: dict[str, float] = {}
    for col in step_cols:
        vals = [d[col] for d in rank_traces.values() if col in d]
        if vals:
            avg_steps[col] = round(mean(vals), 3)

    comp = avg_steps.get("Computing", 0.0)
    comm_exposed = avg_steps.get("Communication(Not Overlapped)", 0.0)
    free_ms = avg_steps.get("Free", 0.0)
    denom = max(comp + comm_exposed + free_ms, 1e-6)
    shares = {
        "computing_pct": round(100.0 * comp / denom, 2),
        "unoverlapped_comm_pct": round(100.0 * comm_exposed / denom, 2),
        "free_host_bubble_pct": round(100.0 * free_ms / denom, 2),
    }

    ranked_ops = sorted(
        ({"op": op, "ms": round(mean(vals), 3)} for op, vals in op_totals.items()),
        key=lambda x: x["ms"],
        reverse=True,
    )
    comm_ops = [
        o for o in ranked_ops
        if any(k in o["op"].lower() for k in ("hccl", "allgather", "reducescatter", "allreduce", "broadcast", "send", "recv"))
    ]
    non_matmul_ops = [
        o for o in ranked_ops
        if not any(k in o["op"].lower() for k in ("matmul", "gemm", "hccl", "allgather", "reducescatter", "allreduce"))
    ]
    return {
        "step_trace_ms": avg_steps,
        "wall_shares_pct": shares,
        "top_ops_ms": ranked_ops[:top_k_ops],
        "top_non_matmul_ops_ms": non_matmul_ops[:top_k_ops],
        "comm_ops_ms": comm_ops[:8],
    }
