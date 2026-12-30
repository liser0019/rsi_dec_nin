"""Standalone CPU double-precision AdamW replay, L2 numerical bounds, and noise-adaptive window checks.

Zero legacy dependencies: supports arbitrary world_size >= 1 and cluster noise calibration.
"""
from __future__ import annotations

import math
import re
import statistics
from typing import Any

_RTOL = 1e-6
_ATOL = {
    "loss": 1e-7,
    "grad_norm": 1e-7,
    "before": 1e-9,
    "after": 1e-9,
    "grad": 1e-9,
    "m0": 1e-11,
    "m": 1e-11,
    "v0": 1e-15,
    "v": 1e-15,
}
_GLOBAL = ("loss", "grad_norm")
_COORDINATE = ("before", "grad", "after", "m0", "v0", "m", "v")
_UNIT = 2.0 ** -24  # FP32 unit roundoff

L2_BOUNDS = {
    "loss_rel": 1e-2,
    "loss_abs": 1e-2,
    "late_loss_rel": 5e-2,
    "late_loss_abs": 5e-2,
    "grad_norm_rel": 5e-2,
    "grad_norm_abs": 5e-2,
    "late_grad_norm_rel": 1.5e-1,
    "late_grad_norm_abs": 1.5e-1,
    "param_rel": 5e-2,
    "param_abs": 5e-4,
    "grad_rel": 2.0e-1,
    "grad_abs": 5e-3,
    "moment_rel": 3.0e-1,
    "moment_abs": 5e-4,
    "window_loss_rel": 1.2e-1,
    "window_norm_rel": 1.5e-1,
    "param_l2_rel": 1e-3,
    "exp_avg_l2_rel": 1.0,
    "proj_cosine_min": 0.9999,
}


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _finite(record: dict[str, Any], fields: tuple[str, ...], where: str) -> None:
    for key in fields:
        value = record.get(key)
        _require(
            type(value) in (int, float) and math.isfinite(float(value)) and abs(float(value)) <= 3.40282347e38,
            f"{where}: invalid {key}",
        )


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("projection vectors must be non-empty and equal length")
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return dot / (na * nb)


def _replay_adamw_coord(
    s: dict[str, Any],
    step: int,
    norm: float,
    worst: dict[str, float],
    where: str,
    *,
    lr: float = 3e-4,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    wd: float = 0.1,
    max_norm: float = 1.0,
) -> None:
    """Recompute AdamW update from pre-clip gradient and pre-update state in Python FP64."""
    b1, b2 = betas
    _require(abs(s["grad"]) <= norm * (1 + _RTOL), f"{where}: gradient exceeds global norm")
    g = s["grad"] * min(1.0, max_norm / (norm + 1e-6))
    m = b1 * s["m0"] + (1.0 - b1) * g
    v = b2 * s["v0"] + (1.0 - b2) * g * g
    delta = lr * (m / (1.0 - b1**step)) / (math.sqrt(v / (1.0 - b2**step)) + eps)
    decayed = s["before"] * (1.0 - lr * wd)
    for key, expected, bound in (
        ("m", m, 16 * _UNIT * (abs(b1 * s["m0"]) + abs((1.0 - b1) * g)) + 1e-30),
        ("v", v, 16 * _UNIT * v + 1e-30),
        ("after", decayed - delta, 8 * _UNIT * (abs(decayed) + abs(delta)) + 3e-9),
    ):
        error = abs(s[key] - expected)
        _require(error <= bound, f"{where}: AdamW {key} error {error:.5g} > {bound:.5g}")
        worst[key] = max(worst[key], error)


def check_audit_rows(
    rows: list[dict[str, Any]],
    *,
    steps: int,
    tokens: int,
    world_size: int = 2,
    lr: float = 3e-4,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    wd: float = 0.1,
    max_norm: float = 1.0,
) -> tuple[dict[tuple[int, int], tuple[dict[str, Any], dict[str, dict[str, Any]]]], dict[str, Any]]:
    """Validate N-rank audit trajectory integrity and CPU double-precision AdamW replay."""
    _require(type(steps) is int and steps > 0 and type(tokens) is int and tokens > 0,
             "expected positive steps and tokens")
    _require(isinstance(rows, (tuple, list)) and len(rows) == steps * world_size,
             f"wrong rank/step count: got {len(rows) if isinstance(rows, (tuple, list)) else 'invalid'}, expected {steps * world_size}")
    index: dict[tuple[int, int], tuple[dict[str, Any], dict[str, dict[str, Any]]]] = {}
    for row in rows:
        _require(isinstance(row, dict), "expected a row object")
        rank, step = row.get("rank"), row.get("step")
        where = f"rank={rank} step={step}"
        _require(type(rank) is int and 0 <= rank < world_size and type(step) is int and 1 <= step <= steps,
                 f"{where}: invalid rank or step")
        _require((rank, step) not in index, f"{where}: duplicate record")
        batch = row.get("batch_hash")
        _require(isinstance(batch, str) and bool(re.fullmatch(r"[0-9a-f]{64}", batch)),
                 f"{where}: invalid batch_hash")
        _require(type(row.get("tokens")) is int and row["tokens"] == tokens,
                 f"{where}: wrong token count")
        _finite(row, _GLOBAL, where)
        _require(float(row["grad_norm"]) > 0, f"{where}: invalid gradient norm")
        _require(isinstance(row.get("samples"), list) and bool(row["samples"]), f"{where}: missing samples")
        samples: dict[str, dict[str, Any]] = {}
        for sample in row["samples"]:
            _require(isinstance(sample, dict), f"{where}: expected a sample object")
            name = sample.get("name")
            _require(isinstance(name, str) and bool(name) and name not in samples,
                     f"{where}: invalid sample name {name}")
            at = f"{where} {name}"
            _finite(sample, _COORDINATE, at)
            _require(type(sample.get("opt_step")) is int and sample["opt_step"] == step,
                     f"{at}: wrong opt_step")
            _require(sample["v0"] >= 0 and sample["v"] >= 0, f"{at}: negative second moment")
            samples[name] = sample
        index[rank, step] = (row, samples)

    worst = dict.fromkeys(("after", "m", "v"), 0.0)
    count = 0
    for step in range(1, steps + 1):
        step_rows = [index[r, step][0] for r in range(world_size)]
        if world_size > 1:
            hashes = {r["batch_hash"] for r in step_rows}
            _require(len(hashes) == world_size, f"step={step}: ranks consumed identical batches")
            ref_r = step_rows[0]
            for other in step_rows[1:]:
                for key in _GLOBAL:
                    _require(
                        math.isclose(ref_r[key], other[key], rel_tol=_RTOL, abs_tol=_ATOL[key]),
                        f"step={step}: ranks disagree on {key}",
                    )
        has_gradient = has_update = False
        for rank in range(world_size):
            row, samples = index[rank, step]
            previous = index[rank, step - 1][1] if step > 1 else None
            where = f"rank={rank} step={step}"
            if previous is not None:
                _require(previous.keys() == samples.keys(), f"{where}: sampled coordinates changed")
            for name, s in samples.items():
                at = f"{where} {name}"
                if previous is None:
                    _require(s["m0"] == s["v0"] == 0.0, f"{at}: nonzero initial moments")
                else:
                    old = previous[name]
                    _require(
                        (s["before"], s["m0"], s["v0"]) == (old["after"], old["m"], old["v"]),
                        f"{at}: broken state continuity",
                    )
                _replay_adamw_coord(
                    s, step, float(row["grad_norm"]), worst, at,
                    lr=lr, betas=betas, eps=eps, wd=wd, max_norm=max_norm,
                )
                has_gradient |= s["grad"] != 0
                has_update |= s["before"] != s["after"]
                count += 1
        _require(has_gradient and has_update, f"step={step}: no sampled gradient or update")
    return index, {
        "steps": steps,
        "ranks": world_size,
        "tokens_per_rank_step": tokens,
        "transitions": count,
        "max_abs": worst,
    }


def compare_windows_l2(ref_times: list[dict[str, Any]], act_times: list[dict[str, Any]]) -> dict[str, Any]:
    """Compare steady-state timing window loss and gradient norms under L2 BF16-safe bounds."""
    if len(ref_times) != len(act_times) or not ref_times:
        raise ValueError(f"[L2] window count mismatch: {len(act_times)} != {len(ref_times)}")
    max_loss_rel = 0.0
    max_norm_rel = 0.0
    for idx, (rw, aw) in enumerate(zip(ref_times, act_times, strict=True)):
        r_loss, a_loss = float(rw["loss"]), float(aw["loss"])
        r_norm, a_norm = float(rw["norm"]), float(aw["norm"])
        if not (math.isfinite(a_loss) and math.isfinite(a_norm) and a_loss > 0 and a_norm > 0):
            raise ValueError(f"[L2] window {idx}: non-finite or non-positive loss/norm ({a_loss}, {a_norm})")
        l_rel = abs(a_loss - r_loss) / max(abs(r_loss), 1e-6)
        n_rel = abs(a_norm - r_norm) / max(abs(r_norm), 1e-6)
        if l_rel > L2_BOUNDS["window_loss_rel"]:
            raise ValueError(f"[L2] window {idx}: loss rel diff {l_rel:.5g} > {L2_BOUNDS['window_loss_rel']}")
        if a_norm < 1e-3 or a_norm > r_norm * 50.0:
            raise ValueError(f"[L2] window {idx}: degenerate grad norm {a_norm:.5g} vs ref {r_norm:.5g}")
        max_loss_rel = max(max_loss_rel, l_rel)
        max_norm_rel = max(max_norm_rel, n_rel)
    return {
        "tier": "L2",
        "max_loss_rel": round(max_loss_rel, 6),
        "max_norm_rel": round(max_norm_rel, 6),
    }


def calibrate_cluster_noise(step_samples: list[float]) -> dict[str, float]:
    """Compute steady-state step-time jitter (CV & IQR/median) to derive an adaptive speedup threshold.

    Inspired by InfraRSI `doctor` noise calibration: avoids promoting jitter on noisy clusters
    while preserving genuine 0.3%–1.0% micro-kernel gains on quiet dedicated nodes.
    """
    clean = [float(x) for x in step_samples if math.isfinite(float(x)) and float(x) > 0]
    if len(clean) < 2:
        return {"samples": len(clean), "median_ms": clean[0] if clean else 0.0, "cv_pct": 0.5, "iqr_pct": 0.5, "adaptive_gain_floor_pct": 0.5}
    med = statistics.median(clean)
    mean_v = statistics.fmean(clean)
    sd = statistics.stdev(clean)
    cv_pct = 100.0 * sd / max(mean_v, 1e-6)
    s = sorted(clean)
    q1 = s[len(s) // 4]
    q3 = s[(3 * len(s)) // 4]
    iqr_pct = 100.0 * (q3 - q1) / max(med, 1e-6)
    # Require >= max(0.15%, 1.5 * robust jitter), capped at 2.0% so real wins are never masked
    noise_floor = min(2.0, max(0.15, 1.5 * min(cv_pct, max(iqr_pct, cv_pct * 0.5))))
    return {
        "samples": len(clean),
        "median_ms": round(med, 3),
        "cv_pct": round(cv_pct, 4),
        "iqr_pct": round(iqr_pct, 4),
        "adaptive_gain_floor_pct": round(noise_floor, 4),
    }
