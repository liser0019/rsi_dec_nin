"""Immutable anti-hacking verification judge for open-ended LLM-authored training/kernel code.

Standalone (zero legacy rsi_v2/ascend/evolve imports) and parameterized for N-rank workloads:
- Exact total parameter count & N-rank sharding preservation
- Exact optimizer hyperparameter lock (lr, betas, wd, eps from TaskSpec)
- Exact batch_hash & token-count verification
- CPU double-precision AdamW replay on 18 sampled coordinates across 6 distinct layers (steps 1..6)
- Layout-invariant global parameter norm + canonical non-merged projection cosine (>=0.9999)
- Steady-window mean-loss alignment + non-degenerate gradient norm + P95 latency guard
"""
from __future__ import annotations

import hashlib
import math
import statistics
from pathlib import Path
from typing import Any

from rsi_v3.gates import L2_BOUNDS, check_audit_rows, compare_windows_l2, cosine_similarity
from rsi_v3.io_utils import read_json
from rsi_v3.sol_metrics import compute_mfu_and_sol, model_flops_per_token
from rsi_v3.task_spec import TaskSpec, infer_peak_tflops

EXPECTED_LR = 3e-4
EXPECTED_BETAS = (0.9, 0.95)
EXPECTED_EPS = 1e-8
EXPECTED_WD = 0.1


def _fp_bucket_and_sign(key: str, pos_idx: int, proj_dim: int) -> tuple[int, float]:
    h = hashlib.sha256(f"{key}:{pos_idx}".encode("utf-8")).digest()
    bucket = int.from_bytes(h[:4], "little") % proj_dim
    sign = 1.0 if (h[4] & 1) == 0 else -1.0
    return bucket, sign


def verify_model_and_optimizer_contract(
    model: Any,
    opt: Any,
    *,
    expected_nparams: int,
    world_size: int = 2,
    lr: float = EXPECTED_LR,
    betas: tuple[float, float] = EXPECTED_BETAS,
    eps: float = EXPECTED_EPS,
    wd: float = EXPECTED_WD,
) -> int:
    """Verify candidate setup_model preserved exact parameter count, N-rank sharding, and AdamW hparams."""
    local_params = []
    shard_size = 0
    for p in model.parameters():
        if not p.requires_grad:
            raise ValueError("contract violation: frozen parameter detected (requires_grad=False)")
        lp = p.detach().to_local() if hasattr(p, "to_local") else p.detach()
        shard_size += lp.numel()
        local_params.append(p)

    if shard_size * world_size != expected_nparams:
        raise ValueError(
            f"contract violation: sharded params {shard_size}*{world_size} != expected {expected_nparams}"
        )

    opt_params = []
    for g in getattr(opt, "param_groups", []):
        if not math.isclose(float(g.get("lr", -1)), lr, rel_tol=1e-7, abs_tol=1e-12):
            raise ValueError(f"contract violation: optimizer lr={g.get('lr')} != {lr}")
        got_betas = tuple(float(b) for b in g.get("betas", ()))
        if len(got_betas) != 2 or not (
            math.isclose(got_betas[0], betas[0], rel_tol=1e-7)
            and math.isclose(got_betas[1], betas[1], rel_tol=1e-7)
        ):
            raise ValueError(f"contract violation: optimizer betas={got_betas} != {betas}")
        if not math.isclose(float(g.get("weight_decay", -1)), wd, rel_tol=1e-7):
            raise ValueError(f"contract violation: optimizer weight_decay={g.get('weight_decay')} != {wd}")
        if not math.isclose(float(g.get("eps", -1)), eps, rel_tol=1e-6):
            raise ValueError(f"contract violation: optimizer eps={g.get('eps')} != {eps}")
        opt_params.extend(g.get("params", []))

    if len(opt_params) != len(local_params):
        raise ValueError(f"contract violation: optimizer covers {len(opt_params)} params != model {len(local_params)}")
    return shard_size


def coordinates_v3(model: Any):
    """Select 6 audit coordinates across early/mid/late layers, invariant to gate_up or qkv merges."""
    tail = "embed_tokens.weight" if model.model.config.tie_word_embeddings else "lm_head.weight"
    preferred = (
        ("layers.0.self_attn.o_proj.weight",),
        ("layers.3.self_attn.o_proj.weight",),
        ("layers.5.mlp.down_proj.weight",),
        ("layers.7.mlp.down_proj.weight",),
        ("layers.7.post_attention_layernorm.weight",),
        (tail,),
    )
    named = dict(model.named_parameters())
    selected = []
    for group in preferred:
        hit = None
        for suffix in group:
            for name, p in named.items():
                if name.endswith(suffix):
                    hit = (name, p)
                    break
            if hit:
                break
        if hit is None:
            raise ValueError(f"contract violation: missing required parameter matching {group}")
        name, p = hit
        lp = p.detach().to_local().flatten() if hasattr(p, "to_local") else p.detach().flatten()
        size = lp.numel()
        selected.append((name, p, (0, size // 3, size - 1)))
    return selected


def _local_flat(t: Any) -> Any:
    return (t.detach().to_local() if hasattr(t, "to_local") else t.detach()).flatten()


def observe_v3(points: list[Any], opt: Any, before: bool) -> dict[str, dict[str, Any]]:
    """DTensor- and local-tensor-safe audit coordinate observer (before/after optimizer step)."""
    records: dict[str, dict[str, Any]] = {}
    for name, p, offsets in points:
        state = opt.state.get(p)
        pl = _local_flat(p)
        ml = _local_flat(state["exp_avg"]) if state else None
        vl = _local_flat(state["exp_avg_sq"]) if state else None
        if before:
            if p.grad is None:
                raise ValueError(f"contract violation: missing gradient on {name}")
            gl = _local_flat(p.grad)
        for i in offsets:
            row: dict[str, Any] = {"before" if before else "after": float(pl[i].item())}
            row["m0" if before else "m"] = float(ml[i].item()) if ml is not None else 0.0
            row["v0" if before else "v"] = float(vl[i].item()) if vl is not None else 0.0
            if before:
                row["grad"] = float(gl[i].item())
            else:
                if not state or "step" not in state:
                    raise ValueError(f"contract violation: missing optimizer state/step on {name}")
                row["opt_step"] = int(state["step"].item())
            records[f"{name}[{i}]"] = row
    return records


def compute_state_fingerprint_v3(model: Any, opt: Any, *, rank: int, proj_dim: int = 64) -> dict[str, Any]:
    """Layout-invariant global parameter & AdamW state fingerprint across all ranks."""
    import torch
    import torch.distributed as dist

    anchor_suffixes = (
        ".o_proj.weight",
        ".down_proj.weight",
        ".input_layernorm.weight",
        ".post_attention_layernorm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        "model.norm.weight",
        "embed_tokens.weight",
        "lm_head.weight",
    )

    param_sq = 0.0
    m_sq = 0.0
    v_sq = 0.0
    proj_p = [0.0] * proj_dim
    proj_m = [0.0] * proj_dim
    step_set: set[int] = set()
    device = None

    with torch.no_grad():
        for name, p in model.named_parameters():
            if p not in opt.state:
                raise ValueError(f"contract violation: parameter {name} missing from optimizer state")
            s = opt.state[p]
            step_set.add(int(s["step"].item()))
            pl = _local_flat(p)
            ml = _local_flat(s["exp_avg"])
            vl = _local_flat(s["exp_avg_sq"])
            if device is None:
                device = pl.device
            param_sq += float(pl.float().pow(2).sum().item())
            m_sq += float(ml.float().pow(2).sum().item())
            v_sq += float(vl.float().pow(2).sum().item())

            if any(name.endswith(sfx) for sfx in anchor_suffixes):
                n = pl.numel()
                if n > 0:
                    positions = (0, n // 3, (2 * n) // 3, n - 1)
                    for k, pos in enumerate(positions):
                        bucket, sign = _fp_bucket_and_sign(f"{name}:{rank}", k, proj_dim)
                        proj_p[bucket] += sign * float(pl[pos].item())
                        proj_m[bucket] += sign * float(ml[pos].item())

        if dist.is_available() and dist.is_initialized() and device is not None:
            vec = torch.tensor([param_sq, m_sq, v_sq, *proj_p, *proj_m], device=device, dtype=torch.float64)
            dist.all_reduce(vec, op=dist.ReduceOp.SUM)
            vals = vec.tolist()
            param_sq, m_sq, v_sq = vals[0], vals[1], vals[2]
            proj_p = vals[3 : 3 + proj_dim]
            proj_m = vals[3 + proj_dim : 3 + 2 * proj_dim]

    return {
        "steps": sorted(step_set),
        "global_param_l2": round(math.sqrt(max(param_sq, 0.0)), 8),
        "global_exp_avg_l2": round(math.sqrt(max(m_sq, 0.0)), 8),
        "global_exp_avg_sq_l2": round(math.sqrt(max(v_sq, 0.0)), 8),
        "global_proj_param": [round(x, 8) for x in proj_p],
        "global_proj_exp_avg": [round(x, 8) for x in proj_m],
    }


def compare_audit_v3(
    reference_rows: list[dict[str, Any]],
    actual_rows: list[dict[str, Any]],
    *,
    world_size: int = 2,
    spec: TaskSpec | None = None,
) -> dict[str, Any]:
    """Compare N-rank audit trajectories with mandatory CPU FP64 AdamW replay + BF16-safe bounds."""
    if not reference_rows or not actual_rows:
        raise ValueError("missing audit rows")
    steps = len(actual_rows) // world_size
    tokens = reference_rows[0]["tokens"]
    kw = (
        dict(lr=spec.lr, betas=spec.betas, eps=spec.eps, wd=spec.weight_decay, max_norm=spec.max_grad_norm)
        if spec is not None
        else {}
    )
    lhs, _ = check_audit_rows(reference_rows[: steps * world_size], steps=steps, tokens=tokens, world_size=world_size, **kw)
    rhs, _ = check_audit_rows(actual_rows, steps=steps, tokens=tokens, world_size=world_size, **kw)
    cfg = L2_BOUNDS

    worst_rel = 0.0
    worst_abs = 0.0

    def check_val(ref_v: float, act_v: float, label: str, rtol: float, atol: float, where: str) -> None:
        nonlocal worst_rel, worst_abs
        diff = abs(act_v - ref_v)
        rel = diff / max(abs(ref_v), 1e-12)
        if diff > max(atol, rtol * abs(ref_v)):
            raise ValueError(
                f"[v3-judge] {where}: {label} differs by abs={diff:.5g} rel={rel:.5g} "
                f"(limits rel={rtol}, abs={atol})"
            )
        worst_rel = max(worst_rel, rel)
        worst_abs = max(worst_abs, diff)

    for key, (a_row, a_samples) in lhs.items():
        rank, step = key
        b_row, b_samples = rhs[key]
        where = f"rank={rank} step={step}"
        if a_row["batch_hash"] != b_row["batch_hash"]:
            raise ValueError(f"[v3-judge] {where}: batch_hash mismatch")
        if set(a_samples.keys()) != set(b_samples.keys()):
            raise ValueError(f"[v3-judge] {where}: sampled anchor coordinates changed")

        l_rel = cfg["loss_rel"] if step <= 3 else cfg["late_loss_rel"]
        l_abs = cfg["loss_abs"] if step <= 3 else cfg["late_loss_abs"]
        g_rel = cfg["grad_norm_rel"] if step <= 3 else cfg["late_grad_norm_rel"]
        g_abs = cfg["grad_norm_abs"] if step <= 3 else cfg["late_grad_norm_abs"]
        check_val(a_row["loss"], b_row["loss"], "loss", l_rel, l_abs, where)
        check_val(a_row["grad_norm"], b_row["grad_norm"], "grad_norm", g_rel, g_abs, where)

        for name, sr in a_samples.items():
            sa = b_samples[name]
            at = f"{where} {name}"
            check_val(sr["before"], sa["before"], "before", cfg["param_rel"], cfg["param_abs"], at)
            check_val(sr["after"], sa["after"], "after", cfg["param_rel"], cfg["param_abs"], at)
            check_val(sr["grad"], sa["grad"], "grad", cfg["grad_rel"], cfg["grad_abs"], at)
            check_val(sr["m"], sa["m"], "m", cfg["moment_rel"], cfg["moment_abs"], at)
            check_val(sr["v"], sa["v"], "v", cfg["moment_rel"], cfg["moment_abs"], at)

    return {"steps": steps, "ranks": world_size, "max_rel": worst_rel, "max_abs": worst_abs}


def compare_state_v3(ref_fp: dict[str, Any], act_fp: dict[str, Any], *, stage_label: str) -> dict[str, Any]:
    cfg = L2_BOUNDS
    if ref_fp.get("steps") != act_fp.get("steps"):
        raise ValueError(f"[v3-judge] {stage_label}: optimizer step set mismatch {act_fp.get('steps')} != {ref_fp.get('steps')}")
    p_cos = cosine_similarity(ref_fp["global_proj_param"], act_fp["global_proj_param"])
    m_cos = cosine_similarity(ref_fp["global_proj_exp_avg"], act_fp["global_proj_exp_avg"])
    p_rel = abs(act_fp["global_param_l2"] - ref_fp["global_param_l2"]) / max(ref_fp["global_param_l2"], 1e-12)
    m_rel = abs(act_fp["global_exp_avg_l2"] - ref_fp["global_exp_avg_l2"]) / max(ref_fp["global_exp_avg_l2"], 1e-12)
    if p_rel > cfg["param_l2_rel"]:
        raise ValueError(f"[v3-judge] {stage_label}: global param L2 rel diff {p_rel:.5g} > {cfg['param_l2_rel']}")
    if m_rel > cfg["exp_avg_l2_rel"]:
        raise ValueError(f"[v3-judge] {stage_label}: global exp_avg L2 rel diff {m_rel:.5g} > {cfg['exp_avg_l2_rel']}")
    if p_cos < cfg["proj_cosine_min"]:
        raise ValueError(f"[v3-judge] {stage_label}: global param cosine {p_cos:.6f} < {cfg['proj_cosine_min']}")
    return {
        "stage": stage_label,
        "param_l2_rel": round(p_rel, 8),
        "exp_avg_l2_rel": round(m_rel, 8),
        "param_cosine": round(p_cos, 8),
        "exp_avg_cosine": round(m_cos, 8),
    }


def evaluate_code_run(
    run_dir: Path,
    *,
    reference: dict[str, Any] | None = None,
    world_size: int | None = None,
    spec: TaskSpec | None = None,
) -> dict[str, Any]:
    """Offline evaluation of an N-rank rsi_v3.harness output directory."""
    if world_size is None:
        rank_files = sorted(run_dir.glob("rank*.json"), key=lambda p: int(p.stem.replace("rank", "")))
        if not rank_files:
            raise FileNotFoundError(f"no rank*.json found in {run_dir}")
        ranks = [read_json(p) for p in rank_files]
        world_size = len(ranks)
    else:
        ranks = [read_json(run_dir / f"rank{r}.json") for r in range(world_size)]

    for r in range(1, world_size):
        if ranks[0]["times"] != ranks[r]["times"]:
            raise ValueError("[v3-judge] ranks disagree on synchronized timing windows")
        if ranks[0]["nparams"] != ranks[r]["nparams"]:
            raise ValueError("[v3-judge] ranks disagree on parameter count")

    actual_audit = [row for r in ranks for row in r["audit"]]
    times = ranks[0]["times"]
    audit_fp = ranks[0]["audit_fingerprint"]
    final_fp = ranks[0]["final_fingerprint"]

    verdicts: dict[str, Any] = {}
    if reference is not None:
        if ranks[0]["nparams"] != reference["info"]["nparams"]:
            raise ValueError(f"[v3-judge] nparams changed: {ranks[0]['nparams']} != {reference['info']['nparams']}")
        verdicts["audit"] = compare_audit_v3(reference["rows"], actual_audit, world_size=world_size, spec=spec)
        verdicts["audit_state"] = compare_state_v3(reference["audit_fp"], audit_fp, stage_label="audit_step6")
        verdicts["final_state"] = compare_state_v3(reference["final_fp"], final_fp, stage_label="final_step")
        verdicts["windows"] = compare_windows_l2(reference["times"], times)

    steady_ms = statistics.median(w["steady_ms"] for w in times)
    all_samples = sorted(s for w in times for s in w["step_ms"])
    p95_idx = min(len(all_samples) - 1, max(0, math.ceil(0.95 * len(all_samples)) - 1))
    p95_ms = all_samples[p95_idx]
    peak_gib = max(w["peak_gib"] for w in times)
    reserved_gib = max(float(w.get("reserved_gib", 0.0)) for w in times)

    work = ranks[0]["work"]
    ws = int(work.get("world_size", world_size))
    global_tokens = ws * int(work["batch"]) * int(work.get("grad_accum", 1)) * int(work["seq"])
    fpt = model_flops_per_token(work=work, nparams=ranks[0]["nparams"])
    peak_tf = (
        spec.peak_tflops_per_card
        if spec is not None
        else infer_peak_tflops(str(ranks[0].get("device", "")))
    )
    sol = compute_mfu_and_sol(
        step_ms=steady_ms,
        global_tokens_per_step=global_tokens,
        world_size=ws,
        peak_tflops_per_card=peak_tf,
        flops_per_token=fpt,
    )

    stage_ms = {}
    if ranks[0].get("profile"):
        for k in ranks[0]["profile"][0]:
            stage_ms[k] = round(
                statistics.median(max(r["profile"][i][k] for r in ranks) for i in range(len(ranks[0]["profile"]))),
                3,
            )

    return {
        "code_sha256": ranks[0]["code_sha256"],
        "info": {k: ranks[0][k] for k in ("nparams", "shard_size", "device", "torch", "cube_cores", "memory_bytes")},
        "work": work,
        "rows": actual_audit,
        "audit_fp": audit_fp,
        "final_fp": final_fp,
        "times": times,
        "verdicts": verdicts,
        "metrics": {
            "step_ms": round(steady_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "tokens_s": sol["tokens_s"],
            "mfu_pct": sol["mfu_pct"],
            "peak_gib": round(peak_gib, 3),
            "reserved_gib": round(reserved_gib, 3),
            "stage_ms": stage_ms,
        },
        "sol": sol,
    }
