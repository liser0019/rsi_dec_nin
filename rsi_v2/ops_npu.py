"""Zero-dependency high-leverage Ascend NPU operators for rsi_v2 (immune to cann_ops_transformer perms).

Provides:
1. Fused RoPE via torch_npu.npu_rotary_mul (exact orthogonal inverse in backward)
2. Fused Add+RMSNorm via torch_npu.npu_add_rms_norm (exact FP32 residual-norm backward)
3. Native dual-stream Triton Cut Cross-Entropy (loaded cleanly from FSDPTurbo without vendor dir scan)
4. Pre-merged gate_up_proj weight construction (zero-copy single wide GEMM + direct npu_swiglu)
5. Sync-free batched gradient norm clipping (eliminates per-step D2H .item() sync in steady windows)
"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Any


def _load_triton_cce_fn() -> Any:
    """Load FSDPTurbo's pure-Triton CCE autograd function without triggering fsdp_turbo.ops.__init__."""
    fsdp_root = os.environ.get("FSDPTURBO_ROOT")
    candidates = []
    if fsdp_root:
        candidates.append(Path(fsdp_root) / "fsdp_turbo/ops/cce_loss/cce_loss_triton.py")
    repo_parent = Path(__file__).resolve().parents[2]
    candidates.extend([
        repo_parent / "FSDPTurbo/fsdp_turbo/ops/cce_loss/cce_loss_triton.py",
        repo_parent / "references/FSDPTurbo/fsdp_turbo/ops/cce_loss/cce_loss_triton.py",
    ])
    src = next((p for p in candidates if p.is_file()), None)
    if src is None:
        raise FileNotFoundError("cce_loss_triton.py not found in FSDPTURBO_ROOT")

    # Temporarily stub fsdp_turbo.ops.registry so importing cce_loss_triton never touches cann_ops_transformer
    saved = {}
    stub_names = ("fsdp_turbo.ops", "fsdp_turbo.ops.registry")
    for name in stub_names:
        if name in sys.modules:
            saved[name] = sys.modules[name]
    try:
        ops_pkg = types.ModuleType("fsdp_turbo.ops")
        ops_pkg.__path__ = []  # type: ignore[attr-defined]
        reg_mod = types.ModuleType("fsdp_turbo.ops.registry")
        reg_mod.register_op = lambda *_a, **_kw: (lambda fn: fn)  # type: ignore[attr-defined]
        sys.modules["fsdp_turbo.ops"] = ops_pkg
        sys.modules["fsdp_turbo.ops.registry"] = reg_mod

        spec = importlib.util.spec_from_file_location("_rsi_v2_cce_triton", str(src))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"failed to load module spec from {src}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod.cce_loss_triton
    finally:
        for name in stub_names:
            if name in saved:
                sys.modules[name] = saved[name]
            else:
                sys.modules.pop(name, None)


_CCE_TRITON_FN: Any = None


def npu_cce_loss(
    hidden_states: Any,
    head_weight: Any,
    shift_labels: Any,
    *,
    vocab_tile_size: int = 4096,
    store_logits: bool = False,
) -> Any:
    """Compute mean linear cross-entropy via dual-stream Triton-Ascend CCE."""
    global _CCE_TRITON_FN
    if _CCE_TRITON_FN is None:
        _CCE_TRITON_FN = _load_triton_cce_fn()
    flat_h = hidden_states.reshape(-1, hidden_states.size(-1)).contiguous()
    flat_y = shift_labels.reshape(-1).contiguous()
    # Handle DTensor local shard if needed; under FSDP2 root forward hook, head_weight is unsharded
    w = head_weight.to_local() if hasattr(head_weight, "to_local") else head_weight
    loss_sum = _CCE_TRITON_FN(
        flat_h,
        w,
        flat_y,
        vocab_tile_size=vocab_tile_size,
        ignore_index=-100,
        store_logits=store_logits,
    )
    return loss_sum / flat_y.numel()


def make_npu_rope_fn():
    """Return a drop-in replacement for transformers Qwen3 apply_rotary_pos_emb using npu_rotary_mul."""
    import torch
    import torch_npu

    class _NpuRotaryMul(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, cos, sin, neg_sin):
            ctx.save_for_backward(cos, neg_sin)
            return torch_npu.npu_rotary_mul(x, cos, sin, rotary_mode="half")

        @staticmethod
        def backward(ctx, grad_out):
            cos, neg_sin = ctx.saved_tensors
            grad_x = torch_npu.npu_rotary_mul(grad_out.contiguous(), cos, neg_sin, rotary_mode="half")
            return grad_x, None, None, None

    def apply_npu_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        c = cos.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
        s = sin.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
        ns = (-s).contiguous()
        q_embed = _NpuRotaryMul.apply(q.contiguous(), c, s, ns)
        k_embed = _NpuRotaryMul.apply(k.contiguous(), c, s, ns)
        return q_embed, k_embed

    return apply_npu_rotary_pos_emb


def make_npu_add_rms_norm_fn():
    """Return differentiable fused Add+RMSNorm via torch_npu.npu_add_rms_norm."""
    import torch
    import torch_npu

    class _NpuAddRMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, residual, weight, eps):
            output, rstd, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)
            ctx.save_for_backward(x, residual, weight, rstd)
            ctx.set_materialize_grads(False)
            return output, summed

        @staticmethod
        def backward(ctx, grad_output, grad_sum):
            x, residual, weight, rstd = ctx.saved_tensors
            grad = grad_sum
            grad_weight = None
            if grad_output is not None:
                norm = (x.float() + residual.float()) * rstd
                weighted = grad_output.float() * weight.float()
                grad = (weighted - norm * (weighted * norm).mean(-1, keepdim=True)) * rstd
                if grad_sum is not None:
                    grad = grad + grad_sum.float()
                grad_weight = (grad_output.float() * norm).sum_to_size(weight.shape).to(weight.dtype)
            return grad.to(x.dtype), grad.to(residual.dtype), grad_weight, None

    def fn(x, residual, weight, eps):
        return _NpuAddRMSNorm.apply(x, residual, weight, eps)

    return fn


def merge_qwen3_gate_up_inplace(network: Any) -> int:
    """Physically merge (gate_proj, up_proj) into a single gate_up_proj Linear(H, 2*I) BEFORE FSDP2.

    Eliminates per-forward torch.cat weight copies and halves MLP forward GEMMs while preserving
    exact mathematical equivalence and exact total parameter count (N_params unchanged).
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    merged_count = 0
    for layer in network.model.layers:
        mlp = layer.mlp
        if hasattr(mlp, "gate_up_proj"):
            continue
        gp, up = mlp.gate_proj, mlp.up_proj
        if gp.bias is not None or up.bias is not None:
            raise ValueError("pre-merged gate_up_proj requires bias-free projections")
        in_f = gp.in_features
        out_f = gp.out_features + up.out_features
        fused = nn.Linear(in_f, out_f, bias=False, device=gp.weight.device, dtype=gp.weight.dtype)
        with torch.no_grad():
            fused.weight[: gp.out_features].copy_(gp.weight)
            fused.weight[gp.out_features :].copy_(up.weight)
        mlp.gate_up_proj = fused
        mlp._v2_gate_out_features = gp.out_features
        del mlp.gate_proj, mlp.up_proj

        # Default eager forward on merged weight (can be overridden by swiglu=True to call npu_swiglu directly)
        def _merged_eager_fwd(x, _m=mlp):
            gu = _m.gate_up_proj(x)
            g, u = gu.chunk(2, dim=-1)
            return _m.down_proj(_m.act_fn(g) * u)

        mlp._v2_merged_eager_forward = _merged_eager_fwd
        mlp.forward = _merged_eager_fwd
        merged_count += 1
    return merged_count


def fast_clip_grad_norm(
    model: Any,
    max_norm: float = 1.0,
    *,
    return_float: bool = True,
    group: Any = None,
) -> float:
    """Fast device-resident gradient clipping avoiding DTensor inspection & steady-step .item() sync.

    When return_float=False (steady timed windows), keeps clip_coeff on NPU with ZERO D2H sync!
    When return_float=True (audit steps), returns exact Python float global L2 norm matching FSDPTurbo.
    """
    import torch
    import torch.distributed as dist

    grads = []
    for p in model.parameters():
        g = p.grad
        if g is None:
            continue
        lg = g.to_local() if hasattr(g, "to_local") else g
        if lg.requires_grad:
            lg = lg.detach()
        grads.append(lg)

    if not grads:
        return 0.0

    # All FSDP2 FP32 master parameter grads share float32 dtype -> single batched _foreach_norm launch
    norms = torch._foreach_norm(grads)
    local_sq = torch.stack(norms).float().square().sum()
    dist.all_reduce(local_sq, op=dist.ReduceOp.SUM, group=group)
    total_norm = local_sq.sqrt()

    # Clamp on device without branching on host scalar!
    clip_coeff = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    # Prefer sync-free device-tensor foreach_mul_; gracefully fall back if backend rejects 0-D tensor
    try:
        torch._foreach_mul_(grads, clip_coeff)
    except Exception:
        try:
            torch._foreach_mul_(grads, [clip_coeff] * len(grads))
        except Exception:
            coeff_val = float(clip_coeff.item())
            if coeff_val < 1.0:
                torch._foreach_mul_(grads, coeff_val)

    return float(total_norm.item()) if return_float else 0.0
