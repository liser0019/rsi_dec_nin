"""Optimized candidate for Ascend RSI v3 (r03_fix2: corrected fused AdamW bias-correction).

Optimizations:
  - Register torch_npu fused FlashAttention via ALL_ATTENTION_FUNCTIONS
  - Fused RMSNorm (npu_rms_norm) for input/post-attn/q_norm/k_norm/final norm
  - Fused RoPE (npu_rotary_mul) with exact FP32-safe backward
  - Physical merge of mlp.gate_proj/up_proj into gate_up_proj (single GEMM) + fused SwiGLU
  - FSDP2 forward/backward prefetch + force_sum_reduction_for_comms
  - foreach-based global L2 gradient clipping (no per-tensor sync)
  - Fused AdamW via npu_apply_adam_w (beta^t semantics, first step native opt.step())
  - Chunked cross-entropy with fused linear to avoid FP32 logits peak
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from fsdp_turbo.fsdp_turbo import FSDPTurbo

import torch_npu
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


# ---------------------------------------------------------------------------
# Fused attention registration
# ---------------------------------------------------------------------------
_ATTN_NAME = "npu_fused_attention"
_MASK_CACHE = {}


def _get_causal_mask(device, n):
    key = (str(device), n)
    m = _MASK_CACHE.get(key)
    if m is None:
        m = torch.triu(torch.ones((n, n), device=device, dtype=torch.bool), diagonal=1)
        _MASK_CACHE[key] = m
    return m


def _npu_fused_attention(
    module,
    query,
    key,
    value,
    attention_mask=None,
    *,
    scaling=None,
    dropout=0.0,
    is_causal=True,
    **kwargs,
):
    b, h, s, d = query.shape
    mask = _get_causal_mask(query.device, s) if is_causal else None
    out = torch_npu.npu_fusion_attention(
        query,
        key,
        value,
        h,
        "BNSD",
        pse=None,
        padding_mask=None,
        atten_mask=mask,
        actual_seq_qlen=None,
        actual_seq_kvlen=None,
        scale=scaling,
        keep_prob=1.0 - dropout,
        inner_precise=0,
        sparse_mode=3 if is_causal else 0,
    )[0]
    out = out.transpose(1, 2)
    return out, None


ALL_ATTENTION_FUNCTIONS.register(_ATTN_NAME, _npu_fused_attention)


# ---------------------------------------------------------------------------
# Fused RMSNorm autograd wrapper
# ---------------------------------------------------------------------------
class _FusedRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        out, rstd = torch_npu.npu_rms_norm(x, weight, epsilon=eps)
        ctx.save_for_backward(x, weight, rstd)
        ctx.eps = eps
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, weight, rstd = ctx.saved_tensors
        x_f = x.float()
        w_f = weight.float()
        g_f = grad_out.float()
        r = rstd.float()
        xr = x_f * r
        gw = g_f * w_f
        dot = (xr * gw).sum(dim=-1, keepdim=True)
        dx = r * (gw - xr * dot / x_f.shape[-1])
        dw = (g_f * xr).sum(dim=tuple(range(g_f.dim() - 1)))
        return dx.to(x.dtype), dw.to(weight.dtype), None


def _rms_norm(x, weight, eps):
    return _FusedRMSNorm.apply(x, weight, eps)


# ---------------------------------------------------------------------------
# Fused RoPE autograd wrapper
# ---------------------------------------------------------------------------
class _FusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return torch_npu.npu_rotary_mul(x.contiguous(), cos, sin, rotary_mode="half")

    @staticmethod
    def backward(ctx, grad_out):
        cos, sin = ctx.saved_tensors
        neg_sin = -sin
        return (
            torch_npu.npu_rotary_mul(grad_out.contiguous(), cos, neg_sin, rotary_mode="half"),
            None,
            None,
        )


def _apply_rotary(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    c = cos.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
    s = sin.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
    q_out = _FusedRoPE.apply(q, c, s)
    k_out = _FusedRoPE.apply(k, c, s)
    return q_out, k_out


# ---------------------------------------------------------------------------
# Fused SwiGLU autograd wrapper
# ---------------------------------------------------------------------------
class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up):
        ctx.save_for_backward(gate_up)
        return torch_npu.npu_swiglu(gate_up, dim=-1)

    @staticmethod
    def backward(ctx, grad_out):
        (gate_up,) = ctx.saved_tensors
        g, u = gate_up.chunk(2, dim=-1)
        g_f = g.float()
        u_f = u.float()
        go_f = grad_out.float()
        sig = torch.sigmoid(g_f)
        silu = g_f * sig
        dg = go_f * u_f * (sig * (1.0 + g_f * (1.0 - sig)))
        du = go_f * silu
        return torch.cat([dg.to(gate_up.dtype), du.to(gate_up.dtype)], dim=-1)


def _swiglu(gate_up):
    return _FusedSwiGLU.apply(gate_up)


# ---------------------------------------------------------------------------
# Patch model modules (before FSDPTurbo wrapping)
# ---------------------------------------------------------------------------
def _patch_network(network):
    cfg = network.config
    cfg._attn_implementation = _ATTN_NAME

    try:
        import transformers.models.qwen3.modeling_qwen3 as qwen3_mod

        qwen3_mod.apply_rotary_pos_emb = _apply_rotary
    except Exception:
        pass

    layers = network.model.layers
    for layer in layers:
        for norm_name in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(layer, norm_name, None)
            if norm is not None:
                _patch_rmsnorm(norm)

        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            for norm_name in ("q_norm", "k_norm"):
                norm = getattr(attn, norm_name, None)
                if norm is not None:
                    _patch_rmsnorm(norm)

        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            _patch_mlp(mlp)

    final_norm = getattr(network.model, "norm", None)
    if final_norm is not None:
        _patch_rmsnorm(final_norm)


def _patch_rmsnorm(norm):
    eps = getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-6))

    def _fwd(x):
        return _rms_norm(x, norm.weight, eps)

    norm.forward = _fwd


def _patch_mlp(mlp):
    gate_proj = getattr(mlp, "gate_proj", None)
    up_proj = getattr(mlp, "up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    if gate_proj is None or up_proj is None or down_proj is None:
        return

    # Physically merge gate_proj and up_proj into a single Linear (same param count).
    # This must happen before FSDPTurbo wrapping so the merged weight is sharded as one unit.
    in_features = gate_proj.in_features
    out_features = gate_proj.out_features
    merged = nn.Linear(
        in_features,
        out_features * 2,
        bias=False,
        device=gate_proj.weight.device,
        dtype=gate_proj.weight.dtype,
    )
    with torch.no_grad():
        merged.weight[:out_features].copy_(gate_proj.weight)
        merged.weight[out_features:].copy_(up_proj.weight)
    mlp.gate_up_proj = merged
    # Remove old submodules so parameters are not double-counted.
    del mlp.gate_proj
    del mlp.up_proj

    def _fwd(x):
        gate_up = F.linear(x, mlp.gate_up_proj.weight, None)
        act = _swiglu(gate_up)
        return F.linear(act, down_proj.weight, None)

    mlp.forward = _fwd


# ---------------------------------------------------------------------------
# setup_model
# ---------------------------------------------------------------------------
def setup_model(network, fsdp_cfg, device, rank):
    network = network.train().to(device)

    _patch_network(network)

    model = FSDPTurbo(fsdp_cfg, network)
    layers = model.model.model.layers

    # Activation checkpointing for memory guard (18/36 layers)
    for i in range(18):
        layer = layers[i]
        orig_fwd = layer.forward

        def _ckpt_fwd(*args, _orig=orig_fwd, **kwargs):
            if torch.is_grad_enabled():
                return grad_checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)

        layer.forward = _ckpt_fwd

    # FSDP2 prefetch scheduling
    n_layers = len(layers)
    for i, layer in enumerate(layers):
        fwd_targets = [layers[j] for j in range(i + 1, min(i + 2, n_layers))]
        bwd_targets = [layers[j] for j in range(max(i - 1, 0), i)]
        if fwd_targets:
            layer.set_modules_to_forward_prefetch(fwd_targets)
        if bwd_targets:
            layer.set_modules_to_backward_prefetch(bwd_targets)
        layer.set_reshard_after_forward(True, recurse=False)
        layer.set_force_sum_reduction_for_comms(True)

    model.model.set_force_sum_reduction_for_comms(True)

    # Chunked cross-entropy head
    lm_head = model.model.lm_head
    orig_head = lm_head.forward

    def _chunked_head(hidden_states):
        targets = getattr(lm_head, "_targets", None)
        if targets is None:
            return orig_head(hidden_states)
        flat_h = hidden_states.reshape(-1, hidden_states.size(-1))
        flat_y = targets.reshape(-1)
        total = flat_y.numel()
        w = lm_head.weight

        def _slice_ce(hs, ys, weight):
            return F.cross_entropy(F.linear(hs, weight, None).float(), ys, reduction="sum")

        loss_sum = flat_h.new_zeros((), dtype=torch.float32)
        for start in range(0, total, 512):
            end = min(start + 512, total)
            hs, ys = flat_h[start:end], flat_y[start:end]
            if torch.is_grad_enabled():
                part = grad_checkpoint(_slice_ce, hs, ys, w, use_reentrant=False)
            else:
                part = _slice_ce(hs, ys, w)
            loss_sum = loss_sum + part
        return loss_sum / total

    lm_head.forward = _chunked_head

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    return model, opt


# ---------------------------------------------------------------------------
# compute_loss
# ---------------------------------------------------------------------------
def compute_loss(model, x, y):
    lm_head = model.model.lm_head
    lm_head._targets = y
    try:
        return model(input_ids=x).logits
    finally:
        if hasattr(lm_head, "_targets"):
            del lm_head._targets


# ---------------------------------------------------------------------------
# clip_and_step (foreach-based global L2 clip + fused AdamW)
# ---------------------------------------------------------------------------
def _collect_local_grads(model):
    grads = []
    for p in model.parameters():
        g = p.grad
        if g is None:
            continue
        if hasattr(g, "to_local"):
            g = g.to_local()
        grads.append(g)
    return grads


def _fused_adamw_step(opt, model):
    """In-place fused AdamW on DTensor local shards using npu_apply_adam_w.

    Semantics: npu_apply_adam_w internally computes beta^t from the passed
    beta1/beta2 values, so we advance the step counter first and pass beta^t
    to obtain the standard AdamW bias correction.
    """
    beta1, beta2 = opt.param_groups[0]["betas"]
    lr = opt.param_groups[0]["lr"]
    eps = opt.param_groups[0]["eps"]
    wd = opt.param_groups[0]["weight_decay"]

    for group in opt.param_groups:
        for p in group["params"]:
            state = opt.state.get(p, None)
            if state is None or "exp_avg" not in state:
                continue
            step_t = state["step"]
            if isinstance(step_t, torch.Tensor):
                t = int(step_t.item())
            else:
                t = int(step_t)
            if t <= 0:
                continue

            g = p.grad
            if g is None:
                continue

            p_local = p.to_local() if hasattr(p, "to_local") else p
            g_local = g.to_local() if hasattr(g, "to_local") else g
            m_local = (
                state["exp_avg"].to_local()
                if hasattr(state["exp_avg"], "to_local")
                else state["exp_avg"]
            )
            v_local = (
                state["exp_avg_sq"].to_local()
                if hasattr(state["exp_avg_sq"], "to_local")
                else state["exp_avg_sq"]
            )

            # Advance step first, then pass beta^t (npu_apply_adam_w expects beta^t).
            t_new = t + 1
            b1_pow = beta1 ** t_new
            b2_pow = beta2 ** t_new

            torch_npu.npu_apply_adam_w(
                b1_pow,
                b2_pow,
                lr,
                wd,
                beta1,
                beta2,
                eps,
                g_local,
                None,
                False,
                False,
                out=(p_local, m_local, v_local),
            )

            if isinstance(step_t, torch.Tensor):
                step_t.add_(1)
            else:
                state["step"] = t_new


def clip_and_step(model, opt, max_norm: float = 1.0, return_norm: bool = True) -> float:
    grads = _collect_local_grads(model)

    if grads:
        norms = torch._foreach_norm(grads, 2.0)
        local_sq = torch.stack([n.float() ** 2 for n in norms]).sum()
    else:
        local_sq = torch.zeros((), device="npu", dtype=torch.float32)

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(local_sq, op=torch.distributed.ReduceOp.SUM)

    total_norm = torch.sqrt(local_sq)
    clip_coeff = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)

    if grads:
        torch._foreach_mul_(grads, clip_coeff)

    # First step: use native opt.step() to initialize DTensor optimizer states.
    if not getattr(opt, "_fused_initialized", False):
        opt.step()
        opt._fused_initialized = True
    else:
        _fused_adamw_step(opt, model)

    opt.zero_grad(set_to_none=True)
    model.on_step_end()

    if return_norm:
        return float(total_norm.item())
    return 0.0
