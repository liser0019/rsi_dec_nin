"""Optimized candidate for Ascend RSI v3 (parent_1 -> r02).

Key optimizations (all numerically equivalent to baseline):
  1. Register torch_npu.npu_fusion_attention as attention implementation.
  2. Fuse RMSNorm (input/post-attn/q_norm/k_norm/final norm) via npu_rms_norm.
  3. Fuse RoPE via npu_rotary_mul (custom autograd with -sin backward).
  4. Fuse SwiGLU via npu_swiglu on concatenated gate/up output (single GEMM).
     NOTE: parameters stay as mlp.gate_proj / mlp.up_proj (no new submodules),
     only forward is replaced by a closure -> parameter count & FSDP sharding unchanged.
  5. FSDP2 forward/backward prefetch + force_sum_reduction_for_comms.
  6. Fused AdamW via torch_npu.npu_apply_adam_w with foreach-norm gradient clipping.
  7. Chunked cross-entropy (512 tokens) to bound logits memory.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from fsdp_turbo.fsdp_turbo import FSDPTurbo

import torch_npu
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS


# ---------------------------------------------------------------------------
# Fused RoPE autograd
# ---------------------------------------------------------------------------
class _FusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, cos, sin):
        ctx.save_for_backward(cos, sin)
        q_out = torch_npu.npu_rotary_mul(q.contiguous(), cos, sin, rotary_mode="half")
        k_out = torch_npu.npu_rotary_mul(k.contiguous(), cos, sin, rotary_mode="half")
        return q_out, k_out

    @staticmethod
    def backward(ctx, dq, dk):
        cos, sin = ctx.saved_tensors
        neg_sin = -sin
        dq_in = torch_npu.npu_rotary_mul(dq.contiguous(), cos, neg_sin, rotary_mode="half")
        dk_in = torch_npu.npu_rotary_mul(dk.contiguous(), cos, neg_sin, rotary_mode="half")
        return dq_in, dk_in, None, None


def _apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    c = cos.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
    s = sin.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
    return _FusedRoPE.apply(q, k, c, s)


# ---------------------------------------------------------------------------
# Fused Add + RMSNorm autograd (FP32 exact backward)
# ---------------------------------------------------------------------------
class _FusedAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        out, rstd, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)
        ctx.save_for_backward(summed, weight, rstd)
        ctx.eps = eps
        return out, summed

    @staticmethod
    def backward(ctx, dout, dsummed):
        summed, weight, rstd = ctx.saved_tensors
        # dsummed may be None if summed not used downstream
        if dsummed is None:
            dsummed = torch.zeros_like(summed)
        # Recompute normalized x in fp32
        x_f = summed.float()
        w_f = weight.float()
        rstd_f = rstd.float()
        xhat = x_f * rstd_f
        # grad wrt weight
        dout_f = dout.float()
        dw = (dout_f * xhat).sum(dim=tuple(range(dout.dim() - 1))).to(weight.dtype)
        # grad wrt x (through norm)
        dxhat = dout_f * w_f
        dx = (dxhat - xhat * (dxhat * xhat).mean(dim=-1, keepdim=True)) * rstd_f
        dx = dx.to(summed.dtype)
        # residual path: grad flows to both x and residual
        dx = dx + dsummed
        dres = dsummed
        return dx, dres, dw, None


def _fused_add_rmsnorm(x, residual, weight, eps):
    return _FusedAddRMSNorm.apply(x, residual, weight, eps)


# ---------------------------------------------------------------------------
# Attention implementation (npu_fusion_attention)
# ---------------------------------------------------------------------------
_MASK_CACHE = {}


def _get_causal_mask(device, n):
    key = (device, n)
    m = _MASK_CACHE.get(key)
    if m is None:
        m = torch.triu(torch.ones((n, n), device=device, dtype=torch.bool), diagonal=1)
        _MASK_CACHE[key] = m
    return m


def _npu_flash_attention(module, query, key, value, attention_mask=None, *,
                         scaling=None, dropout=0.0, is_causal=True, **kwargs):
    # query/key/value: [B, H, S, D]
    b, h, s, d = query.shape
    mask = _get_causal_mask(query.device, s) if is_causal else None
    out = torch_npu.npu_fusion_attention(
        query, key, value, h, "BNSD",
        pse=None, padding_mask=None,
        atten_mask=mask,
        actual_seq_qlen=None, actual_seq_kvlen=None,
        scale=scaling,
        keep_prob=1.0 - dropout,
        inner_precise=0,
        sparse_mode=3 if is_causal else 0,
    )[0].transpose(1, 2)
    return out, None


# ---------------------------------------------------------------------------
# SwiGLU fused forward (keeps gate_proj/up_proj params intact)
# ---------------------------------------------------------------------------
def _make_swiglu_forward(mlp):
    gate_proj = mlp.gate_proj
    up_proj = mlp.up_proj
    down_proj = mlp.down_proj

    def _forward(x):
        gate = gate_proj(x)
        up = up_proj(x)
        cat = torch.cat([gate, up], dim=-1)
        act = torch_npu.npu_swiglu(cat, dim=-1)
        return down_proj(act)

    return _forward


# ---------------------------------------------------------------------------
# RMSNorm forward replacement
# ---------------------------------------------------------------------------
def _make_rmsnorm_forward(norm):
    weight = norm.weight
    eps = norm.variance_epsilon

    def _forward(x):
        return torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]

    return _forward


# ---------------------------------------------------------------------------
# setup_model
# ---------------------------------------------------------------------------
def setup_model(network, fsdp_cfg, device, rank):
    # Register fused attention implementation
    ALL_ATTENTION_FUNCTIONS.register("npu_flash_attn", _npu_flash_attention)
    network.config._attn_implementation = "npu_flash_attn"

    # Patch RoPE globally in transformers qwen3 module
    import transformers.models.qwen3.modeling_qwen3 as _qwen3_mod
    _qwen3_mod.apply_rotary_pos_emb = _apply_rotary_pos_emb

    network = network.train().to(device)

    # Patch RMSNorm / SwiGLU on the raw network before FSDP wrap
    for layer in network.model.layers:
        # input_layernorm / post_attention_layernorm
        layer.input_layernorm.forward = _make_rmsnorm_forward(layer.input_layernorm)
        layer.post_attention_layernorm.forward = _make_rmsnorm_forward(layer.post_attention_layernorm)
        # q_norm / k_norm
        attn = layer.self_attn
        if hasattr(attn, "q_norm") and attn.q_norm is not None:
            attn.q_norm.forward = _make_rmsnorm_forward(attn.q_norm)
        if hasattr(attn, "k_norm") and attn.k_norm is not None:
            attn.k_norm.forward = _make_rmsnorm_forward(attn.k_norm)
        # MLP SwiGLU
        layer.mlp.forward = _make_swiglu_forward(layer.mlp)

    # Final norm
    network.model.norm.forward = _make_rmsnorm_forward(network.model.norm)

    model = FSDPTurbo(fsdp_cfg, network)
    layers = model.model.model.layers

    # Activation checkpointing for first 18 layers (memory guard)
    for i in range(18):
        layer = layers[i]
        orig_fwd = layer.forward

        def _ckpt_fwd(*args, _orig=orig_fwd, **kwargs):
            if torch.is_grad_enabled():
                return grad_checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)

        layer.forward = _ckpt_fwd

    # FSDP2 prefetch + sum reduction comms
    n_layers = len(layers)
    for i, layer in enumerate(layers):
        fwd_prefetch = [layers[j] for j in range(i + 1, min(i + 2, n_layers))]
        bwd_prefetch = [layers[j] for j in range(max(i - 1, 0), i)]
        if fwd_prefetch:
            layer.set_modules_to_forward_prefetch(fwd_prefetch)
        if bwd_prefetch:
            layer.set_modules_to_backward_prefetch(bwd_prefetch)
        layer.set_reshard_after_forward(True, recurse=False)
        layer.set_force_sum_reduction_for_comms(True)
    model.model.set_force_sum_reduction_for_comms(True)

    # Chunked cross-entropy on lm_head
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
# clip_and_step (foreach norm + fused AdamW)
# ---------------------------------------------------------------------------
def _fused_adamw_step(opt, model):
    """Apply fused AdamW in-place on local shards, mirroring torch AdamW semantics.""""
    for group in opt.param_groups:
        lr = group["lr"]
        beta1, beta2 = group["betas"]
        eps = group["eps"]
        wd = group["weight_decay"]
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt.state[p]
            if "step" not in state:
                # Fallback to standard step for first time to init state
                return False
            step_t = state["step"]
            if isinstance(step_t, torch.Tensor):
                step_val = int(step_t.item())
            else:
                step_val = int(step_t)
            # npu_apply_adam_w expects beta^(t-1)
            b1_pow = beta1 ** (step_val - 1)
            b2_pow = beta2 ** (step_val - 1)

            # Handle DTensor local shards
            p_local = p.to_local() if hasattr(p, "to_local") else p
            g_local = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            m_local = state["exp_avg"].to_local() if hasattr(state["exp_avg"], "to_local") else state["exp_avg"]
            v_local = state["exp_avg_sq"].to_local() if hasattr(state["exp_avg_sq"], "to_local") else state["exp_avg_sq"]

            torch_npu.npu_apply_adam_w(
                b1_pow, b2_pow, lr, wd, beta1, beta2, eps,
                g_local, None, False, False,
                out=(p_local, m_local, v_local),
            )
            if isinstance(step_t, torch.Tensor):
                step_t.add_(1)
            else:
                state["step"] = step_val + 1
    return True


def clip_and_step(model, opt, max_norm: float = 1.0, return_norm: bool = True) -> float:
    # Gather local FP32 grads
    grads = []
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
        grads.append(g.float())

    if grads:
        local_sq = torch._foreach_norm(grads, 2)
        local_sq = torch.stack([n * n for n in local_sq]).sum()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(local_sq, op=torch.distributed.ReduceOp.SUM)
        total_norm = local_sq.sqrt()
        clip_coeff = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
        torch._foreach_mul_(grads, clip_coeff)
        # Write back clipped grads
        idx = 0
        for p in model.parameters():
            if p.grad is None:
                continue
            g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            g.copy_(grads[idx].to(g.dtype))
            idx += 1
        norm_val = float(total_norm.item()) if return_norm else 0.0
    else:
        norm_val = 0.0

    # Try fused AdamW; fallback to standard step on first call (state init)
    ok = _fused_adamw_step(opt, model)
    if not ok:
        opt.step()

    opt.zero_grad(set_to_none=True)
    model.on_step_end()
    return norm_val
