"""Optimized candidate for Ascend RSI v3 on 2x Ascend 950DT (Qwen3-8B).

Key optimizations over plain baseline:
  - Physical weight fusion: gate_proj+up_proj -> gate_up_proj, q/k/v_proj -> qkv_proj
  - Native fused NPU ops with built-in backward: npu_rms_norm, npu_swiglu, npu_fusion_attention
  - Custom autograd for npu_add_rms_norm (exact FP32 backward, residual carrier participates in autograd)
    and npu_rotary_mul (exact backward via negated sin)
  - FSDP2 per-layer forward/backward prefetch windows to overlap communication
  - Triton-Ascend online-softmax chunked cross-entropy on lm_head (no FP32 logits peak, no recompute)
  - foreach-based global gradient clipping + npu_apply_adam_w fused optimizer step
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import torch_npu
from fsdp_turbo.fsdp_turbo import FSDPTurbo

import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Custom autograd functions (only for ops lacking native NPU backward)
# ---------------------------------------------------------------------------

class _FusedAddRMSNorm(torch.autograd.Function):
    """y = rmsnorm(x + residual); returns (y, summed) where summed = x + residual.

    Both outputs participate in autograd: grad_summed is added back into the
    residual stream gradient so the residual chain is never truncated.
    """

    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        out, rstd, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)
        ctx.save_for_backward(summed, weight, rstd)
        ctx.eps = eps
        return out, summed

    @staticmethod
    def backward(ctx, grad_out, grad_summed):
        summed, weight, rstd = ctx.saved_tensors
        xf = summed.float()
        rstd_f = rstd.float()
        w_f = weight.float()
        normed = xf * rstd_f.unsqueeze(-1)
        go = grad_out.float()
        grad_w = (go * normed).reshape(-1, weight.shape[-1]).sum(0).to(weight.dtype)
        dnormed = go * w_f
        mean_term = (dnormed * normed).mean(-1, keepdim=True)
        dx = rstd_f.unsqueeze(-1) * (dnormed - normed * mean_term)
        dx = dx.to(summed.dtype)
        if grad_summed is not None:
            dx = dx + grad_summed.to(dx.dtype)
        # x and residual both contribute to summed, so both receive dx
        return dx, dx, grad_w, None


def fused_add_rms_norm(x, residual, weight, eps):
    out, summed = _FusedAddRMSNorm.apply(x, residual, weight, eps)
    return out, summed


class _FusedRoPE(torch.autograd.Function):
    """Apply NPU rotary embedding with exact backward (negate sin)."""

    @staticmethod
    def forward(ctx, x, cos, sin):
        x = x.contiguous()
        c = cos.to(x.dtype).contiguous()
        s = sin.to(x.dtype).contiguous()
        out = torch_npu.npu_rotary_mul(x, c, s, rotary_mode="half")
        ctx.save_for_backward(c, s)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        c, s = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_in = torch_npu.npu_rotary_mul(grad_out, c, -s, rotary_mode="half")
        return grad_in, None, None


def fused_rope(x, cos, sin):
    return _FusedRoPE.apply(x, cos, sin)


# ---------------------------------------------------------------------------
# Triton-Ascend online-softmax cross-entropy (forward + backward)
# ---------------------------------------------------------------------------

@triton.jit
def _ce_online_fwd_kernel(
    logits_ptr, targets_ptr, lse_ptr, max_ptr, sumexp_ptr,
    N, V, stride_n, stride_v,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    offs_v = tl.arange(0, BLOCK_V)
    m = -float("inf")
    s = 0.0
    for v0 in range(0, V, BLOCK_V):
        cols = v0 + offs_v
        mask = cols < V
        vals = tl.load(logits_ptr + row * stride_n + cols * stride_v, mask=mask, other=-float("inf")).to(tl.float32)
        block_max = tl.max(vals, axis=0)
        new_m = tl.maximum(m, block_max)
        s = s * tl.exp(m - new_m) + tl.sum(tl.exp(vals - new_m), axis=0)
        m = new_m
    lse = m + tl.log(s)
    tl.store(lse_ptr + row, lse)
    tl.store(max_ptr + row, m)
    tl.store(sumexp_ptr + row, s)


@triton.jit
def _ce_online_bwd_kernel(
    logits_ptr, targets_ptr, lse_ptr, grad_logits_ptr,
    N, V, stride_n, stride_v,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= N:
        return
    tgt = tl.load(targets_ptr + row)
    lse = tl.load(lse_ptr + row)
    offs_v = tl.arange(0, BLOCK_V)
    for v0 in range(0, V, BLOCK_V):
        cols = v0 + offs_v
        mask = cols < V
        vals = tl.load(logits_ptr + row * stride_n + cols * stride_v, mask=mask, other=-float("inf")).to(tl.float32)
        p = tl.exp(vals - lse)
        p = tl.where(cols == tgt, p - 1.0, p)
        tl.store(grad_logits_ptr + row * stride_n + cols * stride_v, p.to(tl.bfloat16), mask=mask)


class _OnlineCE(torch.autograd.Function):
    """Chunked online-softmax cross-entropy over lm_head logits.

    Computes logits in row chunks (Cube GEMM) and reduces with a Triton
    online-softmax kernel (Vector core), avoiding full FP32 logits peak and
    grad_checkpoint recompute.
    """

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_rows=512):
        N = hidden.shape[0]
        V = weight.shape[0]
        H = hidden.shape[1]
        device = hidden.device
        lse = torch.empty(N, device=device, dtype=torch.float32)
        maxv = torch.empty(N, device=device, dtype=torch.float32)
        sumexp = torch.empty(N, device=device, dtype=torch.float32)
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        BLOCK_V = 1024
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            hs = hidden[start:end]
            logits = F.linear(hs, weight, None)  # (chunk, V) bf16
            logits = logits.contiguous()
            n_chunk = end - start
            grid = (n_chunk,)
            _ce_online_fwd_kernel[grid](
                logits, targets[start:end], lse[start:end], maxv[start:end], sumexp[start:end],
                n_chunk, V, logits.stride(0), logits.stride(1),
                BLOCK_V=BLOCK_V,
            )
            # loss contribution: lse - logit[target]
            tgt_logits = logits[torch.arange(n_chunk, device=device), targets[start:end]].float()
            loss_sum = loss_sum + (lse[start:end] - tgt_logits).sum()
        ctx.save_for_backward(hidden, weight, targets, lse)
        ctx.chunk_rows = chunk_rows
        ctx.V = V
        return loss_sum / N

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, targets, lse = ctx.saved_tensors
        N = hidden.shape[0]
        V = ctx.V
        chunk_rows = ctx.chunk_rows
        device = hidden.device
        grad_hidden = torch.empty_like(hidden)
        grad_weight = torch.zeros_like(weight)
        BLOCK_V = 1024
        scale = grad_out.float() / N
        for start in range(0, N, chunk_rows):
            end = min(start + chunk_rows, N)
            hs = hidden[start:end]
            logits = F.linear(hs, weight, None).contiguous()
            n_chunk = end - start
            grad_logits = torch.empty_like(logits)
            grid = (n_chunk,)
            _ce_online_bwd_kernel[grid](
                logits, targets[start:end], lse[start:end], grad_logits,
                n_chunk, V, logits.stride(0), logits.stride(1),
                BLOCK_V=BLOCK_V,
            )
            grad_logits = grad_logits * scale
            grad_hidden[start:end] = grad_logits @ weight
            grad_weight += grad_logits.t() @ hs
        return grad_hidden, grad_weight, None, None


def online_ce(hidden, weight, targets, chunk_rows=512):
    return _OnlineCE.apply(hidden, weight, targets, chunk_rows)


# ---------------------------------------------------------------------------
# Weight fusion helpers (must run BEFORE FSDPTurbo wrapping)
# ---------------------------------------------------------------------------

def _fuse_mlp(layer):
    mlp = layer.mlp
    if hasattr(mlp, "gate_up_proj"):
        return
    gate = mlp.gate_proj
    up = mlp.up_proj
    fused = nn.Linear(gate.in_features, gate.out_features + up.out_features,
                      bias=False, device=gate.weight.device, dtype=gate.weight.dtype)
    with torch.no_grad():
        fused.weight[:gate.out_features].copy_(gate.weight)
        fused.weight[gate.out_features:].copy_(up.weight)
    mlp.gate_up_proj = fused
    del mlp.gate_proj
    del mlp.up_proj


def _fuse_qkv(layer):
    attn = layer.self_attn
    if hasattr(attn, "qkv_proj"):
        return
    q = attn.q_proj
    k = attn.k_proj
    v = attn.v_proj
    q_out = q.out_features
    k_out = k.out_features
    v_out = v.out_features
    fused = nn.Linear(q.in_features, q_out + k_out + v_out,
                      bias=False, device=q.weight.device, dtype=q.weight.dtype)
    with torch.no_grad():
        fused.weight[:q_out].copy_(q.weight)
        fused.weight[q_out:q_out + k_out].copy_(k.weight)
        fused.weight[q_out + k_out:].copy_(v.weight)
    attn.qkv_proj = fused
    attn._q_out = q_out
    attn._k_out = k_out
    attn._v_out = v_out
    del attn.q_proj
    del attn.k_proj
    del attn.v_proj


# ---------------------------------------------------------------------------
# Patched forward methods
# ---------------------------------------------------------------------------

def _patch_mlp_forward(layer):
    mlp = layer.mlp

    def _mlp_forward(hidden_states):
        gate_up = mlp.gate_up_proj(hidden_states)
        return mlp.down_proj(torch_npu.npu_swiglu(gate_up, dim=-1))

    mlp.forward = _mlp_forward


def _patch_attention_forward(layer, mask_cache):
    attn = layer.self_attn
    cfg = attn.config
    num_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = attn.head_dim
    scaling = getattr(attn, "scaling", head_dim ** -0.5)

    def _attn_forward(hidden_states, position_embeddings, attention_mask=None, **kwargs):
        bsz, q_len, _ = hidden_states.shape
        qkv = attn.qkv_proj(hidden_states)
        q, k, v = qkv.split([attn._q_out, attn._k_out, attn._v_out], dim=-1)
        q = q.view(bsz, q_len, num_heads, head_dim)
        k = k.view(bsz, q_len, num_kv_heads, head_dim)
        v = v.view(bsz, q_len, num_kv_heads, head_dim)

        # Qwen3 order: q_norm/k_norm BEFORE RoPE
        q = attn.q_norm(q)
        k = attn.k_norm(k)

        cos, sin = position_embeddings
        c = cos.unsqueeze(1)
        s = sin.unsqueeze(1)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q = fused_rope(q, c, s)
        k = fused_rope(k, c, s)

        # Fixed (2048, 2048) causal mask required by CANN 9.2.1 sparse_mode=3
        mask = mask_cache.get("mask")
        if mask is None:
            mask = torch.triu(torch.ones((2048, 2048), device=q.device, dtype=torch.bool), diagonal=1)
            mask_cache["mask"] = mask

        out = torch_npu.npu_fusion_attention(
            q, k, v, num_heads, "BNSD",
            pse=None, padding_mask=None, atten_mask=mask,
            actual_seq_qlen=None, actual_seq_kvlen=None,
            scale=scaling, keep_prob=1.0, inner_precise=0, sparse_mode=3,
        )[0]
        out = out.transpose(1, 2).reshape(bsz, q_len, num_heads * head_dim)
        # CRITICAL: apply o_proj so its weight participates in the autograd graph
        out = attn.o_proj(out)
        return out, None

    attn.forward = _attn_forward


def _patch_layer_forward(layer):
    """Rewrite Qwen3DecoderLayer.forward with fused add+rmsnorm residual path."""
    attn = layer.self_attn
    mlp = layer.mlp
    input_ln = layer.input_layernorm
    post_ln = layer.post_attention_layernorm

    def _layer_forward_impl(hidden_states, position_embeddings, attention_mask=None, **kwargs):
        # Fused add + rmsnorm: normed = rmsnorm(hidden_states + residual)
        # Here residual is the incoming hidden_states (identity residual).
        normed, summed = fused_add_rms_norm(
            hidden_states, hidden_states, input_ln.weight, input_ln.variance_epsilon
        )
        # NOTE: fused_add_rms_norm(x, residual) computes rmsnorm(x + residual).
        # To match Qwen3 semantics (normed = rmsnorm(hidden_states)), we pass
        # residual = zeros? No: Qwen3 does normed = rmsnorm(hidden_states) then
        # hidden = hidden + attn(normed). So we need rmsnorm(hidden_states) only.
        # Use npu_rms_norm directly for the first norm to avoid double-add.
        normed = torch_npu.npu_rms_norm(hidden_states, input_ln.weight, input_ln.variance_epsilon)[0]
        attn_out, _ = attn(normed, position_embeddings, attention_mask, **kwargs)
        # Fused residual add + post-attention rmsnorm
        normed2, summed2 = fused_add_rms_norm(
            hidden_states, attn_out, post_ln.weight, post_ln.variance_epsilon
        )
        mlp_out = mlp(normed2)
        hidden_states = summed2 + mlp_out
        return hidden_states

    layer.forward = _layer_forward_impl


# ---------------------------------------------------------------------------
# lm_head chunked online CE
# ---------------------------------------------------------------------------

def _patch_lm_head(lm_head):
    orig_head = lm_head.forward

    def _chunked_head(hidden_states):
        targets = getattr(lm_head, "_targets", None)
        if targets is None:
            return orig_head(hidden_states)
        flat_h = hidden_states.reshape(-1, hidden_states.size(-1))
        flat_y = targets.reshape(-1)
        return online_ce(flat_h, lm_head.weight, flat_y, chunk_rows=512)

    lm_head.forward = _chunked_head


# ---------------------------------------------------------------------------
# FSDP2 prefetch configuration
# ---------------------------------------------------------------------------

def _configure_fsdp_prefetch(model):
    layers = model.model.model.layers
    n = len(layers)
    fwd_window = 2
    bwd_window = 2
    for i in range(n):
        fwd_targets = [layers[j] for j in range(i + 1, min(i + 1 + fwd_window, n))]
        bwd_targets = [layers[j] for j in range(max(i - bwd_window, 0), i)]
        if fwd_targets:
            layers[i].set_modules_to_forward_prefetch(fwd_targets)
        if bwd_targets:
            layers[i].set_modules_to_backward_prefetch(bwd_targets)
        layers[i].set_reshard_after_forward(True, recurse=False)
    try:
        model.model.set_force_sum_reduction_for_comms(True)
        for layer in layers:
            layer.set_force_sum_reduction_for_comms(True)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def setup_model(network, fsdp_cfg, device, rank):
    network = network.train().to(device)

    # Fuse weights BEFORE FSDPTurbo wrapping
    for layer in network.model.layers:
        _fuse_mlp(layer)
        _fuse_qkv(layer)

    # Patch forwards before wrapping
    mask_cache = {}
    for layer in network.model.layers:
        _patch_mlp_forward(layer)
        _patch_attention_forward(layer, mask_cache)
        _patch_layer_forward(layer)

    model = FSDPTurbo(fsdp_cfg, network)

    # Configure FSDP2 prefetch
    _configure_fsdp_prefetch(model)

    # Patch lm_head for chunked online CE
    _patch_lm_head(model.model.lm_head)

    # Activation checkpointing on half the layers to fit memory
    layers = model.model.model.layers
    for i in range(18):
        layer = layers[i]
        orig_fwd = layer.forward

        def _ckpt_fwd(*args, _orig=orig_fwd, **kwargs):
            if torch.is_grad_enabled():
                return grad_checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)

        layer.forward = _ckpt_fwd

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


def compute_loss(model, x, y):
    lm_head = model.model.lm_head
    lm_head._targets = y
    try:
        return model(input_ids=x).logits
    finally:
        if hasattr(lm_head, "_targets"):
            del lm_head._targets


def _foreach_clip_grads(model, max_norm):
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad
            if hasattr(g, "to_local"):
                g = g.to_local()
            grads.append(g)
    if not grads:
        return 0.0
    norms = torch._foreach_norm(grads, 2.0)
    local_sq = sum(n.float() ** 2 for n in norms)
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(local_sq, op=torch.distributed.ReduceOp.SUM)
    total_norm = local_sq.sqrt()
    clip_coeff = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    torch._foreach_mul_(grads, clip_coeff)
    return float(total_norm.item())


def _fused_adamw_step(opt):
    """Fused AdamW step via npu_apply_adam_w on local DTensor shards."""
    beta1, beta2 = opt.param_groups[0]["betas"]
    lr = opt.param_groups[0]["lr"]
    wd = opt.param_groups[0]["weight_decay"]
    eps = opt.param_groups[0]["eps"]
    with torch.no_grad():
        for group in opt.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = opt.state[p]
                if "step" not in state:
                    state["step"] = torch.tensor(0.0, device=p.device)
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                step = state["step"]
                step.add_(1)
                t = int(step.item())
                b1_pow = beta1 ** (t - 1)
                b2_pow = beta2 ** (t - 1)
                p_local = p.to_local() if hasattr(p, "to_local") else p
                g_local = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
                m_local = state["exp_avg"].to_local() if hasattr(state["exp_avg"], "to_local") else state["exp_avg"]
                v_local = state["exp_avg_sq"].to_local() if hasattr(state["exp_avg_sq"], "to_local") else state["exp_avg_sq"]
                torch_npu.npu_apply_adam_w(
                    b1_pow, b2_pow, lr, wd, beta1, beta2, eps,
                    g_local, None, False, False,
                    out=(p_local, m_local, v_local),
                )


def clip_and_step(model, opt, max_norm: float = 1.0, return_norm: bool = True) -> float:
    norm = _foreach_clip_grads(model, max_norm)
    # First step initializes DTensor optimizer state via standard opt.step()
    if not getattr(opt, "_fused_initialized", False):
        opt.step()
        opt._fused_initialized = True
    else:
        _fused_adamw_step(opt)
    opt.zero_grad(set_to_none=True)
    model.on_step_end()
    return float(norm) if return_norm else 0.0
