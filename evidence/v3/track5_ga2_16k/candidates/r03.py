"""Optimized candidate for Ascend RSI v3 on 2x Ascend 950DT (Qwen3-8B).

Key optimizations over plain baseline:
  - Physical weight fusion: gate_proj+up_proj -> gate_up_proj, q/k/v_proj -> qkv_proj
  - Native fused NPU ops with built-in backward: npu_rms_norm, npu_swiglu, npu_fusion_attention
  - Custom autograd for npu_add_rms_norm and npu_rotary_mul (exact FP32 backward)
  - FSDP2 per-layer forward/backward prefetch windows to overlap communication
  - Triton online-softmax chunked cross-entropy on lm_head (no FP32 logits peak, no recompute)
  - foreach-based global gradient clipping + npu_apply_adam_w fused optimizer step
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
import torch_npu
import triton
import triton.language as tl
from fsdp_turbo.fsdp_turbo import FSDPTurbo


# ---------------------------------------------------------------------------
# Custom autograd functions (only for ops lacking native NPU backward)
# ---------------------------------------------------------------------------

class _FusedAddRMSNorm(torch.autograd.Function):
    """y = rmsnorm(x + residual); returns (y, summed) where summed = x + residual.

    NOTE: `summed` is returned as a plain residual carrier (detached from the
    autograd graph) so that the residual stream is not double-counted.
    """

    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        out, rstd, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)
        ctx.save_for_backward(x, residual, weight, rstd, summed)
        ctx.eps = eps
        return out, summed.detach()

    @staticmethod
    def backward(ctx, grad_out, grad_summed):
        x, residual, weight, rstd, summed = ctx.saved_tensors
        xf = summed.float()
        rstd_f = rstd.float()
        w_f = weight.float()
        normed = xf * rstd_f.unsqueeze(-1)
        go = grad_out.float()
        grad_w = (go * normed).reshape(-1, weight.shape[-1]).sum(0).to(weight.dtype)
        dnormed = go * w_f
        mean_term = (dnormed * normed).mean(-1, keepdim=True)
        dx = rstd_f.unsqueeze(-1) * (dnormed - normed * mean_term)
        dx = dx.to(x.dtype)
        # grad_summed is intentionally ignored: summed is a detached residual carrier.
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
# Triton online-softmax chunked cross-entropy
# ---------------------------------------------------------------------------

@triton.jit
def _ce_online_softmax_kernel(
    logits_ptr, targets_ptr, out_ptr,
    n_rows, n_cols,
    stride_row, stride_col,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    tgt = tl.load(targets_ptr + row)
    row_base = logits_ptr + row * stride_row

    m = -float("inf")
    s = 0.0
    tgt_val = 0.0
    offs = tl.arange(0, BLOCK_V)
    for start in range(0, n_cols, BLOCK_V):
        cols = start + offs
        mask = cols < n_cols
        vals = tl.load(row_base + cols * stride_col, mask=mask, other=-float("inf"))
        vals = vals.to(tl.float32)
        block_max = tl.max(vals, axis=0)
        new_m = tl.maximum(m, block_max)
        s = s * tl.exp(m - new_m) + tl.sum(tl.exp(vals - new_m), axis=0)
        m = new_m
        tgt_mask = cols == tgt
        tgt_val += tl.sum(tl.where(tgt_mask, vals, 0.0), axis=0)

    loss = (m + tl.log(s)) - tgt_val
    tl.store(out_ptr + row, loss)


def _triton_ce_forward(logits, targets):
    """logits: (N, V) fp32/bf16, targets: (N,) int64 -> scalar mean loss."""
    logits = logits.contiguous()
    targets = targets.contiguous()
    n_rows, n_cols = logits.shape
    out = torch.empty((n_rows,), device=logits.device, dtype=torch.float32)
    BLOCK_V = 1024
    grid = (n_rows,)
    _ce_online_softmax_kernel[grid](
        logits, targets, out,
        n_rows, n_cols,
        logits.stride(0), logits.stride(1),
        BLOCK_V=BLOCK_V,
    )
    return out.sum() / n_rows


class _TritonChunkedCE(torch.autograd.Function):
    """Chunked lm_head + online softmax CE with analytic backward.

    Forward: for each chunk of rows, compute logits = h @ W^T (bf16), then
    online-softmax CE in fp32 (no full fp32 logits materialization).
    Backward: recompute logits per chunk, compute (softmax - one_hot) * grad,
    accumulate dW and dh. This avoids grad_checkpoint recompute of the whole
    lm_head and keeps peak memory low.
    """

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_rows):
        ctx.save_for_backward(hidden, weight, targets)
        ctx.chunk_rows = chunk_rows
        flat_h = hidden.reshape(-1, hidden.size(-1))
        flat_y = targets.reshape(-1)
        total = flat_y.numel()
        loss_sum = flat_h.new_zeros((), dtype=torch.float32)
        for start in range(0, total, chunk_rows):
            end = min(start + chunk_rows, total)
            hs = flat_h[start:end]
            ys = flat_y[start:end]
            logits = F.linear(hs, weight, None).float()
            loss_sum = loss_sum + _triton_ce_forward(logits, ys) * (end - start)
        return loss_sum / total

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, targets = ctx.saved_tensors
        chunk_rows = ctx.chunk_rows
        flat_h = hidden.reshape(-1, hidden.size(-1))
        flat_y = targets.reshape(-1)
        total = flat_y.numel()
        grad_h = torch.zeros_like(flat_h)
        grad_w = torch.zeros_like(weight)
        scale = grad_out.float() / total
        for start in range(0, total, chunk_rows):
            end = min(start + chunk_rows, total)
            hs = flat_h[start:end]
            ys = flat_y[start:end]
            logits = F.linear(hs, weight, None).float()
            probs = torch.softmax(logits, dim=-1)
            probs[torch.arange(end - start, device=probs.device), ys] -= 1.0
            probs = probs * scale
            grad_h[start:end] = probs.to(hs.dtype) @ weight
            grad_w += probs.t().to(weight.dtype) @ hs
        return grad_h.reshape_as(hidden), grad_w, None, None


def triton_chunked_ce(hidden, weight, targets, chunk_rows=512):
    return _TritonChunkedCE.apply(hidden, weight, targets, chunk_rows)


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
        residual = hidden_states
        normed, _ = fused_add_rms_norm(hidden_states, residual, input_ln.weight, input_ln.variance_epsilon)
        attn_out, _ = attn(normed, position_embeddings, attention_mask, **kwargs)
        hidden_states = residual + attn_out

        residual2 = hidden_states
        normed2, _ = fused_add_rms_norm(hidden_states, residual2, post_ln.weight, post_ln.variance_epsilon)
        mlp_out = mlp(normed2)
        hidden_states = residual2 + mlp_out
        return hidden_states

    layer.forward = _layer_forward_impl


# ---------------------------------------------------------------------------
# Chunked online cross-entropy on lm_head
# ---------------------------------------------------------------------------

def _patch_lm_head(lm_head):
    orig_head = lm_head.forward

    def _chunked_head(hidden_states):
        targets = getattr(lm_head, "_targets", None)
        if targets is None:
            return orig_head(hidden_states)
        return triton_chunked_ce(hidden_states, lm_head.weight, targets, chunk_rows=512)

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

    # Patch lm_head for chunked CE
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


def _fused_adamw_step(model, opt):
    """Fused AdamW step using npu_apply_adam_w on local DTensor shards."""
    step = opt.state_dict().get("step", None)
    # Determine current step index from optimizer state
    t = 0
    for p in model.parameters():
        st = opt.state.get(p, None)
        if st and "step" in st:
            t = int(st["step"].item()) if hasattr(st["step"], "item") else int(st["step"])
            break
    if t == 0:
        # First step: let PyTorch initialize state
        opt.step()
        return
    beta1, beta2 = 0.9, 0.95
    lr = 3e-4
    wd = 0.1
    eps = 1e-8
    b1_pow = beta1 ** (t - 1)
    b2_pow = beta2 ** (t - 1)
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is None:
                continue
            st = opt.state.get(p, None)
            if st is None or "exp_avg" not in st:
                continue
            g = p.grad
            if hasattr(g, "to_local"):
                g = g.to_local()
            w = p.to_local() if hasattr(p, "to_local") else p
            m = st["exp_avg"]
            v = st["exp_avg_sq"]
            if hasattr(m, "to_local"):
                m = m.to_local()
            if hasattr(v, "to_local"):
                v = v.to_local()
            torch_npu.npu_apply_adam_w(
                b1_pow, b2_pow, lr, wd, beta1, beta2, eps,
                g, None, False, False, out=(w, m, v),
            )
            if "step" in st:
                st["step"].add_(1)


def clip_and_step(model, opt, max_norm: float = 1.0, return_norm: bool = True) -> float:
    norm = _foreach_clip_grads(model, max_norm)
    _fused_adamw_step(model, opt)
    opt.zero_grad(set_to_none=True)
    model.on_step_end()
    return float(norm) if return_norm else 0.0
