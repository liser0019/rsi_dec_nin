"""Optimized candidate for Ascend RSI v3 (parent_1 + stable 1D Triton AdamW).

Optimizations:
  - Register torch_npu fused FlashAttention via ALL_ATTENTION_FUNCTIONS
  - Native fused RMSNorm (npu_rms_norm, built-in C++ backward)
  - Fused RoPE (npu_rotary_mul) with exact backward
  - Physical merge of mlp.gate_proj + mlp.up_proj -> gate_up_proj (single GEMM)
    + native fused SwiGLU (npu_swiglu, built-in C++ backward)
  - Physical merge of q_proj/k_proj/v_proj -> qkv_proj (single GEMM), preserving
    Qwen3 order: q_norm/k_norm BEFORE RoPE, native GQA passed directly to FA
  - BNSD layout applied before RoPE so cos/sin (B,1,S,D) broadcast over heads
  - FSDP2 forward/backward prefetch + force_sum_reduction_for_comms
  - Last layers reshard_after_forward=False to avoid redundant AllGather
  - foreach-based global L2 gradient clipping (no per-tensor sync)
  - Chunked cross-entropy with fused linear to avoid FP32 logits peak
  - Fused AdamW via npu_apply_adam_w (beta^(t-1) semantics) for 2D+ params
  - 1D params (norm/bias) updated in-place by a single @triton.jit fused kernel
    directly on the local view (no packed buffer / no copy_ / zero extra memory)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from fsdp_turbo.fsdp_turbo import FSDPTurbo

import torch_npu
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
import triton
import triton.language as tl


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
# Native fused RMSNorm (torch_npu provides C++ backward)
# ---------------------------------------------------------------------------
def _rms_norm(x, weight, eps):
    return torch_npu.npu_rms_norm(x, weight, epsilon=eps)[0]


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
# Native fused SwiGLU (torch_npu provides C++ backward)
# ---------------------------------------------------------------------------
def _swiglu(gate_up):
    return torch_npu.npu_swiglu(gate_up, dim=-1)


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
            _patch_attention(attn)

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


def _patch_attention(attn):
    """Physically merge q_proj/k_proj/v_proj into a single qkv_proj GEMM.

    Preserves Qwen3 semantics exactly:
      - q_norm / k_norm applied BEFORE RoPE
      - native GQA (32 Q heads, 8 KV heads) passed directly to FA
    """
    q_proj = getattr(attn, "q_proj", None)
    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    if q_proj is None or k_proj is None or v_proj is None:
        return

    cfg = attn.config
    num_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = attn.head_dim

    q_out = q_proj.out_features
    k_out = k_proj.out_features
    v_out = v_proj.out_features
    in_features = q_proj.in_features

    merged = nn.Linear(in_features, q_out + k_out + v_out, bias=False)
    with torch.no_grad():
        merged.weight[:q_out].copy_(q_proj.weight)
        merged.weight[q_out:q_out + k_out].copy_(k_proj.weight)
        merged.weight[q_out + k_out:].copy_(v_proj.weight)
    merged = merged.to(q_proj.weight.device, dtype=q_proj.weight.dtype)

    attn.qkv_proj = merged
    del attn.q_proj
    del attn.k_proj
    del attn.v_proj

    q_norm = getattr(attn, "q_norm", None)
    k_norm = getattr(attn, "k_norm", None)
    q_eps = getattr(q_norm, "variance_epsilon", getattr(q_norm, "eps", 1e-6)) if q_norm is not None else 1e-6
    k_eps = getattr(k_norm, "variance_epsilon", getattr(k_norm, "eps", 1e-6)) if k_norm is not None else 1e-6
    scaling = getattr(attn, "scaling", head_dim ** -0.5)

    def _fwd(hidden_states, position_embeddings=None, attention_mask=None, past_key_value=None, cache_position=None, **kwargs):
        bsz, q_len, _ = hidden_states.shape

        qkv = F.linear(hidden_states, attn.qkv_proj.weight, None)
        q, k, v = torch.split(qkv, [q_out, k_out, v_out], dim=-1)

        q = q.view(bsz, q_len, num_heads, head_dim)
        k = k.view(bsz, q_len, num_kv_heads, head_dim)
        v = v.view(bsz, q_len, num_kv_heads, head_dim)

        # Qwen3 order: q_norm / k_norm BEFORE RoPE
        if q_norm is not None:
            q = _rms_norm(q, q_norm.weight, q_eps)
        if k_norm is not None:
            k = _rms_norm(k, k_norm.weight, k_eps)

        # Move to BNSD layout before RoPE so cos/sin (B,1,S,D) broadcast over heads
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = _apply_rotary(q, k, cos, sin, unsqueeze_dim=1)

        out, _ = _npu_fused_attention(
            attn,
            q,
            k,
            v,
            attention_mask=attention_mask,
            scaling=scaling,
            dropout=0.0,
            is_causal=True,
        )
        out = out.reshape(bsz, q_len, num_heads * head_dim)
        out = F.linear(out, attn.o_proj.weight, None)
        return out, None

    attn.forward = _fwd


def _patch_mlp(mlp):
    gate_proj = getattr(mlp, "gate_proj", None)
    up_proj = getattr(mlp, "up_proj", None)
    down_proj = getattr(mlp, "down_proj", None)
    if gate_proj is None or up_proj is None or down_proj is None:
        return

    # Physically merge gate_proj + up_proj into a single Linear.
    # Parameter count is preserved exactly (4096*12288 * 2).
    in_features = gate_proj.in_features
    out_features = gate_proj.out_features
    merged = nn.Linear(in_features, out_features * 2, bias=False)
    with torch.no_grad():
        merged.weight[:out_features].copy_(gate_proj.weight)
        merged.weight[out_features:].copy_(up_proj.weight)
    merged = merged.to(gate_proj.weight.device, dtype=gate_proj.weight.dtype)

    mlp.gate_up_proj = merged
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

    # Activation checkpointing for memory guard (8/36 layers)
    for i in range(8):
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
        # Keep last few layers resident to avoid redundant AllGather before backward
        if i >= n_layers - 6:
            layer.set_reshard_after_forward(False, recurse=False)
        else:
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
        for start in range(0, total, 1024):
            end = min(start + 1024, total)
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
@triton.jit
def _online_lse_kernel(
    logits_ptr,      # [BR, BV] fp32 tile of logits for this vocab block
    lse_ptr,         # [BR] running logsumexp (fp32), updated in place
    max_ptr,         # [BR] running max (fp32), updated in place
    n_rows,
    BLOCK_V: tl.constexpr,
):
    """Merge one vocab-block tile into running (max, lse) per row.

    Numerically safe: the first block (max_old == -inf) is handled by
    masking the rescale term with tl.where so that -inf * 0 never occurs.
    """
    row = tl.program_id(0)
    if row >= n_rows:
        return

    offs = tl.arange(0, BLOCK_V)
    x = tl.load(logits_ptr + row * BLOCK_V + offs).to(tl.float32)

    m_old = tl.load(max_ptr + row)
    lse_old = tl.load(lse_ptr + row)

    m_block = tl.max(x, axis=0)
    m_new = tl.maximum(m_old, m_block)

    # Guard: when m_old is -inf (first block), the rescale factor is 0.
    is_first = m_old == float("-inf")
    scale_old = tl.where(is_first, 0.0, tl.exp(m_old - m_new))
    lse_block = tl.sum(tl.exp(x - m_new), axis=0)
    lse_new = lse_old * scale_old + lse_block

    tl.store(max_ptr + row, m_new)
    tl.store(lse_ptr + row, lse_new)


@triton.jit
def _dlogits_kernel(
    logits_ptr,      # [BR, BV] fp32 tile of recomputed logits
    lse_ptr,         # [BR] final logsumexp (fp32)
    target_ptr,      # [BR] int64 target ids
    dlogits_ptr,     # [BR, BV] fp32 output dlogits
    vocab_offset,    # int32 start index of this vocab block
    n_rows,
    BLOCK_V: tl.constexpr,
):
    """Compute dlogits = softmax(logits) - one_hot(target) in fp32."""
    row = tl.program_id(0)
    if row >= n_rows:
        return

    offs = tl.arange(0, BLOCK_V)
    x = tl.load(logits_ptr + row * BLOCK_V + offs).to(tl.float32)
    lse = tl.load(lse_ptr + row)
    tgt = tl.load(target_ptr + row)

    p = tl.exp(x - lse)
    global_idx = vocab_offset + offs
    p = tl.where(global_idx == tgt, p - 1.0, p)

    tl.store(dlogits_ptr + row * BLOCK_V + offs, p)


class _ChunkedCrossEntropy(torch.autograd.Function):
    """Chunked (Cut) Cross-Entropy over the vocabulary dimension.

    Forward:  per vocab-block BF16 GEMM -> FP32 online logsumexp (no full
              FP32 logits materialization).
    Backward: recompute each vocab-block logits (BF16 GEMM) -> FP32
              dlogits = softmax - one_hot -> FP32 matmul for dhidden/dweight.
    """

    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_vocab):
        # hidden: [N, H] (bf16), weight: [V, H] (bf16), targets: [N] (int64)
        N, H = hidden.shape
        V = weight.shape[0]
        device = hidden.device

        hidden_2d = hidden.reshape(-1, H).contiguous()
        targets_1d = targets.reshape(-1).contiguous()

        max_buf = torch.full((N,), float("-inf"), dtype=torch.float32, device=device)
        lse_buf = torch.zeros((N,), dtype=torch.float32, device=device)

        BLOCK_V = 256
        for v0 in range(0, V, chunk_vocab):
            v1 = min(v0 + chunk_vocab, V)
            w_blk = weight[v0:v1]
            # BF16 Cube GEMM, then cast to FP32 for softmax statistics.
            logits_blk = torch.matmul(hidden_2d, w_blk.t()).to(torch.float32)
            logits_blk = logits_blk.contiguous()
            bv = v1 - v0
            pad = (BLOCK_V - (bv % BLOCK_V)) % BLOCK_V
            if pad:
                logits_pad = torch.zeros((N, bv + pad), dtype=torch.float32, device=device)
                logits_pad[:, :bv] = logits_blk
                logits_blk = logits_pad
            n_blocks = logits_blk.shape[1] // BLOCK_V
            for b in range(n_blocks):
                tile = logits_blk[:, b * BLOCK_V:(b + 1) * BLOCK_V].contiguous()
                _online_lse_kernel[(N,)](tile, lse_buf, max_buf, N, BLOCK_V=BLOCK_V)

        # Final logsumexp = log(lse) + max
        lse_final = torch.log(lse_buf) + max_buf

        # Gather target logits for the loss.
        tgt_logits = torch.empty((N,), dtype=torch.float32, device=device)
        for v0 in range(0, V, chunk_vocab):
            v1 = min(v0 + chunk_vocab, V)
            mask = (targets_1d >= v0) & (targets_1d < v1)
            if mask.any():
                w_blk = weight[v0:v1]
                logits_blk = torch.matmul(hidden_2d[mask], w_blk.t()).to(torch.float32)
                local_idx = (targets_1d[mask] - v0).unsqueeze(1)
                tgt_logits[mask] = logits_blk.gather(1, local_idx).squeeze(1)

        loss = (lse_final - tgt_logits).mean()

        ctx.save_for_backward(hidden_2d, weight, targets_1d, lse_final)
        ctx.chunk_vocab = chunk_vocab
        ctx.N = N
        ctx.H = H
        ctx.V = V
        return loss

    @staticmethod
    def backward(ctx, grad_output):
        hidden_2d, weight, targets_1d, lse_final = ctx.saved_tensors
        N, H, V = ctx.N, ctx.H, ctx.V
        chunk_vocab = ctx.chunk_vocab
        device = hidden_2d.device

        dhidden = torch.zeros((N, H), dtype=torch.float32, device=device)
        dweight = torch.zeros((V, H), dtype=torch.float32, device=device)

        BLOCK_V = 256
        scale = grad_output.to(torch.float32) / float(N)

        for v0 in range(0, V, chunk_vocab):
            v1 = min(v0 + chunk_vocab, V)
            w_blk = weight[v0:v1]
            logits_blk = torch.matmul(hidden_2d, w_blk.t()).to(torch.float32)
            bv = v1 - v0
            pad = (BLOCK_V - (bv % BLOCK_V)) % BLOCK_V
            if pad:
                logits_pad = torch.zeros((N, bv + pad), dtype=torch.float32, device=device)
                logits_pad[:, :bv] = logits_blk
                logits_blk = logits_pad
            n_blocks = logits_blk.shape[1] // BLOCK_V
            dlogits_blk = torch.empty_like(logits_blk)
            for b in range(n_blocks):
                tile = logits_blk[:, b * BLOCK_V:(b + 1) * BLOCK_V].contiguous()
                out_tile = dlogits_blk[:, b * BLOCK_V:(b + 1) * BLOCK_V].contiguous()
                _dlogits_kernel[(N,)](
                    tile, lse_final, targets_1d, out_tile,
                    v0 + b * BLOCK_V, N, BLOCK_V=BLOCK_V,
                )
                dlogits_blk[:, b * BLOCK_V:(b + 1) * BLOCK_V] = out_tile
            dlogits_blk = dlogits_blk[:, :bv] * scale

            # FP32 matmuls for gradients (no bf16 truncation).
            dhidden += torch.matmul(dlogits_blk, w_blk.to(torch.float32))
            dweight[v0:v1] = torch.matmul(dlogits_blk.t(), hidden_2d.to(torch.float32))

        return dhidden.to(hidden_2d.dtype), dweight.to(weight.dtype), None, None


def lm_head_loss(hidden_states, weight, targets):
    """Chunked cross-entropy loss over the vocabulary dimension.

    Returns a scalar loss tensor (requires_grad=True).
    """
    chunk_vocab = 16384
    return _ChunkedCrossEntropy.apply(hidden_states, weight, targets, chunk_vocab)


def compute_loss(model, x, y):
    """Compute scalar cross-entropy loss for the model.

    Runs the backbone to obtain hidden states, then applies chunked
    cross-entropy via lm_head_loss. Returns a scalar loss tensor.
    """
    lm_head = model.model.lm_head
    if not getattr(lm_head, "_loss_patched", False):
        orig_forward = lm_head.forward

        def _patched_forward(hidden_states, *args, **kwargs):
            targets = getattr(lm_head, "_targets", None)
            if targets is not None:
                return lm_head_loss(hidden_states, lm_head.weight, targets)
            return orig_forward(hidden_states, *args, **kwargs)

        lm_head.forward = _patched_forward
        lm_head._loss_patched = True

    # Run the backbone to obtain hidden states, then compute chunked CE loss.
    out = model(input_ids=x, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return lm_head_loss(hidden, lm_head.weight, y)



# ---------------------------------------------------------------------------
# Fused AdamW step via npu_apply_adam_w + in-place 1D Triton kernel
# ---------------------------------------------------------------------------
_FUSED_STATE = {"ready": False, "step": 0}


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


@triton.jit
def _adamw_1d_kernel(
    w_ptr, m_ptr, v_ptr, g_ptr,
    n_elements,
    b1_pow, b2_pow, lr, wd, beta1, beta2, eps,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * g * g

    m_hat = m_new / (1.0 - b1_pow * beta1)
    v_hat = v_new / (1.0 - b2_pow * beta2)

    denom = tl.sqrt(v_hat) + eps
    w_new = w - lr * (m_hat / denom) - lr * wd * w

    tl.store(w_ptr + offs, w_new.to(w_ptr.dtype.element_ty), mask=mask)
    tl.store(m_ptr + offs, m_new.to(m_ptr.dtype.element_ty), mask=mask)
    tl.store(v_ptr + offs, v_new.to(v_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _adamw_1d_multi_kernel(
    w_ptr, m_ptr, v_ptr, g_ptr,
    off_ptr,          # int32 offsets table, length n_tensors+1
    n_tensors,
    b1_pow, b2_pow, lr, wd, beta1, beta2, eps,
    BLOCK: tl.constexpr,
):
    """Fused AdamW over a packed 1D buffer split into n_tensors segments.

    Each program handles one BLOCK of the concatenated buffer; segment
    boundaries are resolved via binary search on the offsets table so that
    no per-tensor kernel launch is required.
    """
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)

    # Resolve segment index for each element via linear scan over offsets.
    # n_tensors is small (<= 512) and BLOCK is 1024, so this is cheap.
    seg = tl.zeros([BLOCK], dtype=tl.int32)
    for i in range(0, n_tensors):
        start = tl.load(off_ptr + i)
        seg = tl.where(offs >= start, i, seg)

    seg_start = tl.load(off_ptr + seg)
    seg_end = tl.load(off_ptr + seg + 1)
    mask = (offs >= seg_start) & (offs < seg_end)

    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * g * g

    m_hat = m_new / (1.0 - b1_pow * beta1)
    v_hat = v_new / (1.0 - b2_pow * beta2)

    denom = tl.sqrt(v_hat) + eps
    w_new = w - lr * (m_hat / denom) - lr * wd * w

    tl.store(w_ptr + offs, w_new.to(w_ptr.dtype.element_ty), mask=mask)
    tl.store(m_ptr + offs, m_new.to(m_ptr.dtype.element_ty), mask=mask)
    tl.store(v_ptr + offs, v_new.to(v_ptr.dtype.element_ty), mask=mask)


def _fused_adamw_step(opt):
    """In-place fused AdamW.

    2D+ params: npu_apply_adam_w (native fused), zero extra memory.
    1D params: custom @triton.jit fused kernel, updated in-place directly on
    the local view -> zero copy / zero extra memory.
    """
    beta1, beta2 = opt.param_groups[0]["betas"]
    lr = opt.param_groups[0]["lr"]
    wd = opt.param_groups[0]["weight_decay"]
    eps = opt.param_groups[0]["eps"]

    t = _FUSED_STATE["step"] + 1
    b1_pow = beta1 ** (t - 1)
    b2_pow = beta2 ** (t - 1)

    BLOCK = 1024

    with torch.no_grad():
        step_tensors = []
        for group in opt.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = opt.state[p]
                if "exp_avg" not in state:
                    continue

                g = _local(p.grad)
                w = _local(p)
                m = _local(state["exp_avg"])
                v = _local(state["exp_avg_sq"])

                if p.dim() == 1:
                    n = w.numel()
                    if n > 0:
                        grid = (triton.cdiv(n, BLOCK),)
                        _adamw_1d_kernel[grid](
                            w, m, v, g,
                            n,
                            b1_pow, b2_pow, lr, wd, beta1, beta2, eps,
                            BLOCK=BLOCK,
                        )
                else:
                    torch_npu.npu_apply_adam_w(
                        b1_pow,
                        b2_pow,
                        lr,
                        wd,
                        beta1,
                        beta2,
                        eps,
                        g,
                        None,
                        False,
                        False,
                        out=(w, m, v),
                    )

                if "step" in state:
                    step_tensors.append(state["step"])

        if step_tensors:
            torch._foreach_add_(step_tensors, 1)

    _FUSED_STATE["step"] = t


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

    if not _FUSED_STATE["ready"]:
        opt.step()
        _FUSED_STATE["ready"] = True
        _FUSED_STATE["step"] = 1
    else:
        _fused_adamw_step(opt)

    opt.zero_grad(set_to_none=True)
    model.on_step_end()

    if return_norm:
        return float(total_norm.item())
    return 0.0
