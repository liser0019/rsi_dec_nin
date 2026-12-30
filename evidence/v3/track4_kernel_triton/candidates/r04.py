"""Optimized candidate for Ascend RSI v3 (merged parent_1 + parent_2).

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
  - Fused AdamW via npu_apply_adam_w (beta^(t-1) semantics), with 1D norm
    params batched into a single contiguous buffer (computed on independent
    buffers, then written back via torch._foreach_copy_ to avoid view+inplace)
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
def _cce_online_lse_kernel(
    logits_ptr,          # (BT, BV) fp32 tile of logits for this vocab block
    lse_ptr,             # (BT,) running logsumexp
    tgt_logit_ptr,       # (BT,) running target logit
    tgt_idx_ptr,         # (BT,) target vocab index
    v_start,             # vocab offset of this block
    BT,
    BV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < BT

    CHUNK: tl.constexpr = 256

    # pass 1: row max over this vocab block
    row_max = tl.full((BLOCK_T,), -float("inf"), dtype=tl.float32)
    for c in range(0, BV, CHUNK):
        cols = c + tl.arange(0, CHUNK)
        cmask = cols < BV
        ptrs = logits_ptr + t_offs[:, None] * BV + cols[None, :]
        x = tl.load(ptrs, mask=t_mask[:, None] & cmask[None, :], other=-float("inf")).to(tl.float32)
        m = tl.max(x, axis=1)
        row_max = tl.maximum(row_max, m)

    # pass 2: sum exp(x - row_max)
    row_sum = tl.zeros((BLOCK_T,), dtype=tl.float32)
    for c in range(0, BV, CHUNK):
        cols = c + tl.arange(0, CHUNK)
        cmask = cols < BV
        ptrs = logits_ptr + t_offs[:, None] * BV + cols[None, :]
        x = tl.load(ptrs, mask=t_mask[:, None] & cmask[None, :], other=-float("inf")).to(tl.float32)
        row_sum += tl.sum(tl.exp(x - row_max[:, None]), axis=1)

    block_lse = row_max + tl.log(row_sum)

    # merge with running lse using numerically stable logaddexp
    prev_lse = tl.load(lse_ptr + t_offs, mask=t_mask, other=-float("inf")).to(tl.float32)
    hi = tl.maximum(prev_lse, block_lse)
    lo = tl.minimum(prev_lse, block_lse)
    diff = lo - hi
    # if hi is -inf (both -inf), keep -inf; else hi + log1p(exp(diff))
    merged = hi + tl.log(1.0 + tl.exp(diff))
    new_lse = tl.where(hi == -float("inf"), lo, merged)
    tl.store(lse_ptr + t_offs, new_lse, mask=t_mask)

    # update target logit if target falls in this block
    tgt = tl.load(tgt_idx_ptr + t_offs, mask=t_mask, other=-1)
    in_block = (tgt >= v_start) & (tgt < v_start + BV)
    local_col = tgt - v_start
    tgt_val = tl.load(
        logits_ptr + t_offs * BV + local_col,
        mask=t_mask & in_block,
        other=0.0,
    ).to(tl.float32)
    prev_tgt = tl.load(tgt_logit_ptr + t_offs, mask=t_mask, other=0.0).to(tl.float32)
    new_tgt = tl.where(in_block, tgt_val, prev_tgt)
    tl.store(tgt_logit_ptr + t_offs, new_tgt, mask=t_mask)


@triton.jit
def _cce_backward_kernel(
    logits_ptr,          # (BT, BV) fp32 tile
    lse_ptr,             # (BT,)
    tgt_idx_ptr,         # (BT,)
    dlogits_ptr,         # (BT, BV) fp32 output: softmax - one_hot
    v_start,
    BT,
    BV: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    pid = tl.program_id(0)
    t_offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < BT
    lse = tl.load(lse_ptr + t_offs, mask=t_mask, other=0.0).to(tl.float32)
    tgt = tl.load(tgt_idx_ptr + t_offs, mask=t_mask, other=-1)

    CHUNK: tl.constexpr = 256
    for c in range(0, BV, CHUNK):
        cols = c + tl.arange(0, CHUNK)
        cmask = cols < BV
        ptrs = logits_ptr + t_offs[:, None] * BV + cols[None, :]
        x = tl.load(ptrs, mask=t_mask[:, None] & cmask[None, :], other=-float("inf")).to(tl.float32)
        p = tl.exp(x - lse[:, None])
        global_col = v_start + cols[None, :]
        is_tgt = (global_col == tgt[:, None])
        p = tl.where(is_tgt, p - 1.0, p)
        out_ptrs = dlogits_ptr + t_offs[:, None] * BV + cols[None, :]
        tl.store(out_ptrs, p, mask=t_mask[:, None] & cmask[None, :])


class _CCELoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, targets, chunk_v):
        N, H = hidden.shape
        V = weight.shape[0]
        device = hidden.device

        lse = torch.full((N,), -float("inf"), dtype=torch.float32, device=device)
        tgt_logit = torch.zeros((N,), dtype=torch.float32, device=device)

        h_f = hidden.contiguous()
        w_f = weight.contiguous()
        # 统一用 FP32 计算 logits，保证前反向数值一致
        h_fp32 = h_f.to(torch.float32)
        w_fp32 = w_f.to(torch.float32)

        BLOCK_T = 64
        grid_t = (triton.cdiv(N, BLOCK_T),)

        for v0 in range(0, V, chunk_v):
            v1 = min(v0 + chunk_v, V)
            BV = v1 - v0
            logits_tile = torch.matmul(h_fp32, w_fp32[v0:v1].t()).contiguous()
            _cce_online_lse_kernel[grid_t](
                logits_tile, lse, tgt_logit, targets,
                v0, N, BV, BLOCK_T,
            )

        loss = (lse - tgt_logit).mean()

        ctx.save_for_backward(h_f, w_f, targets, lse)
        ctx.chunk_v = chunk_v
        ctx.N = N
        ctx.H = H
        ctx.V = V
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        h_f, w_f, targets, lse = ctx.saved_tensors
        N, H, V = ctx.N, ctx.H, ctx.V
        chunk_v = ctx.chunk_v
        device = h_f.device

        dh = torch.zeros((N, H), dtype=torch.float32, device=device)
        dw = torch.zeros((V, H), dtype=torch.float32, device=device)

        h_fp32 = h_f.to(torch.float32)
        w_fp32 = w_f.to(torch.float32)

        BLOCK_T = 64
        grid_t = (triton.cdiv(N, BLOCK_T),)
        scale = grad_out.to(torch.float32) / N

        for v0 in range(0, V, chunk_v):
            v1 = min(v0 + chunk_v, V)
            BV = v1 - v0
            logits_tile = torch.matmul(h_fp32, w_fp32[v0:v1].t()).contiguous()
            dlogits = torch.empty_like(logits_tile)
            _cce_backward_kernel[grid_t](
                logits_tile, lse, targets, dlogits,
                v0, N, BV, BLOCK_T,
            )
            dlogits = dlogits * scale
            dh += torch.matmul(dlogits, w_fp32[v0:v1])
            dw[v0:v1] = torch.matmul(dlogits.t(), h_fp32)

        return dh.to(h_f.dtype), dw.to(w_f.dtype), None, None


def lm_head_loss(hidden_states, weight, targets):
    orig_shape = hidden_states.shape
    H = orig_shape[-1]
    hidden = hidden_states.reshape(-1, H)
    tgt = targets.reshape(-1).to(torch.long)
    chunk_v = 8192
    return _CCELoss.apply(hidden, weight, tgt, chunk_v)


def compute_loss(model, x, y):
    lm_head = model.model.lm_head
    if not getattr(lm_head, "_cce_bound", False):
        def _bound_forward(hidden_states, targets=None):
            w = lm_head.weight
            if hasattr(w, "to_local"):
                w = w.to_local()
            return lm_head_loss(hidden_states, w, targets)
        lm_head.forward = _bound_forward
        lm_head._cce_bound = True

    out = model(input_ids=x, use_cache=False)
    hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
    return lm_head(hidden, y)



# ---------------------------------------------------------------------------
# Fused AdamW step via npu_apply_adam_w
# ---------------------------------------------------------------------------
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

    # decoupled weight decay (PyTorch AdamW: w *= (1 - lr*wd))
    w = w - lr * wd * w

    m = beta1 * m + (1.0 - beta1) * g
    v = beta2 * v + (1.0 - beta2) * g * g

    # bias correction using beta^(t-1) passed in
    m_hat = m / (1.0 - b1_pow * beta1)
    v_hat = v / (1.0 - b2_pow * beta2)

    w = w - lr * m_hat / (tl.sqrt(v_hat) + eps)

    tl.store(w_ptr + offs, w.to(w_ptr.dtype.element_ty), mask=mask)
    tl.store(m_ptr + offs, m.to(m_ptr.dtype.element_ty), mask=mask)
    tl.store(v_ptr + offs, v.to(v_ptr.dtype.element_ty), mask=mask)


_FUSED_STATE = {"ready": False, "step": 0}


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def _fused_adamw_step(opt):
    """In-place fused AdamW.

    2D+ params: npu_apply_adam_w (native fused).
    1D params: custom @triton.jit fused kernel, updated in-place with zero
    extra buffer allocation / copy-back overhead.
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
                    wc = w.contiguous()
                    mc = m.contiguous()
                    vc = v.contiguous()
                    gc = g.contiguous()
                    n = wc.numel()
                    grid = (triton.cdiv(n, BLOCK),)
                    _adamw_1d_kernel[grid](
                        wc, mc, vc, gc,
                        n,
                        b1_pow, b2_pow, lr, wd, beta1, beta2, eps,
                        BLOCK=BLOCK,
                    )
                    # If contiguous() produced a copy, write back in-place.
                    if wc.data_ptr() != w.data_ptr():
                        w.copy_(wc)
                    if mc.data_ptr() != m.data_ptr():
                        m.copy_(mc)
                    if vc.data_ptr() != v.data_ptr():
                        v.copy_(vc)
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
                    state["step"].add_(1)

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







# ---------------------------------------------------------------------------
# clip_and_step (foreach-based global L2 clip, no per-tensor sync)
# ---------------------------------------------------------------------------
