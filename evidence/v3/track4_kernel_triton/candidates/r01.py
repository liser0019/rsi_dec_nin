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
def _cce_forward(hidden_2d, weight, targets_flat, chunk_vocab=8192):
    """
    hidden_2d: [N, H] bf16
    weight:    [V, H] bf16
    targets_flat: [N] int64
    返回 (loss, m, s, target_logits)
    """
    N, H = hidden_2d.shape
    V = weight.shape[0]
    device = hidden_2d.device

    m = torch.full((N,), -float("inf"), device=device, dtype=torch.float32)
    s = torch.zeros((N,), device=device, dtype=torch.float32)
    target_logits = torch.zeros((N,), device=device, dtype=torch.float32)

    for v0 in range(0, V, chunk_vocab):
        v1 = min(v0 + chunk_vocab, V)
        w_tile = weight[v0:v1]                                   # [BV, H] bf16
        # 与参考实现一致：bf16 GEMM 得到 logits，再转 FP32
        logits_tile = torch.matmul(hidden_2d, w_tile.t()).float()  # [N, BV] fp32

        tgt_mask = (targets_flat >= v0) & (targets_flat < v1)
        if tgt_mask.any():
            rows = torch.nonzero(tgt_mask, as_tuple=False).squeeze(-1)
            cols = targets_flat[rows] - v0
            target_logits[rows] = logits_tile[rows, cols]

        tile_max = logits_tile.max(dim=1).values
        tile_sum = torch.exp(logits_tile - tile_max[:, None]).sum(dim=1)

        m_new = torch.maximum(m, tile_max)
        s = s * torch.exp(m - m_new) + tile_sum * torch.exp(tile_max - m_new)
        m = m_new

    lse = m + torch.log(s)
    loss = (lse - target_logits).mean()
    return loss, m, s, target_logits


def _cce_backward(hidden_2d, weight, targets_flat, m, s, grad_loss,
                  chunk_vocab=8192):
    N, H = hidden_2d.shape
    V = weight.shape[0]
    device = hidden_2d.device

    grad_scale = (grad_loss / N).to(torch.float32)

    dhidden = torch.zeros((N, H), device=device, dtype=torch.float32)
    dweight = torch.zeros((V, H), device=device, dtype=torch.float32)

    for v0 in range(0, V, chunk_vocab):
        v1 = min(v0 + chunk_vocab, V)
        w_tile = weight[v0:v1]                                   # [BV, H] bf16
        logits_tile = torch.matmul(hidden_2d, w_tile.t()).float()  # [N, BV] fp32

        p = torch.exp(logits_tile - m[:, None]) / s[:, None]     # [N, BV] fp32

        tgt_mask = (targets_flat >= v0) & (targets_flat < v1)
        if tgt_mask.any():
            rows = torch.nonzero(tgt_mask, as_tuple=False).squeeze(-1)
            cols = targets_flat[rows] - v0
            p[rows, cols] -= 1.0

        dlogits_tile = (p * grad_scale).to(hidden_2d.dtype)      # bf16，与参考 GEMM 反向一致

        # dhidden += dlogits_tile @ w_tile  (bf16 GEMM，FP32 累加)
        dhidden += torch.matmul(dlogits_tile, w_tile).float()
        # dweight[v0:v1] += dlogits_tile.T @ hidden_2d
        dweight[v0:v1] += torch.matmul(dlogits_tile.t(), hidden_2d).float()

    return dhidden.to(hidden_2d.dtype), dweight.to(weight.dtype)


class _CutCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_2d, weight, targets_flat):
        loss, m, s, _ = _cce_forward(hidden_2d, weight, targets_flat)
        ctx.save_for_backward(hidden_2d, weight, targets_flat, m, s)
        return loss

    @staticmethod
    def backward(ctx, grad_loss):
        hidden_2d, weight, targets_flat, m, s = ctx.saved_tensors
        dhidden, dweight = _cce_backward(
            hidden_2d, weight, targets_flat, m, s, grad_loss
        )
        return dhidden, dweight, None


def lm_head_loss(hidden_states, weight, targets):
    """
    hidden_states: [B, S, H] (bf16)
    weight:        [V, H] (bf16)
    targets:       [B, S] (int64)
    返回 scalar loss tensor (requires_grad=True)
    """
    H = hidden_states.shape[-1]
    hidden_2d = hidden_states.reshape(-1, H).contiguous()
    targets_flat = targets.reshape(-1).contiguous()
    return _CutCrossEntropy.apply(hidden_2d, weight, targets_flat)


def compute_loss(model, x, y):
    lm_head = model.model.lm_head

    if not getattr(lm_head, "_cce_bound", False):
        def _lm_head_forward(hidden_states, targets=None):
            if targets is None:
                return F.linear(hidden_states, lm_head.weight)
            return lm_head_loss(hidden_states, lm_head.weight, targets)

        lm_head.forward = _lm_head_forward
        lm_head._cce_bound = True

    lm_head._targets = y
    try:
        out = model(input_ids=x)
        if isinstance(out, torch.Tensor) and out.dim() == 0:
            return out
        if hasattr(out, "loss") and out.loss is not None:
            return out.loss
        return out
    finally:
        if hasattr(lm_head, "_targets"):
            del lm_head._targets



# ---------------------------------------------------------------------------
# Fused AdamW step via npu_apply_adam_w
# ---------------------------------------------------------------------------
_FUSED_STATE = {"ready": False, "step": 0}


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def _fused_adamw_step(opt):
    """In-place fused AdamW using npu_apply_adam_w.

    Semantics: npu_apply_adam_w internally multiplies beta1/beta2 by the
    passed values, so we pass beta^(t-1) to obtain beta^t bias correction
    matching PyTorch AdamW.
    """
    beta1, beta2 = opt.param_groups[0]["betas"]
    lr = opt.param_groups[0]["lr"]
    wd = opt.param_groups[0]["weight_decay"]
    eps = opt.param_groups[0]["eps"]

    t = _FUSED_STATE["step"] + 1
    b1_pow = beta1 ** (t - 1)
    b2_pow = beta2 ** (t - 1)

    # Collect 1D norm params to batch into a single contiguous buffer.
    vec_items = []
    with torch.no_grad():
        for group in opt.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = opt.state[p]
                if "exp_avg" not in state:
                    continue
                if p.dim() == 1:
                    vec_items.append((p, state))
                    continue
                g = _local(p.grad)
                w = _local(p)
                m = _local(state["exp_avg"])
                v = _local(state["exp_avg_sq"])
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

        # Batched update for 1D norm parameters.
        if vec_items:
            ws, ms, vs, gs = [], [], [], []
            for p, state in vec_items:
                g = _local(p.grad)
                w = _local(p)
                m = _local(state["exp_avg"])
                v = _local(state["exp_avg_sq"])
                ws.append(w)
                ms.append(m)
                vs.append(v)
                gs.append(g)

            w_buf = torch.cat([x.reshape(-1) for x in ws])
            m_buf = torch.cat([x.reshape(-1) for x in ms])
            v_buf = torch.cat([x.reshape(-1) for x in vs])
            g_buf = torch.cat([x.reshape(-1) for x in gs])

            torch_npu.npu_apply_adam_w(
                b1_pow,
                b2_pow,
                lr,
                wd,
                beta1,
                beta2,
                eps,
                g_buf,
                None,
                False,
                False,
                out=(w_buf, m_buf, v_buf),
            )

            # Write back into original tensors using foreach copy to avoid
            # autograd view+inplace issues on DTensor local views.
            offset = 0
            w_slices, m_slices, v_slices = [], [], []
            for w, m, v, (p, state) in zip(ws, ms, vs, vec_items):
                n = w.numel()
                w_slices.append(w_buf[offset:offset + n].view_as(w))
                m_slices.append(m_buf[offset:offset + n].view_as(m))
                v_slices.append(v_buf[offset:offset + n].view_as(v))
                offset += n
                if "step" in state:
                    state["step"].add_(1)

            torch._foreach_copy_(ws, w_slices)
            torch._foreach_copy_(ms, m_slices)
            torch._foreach_copy_(vs, v_slices)

    _FUSED_STATE["step"] = t


# ---------------------------------------------------------------------------
# clip_and_step (foreach-based global L2 clip, no per-tensor sync)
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
        # First step: use native AdamW to initialize DTensor state (exp_avg,
        # exp_avg_sq, step) exactly like PyTorch.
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
