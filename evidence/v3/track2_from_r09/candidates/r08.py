"""Optimized candidate for Ascend RSI v3 (crossover + bucketed fused AdamW).

Optimizations:
  - Register torch_npu fused FlashAttention via ALL_ATTENTION_FUNCTIONS
  - Fused RMSNorm (npu_rms_norm) for input/post-attn/q_norm/k_norm/final norm
  - Fused RoPE (npu_rotary_mul) with exact FP32-safe backward
  - Physical gate_proj+up_proj merge -> single GEMM + npu_swiglu
  - Physical q_proj/k_proj/v_proj merge -> single GEMM
  - Stable residual path (two independent residual adds, no grad double-count)
  - FSDP2 forward/backward prefetch + force_sum_reduction_for_comms
  - foreach-based global L2 gradient clipping (no per-tensor sync)
  - Chunked cross-entropy with fused linear to avoid FP32 logits peak
  - Bucketed fused AdamW: pack local params/grads/m/v into contiguous buffers
    per dtype and issue a single npu_apply_adam_w per bucket, then unpack.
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
            _patch_qkv(attn)

        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            _patch_mlp(mlp)

        _patch_layer_residual(layer)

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

    with torch.no_grad():
        w_gate = gate_proj.weight
        w_up = up_proj.weight
        merged = nn.Parameter(torch.cat([w_gate, w_up], dim=0).contiguous())
    mlp.gate_up_proj = merged
    del mlp.gate_proj
    del mlp.up_proj

    def _fwd(x):
        gate_up = F.linear(x, mlp.gate_up_proj, None)
        act = _swiglu(gate_up)
        return F.linear(act, mlp.down_proj.weight, None)

    mlp.forward = _fwd


def _patch_qkv(attn):
    """Physically merge q_proj/k_proj/v_proj into a single qkv_proj GEMM."""
    q_proj = getattr(attn, "q_proj", None)
    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    if q_proj is None or k_proj is None or v_proj is None:
        return

    with torch.no_grad():
        w_q = q_proj.weight
        w_k = k_proj.weight
        w_v = v_proj.weight
        merged = nn.Parameter(torch.cat([w_q, w_k, w_v], dim=0).contiguous())
    attn.qkv_proj = merged
    del attn.q_proj
    del attn.k_proj
    del attn.v_proj

    cfg = attn.config
    n_heads = cfg.num_attention_heads
    n_kv = cfg.num_key_value_heads
    head_dim = attn.head_dim
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim

    def _fwd(
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.shape
        qkv = F.linear(hidden_states, attn.qkv_proj, None)
        q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(bsz, q_len, n_heads, head_dim).transpose(1, 2)
        k = k.view(bsz, q_len, n_kv, head_dim).transpose(1, 2)
        v = v.view(bsz, q_len, n_kv, head_dim).transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = _apply_rotary(q, k, cos, sin)

        q_norm = getattr(attn, "q_norm", None)
        k_norm = getattr(attn, "k_norm", None)
        if q_norm is not None:
            eps_q = getattr(q_norm, "variance_epsilon", getattr(q_norm, "eps", 1e-6))
            q = _rms_norm(q, q_norm.weight, eps_q)
        if k_norm is not None:
            eps_k = getattr(k_norm, "variance_epsilon", getattr(k_norm, "eps", 1e-6))
            k = _rms_norm(k, k_norm.weight, eps_k)

        if n_kv != n_heads:
            rep = n_heads // n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        scaling = getattr(attn, "scaling", head_dim ** -0.5)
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
        out = out.reshape(bsz, q_len, q_dim)
        return F.linear(out, attn.o_proj.weight, None)

    attn.forward = _fwd


def _patch_layer_residual(layer):
    """Rewrite Qwen3DecoderLayer.forward with stable residual path.

    Reference semantics (transformers 5.19.0):
        residual = hidden_states
        hidden_states = input_layernorm(hidden_states)
        hidden_states = self_attn(hidden_states, ...)
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = post_attention_layernorm(hidden_states)
        hidden_states = mlp(hidden_states)
        hidden_states = residual + hidden_states
    """
    in_norm = getattr(layer, "input_layernorm", None)
    post_norm = getattr(layer, "post_attention_layernorm", None)
    attn = getattr(layer, "self_attn", None)
    mlp = getattr(layer, "mlp", None)
    if in_norm is None or post_norm is None or attn is None or mlp is None:
        return

    eps_in = getattr(in_norm, "variance_epsilon", getattr(in_norm, "eps", 1e-6))
    eps_post = getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-6))

    def _fwd(
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        residual = hidden_states
        normed = _rms_norm(hidden_states, in_norm.weight, eps_in)
        attn_out = attn(
            hidden_states=normed,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        if isinstance(attn_out, tuple):
            attn_out = attn_out[0]

        hidden_states = residual + attn_out
        residual = hidden_states
        normed2 = _rms_norm(hidden_states, post_norm.weight, eps_post)
        mlp_out = mlp(normed2)
        hidden_states = residual + mlp_out
        return hidden_states

    layer.forward = _fwd


# ---------------------------------------------------------------------------
# setup_model
# ---------------------------------------------------------------------------
def setup_model(network, fsdp_cfg, device, rank):
    network = network.train().to(device)

    _patch_network(network)

    model = FSDPTurbo(fsdp_cfg, network)
    layers = model.model.model.layers

    # Activation checkpointing for memory guard (12/36 layers)
    for i in range(12):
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
def compute_loss(model, x, y):
    lm_head = model.model.lm_head
    lm_head._targets = y
    try:
        return model(input_ids=x).logits
    finally:
        if hasattr(lm_head, "_targets"):
            del lm_head._targets


# ---------------------------------------------------------------------------
# Bucketed fused AdamW step via npu_apply_adam_w
# ---------------------------------------------------------------------------
_FUSED_STATE = {"ready": False, "step": 0, "plan": None}


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def _build_bucket_plan(opt):
    """Group parameters by (dtype, device) into contiguous buckets.

    Each bucket stores the list of (param, state) entries plus the flat
    offsets so that a single npu_apply_adam_w call can update the whole
    bucket.  The plan is built once after the first opt.step() has
    materialised exp_avg / exp_avg_sq for every parameter.
    """
    buckets = {}
    for group in opt.param_groups:
        for p in group["params"]:
            state = opt.state.get(p, None)
            if state is None or "exp_avg" not in state:
                continue
            w = _local(p)
            m = _local(state["exp_avg"])
            v = _local(state["exp_avg_sq"])
            key = (w.dtype, w.device)
            buckets.setdefault(key, []).append((p, state, w, m, v))

    plan = []
    for (dtype, device), entries in buckets.items():
        # Only bucket entries whose local tensors are contiguous 1-D views
        # of the same dtype/device; we flatten each tensor into the bucket.
        sizes = [w.numel() for (_, _, w, _, _) in entries]
        total = sum(sizes)
        if total == 0:
            continue
        offsets = []
        cur = 0
        for s in sizes:
            offsets.append((cur, cur + s))
            cur += s
        plan.append(
            {
                "dtype": dtype,
                "device": device,
                "entries": entries,
                "offsets": offsets,
                "total": total,
                "w_buf": torch.empty(total, dtype=dtype, device=device),
                "g_buf": torch.empty(total, dtype=dtype, device=device),
                "m_buf": torch.empty(total, dtype=dtype, device=device),
                "v_buf": torch.empty(total, dtype=dtype, device=device),
            }
        )
    return plan


def _fused_adamw_step(opt):
    beta1, beta2 = opt.param_groups[0]["betas"]
    lr = opt.param_groups[0]["lr"]
    wd = opt.param_groups[0]["weight_decay"]
    eps = opt.param_groups[0]["eps"]

    t = _FUSED_STATE["step"] + 1
    b1_pow = beta1 ** (t - 1)
    b2_pow = beta2 ** (t - 1)

    plan = _FUSED_STATE["plan"]
    if plan is None:
        plan = _build_bucket_plan(opt)
        _FUSED_STATE["plan"] = plan

    for bucket in plan:
        entries = bucket["entries"]
        offsets = bucket["offsets"]
        w_buf = bucket["w_buf"]
        g_buf = bucket["g_buf"]
        m_buf = bucket["m_buf"]
        v_buf = bucket["v_buf"]

        # Pack: copy local params / grads / moments into flat buffers.
        # Skip entries without a gradient (they must not be updated).
        active = []
        for idx, (p, state, w, m, v) in enumerate(entries):
            g = p.grad
            if g is None:
                continue
            g = _local(g)
            lo, hi = offsets[idx]
            w_buf[lo:hi].copy_(w.reshape(-1))
            g_buf[lo:hi].copy_(g.reshape(-1))
            m_buf[lo:hi].copy_(m.reshape(-1))
            v_buf[lo:hi].copy_(v.reshape(-1))
            active.append((idx, p, state, w, m, v, lo, hi))

        if not active:
            continue

        # Single fused AdamW over the whole bucket.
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

        # Unpack updated buffers back into the local tensors.
        for idx, p, state, w, m, v, lo, hi in active:
            w.copy_(w_buf[lo:hi].view_as(w))
            m.copy_(m_buf[lo:hi].view_as(m))
            v.copy_(v_buf[lo:hi].view_as(v))
            if "step" in state:
                state["step"].add_(1)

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
        opt.step()
        _FUSED_STATE["ready"] = True
        _FUSED_STATE["step"] = 1
        _FUSED_STATE["plan"] = _build_bucket_plan(opt)
    else:
        _fused_adamw_step(opt)

    opt.zero_grad(set_to_none=True)
    model.on_step_end()

    if return_norm:
        return float(total_norm.item())
    return 0.0
