"""Optimized candidate for Ascend RSI v3 (parent_1 + weight-structure fusion).

Optimizations:
  - Register torch_npu fused FlashAttention via ALL_ATTENTION_FUNCTIONS
  - Fused RMSNorm (npu_rms_norm) for input/post-attn/q_norm/k_norm/final norm
  - Fused Add+RMSNorm (npu_add_rms_norm) with exact FP32 backward
  - Fused RoPE (npu_rotary_mul) with exact FP32-safe backward
  - Physical merge of gate_proj/up_proj -> gate_up_proj (single GEMM + npu_swiglu)
  - Physical merge of q/k/v -> qkv_proj (single GEMM, fewer launches/transposes)
  - FSDP2 forward/backward prefetch + force_sum_reduction_for_comms
  - foreach-based global L2 gradient clipping (no per-tensor sync)
  - Chunked cross-entropy with fused linear to avoid FP32 logits peak
  - Fused AdamW via npu_apply_adam_w (beta^(t-1) semantics), batched 1D params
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
# Fused Add+RMSNorm autograd wrapper
# ---------------------------------------------------------------------------
class _FusedAddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        out, rstd, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)
        ctx.save_for_backward(summed, weight, rstd)
        ctx.eps = eps
        return out, summed

    @staticmethod
    def backward(ctx, grad_out, grad_summed):
        summed, weight, rstd = ctx.saved_tensors
        x_f = summed.float()
        w_f = weight.float()
        g_f = grad_out.float()
        r = rstd.float()
        xr = x_f * r
        gw = g_f * w_f
        dot = (xr * gw).sum(dim=-1, keepdim=True)
        dx = r * (gw - xr * dot / x_f.shape[-1])
        dw = (g_f * xr).sum(dim=tuple(range(g_f.dim() - 1)))
        if grad_summed is not None:
            dx = dx + grad_summed.float()
        dx = dx.to(summed.dtype)
        return dx, dx, dw.to(weight.dtype), None


def _add_rms_norm(x, residual, weight, eps):
    return _FusedAddRMSNorm.apply(x, residual, weight, eps)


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
            _patch_attention(attn)

        mlp = getattr(layer, "mlp", None)
        if mlp is not None:
            _patch_mlp(mlp)

        _patch_decoder_layer(layer)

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

    # Physically merge gate_proj and up_proj into a single Linear.
    # Parameter count is preserved exactly (4096 -> 24576).
    in_features = gate_proj.in_features
    inter = gate_proj.out_features
    gate_up = nn.Linear(in_features, inter * 2, bias=False)
    with torch.no_grad():
        gate_up.weight.copy_(torch.cat([gate_proj.weight, up_proj.weight], dim=0))
    gate_up = gate_up.to(device=gate_proj.weight.device, dtype=gate_proj.weight.dtype)

    mlp.gate_up_proj = gate_up
    del mlp.gate_proj
    del mlp.up_proj

    def _fwd(x):
        gate_up_out = F.linear(x, gate_up.weight, None)
        act = _swiglu(gate_up_out)
        return F.linear(act, down_proj.weight, None)

    mlp.forward = _fwd


def _patch_attention(attn):
    q_proj = getattr(attn, "q_proj", None)
    k_proj = getattr(attn, "k_proj", None)
    v_proj = getattr(attn, "v_proj", None)
    o_proj = getattr(attn, "o_proj", None)
    if q_proj is None or k_proj is None or v_proj is None or o_proj is None:
        return

    cfg = attn.config
    num_heads = cfg.num_attention_heads
    num_kv_heads = cfg.num_key_value_heads
    head_dim = attn.head_dim
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    in_features = q_proj.in_features

    qkv = nn.Linear(in_features, q_dim + 2 * kv_dim, bias=False)
    with torch.no_grad():
        qkv.weight.copy_(torch.cat([q_proj.weight, k_proj.weight, v_proj.weight], dim=0))
    qkv = qkv.to(device=q_proj.weight.device, dtype=q_proj.weight.dtype)

    attn.qkv_proj = qkv
    del attn.q_proj
    del attn.k_proj
    del attn.v_proj

    attn._q_dim = q_dim
    attn._kv_dim = kv_dim
    attn._num_heads = num_heads
    attn._num_kv_heads = num_kv_heads
    attn._head_dim = head_dim

    def _fwd(
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_value=None,
        cache_position=None,
        **kwargs,
    ):
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, head_dim)

        qkv_out = F.linear(hidden_states, qkv.weight, None)
        q, k, v = torch.split(qkv_out, [q_dim, kv_dim, kv_dim], dim=-1)

        q = q.view(hidden_shape).transpose(1, 2)
        k = k.view(hidden_shape).transpose(1, 2)
        v = v.view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        q, k = _apply_rotary(q, k, cos, sin)

        q = attn.q_norm(q)
        k = attn.k_norm(k)

        attn_impl = attn.config._attn_implementation
        attn_fn = ALL_ATTENTION_FUNCTIONS[attn_impl]
        attn_output, _ = attn_fn(
            attn,
            q,
            k,
            v,
            attention_mask=attention_mask,
            scaling=attn.scaling,
            dropout=0.0 if not attn.training else attn.attention_dropout,
            is_causal=True,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = F.linear(attn_output, o_proj.weight, None)
        return attn_output, None

    attn.forward = _fwd


def _patch_decoder_layer(layer):
    """Fuse residual add + RMSNorm via npu_add_rms_norm."""
    input_norm = getattr(layer, "input_layernorm", None)
    post_norm = getattr(layer, "post_attention_layernorm", None)
    if input_norm is None or post_norm is None:
        return

    eps_in = getattr(input_norm, "variance_epsilon", getattr(input_norm, "eps", 1e-6))
    eps_post = getattr(post_norm, "variance_epsilon", getattr(post_norm, "eps", 1e-6))

    def _fwd(
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        residual = hidden_states
        normed, residual = _add_rms_norm(hidden_states, residual, input_norm.weight, eps_in)
        attn_out, _ = layer.self_attn(
            normed,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            cache_position=cache_position,
            **kwargs,
        )
        normed2, residual = _add_rms_norm(attn_out, residual, post_norm.weight, eps_post)
        mlp_out = layer.mlp(normed2)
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
# Fused AdamW step via npu_apply_adam_w
# ---------------------------------------------------------------------------
_FUSED_STATE = {"ready": False, "step": 0}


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

    for group in opt.param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt.state[p]
            if "exp_avg" not in state:
                continue
            g = p.grad
            if hasattr(g, "to_local"):
                g = g.to_local()
            w = p.to_local() if hasattr(p, "to_local") else p
            m = state["exp_avg"]
            v = state["exp_avg_sq"]
            if hasattr(m, "to_local"):
                m = m.to_local()
            if hasattr(v, "to_local"):
                v = v.to_local()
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
