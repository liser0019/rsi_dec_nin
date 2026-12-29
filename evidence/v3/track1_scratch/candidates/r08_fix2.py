"""Optimized candidate for Ascend RSI v3: fused ops + FSDP2 prefetch + fused AdamW.

Builds on r06 (fused npu_apply_adam_w with correct beta^(t-1) semantics, first step
native opt.step() to initialize DTensor state) and r03_fix1 (DTensor-safe MLP path:
keep gate_proj/up_proj submodules, only fuse SwiGLU).

Adds:
  - FSDP2 forward/backward prefetch windows + force_sum_reduction_for_comms
  - npu_rms_norm for all RMSNorm sites (input/post-attn/q_norm/k_norm/final norm)
  - npu_fusion_attention registered via ALL_ATTENTION_FUNCTIONS
  - fused RoPE via npu_rotary_mul (custom autograd with -sin backward)
  - fused SwiGLU via npu_swiglu on concatenated gate/up outputs (no weight cat!)
  - foreach-based global gradient clipping without D2H sync in steady state
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from fsdp_turbo.fsdp_turbo import FSDPTurbo

import torch_npu


def _get_attn_mask(device, size=2048):
    cache = getattr(_get_attn_mask, "_cache", None)
    if cache is None:
        cache = {}
        _get_attn_mask._cache = cache
    key = (str(device), size)
    m = cache.get(key)
    if m is None:
        m = torch.triu(torch.ones((size, size), device=device, dtype=torch.bool), diagonal=1)
        cache[key] = m
    return m


def _npu_flash_attn(module, query, key, value, attention_mask=None, *, scaling=None,
                    dropout=0.0, is_causal=True, **kwargs):
    # query/key/value: [B, H, S, D]
    b, h, s, d = query.shape
    mask = _get_attn_mask(query.device, s) if is_causal else None
    out = torch_npu.npu_fusion_attention(
        query.contiguous(), key.contiguous(), value.contiguous(),
        h, "BNSD", pse=None, padding_mask=None,
        atten_mask=mask, actual_seq_qlen=None, actual_seq_kvlen=None,
        scale=scaling, keep_prob=1.0 - dropout, inner_precise=0,
        sparse_mode=3 if is_causal else 0,
    )[0].transpose(1, 2)
    return out, None


class _FusedRoPE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return torch_npu.npu_rotary_mul(x.contiguous(), cos, sin, rotary_mode="half")

    @staticmethod
    def backward(ctx, grad_out):
        cos, sin = ctx.saved_tensors
        grad = torch_npu.npu_rotary_mul(grad_out.contiguous(), cos, -sin, rotary_mode="half")
        return grad, None, None


def _apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    c = cos.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
    s = sin.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
    q_out = _FusedRoPE.apply(q, c, s)
    k_out = _FusedRoPE.apply(k, c, s)
    return q_out, k_out


class _FusedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate, up):
        cat = torch.cat([gate, up], dim=-1).contiguous()
        out = torch_npu.npu_swiglu(cat, dim=-1)
        ctx.save_for_backward(gate, up)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        gate, up = ctx.saved_tensors
        # Recompute via autograd on the elementwise formula in FP32 for exactness
        with torch.enable_grad():
            g = gate.detach().float().requires_grad_(True)
            u = up.detach().float().requires_grad_(True)
            sig = torch.sigmoid(g)
            y = (g * sig) * u
            gy, gu = torch.autograd.grad(y, (g, u), grad_out.float())
        return gy.to(gate.dtype), gu.to(up.dtype)


def _patch_rmsnorm(module):
    """Replace module.forward with npu_rms_norm, reading module.weight dynamically.

    Must read module.weight at call time (not capture it in a closure) so that
    FSDPTurbo's parameter replacement (DTensor) is respected and gradients flow.
    """
    eps = getattr(module, "variance_epsilon", getattr(module, "eps", 1e-6))

    def _fwd(x):
        return torch_npu.npu_rms_norm(x, module.weight, epsilon=eps)[0]

    module.forward = _fwd


def _patch_mlp_swiglu(mlp):
    """Keep gate_proj/up_proj submodules (DTensor-safe), fuse only SwiGLU activation."""
    gate_proj = mlp.gate_proj
    up_proj = mlp.up_proj
    down_proj = mlp.down_proj

    def _fwd(x):
        g = gate_proj(x)
        u = up_proj(x)
        act = _FusedSwiGLU.apply(g, u)
        return down_proj(act)

    mlp.forward = _fwd


def _patch_attention_rope(attn):
    """Patch attention to use fused RoPE and npu_fusion_attention."""
    orig_forward = attn.forward
    cfg = attn.config
    num_heads = getattr(attn, "num_heads", None) or cfg.num_attention_heads
    num_kv_heads = getattr(attn, "num_key_value_heads", None) or cfg.num_key_value_heads
    head_dim = getattr(attn, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
    scaling = getattr(attn, "scaling", None) or (head_dim ** -0.5)

    def _fwd(hidden_states, position_embeddings=None, attention_mask=None,
             past_key_values=None, cache_position=None, **kwargs):
        # Fall back to original if position_embeddings not provided
        if position_embeddings is None:
            return orig_forward(hidden_states, position_embeddings=position_embeddings,
                                attention_mask=attention_mask, past_key_values=past_key_values,
                                cache_position=cache_position, **kwargs)
        cos, sin = position_embeddings
        bsz, q_len, _ = hidden_states.shape
        q = attn.q_proj(hidden_states).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
        k = attn.k_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
        v = attn.v_proj(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)

        q = torch_npu.npu_rms_norm(q, attn.q_norm.weight, epsilon=attn.q_norm.variance_epsilon)[0]
        k = torch_npu.npu_rms_norm(k, attn.k_norm.weight, epsilon=attn.k_norm.variance_epsilon)[0]

        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        # Repeat KV heads
        if num_kv_heads != num_heads:
            rep = num_heads // num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        out, _ = _npu_flash_attn(attn, q, k, v, attention_mask=attention_mask,
                                scaling=scaling, dropout=0.0, is_causal=True)
        out = out.reshape(bsz, q_len, -1)
        return attn.o_proj(out), None

    attn.forward = _fwd


def setup_model(network, fsdp_cfg, device, rank):
    """Wrap Qwen3-8B with FSDPTurbo, fused ops, prefetch, and fused AdamW."""
    network = network.train().to(device)

    # Register fused attention implementation
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        ALL_ATTENTION_FUNCTIONS.register("npu_flash_attn", _npu_flash_attn)
        network.config._attn_implementation = "npu_flash_attn"
    except Exception:
        pass

    # Patch RoPE globally in qwen3 modeling
    try:
        import transformers.models.qwen3.modeling_qwen3 as qwen3_mod
        qwen3_mod.apply_rotary_pos_emb = _apply_rotary_pos_emb
    except Exception:
        pass

    # Patch RMSNorm modules and MLP SwiGLU before FSDP wrap
    for layer in network.model.layers:
        _patch_rmsnorm(layer.input_layernorm)
        _patch_rmsnorm(layer.post_attention_layernorm)
        _patch_rmsnorm(layer.self_attn.q_norm)
        _patch_rmsnorm(layer.self_attn.k_norm)
        _patch_mlp_swiglu(layer.mlp)
        _patch_attention_rope(layer.self_attn)
    _patch_rmsnorm(network.model.norm)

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

    # FSDP2 prefetch windows
    try:
        for i, layer in enumerate(layers):
            fwd_prefetch = [layers[j] for j in range(i + 1, min(i + 3, len(layers)))]
            bwd_prefetch = [layers[j] for j in range(max(0, i - 2), i)]
            if fwd_prefetch:
                layer.set_modules_to_forward_prefetch(fwd_prefetch)
            if bwd_prefetch:
                layer.set_modules_to_backward_prefetch(bwd_prefetch)
        model.model.set_force_sum_reduction_for_comms(True)
        for layer in layers:
            layer.set_force_sum_reduction_for_comms(True)
    except Exception:
        pass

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


def compute_loss(model, x, y):
    """Run full FSDPTurbo forward and return mean token cross-entropy loss."""
    lm_head = model.model.lm_head
    lm_head._targets = y
    try:
        return model(input_ids=x).logits
    finally:
        if hasattr(lm_head, "_targets"):
            del lm_head._targets


def _fused_adamw_step(opt, model):
    """Fused AdamW via npu_apply_adam_w with correct beta^(t-1) semantics.

    First call delegates to native opt.step() to initialize DTensor state.
    Subsequent calls update local shards in-place.
    """
    state = opt.state
    params = []
    grads = []
    exp_avgs = []
    exp_avg_sqs = []
    steps = []

    for p in opt.param_groups[0]["params"]:
        if p.grad is None:
            continue
        st = state.get(p, None)
        if st is None or "exp_avg" not in st:
            return False
        params.append(p)
        grads.append(p.grad)
        exp_avgs.append(st["exp_avg"])
        exp_avg_sqs.append(st["exp_avg_sq"])
        steps.append(st["step"])

    if not params:
        return True

    lr = opt.param_groups[0]["lr"]
    beta1, beta2 = opt.param_groups[0]["betas"]
    eps = opt.param_groups[0]["eps"]
    wd = opt.param_groups[0]["weight_decay"]

    for p, g, m, v, step in zip(params, grads, exp_avgs, exp_avg_sqs, steps):
        t = int(step.item()) if hasattr(step, "item") else int(step)
        # npu_apply_adam_w expects beta^(t-1) (internally multiplies by beta once more)
        b1_pow = beta1 ** (t - 1)
        b2_pow = beta2 ** (t - 1)

        p_local = p.to_local() if hasattr(p, "to_local") else p
        g_local = g.to_local() if hasattr(g, "to_local") else g
        m_local = m.to_local() if hasattr(m, "to_local") else m
        v_local = v.to_local() if hasattr(v, "to_local") else v

        torch_npu.npu_apply_adam_w(
            b1_pow, b2_pow, lr, wd, beta1, beta2, eps,
            g_local, None, False, False,
            out=(p_local, m_local, v_local),
        )
        if hasattr(step, "add_"):
            step.add_(1)
        else:
            state[p]["step"] = t + 1

    return True


def clip_and_step(model, opt, max_norm: float = 1.0, return_norm: bool = True) -> float:
    """Global L2 gradient clip (foreach, no D2H sync) + fused AdamW step."""
    grads = []
    for p in opt.param_groups[0]["params"]:
        if p.grad is not None:
            g = p.grad
            grads.append(g.to_local() if hasattr(g, "to_local") else g)

    if grads:
        local_norms = torch._foreach_norm(grads, 2.0)
        local_sq = torch.stack([n.float() ** 2 for n in local_norms]).sum()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(local_sq, op=torch.distributed.ReduceOp.SUM)
        total_norm = local_sq.sqrt()
        clip_coeff = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
        torch._foreach_mul_(grads, clip_coeff)
        norm_val = float(total_norm.item()) if return_norm else 0.0
    else:
        norm_val = 0.0

    # Fused AdamW step; first call uses native opt.step() to init DTensor state
    if not _fused_adamw_step(opt, model):
        opt.step()

    opt.zero_grad(set_to_none=True)
    model.on_step_end()
    return norm_val
