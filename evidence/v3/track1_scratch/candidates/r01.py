from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

import torch_npu
from fsdp_turbo.fsdp_turbo import FSDPTurbo

from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
import transformers.models.qwen3.modeling_qwen3 as qwen3_mod


# ---------------------------------------------------------------------------
# 1. Fused attention (npu_fusion_attention) registered into transformers
# ---------------------------------------------------------------------------
_MASK_CACHE = {}


def _get_causal_mask(device, n):
    key = (str(device), n)
    m = _MASK_CACHE.get(key)
    if m is None:
        m = torch.triu(torch.ones((n, n), device=device, dtype=torch.bool), diagonal=1)
        _MASK_CACHE[key] = m
    return m


def _npu_attention_forward(module, query, key, value, attention_mask=None, *,
                           scaling=None, dropout=0.0, is_causal=True, **kwargs):
    # query/key/value: [B, H, S, D]
    b, h, s, d = query.shape
    q = query.contiguous()
    k = key.contiguous()
    v = value.contiguous()
    mask = _get_causal_mask(q.device, s) if is_causal else None
    out = torch_npu.npu_fusion_attention(
        q, k, v, h, "BNSD",
        pse=None, padding_mask=None,
        atten_mask=mask,
        actual_seq_qlen=None, actual_seq_kvlen=None,
        scale=scaling,
        keep_prob=1.0 - dropout,
        inner_precise=0,
        sparse_mode=3 if is_causal else 0,
    )[0]
    out = out.transpose(1, 2)
    return out, None


ALL_ATTENTION_FUNCTIONS.register("npu_fa", _npu_attention_forward)


# ---------------------------------------------------------------------------
# 2. Fused RoPE via npu_rotary_mul with custom autograd
# ---------------------------------------------------------------------------
class _FusedRotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, s):
        ctx.save_for_backward(c, s)
        return torch_npu.npu_rotary_mul(x.contiguous(), c, s, rotary_mode="half")

    @staticmethod
    def backward(ctx, grad):
        c, s = ctx.saved_tensors
        grad = grad.contiguous()
        return torch_npu.npu_rotary_mul(grad, c, -s, rotary_mode="half"), None, None


def _apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    c = cos.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
    s = sin.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()
    q_out = _FusedRotary.apply(q, c, s)
    k_out = _FusedRotary.apply(k, c, s)
    return q_out, k_out


qwen3_mod.apply_rotary_pos_emb = _apply_rotary_pos_emb


# ---------------------------------------------------------------------------
# 3. Fused Add + RMSNorm autograd (FP32 exact backward)
# ---------------------------------------------------------------------------
class _AddRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, residual, weight, eps):
        out, rstd, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)
        ctx.save_for_backward(summed, weight, rstd)
        ctx.eps = eps
        return out, summed

    @staticmethod
    def backward(ctx, grad_out, grad_summed):
        summed, weight, rstd = ctx.saved_tensors
        # grad wrt summed: from both outputs
        g = grad_out
        if grad_summed is not None:
            g = g + grad_summed
        # d(summed) = g + d(rmsnorm)
        x_f = summed.float()
        w_f = weight.float()
        r = rstd.float()
        g_f = g.float()
        # y = x * r * w ; dy/dx
        # grad_x = r*w*g - (r^3 * x * sum(g*w*x)) / N
        n = x_f.shape[-1]
        gw = g_f * w_f
        dot = (gw * x_f).sum(dim=-1, keepdim=True)
        grad_x = gw * r - (r * r * r) * x_f * dot / n
        grad_w = (g_f * x_f * r).sum(dim=tuple(range(g_f.dim() - 1)))
        grad_x = grad_x.to(summed.dtype)
        grad_w = grad_w.to(weight.dtype)
        # residual grad = grad wrt summed (identity path)
        grad_res = g
        return grad_x, grad_res, grad_w, None


def _fused_add_rmsnorm(x, residual, weight, eps):
    return _AddRMSNorm.apply(x, residual, weight, eps)


# ---------------------------------------------------------------------------
# 4. Merged gate/up projection + SwiGLU
# ---------------------------------------------------------------------------
class _MergedGateUp(nn.Module):
    def __init__(self, gate_proj, up_proj):
        super().__init__()
        self.gate_proj = gate_proj
        self.up_proj = up_proj

    def forward(self, x):
        g = self.gate_proj(x)
        u = self.up_proj(x)
        cat = torch.cat([g, u], dim=-1)
        return torch_npu.npu_swiglu(cat, dim=-1)


# ---------------------------------------------------------------------------
# 5. Patch Qwen3 decoder layer forward for fused residual + rmsnorm
# ---------------------------------------------------------------------------
def _patch_decoder_layer(layer):
    orig_forward = layer.forward

    def _fused_forward(hidden_states, attention_mask=None, position_ids=None,
                       past_key_values=None, use_cache=False, cache_position=None,
                       position_embeddings=None, **kwargs):
        residual = hidden_states
        # input layernorm fused with residual add
        normed, hidden_states = _fused_add_rmsnorm(
            hidden_states, residual, layer.input_layernorm.weight,
            layer.input_layernorm.variance_epsilon,
        )
        # attention
        attn_out = layer.self_attn(
            hidden_states=normed,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        if isinstance(attn_out, tuple):
            attn_out = attn_out[0]
        # post-attention residual + norm
        normed2, hidden_states = _fused_add_rmsnorm(
            attn_out, hidden_states, layer.post_attention_layernorm.weight,
            layer.post_attention_layernorm.variance_epsilon,
        )
        # mlp
        mlp_out = layer.mlp(normed2)
        hidden_states = hidden_states + mlp_out
        return hidden_states

    layer.forward = _fused_forward


# ---------------------------------------------------------------------------
# 6. setup_model
# ---------------------------------------------------------------------------
def setup_model(network, fsdp_cfg, device, rank):
    network = network.train().to(device)
    network.config._attn_implementation = "npu_fa"

    # Merge gate/up projections before FSDP wrapping (param count preserved)
    for layer in network.model.layers:
        mlp = layer.mlp
        if not isinstance(mlp, _MergedGateUp):
            merged = _MergedGateUp(mlp.gate_proj, mlp.up_proj)
            layer.mlp = merged

    model = FSDPTurbo(fsdp_cfg, network)
    layers = model.model.model.layers

    # Patch decoder layers for fused residual + rmsnorm
    for layer in layers:
        _patch_decoder_layer(layer)

    # Activation checkpointing on first 18 layers (memory guard)
    for i in range(18):
        layer = layers[i]
        orig_fwd = layer.forward

        def _ckpt_fwd(*args, _orig=orig_fwd, **kwargs):
            if torch.is_grad_enabled():
                return grad_checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)

        layer.forward = _ckpt_fwd

    # FSDP2 prefetch scheduling
    n = len(layers)
    for i in range(n):
        fwd_prefetch = [layers[j] for j in range(i + 1, min(i + 3, n))]
        bwd_prefetch = [layers[j] for j in range(max(i - 2, 0), i)]
        layers[i].set_modules_to_forward_prefetch(fwd_prefetch)
        layers[i].set_modules_to_backward_prefetch(bwd_prefetch)
        layers[i].set_reshard_after_forward(True, recurse=False)
        layers[i].set_force_sum_reduction_for_comms(True)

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
# 7. compute_loss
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
# 8. clip_and_step with fused AdamW + foreach clip
# ---------------------------------------------------------------------------
_OPT_STATE = {"initialized": False}


def _fused_adamw_step(opt):
    beta1, beta2 = opt.param_groups[0]["betas"]
    lr = opt.param_groups[0]["lr"]
    eps = opt.param_groups[0]["eps"]
    wd = opt.param_groups[0]["weight_decay"]

    for group in opt.param_groups:
        for p in group["params"]:
            if p.grad is None:
                continue
            state = opt.state[p]
            if "step" not in state:
                continue
            step = state["step"]
            t = int(step.item()) if hasattr(step, "item") else int(step)
            # npu_apply_adam_w expects beta^(t-1)
            b1_pow = beta1 ** (t - 1)
            b2_pow = beta2 ** (t - 1)

            w = p.to_local() if hasattr(p, "to_local") else p
            g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            m = state["exp_avg"].to_local() if hasattr(state["exp_avg"], "to_local") else state["exp_avg"]
            v = state["exp_avg_sq"].to_local() if hasattr(state["exp_avg_sq"], "to_local") else state["exp_avg_sq"]

            torch_npu.npu_apply_adam_w(
                b1_pow, b2_pow, lr, wd, beta1, beta2, eps,
                g, None, False, False, out=(w, m, v),
            )
            if hasattr(step, "add_"):
                step.add_(1)
            else:
                state["step"] = t + 1


def clip_and_step(model, opt, max_norm: float = 1.0, return_norm: bool = True) -> float:
    # Gather local FP32 grads
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.to_local() if hasattr(p.grad, "to_local") else p.grad
            grads.append(g)

    if not grads:
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.on_step_end()
        return 0.0

    # Compute local squared norm via foreach
    norms = torch._foreach_norm(grads, 2)
    local_sq = torch.stack([n.float() ** 2 for n in norms]).sum()

    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(local_sq, op=torch.distributed.ReduceOp.SUM)

    total_norm = torch.sqrt(local_sq)
    clip_coeff = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)
    torch._foreach_mul_(grads, clip_coeff)

    # First step: use standard optimizer to initialize DTensor states
    if not _OPT_STATE["initialized"]:
        opt.step()
        _OPT_STATE["initialized"] = True
    else:
        _fused_adamw_step(opt)

    opt.zero_grad(set_to_none=True)
    model.on_step_end()

    if return_norm:
        return float(total_norm.item())
    return 0.0
