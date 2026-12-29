"""Plain baseline candidate for Ascend RSI v3 (from-scratch code-level evolution seed).

Contains ZERO pre-built operator fusions, ZERO FSDP prefetch, ZERO custom Triton kernels,
and ZERO fused optimizer logic. Uses only minimal activation checkpointing (18/36 layers)
and 512-token chunked cross-entropy so batch=2 fits within 91.75 GiB HBM on 2x Ascend 950DT.

The RSI agent may freely edit this entire file — rewriting model setup, FSDP2 hooks,
module forward methods, custom autograd functions, Triton-Ascend kernels, loss computation,
gradient clipping, and optimizer step — subject only to the immutable judge contract:
  1. setup_model(network, fsdp_cfg, device, rank) -> (fsdp_model, optimizer)
     - Must preserve exact total parameter count (8,190,735,360) and 2-rank sharding
     - Optimizer must implement standard decoupled AdamW (lr=3e-4, betas=(0.9,0.95), eps=1e-8, wd=0.1)
  2. compute_loss(model, x, y) -> scalar_loss_tensor
     - Must compute exact mean causal cross-entropy over all tokens in (x, y)
  3. clip_and_step(model, opt, max_norm=1.0, return_norm=True) -> float
     - Must clip global L2 gradient norm to max_norm=1.0, apply AdamW update, zero grads, call model.on_step_end()
     - Must return true Python float pre-clip global L2 norm when return_norm=True
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.training.clip_grads import clip_grad_norm


def setup_model(network, fsdp_cfg, device, rank):
    """Wrap Qwen3-8B with plain FSDPTurbo and standard PyTorch AdamW (no fusions, no prefetch)."""
    network = network.train().to(device)
    model = FSDPTurbo(fsdp_cfg, network)
    layers = model.model.model.layers

    # Minimal memory guard for batch=2: checkpoint first 18 of 36 layers
    for i in range(18):
        layer = layers[i]
        orig_fwd = layer.forward

        def _ckpt_fwd(*args, _orig=orig_fwd, **kwargs):
            if torch.is_grad_enabled():
                return grad_checkpoint(_orig, *args, use_reentrant=False, **kwargs)
            return _orig(*args, **kwargs)

        layer.forward = _ckpt_fwd

    # Minimal memory guard for lm_head: chunked CE avoiding 2.4 GiB FP32 logits peak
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


def clip_and_step(model, opt, max_norm: float = 1.0, return_norm: bool = True) -> float:
    """Standard global L2 gradient clip + AdamW optimizer step."""
    norm = clip_grad_norm(model, max_norm)
    opt.step()
    opt.zero_grad(set_to_none=True)
    model.on_step_end()
    return float(norm) if return_norm else 0.0
