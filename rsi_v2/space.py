"""High-leverage optimization space and execution adapters for dual-NPU Qwen3 on FSDPTurbo.

Backward-compatible with the 7-field v1 program while unlocking L2 compute/memory optimizations:
- attn: 'sdpa' | 'fa2' (NPU npu_fusion_attention)
- swiglu: bool (torch_npu.npu_swiglu fused MLP activation)
- ce_mode: 'eager' | 'chunk_256' | 'chunk_512' | 'chunk_1024' | 'cce' | 'cce_store'
  (chunk_ce kept transparently synchronized for v1/v2 backward compatibility)
- recompute: 0 | 3 | 6 | 9 | 12 | 18 | 27 | 36 (fine-grained selective activation checkpointing)
- rope: bool (fused torch_npu.npu_rotary_mul)
- add_rms: bool (fused residual-add + post_attention_layernorm via torch_npu.npu_add_rms_norm)
- fused_gate_up: bool (pre-merged gate_up_proj weight -> single wide GEMM + direct npu_swiglu)
- fast_clip: bool (sync-free batched gradient norm clipping in steady windows)
- opt: 'dtensor' | 'local' | 'packed' | 'bulk' | 'foreach' | 'npu_fused'
- optional mlp_patch: AST-validated whitelisted MLP forward snippet
"""
from __future__ import annotations

import math
from typing import Any

from evo8_plan import NATIVE as V1_NATIVE, schedule as compile_schedule, targets as v1_targets
from infra8.patch import compile_body, install_mlp
from rsi_v2.code_patch import build_patched_mlp_forward, compile_mlp_patch

NATIVE_V2: dict[str, Any] = dict(
    V1_NATIVE,
    attn="sdpa",
    swiglu=False,
    chunk_ce=0,
    recompute=0,
    rope=False,
    add_rms=False,
    ce_mode="eager",
    fused_gate_up=False,
    fast_clip=False,
)

VALID_OPTS = ("dtensor", "local", "packed", "bulk", "foreach", "npu_fused")
VALID_ATTNS = ("sdpa", "fa2")
VALID_CHUNK_CE = (0, 256, 512, 1024)
VALID_CE_MODES = ("eager", "chunk_256", "chunk_512", "chunk_1024", "cce", "cce_store")
VALID_RECOMPUTE = (0, 3, 6, 9, 12, 18, 27, 36)
VALID_RETAIN = (0, 1, 2, 4, 8)
VALID_CHUNKS = (1, 2, 4, 8)

_CHUNK_TO_CE_MODE = {0: "eager", 256: "chunk_256", 512: "chunk_512", 1024: "chunk_1024"}
_CE_MODE_TO_CHUNK = {"eager": 0, "chunk_256": 256, "chunk_512": 512, "chunk_1024": 1024, "cce": 0, "cce_store": 0}

V2_EXTRA_DEFAULTS = {
    "attn": "sdpa",
    "swiglu": False,
    "chunk_ce": 0,
    "recompute": 0,
    "rope": False,
    "add_rms": False,
    "ce_mode": "eager",
    "fused_gate_up": False,
    "fast_clip": False,
}


def normalize(program: dict[str, Any]) -> dict[str, Any]:
    """Return a canonical v2 program dict (upcasting v1/v2 dicts and syncing ce_mode <-> chunk_ce)."""
    if not isinstance(program, dict):
        raise ValueError("program must be a dict")
    out = dict(V2_EXTRA_DEFAULTS)
    out.update(program)
    if "code" in out and ("f" not in program or "b" not in program):
        table = compile_schedule(out["code"])
        out["f"] = [table[i][0] for i in (0, 12, 24)]
        out["b"] = [table[i][1] for i in (0, 12, 24)]

    # Synchronize ce_mode <-> chunk_ce transparently for backward compatibility
    cm = out.get("ce_mode")
    cc = out.get("chunk_ce")
    if cm == "eager" and cc in (256, 512, 1024):
        out["ce_mode"] = _CHUNK_TO_CE_MODE[cc]
    elif cm in _CE_MODE_TO_CHUNK:
        out["chunk_ce"] = _CE_MODE_TO_CHUNK[cm]
    return out


def validate_v2(program: dict[str, Any], *, allow_l2: bool = True) -> dict[str, Any]:
    """Validate a v1 or v2 program strictly without executing arbitrary code."""
    p = normalize(program)
    allowed_keys = set(NATIVE_V2.keys()) | {"code", "mlp", "mlp_patch"}
    if not set(NATIVE_V2.keys()) <= set(p.keys()) or not set(p.keys()) <= allowed_keys:
        raise ValueError(f"unexpected program fields: {sorted(set(p.keys()) - allowed_keys)}")
    if "mlp" in p and "mlp_patch" in p:
        raise ValueError("cannot specify both legacy mlp and mlp_patch")
    if "mlp" in p:
        if type(p["mlp"]) is not str:
            raise ValueError("mlp must be a string")
        compile_body(p["mlp"])
        if p["swiglu"] or p["fused_gate_up"]:
            raise ValueError("cannot combine legacy mlp body with swiglu=True or fused_gate_up=True")
    if "mlp_patch" in p:
        if type(p["mlp_patch"]) is not str:
            raise ValueError("mlp_patch must be a string")
        compile_mlp_patch(p["mlp_patch"], fused_gate_up=bool(p["fused_gate_up"]))
        if p["swiglu"]:
            raise ValueError("cannot set both swiglu=True and custom mlp_patch (use swiglu_pair/swiglu_fused inside mlp_patch)")
    if "code" in p:
        if type(p["code"]) is not str:
            raise ValueError("code must be a string")
        table = compile_schedule(p["code"])
    for band in (p["f"], p["b"]):
        if type(band) is not list or len(band) != 3 or any(type(i) is not int or not 0 <= i <= 3 for i in band):
            raise ValueError("f and b must be 3 integers in [0, 3]")
    if "code" in p and any(table[i] != (p["f"][j], p["b"][j]) for j, i in enumerate((0, 12, 24))):
        raise ValueError("f,b must equal computed schedule at layers 0,12,24")
    if (
        type(p["retain"]) is not int
        or p["retain"] not in VALID_RETAIN
        or type(p["chunks"]) is not int
        or p["chunks"] not in VALID_CHUNKS
        or p["opt"] not in VALID_OPTS
        or (p["chunks"] != 1 and p["opt"] not in ("packed", "bulk"))
        or any(type(p[k]) is not bool for k in ("sum", "rms", "swiglu", "rope", "add_rms", "fused_gate_up", "fast_clip"))
        or p["attn"] not in VALID_ATTNS
        or p["ce_mode"] not in VALID_CE_MODES
        or type(p["chunk_ce"]) is not int
        or p["chunk_ce"] not in VALID_CHUNK_CE
        or type(p["recompute"]) is not int
        or p["recompute"] not in VALID_RECOMPUTE
    ):
        raise ValueError("invalid or incompatible v2 program options")
    if not allow_l2 and classify_tier(p) != "L1":
        raise ValueError("L2 compute/memory fusion options are disabled in L1-only mode")
    return p


def classify_tier(program: dict[str, Any]) -> str:
    """Classify candidate into L1 (strict bit-exact schedule) vs L2 (BF16-safe compute/memory fusion)."""
    p = normalize(program)
    if (
        p["rms"]
        or p["swiglu"]
        or p["attn"] != "sdpa"
        or p["chunk_ce"] != 0
        or p["ce_mode"] != "eager"
        or p["recompute"] != 0
        or p["rope"]
        or p["add_rms"]
        or p["fused_gate_up"]
        or p["fast_clip"]
        or p["opt"] in ("foreach", "npu_fused")
    ):
        return "L2"
    if "mlp" in p:
        ops = compile_body(p["mlp"])
        if any(op in ("gate_up", "swiglu") for op in ops):
            return "L2"
    if "mlp_patch" in p:
        ops = compile_mlp_patch(p["mlp_patch"], fused_gate_up=bool(p["fused_gate_up"]))
        if any(op in ("gate_up_fused", "swiglu_pair", "swiglu_fused") for op in ops):
            return "L2"
    return "L1"


def mechanism_family(program: dict[str, Any]) -> tuple[Any, ...]:
    """Single canonical mechanism family shared by parent selection AND portfolio ranking."""
    p = normalize(program)
    mlp_ops = (
        compile_mlp_patch(p["mlp_patch"], fused_gate_up=bool(p["fused_gate_up"]))
        if "mlp_patch" in p
        else (compile_body(p["mlp"]) if "mlp" in p else ())
    )
    return (
        p["sum"],
        p["retain"],
        p["opt"],
        p["chunks"],
        p["rms"],
        p["attn"],
        p["swiglu"],
        p["ce_mode"],
        p["recompute"],
        p["rope"],
        p["add_rms"],
        p["fused_gate_up"],
        p["fast_clip"],
        mlp_ops,
    )


def behavior_signature(program: dict[str, Any]) -> tuple[Any, Any]:
    """Canonical execution equivalence signature across all 36 decoder layers."""
    p = normalize(program)
    sched = tuple((tuple(f), tuple(b), shard) for f, b, shard in (v1_targets(p, i) for i in range(36)))
    return (mechanism_family(p), sched)


def compact_summary(program: dict[str, Any]) -> str:
    """Short human/LLM-readable delta string relative to NATIVE_V2 for prompt compression."""
    p = normalize(program)
    parts = []
    if p["f"] != [0, 0, 0]:
        parts.append(f"f={p['f']}")
    if p["b"] != [0, 0, 0]:
        parts.append(f"b={p['b']}")
    if "code" in p:
        parts.append(f"code={p['code']}")
    for k in (
        "retain", "opt", "chunks", "sum", "rms", "attn", "swiglu",
        "ce_mode", "recompute", "rope", "add_rms", "fused_gate_up", "fast_clip",
    ):
        if p[k] != NATIVE_V2[k]:
            if k == "ce_mode" and p["chunk_ce"] > 0:
                parts.append(f"chunk_ce={p['chunk_ce']}")
            else:
                parts.append(f"{k}={p[k]}")
    if "mlp" in p:
        parts.append("mlp=" + ",".join(compile_body(p["mlp"])))
    if "mlp_patch" in p:
        parts.append("mlp_patch=" + ",".join(compile_mlp_patch(p["mlp_patch"], fused_gate_up=bool(p["fused_gate_up"]))))
    return " ".join(parts) if parts else "native"


_FA2_MASK_CACHE: dict[Any, Any] = {}
_FA2_REGISTERED = False


def _register_npu_fa2() -> None:
    """Register a zero-dependency NPU npu_fusion_attention backend (avoids cann_ops_transformer)."""
    global _FA2_REGISTERED
    if _FA2_REGISTERED:
        return
    import torch
    import torch_npu
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def _npu_fa2_forward(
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
        if scaling is None:
            scaling = query.shape[-1] ** -0.5
        dev = query.device
        if dev not in _FA2_MASK_CACHE:
            _FA2_MASK_CACHE[dev] = torch.triu(torch.ones((2048, 2048), device=dev), diagonal=1).bool()
        atten_mask = _FA2_MASK_CACHE[dev] if is_causal else None
        out = torch_npu.npu_fusion_attention(
            query,
            key,
            value,
            query.shape[1],
            "BNSD",
            pse=None,
            padding_mask=None,
            atten_mask=atten_mask,
            actual_seq_qlen=None,
            actual_seq_kvlen=None,
            scale=scaling,
            keep_prob=1.0 - dropout,
            inner_precise=0,
            sparse_mode=3 if is_causal else 0,
        )[0].transpose(1, 2)
        return out, None

    ALL_ATTENTION_FUNCTIONS.register("rsi_npu_fa2", _npu_fa2_forward)
    _FA2_REGISTERED = True


def install_v2(net: Any, program: dict[str, Any]) -> dict[str, Any]:
    """Apply validated v2 program onto a 36-layer Qwen3ForCausalLM wrapped in FSDPTurbo.

    Cleanly restores any previously monkey-patched methods so resident worker reuse stays leak-free.
    """
    import torch
    import torch.nn.functional as F
    import torch_npu
    from torch.utils.checkpoint import checkpoint as grad_checkpoint
    from transformers.models.qwen3 import modeling_qwen3
    from rsi_v2.ops_npu import (
        make_npu_add_rms_norm_fn,
        make_npu_rope_fn,
        npu_cce_loss,
    )

    p = validate_v2(program)
    layers = net.model.layers
    if len(layers) != 36:
        raise ValueError(f"expected 36 decoder layers, got {len(layers)}")

    # Fused RoPE toggle on modeling_qwen3.apply_rotary_pos_emb (with exact clean restore)
    if not hasattr(modeling_qwen3, "_v2_orig_rope"):
        modeling_qwen3._v2_orig_rope = modeling_qwen3.apply_rotary_pos_emb
    if p["rope"]:
        modeling_qwen3.apply_rotary_pos_emb = make_npu_rope_fn()
    else:
        modeling_qwen3.apply_rotary_pos_emb = modeling_qwen3._v2_orig_rope

    # Attention backend selection (fa2 -> zero-dependency torch_npu.npu_fusion_attention)
    if p["attn"] == "fa2":
        _register_npu_fa2()
        net.config._attn_implementation = "rsi_npu_fa2"
    else:
        net.config._attn_implementation = "sdpa"

    # Install/restore transparent linear CE on lm_head so FSDP2 root unshard hooks work natively
    lm_head = net.lm_head
    if getattr(lm_head, "_v2_orig_forward", None) is not None:
        lm_head.forward = lm_head._v2_orig_forward
        del lm_head._v2_orig_forward
    if hasattr(lm_head, "_v2_targets"):
        del lm_head._v2_targets

    ce_mode = p["ce_mode"]
    chunk_ce = int(p["chunk_ce"])
    if ce_mode in ("cce", "cce_store"):
        orig_head_fwd = lm_head.forward
        lm_head._v2_orig_forward = orig_head_fwd
        store_flag = ce_mode == "cce_store"

        def _cce_head_forward(hidden_states, _orig=orig_head_fwd, _mod=lm_head, _store=store_flag):
            targets = getattr(_mod, "_v2_targets", None)
            if targets is None:
                return _orig(hidden_states)
            if hidden_states.dtype != torch.bfloat16:
                raise RuntimeError(f"Unexpected hidden dtype {hidden_states.dtype}")
            return npu_cce_loss(hidden_states, _mod.weight, targets, store_logits=_store)

        lm_head.forward = _cce_head_forward
    elif chunk_ce > 0:
        orig_head_fwd = lm_head.forward
        lm_head._v2_orig_forward = orig_head_fwd

        def _chunked_head_forward(hidden_states, _orig=orig_head_fwd, _mod=lm_head, _cs=chunk_ce):
            targets = getattr(_mod, "_v2_targets", None)
            if targets is None:
                return _orig(hidden_states)
            if hidden_states.dtype != torch.bfloat16:
                raise RuntimeError(f"Unexpected hidden dtype {hidden_states.dtype}")
            flat_h = hidden_states.reshape(-1, hidden_states.size(-1))
            flat_y = targets.reshape(-1)
            total_tokens = flat_y.numel()
            w = _mod.weight
            b = _mod.bias

            def _slice_ce(hs, ys, weight, bias):
                return F.cross_entropy(F.linear(hs, weight, bias).float(), ys, reduction="sum")

            loss_sum = flat_h.new_zeros((), dtype=torch.float32)
            for start in range(0, total_tokens, _cs):
                end = min(start + _cs, total_tokens)
                hs = flat_h[start:end]
                ys = flat_y[start:end]
                if torch.is_grad_enabled():
                    if b is None:
                        part = grad_checkpoint(
                            lambda h_in, y_in, w_in: _slice_ce(h_in, y_in, w_in, None),
                            hs, ys, w,
                            use_reentrant=False,
                        )
                    else:
                        part = grad_checkpoint(_slice_ce, hs, ys, w, b, use_reentrant=False)
                else:
                    part = _slice_ce(hs, ys, w, b)
                loss_sum = loss_sum + part
            return loss_sum / total_tokens

        lm_head.forward = _chunked_head_forward

    net.set_force_sum_reduction_for_comms(p["sum"])

    # Final RMSNorm fusion
    final_norm = getattr(net.model, "norm", None)
    if final_norm is not None:
        if p["rms"]:
            def fused_final(x, layer=final_norm):
                return torch_npu.npu_rms_norm(x, layer.weight, epsilon=layer.variance_epsilon)[0]
            final_norm.forward = fused_final
        elif "forward" in vars(final_norm):
            del final_norm.forward

    add_rms_fn = make_npu_add_rms_norm_fn() if p["add_rms"] else None

    for i, m in enumerate(layers):
        # Reset any prior recompute wrapper AND prior add_rms layer wrapper before modifying inner modules
        if getattr(m, "_v2_orig_forward", None) is not None:
            m.forward = m._v2_orig_forward
            del m._v2_orig_forward
        if getattr(m, "_v2_orig_layer_forward", None) is not None:
            m.forward = m._v2_orig_layer_forward
            del m._v2_orig_layer_forward

        mlp = m.mlp
        is_merged = hasattr(mlp, "gate_up_proj")
        if bool(p["fused_gate_up"]) != is_merged:
            raise RuntimeError(
                f"Worker weight layout mismatch: program fused_gate_up={p['fused_gate_up']} "
                f"but model has gate_up_proj={is_merged}"
            )

        # Reset/apply MLP forward (supporting pre-merged gate_up_proj, npu_swiglu, mlp_patch, and legacy mlp)
        if not is_merged:
            install_mlp(m, None)
            if getattr(mlp, "_v2_swiglu_patched", False) or getattr(mlp, "_v2_patch_applied", False):
                if "forward" in vars(mlp):
                    del mlp.forward
                mlp._v2_swiglu_patched = False
                mlp._v2_patch_applied = False
        else:
            mlp.forward = mlp._v2_merged_eager_forward
            mlp._v2_swiglu_patched = False
            mlp._v2_patch_applied = False

        if "mlp_patch" in p:
            ops = compile_mlp_patch(p["mlp_patch"], fused_gate_up=is_merged)
            mlp.forward = build_patched_mlp_forward(mlp, ops)
            mlp._v2_patch_applied = True
        elif "mlp" in p:
            install_mlp(m, p["mlp"])
        elif p["swiglu"]:
            if is_merged:
                def fused_merged_swiglu_fwd(x, mod=mlp):
                    return mod.down_proj(torch_npu.npu_swiglu(mod.gate_up_proj(x), dim=-1))
                mlp.forward = fused_merged_swiglu_fwd
            else:
                def fused_swiglu_fwd(x, mod=mlp):
                    g = mod.gate_proj(x)
                    u = mod.up_proj(x)
                    h = torch_npu.npu_swiglu(torch.cat((g, u), dim=-1), dim=-1)
                    return mod.down_proj(h)
                mlp.forward = fused_swiglu_fwd
            mlp._v2_swiglu_patched = True

        # FSDP prefetch & reshard schedule
        f_idx, b_idx, shard = v1_targets(p, i)
        m.set_modules_to_forward_prefetch([layers[j] for j in f_idx])
        m.set_modules_to_backward_prefetch([layers[j] for j in b_idx])
        m.set_reshard_after_forward(shard, recurse=False)
        m.set_force_sum_reduction_for_comms(p["sum"])

        # RMSNorm fusion (input + post_attention + q_norm/k_norm if present)
        norms = [m.input_layernorm, m.post_attention_layernorm]
        attn_mod = getattr(m, "self_attn", None)
        if attn_mod is not None:
            for qk_name in ("q_norm", "k_norm"):
                qn = getattr(attn_mod, qk_name, None)
                if qn is not None and hasattr(qn, "variance_epsilon"):
                    norms.append(qn)
        for norm in norms:
            if p["rms"]:
                def fused_norm(x, layer=norm):
                    return torch_npu.npu_rms_norm(x, layer.weight, epsilon=layer.variance_epsilon)[0]
                norm.forward = fused_norm
            elif "forward" in vars(norm):
                del norm.forward

        # Fused residual-add + post_attention_layernorm via torch_npu.npu_add_rms_norm
        if add_rms_fn is not None:
            m._v2_orig_layer_forward = m.forward

            def _add_rms_layer_forward(
                hidden_states,
                attention_mask=None,
                position_ids=None,
                past_key_values=None,
                use_cache=False,
                position_embeddings=None,
                _layer=m,
                _fn=add_rms_fn,
                **kwargs,
            ):
                residual = hidden_states
                hidden_states = _layer.input_layernorm(hidden_states)
                hidden_states, _ = _layer.self_attn(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    position_embeddings=position_embeddings,
                    **kwargs,
                )
                hidden_states, residual = _fn(
                    hidden_states,
                    residual,
                    _layer.post_attention_layernorm.weight,
                    _layer.post_attention_layernorm.variance_epsilon,
                )
                hidden_states = _layer.mlp(hidden_states)
                hidden_states = residual + hidden_states
                return hidden_states

            m.forward = _add_rms_layer_forward

        # Selective activation checkpointing on first `recompute` decoder layers
        if i < p["recompute"]:
            orig_fwd = m.forward
            m._v2_orig_forward = orig_fwd

            def ckpt_fwd(*args, _orig=orig_fwd, **kwargs):
                if torch.is_grad_enabled():
                    return grad_checkpoint(_orig, *args, use_reentrant=False, **kwargs)
                return _orig(*args, **kwargs)

            m.forward = ckpt_fwd

    return p


def compute_loss_v2(model: Any, x: Any, y: Any, program: dict[str, Any]) -> Any:
    """Forward pass + cross-entropy with FSDP2-safe chunked CE or native Triton CCE.

    When ce_mode != 'eager', runs full `model(input_ids=x)` so FSDP2 root unshard/reshard hooks
    execute normally while `lm_head.forward` computes fused/chunked linear CE without full FP32 logits.
    """
    import torch
    import torch.nn.functional as F

    ce_mode = normalize(program).get("ce_mode", "eager")
    if ce_mode == "eager":
        logits = model(input_ids=x).logits
        if logits.dtype != torch.bfloat16:
            raise RuntimeError(f"Unexpected logits dtype {logits.dtype}")
        return F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())

    lm_head = model.model.lm_head
    lm_head._v2_targets = y
    try:
        out = model(input_ids=x)
        return out.logits
    finally:
        if hasattr(lm_head, "_v2_targets"):
            del lm_head._v2_targets


def optimizer_step_v2(opt: Any, program: dict[str, Any]) -> None:
    """Optimizer step supporting v1 modes plus 'npu_fused' (torch_npu.npu_apply_adam_w)."""
    from evo8_plan import update as v1_update

    mode = program.get("opt", "dtensor")
    if mode != "npu_fused" or not opt.state:
        return v1_update(opt, program)

    import torch
    import torch_npu

    with torch.no_grad():
        for group in opt.param_groups:
            beta1, beta2 = group["betas"]
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            eps = float(group["eps"])
            # Group 1D vectors to minimize launch overhead while keeping DCP-compatible states
            vecs = []
            for p in group["params"]:
                if p.grad is None:
                    continue
                s = opt.state[p]
                step_t = s["step"]
                step_t.add_(1)
                step_val = int(step_t.item())
                bc1 = 1.0 - (beta1 ** step_val)
                bc2 = 1.0 - (beta2 ** step_val)
                # Decoupled AdamW weight decay + fused NPU Adam update
                w = p.to_local()
                g = p.grad.to_local()
                m = s["exp_avg"].to_local()
                v = s["exp_avg_sq"].to_local()
                if p.ndim == 1:
                    vecs.append((w, g, m, v, bc1, bc2))
                    continue
                _apply_npu_adamw_tensor(torch_npu, w, g, m, v, beta1, beta2, lr, wd, eps, step_val)

            if vecs:
                ws, gs, ms, vs = ([item[k] for item in vecs] for k in range(4))
                flat_w = torch.cat(ws)
                flat_g = torch.cat(gs)
                flat_m = torch.cat(ms)
                flat_v = torch.cat(vs)
                step_val = int(opt.state[group["params"][0]]["step"].item())
                _apply_npu_adamw_tensor(
                    torch_npu, flat_w, flat_g, flat_m, flat_v,
                    beta1, beta2, lr, wd, eps, step_val,
                )
                sizes = [x.numel() for x in ws]
                for dest, src in ((ws, flat_w), (ms, flat_m), (vs, flat_v)):
                    torch._foreach_copy_(dest, list(src.split(sizes)))


def _apply_npu_adamw_tensor(
    torch_npu: Any,
    w: Any,
    g: Any,
    m: Any,
    v: Any,
    beta1: float,
    beta2: float,
    lr: float,
    wd: float,
    eps: float,
    step_val: int,
) -> None:
    """Single-tensor fused NPU AdamW update via native AscendC torch_npu.npu_apply_adam_w.

    CANN npu_apply_adam_w takes beta1^(t-1) and beta2^(t-1) and internally multiplies by beta1/beta2
    to form beta1^t / beta2^t, matching PyTorch FP32 AdamW arithmetic to machine epsilon.
    """
    b1p_prev = beta1 ** (step_val - 1)
    b2p_prev = beta2 ** (step_val - 1)
    if hasattr(torch_npu, "npu_apply_adam_w"):
        torch_npu.npu_apply_adam_w(
            b1p_prev, b2p_prev, lr, wd, beta1, beta2, eps, g, None, False, False, out=(w, m, v)
        )
        return
    # Safe vectorized fallback (decoupled AdamW)
    import math

    if wd != 0.0:
        w.mul_(1.0 - lr * wd)
    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
    denom = (v.sqrt() / math.sqrt(1.0 - beta2 ** step_val)).add_(eps)
    w.addcdiv_(m, denom, value=-lr / (1.0 - beta1 ** step_val))
