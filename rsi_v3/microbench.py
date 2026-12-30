"""Fast pre-gates for Ascend RSI v3:
1. Perturbed-Weight Probe (`run_perturbed_weight_probe`):
   Instantiates a tiny 36-layer isomorphic Qwen3 (~55M params, exact 36 layers, head_dim=128,
   4:1 GQA ratio) with NON-UNIFORM norm weights (`1.0 + N(0, 0.25)` on all input/post/q/k/final
   RMSNorms) and compares 1-step forward loss & structural anchor gradients against an unpatched
   reference. Breaks the `norm_weight == 1.0` orthogonality degeneracy in ~2-3s, immediately
   catching subtle operator-reordering bugs (such as placing q_norm/k_norm after RoPE).
2. Single-Kernel Micro-Bench Pre-Gate (`run_kernel_microbench`):
   Runs 3-5s single-NPU compilation, numerical accuracy (vs PyTorch FP32 reference), and latency
   checks on scoped `loss` (`lm_head_loss` / Triton CCE) or `optim` (`clip_and_step` / AdamW)
   edits before launching full 8.19B dual-NPU evaluation.
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import os
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from rsi_v3.sandbox import load_candidate_module

PROBE_ANCHOR_SUFFIXES = (
    ".o_proj.weight",
    ".down_proj.weight",
    ".q_norm.weight",
    ".k_norm.weight",
    ".input_layernorm.weight",
    ".post_attention_layernorm.weight",
    "model.norm.weight",
    "lm_head.weight",
)


def _cosine(a: Any, b: Any) -> float:
    import torch

    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    na = float(af.norm().item())
    nb = float(bf.norm().item())
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(torch.dot(af, bf).item() / (na * nb))


def _restore_global_hooks(orig_rope: Any, orig_attn_keys: set[str]) -> None:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3 import modeling_qwen3

    modeling_qwen3.apply_rotary_pos_emb = orig_rope
    for extra_k in list(ALL_ATTENTION_FUNCTIONS.keys()):
        if extra_k not in orig_attn_keys:
            if hasattr(ALL_ATTENTION_FUNCTIONS, "_global_mapping"):
                ALL_ATTENTION_FUNCTIONS._global_mapping.pop(extra_k, None)
            if hasattr(ALL_ATTENTION_FUNCTIONS, "_local_mapping"):
                ALL_ATTENTION_FUNCTIONS._local_mapping.pop(extra_k, None)


def build_perturbed_probe_state(seed: int = 7123) -> tuple[Any, dict[str, Any], Any, Any]:
    """Build deterministic 36-layer tiny isomorphic Qwen3 config, perturbed weights, and batch."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    cfg = Qwen3Config(
        num_hidden_layers=36,
        hidden_size=512,
        intermediate_size=512,
        vocab_size=512,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        use_cache=False,
        tie_word_embeddings=False,
        attention_dropout=0.0,
        attn_implementation="sdpa",
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        max_position_embeddings=2048,
    )
    gen = torch.Generator(device="cpu").manual_seed(seed + 4099)
    net = Qwen3ForCausalLM(cfg)
    sd: dict[str, Any] = {}
    with torch.no_grad():
        for name, p in net.named_parameters():
            if any(k in name for k in ("layernorm", "q_norm", "k_norm", "model.norm")):
                # Non-trivial norm weights break RoPE-orthogonality / unity-weight masking!
                w = 1.0 + 0.25 * torch.randn(p.shape, generator=gen, dtype=torch.float32)
            elif name.endswith((".o_proj.weight", ".down_proj.weight")):
                w = (0.02 / math.sqrt(72.0)) * torch.randn(p.shape, generator=gen, dtype=torch.float32)
            else:
                w = 0.02 * torch.randn(p.shape, generator=gen, dtype=torch.float32)
            sd[name] = w
    del net

    # Use seq=2048 (batch=1) so CANN sparse_mode=3 fixed (2048,2048) causal masks work seamlessly
    x = torch.randint(3, 512, (1, 2048), generator=gen, dtype=torch.long)
    y = torch.randint(3, 512, (1, 2048), generator=gen, dtype=torch.long)
    return cfg, sd, x, y


def run_perturbed_weight_probe(
    code_path: Path,
    *,
    device: Any,
    rank: int,
    seed: int = 7123,
    probe_cache: dict[str, Any] | None = None,
    orig_rope: Any = None,
    orig_attn_keys: set[str] | None = None,
    loss_rel_limit: float = 0.02,
    grad_cos_limit: float = 0.995,
    worst_anchor_cos_limit: float = 0.985,
    qk_norm_cos_limit: float = 0.990,
) -> dict[str, Any]:
    """Run 36-layer non-uniform-norm probe comparing unpatched reference vs candidate code.

    Requires an initialized 2-rank distributed process group (reuses the resident dual-NPU worker!).
    Raises ValueError with exact diagnostic if candidate alters mathematical semantics.
    """
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from transformers import Qwen3ForCausalLM
    from transformers.initialization import no_init_weights
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3 import modeling_qwen3
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig
    from fsdp_turbo.utils.random import set_seed

    if orig_rope is None:
        orig_rope = modeling_qwen3.apply_rotary_pos_emb
    if orig_attn_keys is None:
        orig_attn_keys = set(ALL_ATTENTION_FUNCTIONS.keys())

    cache = probe_cache if probe_cache is not None else {}
    if "cfg" not in cache:
        cfg, sd, x_cpu, y_cpu = build_perturbed_probe_state(seed=seed)
        cache["cfg"] = cfg
        cache["sd"] = sd
        cache["x"] = x_cpu.to(device)
        cache["y"] = y_cpu.to(device)

    cfg = cache["cfg"]
    sd = cache["sd"]
    x_dev = cache["x"]
    y_dev = cache["y"]

    plan_cfg = FSDPPlanConfig(
        apply_modules={"model.layers.{*}": {}},
        param_dtype="bf16",
        reduce_dtype="fp32",
        num_to_forward_prefetch=0,
        num_to_backward_prefetch=0,
        fsdp_implementation="native",
    )
    fsdp_cfg = FSDPTurboConfig(distributed=DistributedConfig(fully_shard_parallel_size=2, fsdp_plan=plan_cfg))

    def _collect_anchor_grads(model: Any) -> dict[str, Any]:
        out = {}
        for name, p in model.named_parameters():
            if not any(name.endswith(sfx) for sfx in PROBE_ANCHOR_SUFFIXES):
                continue
            if p.grad is None:
                raise ValueError(f"[probe] missing gradient on anchor parameter {name}")
            g = p.grad.detach().to_local() if hasattr(p.grad, "to_local") else p.grad.detach()
            out[name] = g.float().cpu()
        return out

    # Compute immutable unpatched reference once per resident worker lifetime
    if "ref_loss" not in cache:
        _restore_global_hooks(orig_rope, orig_attn_keys)
        set_seed(seed, set_deterministic=True)
        with no_init_weights():
            ref_net = Qwen3ForCausalLM(copy.deepcopy(cfg))
        ref_net.load_state_dict({k: v.clone() for k, v in sd.items()}, strict=True, assign=True)
        ref_net = ref_net.train().to(device)
        ref_model = FSDPTurbo(fsdp_cfg, ref_net)
        dist.barrier()
        logits = ref_model(input_ids=x_dev).logits
        ref_loss = F.cross_entropy(logits.flatten(0, 1).float(), y_dev.flatten())
        ref_loss.backward()
        torch.accelerator.synchronize()
        cache["ref_loss"] = float(ref_loss.detach().item())
        cache["ref_grads"] = _collect_anchor_grads(ref_model)
        del ref_model, ref_net, logits, ref_loss
        gc.collect()
        if hasattr(torch, "npu"):
            torch.npu.empty_cache()

    # Evaluate candidate under identical non-trivial perturbed weights
    t0 = time.monotonic()
    _restore_global_hooks(orig_rope, orig_attn_keys)
    mod_name = f"_rsi_v3_probe_{int(time.monotonic() * 1000) % 1000000}"
    cand_model = cand_opt = cand_net = None
    try:
        cand = load_candidate_module(code_path, module_name=mod_name)
        set_seed(seed, set_deterministic=True)
        with no_init_weights():
            cand_net = Qwen3ForCausalLM(copy.deepcopy(cfg))
        cand_net.load_state_dict({k: v.clone() for k, v in sd.items()}, strict=True, assign=True)
        dist.barrier()
        cand_model, cand_opt = cand.setup_model(cand_net, fsdp_cfg, device, rank)
        dist.barrier()
        c_loss = cand.compute_loss(cand_model, x_dev, y_dev)
        c_loss.backward()
        torch.accelerator.synchronize()
        cand_loss_val = float(c_loss.detach().item())
        cand_grads = _collect_anchor_grads(cand_model)
    finally:
        del cand_model, cand_opt, cand_net
        sys.modules.pop(mod_name, None)
        _restore_global_hooks(orig_rope, orig_attn_keys)
        gc.collect()
        if hasattr(torch, "npu"):
            torch.npu.empty_cache()

    ref_loss_val = cache["ref_loss"]
    ref_grads = cache["ref_grads"]
    loss_rel = abs(cand_loss_val - ref_loss_val) / max(abs(ref_loss_val), 1e-12)

    anchor_cosines: list[float] = []
    worst_qk_cos = 1.0
    worst_qk_name = ""
    worst_anchor_cos = 1.0
    worst_anchor_name = ""

    for name, rg in ref_grads.items():
        if name not in cand_grads:
            raise ValueError(f"[probe] candidate dropped required anchor parameter {name}")
        cg = cand_grads[name]
        if rg.shape != cg.shape:
            raise ValueError(f"[probe] anchor grad shape mismatch on {name}: {tuple(cg.shape)} != {tuple(rg.shape)}")
        cos = _cosine(rg, cg)
        anchor_cosines.append(cos)
        if cos < worst_anchor_cos:
            worst_anchor_cos = cos
            worst_anchor_name = name
        if name.endswith((".q_norm.weight", ".k_norm.weight")) and cos < worst_qk_cos:
            worst_qk_cos = cos
            worst_qk_name = name

    mean_anchor_cos = statistics.mean(anchor_cosines) if anchor_cosines else 0.0
    dt = round(time.monotonic() - t0, 2)

    if loss_rel > loss_rel_limit:
        raise ValueError(
            f"[probe] perturbed-weight loss mismatch: cand={cand_loss_val:.6f} ref={ref_loss_val:.6f} "
            f"rel={loss_rel:.5g} > {loss_rel_limit}"
        )
    if worst_qk_cos < qk_norm_cos_limit:
        raise ValueError(
            f"[probe] perturbed-weight q/k norm grad cosine {worst_qk_cos:.6f} < {qk_norm_cos_limit} "
            f"on {worst_qk_name} (likely q_norm/k_norm vs RoPE ordering bug!)"
        )
    if mean_anchor_cos < grad_cos_limit or worst_anchor_cos < worst_anchor_cos_limit:
        raise ValueError(
            f"[probe] perturbed-weight anchor grad cosine mean={mean_anchor_cos:.6f} worst={worst_anchor_cos:.6f} "
            f"on {worst_anchor_name} (limits mean>={grad_cos_limit}, worst>={worst_anchor_cos_limit})"
        )

    return {
        "passed": True,
        "elapsed_s": dt,
        "loss_rel": round(loss_rel, 6),
        "mean_anchor_cos": round(mean_anchor_cos, 6),
        "worst_qk_norm_cos": round(worst_qk_cos, 6),
        "worst_anchor_cos": round(worst_anchor_cos, 6),
        "worst_anchor": worst_anchor_name,
    }


def run_kernel_microbench(
    code_path: Path,
    *,
    scope: str,
    device: Any,
) -> dict[str, Any]:
    """Run 3-5s single-NPU micro-benchmark & exactness check for scoped `loss` or `optim` code."""
    import torch
    import torch.nn.functional as F

    mod_name = f"_rsi_v3_mbench_{int(time.monotonic() * 1000) % 1000000}"
    t0 = time.monotonic()
    try:
        cand = load_candidate_module(code_path, module_name=mod_name)
        if scope == "loss":
            fn = getattr(cand, "lm_head_loss", None)
            if not callable(fn):
                raise ValueError(
                    "scope=loss requires defining top-level `lm_head_loss(hidden_states, weight, targets) -> scalar_loss` "
                    "for 5s microbench verification (do not hide loss logic only inside compute_loss)"
                )

            # Realistic BF16 shape: 512 tokens x 4096 hidden x 16384 vocab (fits in <0.5s)
            gen = torch.Generator(device="cpu").manual_seed(1024)
            h_cpu = (0.15 * torch.randn((2, 256, 4096), generator=gen)).to(torch.bfloat16)
            w_cpu = (0.04 * torch.randn((16384, 4096), generator=gen)).to(torch.bfloat16)
            y_cpu = torch.randint(0, 16384, (2, 256), generator=gen, dtype=torch.long)

            # Reference exact FP32 CE
            h_ref = h_cpu.to(device).requires_grad_(True)
            w_ref = w_cpu.to(device).requires_grad_(True)
            y_dev = y_cpu.to(device)
            loss_ref = F.cross_entropy(F.linear(h_ref.reshape(-1, 4096), w_ref, None).float(), y_dev.reshape(-1))
            loss_ref.backward()
            torch.accelerator.synchronize()
            ref_val = float(loss_ref.detach().item())
            ref_gh = h_ref.grad.detach().float().cpu()
            ref_gw = w_ref.grad.detach().float().cpu()

            # Candidate forward + backward
            h_c = h_cpu.to(device).requires_grad_(True)
            w_c = w_cpu.to(device).requires_grad_(True)
            loss_c = fn(h_c, w_c, y_dev)
            if not isinstance(loss_c, torch.Tensor) or loss_c.ndim != 0 or not loss_c.requires_grad:
                raise ValueError("lm_head_loss must return a scalar tensor with requires_grad=True")
            loss_c.backward()
            torch.accelerator.synchronize()
            c_val = float(loss_c.detach().item())
            if not math.isfinite(c_val):
                raise ValueError(f"lm_head_loss produced non-finite loss: {c_val}")
            if h_c.grad is None or w_c.grad is None:
                raise ValueError("lm_head_loss missing grad for hidden_states or weight")

            loss_rel = abs(c_val - ref_val) / max(abs(ref_val), 1e-12)
            gh_cos = _cosine(ref_gh, h_c.grad.cpu())
            gw_cos = _cosine(ref_gw, w_c.grad.cpu())
            if loss_rel > 5e-3:
                raise ValueError(f"lm_head_loss forward rel diff {loss_rel:.5g} > 5e-3 (cand={c_val:.5f} ref={ref_val:.5f})")
            if gh_cos < 0.998 or gw_cos < 0.998:
                raise ValueError(f"lm_head_loss backward grad mismatch: grad_h_cos={gh_cos:.6f}, grad_w_cos={gw_cos:.6f}")

            # Quick warm latency benchmark (5 iters) vs baseline chunked-1024 CE
            def _bench(call):
                for _ in range(2):
                    h_b = h_cpu.to(device).requires_grad_(True)
                    w_b = w_cpu.to(device).requires_grad_(True)
                    call(h_b, w_b, y_dev).backward()
                torch.accelerator.synchronize()
                dts = []
                for _ in range(5):
                    h_b = h_cpu.to(device).requires_grad_(True)
                    w_b = w_cpu.to(device).requires_grad_(True)
                    torch.accelerator.synchronize()
                    ts = time.perf_counter()
                    call(h_b, w_b, y_dev).backward()
                    torch.accelerator.synchronize()
                    dts.append((time.perf_counter() - ts) * 1000.0)
                return round(statistics.median(dts), 3)

            def _base_ce(h_in, w_in, y_in):
                return F.cross_entropy(F.linear(h_in.reshape(-1, 4096), w_in, None).float(), y_in.reshape(-1))

            cand_ms = _bench(fn)
            ref_ms = _bench(_base_ce)
            return {
                "ok": True,
                "scope": "loss",
                "elapsed_s": round(time.monotonic() - t0, 2),
                "loss_rel": round(loss_rel, 6),
                "grad_h_cos": round(gh_cos, 6),
                "grad_w_cos": round(gw_cos, 6),
                "cand_ms": cand_ms,
                "ref_ms": ref_ms,
            }

        if scope == "optim":
            # Verify candidate clip_and_step against exact PyTorch AdamW across 3 steps
            import torch.nn as nn

            gen = torch.Generator(device="cpu").manual_seed(2048)

            class _TinyMod(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.mats = nn.ParameterList([
                        nn.Parameter(0.05 * torch.randn((512, 512), generator=gen, dtype=torch.float32))
                        for _ in range(6)
                    ])
                    self.vecs = nn.ParameterList([
                        nn.Parameter(1.0 + 0.1 * torch.randn((512,), generator=gen, dtype=torch.float32))
                        for _ in range(32)
                    ])

                def on_step_end(self):
                    pass

            m_ref = _TinyMod().to(device)
            m_cand = copy.deepcopy(m_ref).to(device)
            opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
            opt_cand = torch.optim.AdamW(m_cand.parameters(), lr=3e-4, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)

            g_seq = [
                [0.2 * torch.randn(p.shape, generator=gen, dtype=torch.float32).to(device) for p in m_ref.parameters()]
                for _ in range(3)
            ]
            import torch.distributed as dist

            ws = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
            for step_i in range(3):
                for p, g in zip(m_ref.parameters(), g_seq[step_i]):
                    p.grad = g.clone()
                for p, g in zip(m_cand.parameters(), g_seq[step_i]):
                    p.grad = g.clone()

                # Compute exact global L2 norm matching ws identical replicas so clip matches 2-rank all_reduce
                local_sq = sum(float(p.grad.detach().float().pow(2).sum().item()) for p in m_ref.parameters())
                global_norm = math.sqrt(ws * local_sq)
                coeff = min(1.0, 1.0 / (global_norm + 1e-6))
                with torch.no_grad():
                    for p in m_ref.parameters():
                        p.grad.mul_(coeff)
                opt_ref.step()
                opt_ref.zero_grad(set_to_none=True)

                c_norm = float(cand.clip_and_step(m_cand, opt_cand, 1.0, True))
                if not math.isclose(c_norm, global_norm, rel_tol=1e-4, abs_tol=1e-4):
                    raise ValueError(f"clip_and_step step {step_i+1}: norm {c_norm:.6f} != ref {global_norm:.6f}")

            max_p_err = max(float((a - b).abs().max().item()) for a, b in zip(m_ref.parameters(), m_cand.parameters()))
            if max_p_err > 2e-5:
                raise ValueError(f"optim microbench param max_abs diff {max_p_err:.5g} > 2e-5 after 3 steps")
            return {
                "ok": True,
                "scope": "optim",
                "world_size": ws,
                "max_p_err": round(max_p_err, 8),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }

        return {"ok": True, "skipped": True, "reason": f"no microbench for scope={scope}"}
    except BaseException as exc:
        txt = f"{type(exc).__name__}: {exc}".lower()
        kind = "triton_compile_error" if any(k in txt for k in ("triton", "mlir", "bisheng", "compilation")) else "microbench_error"
        return {
            "ok": False,
            "kind": kind,
            "message": str(exc)[:600],
            "traceback": traceback.format_exc()[-2000:],
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
    finally:
        sys.modules.pop(mod_name, None)
        gc.collect()
        if hasattr(torch, "npu"):
            torch.npu.empty_cache()


def main() -> None:
    """Standalone CLI for validating the perturbed-weight probe or microbench on a5411."""
    parser = argparse.ArgumentParser(description="Ascend RSI v3 perturbed-weight probe & kernel microbench CLI")
    parser.add_argument("--mode", choices=["probe", "microbench"], required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--scope", type=str, default="loss")
    parser.add_argument("--seed", type=int, default=7123)
    args = parser.parse_args()

    if os.environ.get("RSI_DENSE_ONLY", "1") == "1":
        sys.modules["cann_ops_transformer"] = None
    for cand_root in (
        os.environ.get("FSDPTURBO_ROOT", ""),
        str(Path(__file__).resolve().parents[2] / "FSDPTurbo"),
    ):
        if cand_root and Path(cand_root).is_dir() and cand_root not in sys.path:
            sys.path.insert(0, cand_root)

    import json
    import torch
    import torch.distributed as dist
    import torch_npu
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(torch.npu)
    if args.mode == "microbench":
        torch.accelerator.set_device(0)
        res = run_kernel_microbench(args.code, scope=args.scope, device=torch.device("npu", 0))
        print(json.dumps(res, ensure_ascii=False), flush=True)
        sys.exit(0 if res.get("ok") else 1)

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.accelerator.set_device(rank)
    dist.init_process_group(backend="cpu:gloo,npu:hccl")
    try:
        dev = torch.device("npu", rank)
        _p = torch.ones(1, device=dev)
        dist.all_reduce(_p)
        torch.accelerator.synchronize()
        try:
            res = run_perturbed_weight_probe(args.code, device=dev, rank=rank, seed=args.seed)
            if rank == 0:
                print("PROBE_PASS", json.dumps(res, ensure_ascii=False), flush=True)
        except ValueError as exc:
            if rank == 0:
                print("PROBE_REJECT", str(exc), flush=True)
            sys.exit(2)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
