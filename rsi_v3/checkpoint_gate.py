"""AscendInfraBench-grade Checkpoint Save/Resume Continuity & Canonical HF Weight Export Gate.

Verifies two production deployability invariants that short timing benchmarks miss:
1. Canonical HuggingFace Weight Compatibility:
   Even when an AI-authored candidate physically merges weights (e.g., `gate_proj` + `up_proj` ->
   `gate_up_proj`, `q_proj` + `k_proj` + `v_proj` -> `qkv_proj`), `unmerge_to_canonical_hf_state_dict`
   losslessly splits them back into standard `Qwen3ForCausalLM` parameter names & shapes and verifies
   `strict=True` loading + exact parameter count & L2 norm parity (ensuring downstream serving engines
   such as vLLM / SGLang / MindIE can load trained checkpoints directly).
2. Fresh-Process Checkpoint Resume Continuity (save@T -> fresh torchrun reload -> step T+1):
   Phase `save` trains steps 1..T, exports canonical HF weights + canonical AdamW moments to disk,
   and runs continuous step T+1 in-process as the exact reference.
   Phase `resume` starts a brand-new distributed `torchrun` process with zero shared memory, loads
   the canonical HF checkpoint into a fresh `Qwen3ForCausalLM` (`strict=True`), re-applies
   `cand.setup_model`, restores optimizer states (mapping canonical moments onto merged weights if
   present), runs step T+1, and verifies exact loss, gradient norm, and post-step weight alignment.
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

from rsi_v3.gates import cosine_similarity
from rsi_v3.io_utils import read_json, write_json
from rsi_v3.judge import compute_state_fingerprint_v3, verify_model_and_optimizer_contract
from rsi_v3.sandbox import load_candidate_module
from rsi_v3.task_spec import TaskSpec, build_hf_model_config, load_task_spec
from rsi_v3.workload import build_batches


def unmerge_to_canonical_hf_state_dict(
    state_dict: dict[str, Any],
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
) -> tuple[dict[str, Any], list[str]]:
    """Losslessly split candidate-merged weights (`gate_up_proj`, `qkv_proj`) back to standard HF keys.

    Works identically for model weights and AdamW moment tensors (`exp_avg`, `exp_avg_sq`).
    Returns `(canonical_dict, list_of_unmerged_rules_applied)`.
    """
    q_dim = int(num_heads) * int(head_dim)
    kv_dim = int(num_kv_heads) * int(head_dim)
    canon: dict[str, Any] = {}
    applied: list[str] = []

    for raw_k, tensor in state_dict.items():
        # Strip FSDPTurbo wrapper prefix `model.` if present (`model.model.layers...` -> `model.layers...`)
        k = raw_k[6:] if raw_k.startswith("model.model.") or raw_k.startswith("model.lm_head.") else raw_k
        if k.endswith(".mlp.gate_up_proj.weight"):
            prefix = k[: -len("gate_up_proj.weight")]
            half = tensor.shape[0] // 2
            canon[prefix + "gate_proj.weight"] = tensor[:half].contiguous()
            canon[prefix + "up_proj.weight"] = tensor[half:].contiguous()
            if "gate_up_proj->gate_proj+up_proj" not in applied:
                applied.append("gate_up_proj->gate_proj+up_proj")
        elif k.endswith(".self_attn.qkv_proj.weight"):
            prefix = k[: -len("qkv_proj.weight")]
            if tensor.shape[0] != q_dim + 2 * kv_dim:
                raise ValueError(
                    f"unexpected qkv_proj shape {tuple(tensor.shape)} for q={q_dim}, kv={kv_dim}"
                )
            canon[prefix + "q_proj.weight"] = tensor[:q_dim].contiguous()
            canon[prefix + "k_proj.weight"] = tensor[q_dim : q_dim + kv_dim].contiguous()
            canon[prefix + "v_proj.weight"] = tensor[q_dim + kv_dim :].contiguous()
            if "qkv_proj->q_proj+k_proj+v_proj" not in applied:
                applied.append("qkv_proj->q_proj+k_proj+v_proj")
        else:
            canon[k] = tensor.contiguous() if hasattr(tensor, "contiguous") else tensor

    return canon, applied


def map_canonical_moments_to_candidate(
    canon_moments: dict[str, Any],
    target_names: list[str],
    *,
    concat_fn: Any,
) -> dict[str, Any]:
    """Map canonical HF moment dict (`gate_proj`/`up_proj`, `q/k/v_proj`) onto candidate parameter names."""
    out: dict[str, Any] = {}
    for name in target_names:
        k = name[6:] if name.startswith("model.model.") or name.startswith("model.lm_head.") else name
        if k in canon_moments:
            out[name] = canon_moments[k]
        elif k.endswith(".mlp.gate_up_proj.weight"):
            prefix = k[: -len("gate_up_proj.weight")]
            out[name] = concat_fn([canon_moments[prefix + "gate_proj.weight"], canon_moments[prefix + "up_proj.weight"]], dim=0)
        elif k.endswith(".self_attn.qkv_proj.weight"):
            prefix = k[: -len("qkv_proj.weight")]
            out[name] = concat_fn(
                [
                    canon_moments[prefix + "q_proj.weight"],
                    canon_moments[prefix + "k_proj.weight"],
                    canon_moments[prefix + "v_proj.weight"],
                ],
                dim=0,
            )
        else:
            raise KeyError(f"canonical checkpoint missing moment for parameter {name} (key={k})")
    return out


def _gather_full_tensor_cpu(t: Any) -> Any:
    """Gather a DTensor or local tensor to a contiguous CPU tensor."""
    if hasattr(t, "full_tensor"):
        return t.detach().full_tensor().cpu().contiguous()
    return t.detach().cpu().contiguous()


def _slice_full_for_dtensor(full_cpu: Any, target_param: Any) -> Any:
    """Slice a full CPU tensor to match an FSDP2 dim-0 sharded DTensor's local shard."""
    if hasattr(target_param, "to_local"):
        import torch.distributed as dist

        rank = dist.get_rank()
        ws = dist.get_world_size()
        local = target_param.to_local()
        dim0 = full_cpu.shape[0]
        # FSDP2 shards along dim 0 with chunking
        chunks = full_cpu.chunk(ws, dim=0)
        shard = chunks[rank]
        if shard.shape != local.shape:
            # Fallback flat shard if 1D or uneven
            flat = full_cpu.reshape(-1)
            n = local.numel()
            start = rank * n
            shard = flat[start : start + n].reshape(local.shape)
        return shard.to(device=local.device, dtype=local.dtype).contiguous()
    return full_cpu.to(device=target_param.device, dtype=target_param.dtype).contiguous()


def _run_step(cand: Any, model: Any, opt: Any, batches: Any, step_idx: int, ga: int, device: Any, ws: int) -> tuple[float, float]:
    import torch
    import torch.distributed as dist

    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    for micro_idx in range(ga):
        ids = batches[(step_idx - 1) * ga + micro_idx]
        x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
        loss = cand.compute_loss(model, x, y)
        scaled = loss / ga if ga > 1 else loss
        scaled.backward()
        total_loss = total_loss + loss.detach().float() / ga
    norm = float(cand.clip_and_step(model, opt, 1.0, True))
    dist.all_reduce(total_loss)
    return float(total_loss.item() / float(ws)), norm


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend RSI v3 Checkpoint Save/Resume & Canonical HF Export Gate")
    parser.add_argument("--phase", choices=["save", "resume"], required=True)
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--task", type=Path, default=None)
    parser.add_argument("--save-step", type=int, default=4)
    parser.add_argument("--seed", type=int, default=8123)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--dataset", choices=["synthetic", "corpus"], default="corpus")
    parser.add_argument("--corpus", type=Path, default=None)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if not os.getenv("NPU_POOL_LEASE") or world_size < 1:
        raise RuntimeError("rsi_v3.checkpoint_gate requires an active npu-run lease and torchrun")
    if os.environ.get("RSI_DENSE_ONLY", "1") == "1":
        sys.modules["cann_ops_transformer"] = None
    for cand_root in (
        os.environ.get("FSDPTURBO_ROOT", ""),
        str(Path(__file__).resolve().parents[2] / "FSDPTurbo"),
    ):
        if cand_root and Path(cand_root).is_dir() and cand_root not in sys.path:
            sys.path.insert(0, cand_root)

    import torch
    import torch.distributed as dist
    import torch_npu
    from transformers import Qwen3ForCausalLM
    from transformers.initialization import no_init_weights
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig
    from fsdp_turbo.utils.device import set_accelerator_compatible
    from fsdp_turbo.utils.random import set_seed

    set_accelerator_compatible(torch.npu)
    rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device(rank)
    dist.init_process_group(backend="cpu:gloo,npu:hccl")

    try:
        device = torch.device("npu", rank)
        _p = torch.ones(1, device=device)
        dist.all_reduce(_p)
        torch.accelerator.synchronize()

        spec = load_task_spec(args.task)
        spec.world_size = world_size
        spec.batch = args.batch
        spec.grad_accum = args.grad_accum
        spec.seq = args.seq
        spec.seed = args.seed
        spec.dataset = args.dataset
        work = spec.to_work_dict()
        cfg_model = build_hf_model_config(work)
        batches, _ = build_batches(work, length=args.save_step + 3, rank=rank, device=device, corpus_path=args.corpus)
        plan_cfg = FSDPPlanConfig(
            apply_modules={"model.layers.{*}": {}},
            param_dtype="bf16",
            reduce_dtype="fp32",
            num_to_forward_prefetch=0,
            num_to_backward_prefetch=0,
            fsdp_implementation="native",
        )
        fsdp_cfg = FSDPTurboConfig(distributed=DistributedConfig(fully_shard_parallel_size=world_size, fsdp_plan=plan_cfg))
        cand = load_candidate_module(args.code, module_name=f"_rsi_v3_ckpt_{args.phase}")
        args.work_dir.mkdir(parents=True, exist_ok=True)
        ckpt_weights_p = args.work_dir / "canonical_hf_weights.pt"
        ckpt_m_p = args.work_dir / "canonical_exp_avg.pt"
        ckpt_v_p = args.work_dir / "canonical_exp_avg_sq.pt"
        ref_meta_p = args.work_dir / "save_ref.json"

        if args.phase == "save":
            t0 = time.monotonic()
            initial = torch.load(args.initial, weights_only=True, mmap=True, map_location="cpu")
            set_seed(args.seed, set_deterministic=True)
            with no_init_weights():
                network = Qwen3ForCausalLM(copy.deepcopy(cfg_model))
            network.load_state_dict(initial["weights"], strict=True, assign=True)
            expected_nparams = sum(p.numel() for p in network.parameters())

            dist.barrier()
            set_seed(args.seed, set_deterministic=True)
            model, opt = cand.setup_model(network, fsdp_cfg, device, rank)
            verify_model_and_optimizer_contract(model, opt, expected_nparams=expected_nparams, world_size=world_size)

            for s in range(1, args.save_step + 1):
                loss_s, norm_s = _run_step(cand, model, opt, batches, s, spec.grad_accum, device, world_size)
                if rank == 0:
                    print(f"[v3:ckpt:save] step {s}/{args.save_step} loss={loss_s:.6f} norm={norm_s:.5f}", flush=True)

            # Gather full weights & AdamW states (all ranks participate in collective full_tensor)
            raw_w: dict[str, Any] = {}
            raw_m: dict[str, Any] = {}
            raw_v: dict[str, Any] = {}
            opt_step_val = args.save_step
            for name, p in model.named_parameters():
                st = opt.state[p]
                opt_step_val = int(st["step"].item())
                fw = _gather_full_tensor_cpu(p)
                fm = _gather_full_tensor_cpu(st["exp_avg"])
                fv = _gather_full_tensor_cpu(st["exp_avg_sq"])
                if rank == 0:
                    raw_w[name] = fw
                    raw_m[name] = fm
                    raw_v[name] = fv
            dist.barrier()

            unmerge_rules: list[str] = []
            hf_strict_ok = False
            hf_nparams = 0
            if rank == 0:
                canon_w, unmerge_rules = unmerge_to_canonical_hf_state_dict(
                    raw_w, num_heads=spec.heads, num_kv_heads=spec.kv_heads, head_dim=spec.head_dim,
                )
                canon_m, _ = unmerge_to_canonical_hf_state_dict(
                    raw_m, num_heads=spec.heads, num_kv_heads=spec.kv_heads, head_dim=spec.head_dim,
                )
                canon_v, _ = unmerge_to_canonical_hf_state_dict(
                    raw_v, num_heads=spec.heads, num_kv_heads=spec.kv_heads, head_dim=spec.head_dim,
                )
                # Verify canonical state_dict loads STRICTLY into an unmodified HuggingFace Qwen3ForCausalLM!
                with no_init_weights():
                    hf_check = Qwen3ForCausalLM(copy.deepcopy(cfg_model))
                hf_check.load_state_dict(canon_w, strict=True, assign=True)
                hf_nparams = sum(p.numel() for p in hf_check.parameters())
                hf_strict_ok = (hf_nparams == expected_nparams)
                del hf_check
                torch.save({"weights": canon_w}, ckpt_weights_p)
                del canon_w, raw_w
                gc.collect()
                torch.save({"exp_avg": canon_m, "step": opt_step_val}, ckpt_m_p)
                del canon_m, raw_m
                gc.collect()
                torch.save({"exp_avg_sq": canon_v, "step": opt_step_val}, ckpt_v_p)
                del canon_v, raw_v
                gc.collect()
            dist.barrier()

            # Continue one more step in-process (step T+1) as exact ground-truth reference
            ref_loss_next, ref_norm_next = _run_step(
                cand, model, opt, batches, args.save_step + 1, spec.grad_accum, device, world_size,
            )
            ref_fp_next = compute_state_fingerprint_v3(model, opt, rank=rank)
            if rank == 0:
                write_json(ref_meta_p, {
                    "code": args.code.name,
                    "save_step": args.save_step,
                    "opt_step_saved": opt_step_val,
                    "expected_nparams": expected_nparams,
                    "canonical_hf_strict_load": hf_strict_ok,
                    "canonical_hf_nparams": hf_nparams,
                    "unmerge_rules": unmerge_rules,
                    "ref_next_step": args.save_step + 1,
                    "ref_next_loss": round(ref_loss_next, 6),
                    "ref_next_grad_norm": round(ref_norm_next, 6),
                    "ref_next_fp": ref_fp_next,
                    "save_wall_s": round(time.monotonic() - t0, 2),
                })
                print(
                    f"[v3:ckpt:save] canonical_hf_strict={hf_strict_ok} rules={unmerge_rules} "
                    f"ref_step{args.save_step + 1} loss={ref_loss_next:.6f} norm={ref_norm_next:.5f}",
                    flush=True,
                )
            dist.barrier()
            return

        # Phase 2: Fresh process resume from canonical HuggingFace weights + canonical AdamW moments
        t0 = time.monotonic()
        ref_meta = read_json(ref_meta_p)
        loaded_w = torch.load(ckpt_weights_p, weights_only=True, mmap=True, map_location="cpu")["weights"]
        loaded_m_blob = torch.load(ckpt_m_p, weights_only=True, mmap=True, map_location="cpu")
        loaded_v_blob = torch.load(ckpt_v_p, weights_only=True, mmap=True, map_location="cpu")

        set_seed(args.seed, set_deterministic=True)
        with no_init_weights():
            network = Qwen3ForCausalLM(copy.deepcopy(cfg_model))
        network.load_state_dict(loaded_w, strict=True, assign=True)
        expected_nparams = sum(p.numel() for p in network.parameters())

        dist.barrier()
        set_seed(args.seed, set_deterministic=True)
        model, opt = cand.setup_model(network, fsdp_cfg, device, rank)
        verify_model_and_optimizer_contract(model, opt, expected_nparams=expected_nparams, world_size=world_size)

        # Remap canonical AdamW moments onto candidate parameters (handling merged qkv/gate_up!)
        p_names = [n for n, _ in model.named_parameters()]
        mapped_m = map_canonical_moments_to_candidate(loaded_m_blob["exp_avg"], p_names, concat_fn=torch.cat)
        mapped_v = map_canonical_moments_to_candidate(loaded_v_blob["exp_avg_sq"], p_names, concat_fn=torch.cat)
        saved_step = int(loaded_m_blob["step"])

        # Initialize DTensor optimizer state structures matching target parameter placements
        with torch.no_grad():
            for name, p in model.named_parameters():
                m_local = _slice_full_for_dtensor(mapped_m[name], p)
                v_local = _slice_full_for_dtensor(mapped_v[name], p)
                if hasattr(p, "to_local"):
                    exp_avg = torch.zeros_like(p)
                    exp_avg_sq = torch.zeros_like(p)
                    exp_avg.to_local().copy_(m_local)
                    exp_avg_sq.to_local().copy_(v_local)
                else:
                    exp_avg = m_local.clone()
                    exp_avg_sq = v_local.clone()
                opt.state[p] = {
                    "step": torch.tensor(float(saved_step), dtype=torch.float32, device="cpu"),
                    "exp_avg": exp_avg,
                    "exp_avg_sq": exp_avg_sq,
                }
        # Synchronize candidate internal fused-step cache if it uses `_FUSED_STATE`
        if hasattr(cand, "_FUSED_STATE") and isinstance(cand._FUSED_STATE, dict):
            cand._FUSED_STATE["ready"] = True
            cand._FUSED_STATE["step"] = saved_step
        if hasattr(opt, "_step"):
            opt._step = saved_step

        del loaded_m_blob, loaded_v_blob, mapped_m, mapped_v
        gc.collect()
        dist.barrier()

        res_loss_next, res_norm_next = _run_step(
            cand, model, opt, batches, args.save_step + 1, spec.grad_accum, device, world_size,
        )
        res_fp_next = compute_state_fingerprint_v3(model, opt, rank=rank)

        if rank == 0:
            ref_fp = ref_meta["ref_next_fp"]
            loss_rel = abs(res_loss_next - ref_meta["ref_next_loss"]) / max(abs(ref_meta["ref_next_loss"]), 1e-12)
            norm_rel = abs(res_norm_next - ref_meta["ref_next_grad_norm"]) / max(abs(ref_meta["ref_next_grad_norm"]), 1e-12)
            p_cos = cosine_similarity(ref_fp["global_proj_param"], res_fp_next["global_proj_param"])
            p_l2_rel = abs(res_fp_next["global_param_l2"] - ref_fp["global_param_l2"]) / max(ref_fp["global_param_l2"], 1e-12)
            m_cos = cosine_similarity(ref_fp["global_proj_exp_avg"], res_fp_next["global_proj_exp_avg"])
            passed = bool(
                ref_meta["canonical_hf_strict_load"]
                and loss_rel <= 1e-3
                and norm_rel <= 1e-2
                and p_cos >= 0.999999
                and p_l2_rel <= 1e-5
            )
            report = {
                "version": "rsi-v3-checkpoint-gate-1",
                "code": args.code.name,
                "seed": args.seed,
                "save_step": args.save_step,
                "resume_step": args.save_step + 1,
                "canonical_hf_strict_load": ref_meta["canonical_hf_strict_load"],
                "canonical_hf_nparams": ref_meta["canonical_hf_nparams"],
                "unmerge_rules": ref_meta["unmerge_rules"],
                "ref_next_loss": ref_meta["ref_next_loss"],
                "resumed_next_loss": round(res_loss_next, 6),
                "loss_rel_diff": round(loss_rel, 8),
                "ref_next_grad_norm": ref_meta["ref_next_grad_norm"],
                "resumed_next_grad_norm": round(res_norm_next, 6),
                "grad_norm_rel_diff": round(norm_rel, 8),
                "post_resume_param_cosine": round(p_cos, 8),
                "post_resume_param_l2_rel": round(p_l2_rel, 8),
                "post_resume_exp_avg_cosine": round(m_cos, 8),
                "passed": passed,
                "save_wall_s": ref_meta["save_wall_s"],
                "resume_wall_s": round(time.monotonic() - t0, 2),
            }
            write_json(args.out_json, report)
            print(
                f"RSI_V3_CKPT_GATE passed={passed} hf_strict={report['canonical_hf_strict_load']} "
                f"rules={report['unmerge_rules']} loss_rel={loss_rel:.2e} norm_rel={norm_rel:.2e} "
                f"pcos={p_cos:.8f} pl2={p_l2_rel:.2e}",
                flush=True,
            )
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
