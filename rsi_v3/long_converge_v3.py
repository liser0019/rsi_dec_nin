"""200-step real-corpus long-horizon convergence verification for arbitrary RSI v3 candidate `.py` code.

Runs both `--base-code` (e.g. plain_baseline.py) and `--cand-code` (e.g. AI-authored r06.py) on the
same deterministic real-corpus batch stream (seed=8123) for 200 steps on 2x Ascend 950DT, logging
loss checkpoints every 20 steps, sustained steady step time / MFU / peak HBM, and Step-200 global
8.19B layout-invariant parameter alignment (`param_cosine`, `param_l2_rel`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from rsi_v3.gates import cosine_similarity
from rsi_v3.io_utils import read_json as read, write_json as write
from rsi_v3.judge import compute_state_fingerprint_v3, verify_model_and_optimizer_contract
from rsi_v3.sandbox import load_candidate_module
from rsi_v3.sol_metrics import compute_mfu_and_sol, model_flops_per_token as qwen3_flops_per_token
from rsi_v3.task_spec import TaskSpec, build_hf_model_config
from rsi_v3.workload import build_batches


def _run_long_arm(
    *,
    code_path: Path,
    arm_name: str,
    cfg_model: Any,
    initial_weights: dict[str, Any],
    batches: Any,
    work: dict[str, Any],
    device: Any,
    rank: int,
    seed: int,
    steps: int,
    warmup: int,
    log_every: int,
    orig_rope: Any,
    orig_attn_keys: set[str],
) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from transformers import Qwen3ForCausalLM
    from transformers.initialization import no_init_weights
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3 import modeling_qwen3
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig
    from fsdp_turbo.utils.random import set_seed

    modeling_qwen3.apply_rotary_pos_emb = orig_rope
    for extra_k in list(ALL_ATTENTION_FUNCTIONS.keys()):
        if extra_k not in orig_attn_keys:
            if hasattr(ALL_ATTENTION_FUNCTIONS, "_global_mapping"):
                ALL_ATTENTION_FUNCTIONS._global_mapping.pop(extra_k, None)
            if hasattr(ALL_ATTENTION_FUNCTIONS, "_local_mapping"):
                ALL_ATTENTION_FUNCTIONS._local_mapping.pop(extra_k, None)

    mod_name = f"_rsi_v3_long_{arm_name}"
    model = opt = network = None
    try:
        cand = load_candidate_module(code_path, module_name=mod_name)
        set_seed(seed, set_deterministic=True)
        with no_init_weights():
            network = Qwen3ForCausalLM(copy.deepcopy(cfg_model))
        network.load_state_dict(initial_weights, strict=True, assign=True)
        nparams = sum(p.numel() for p in network.parameters())

        plan_cfg = FSDPPlanConfig(
            apply_modules={"model.layers.{*}": {}},
            param_dtype="bf16",
            reduce_dtype="fp32",
            num_to_forward_prefetch=0,
            num_to_backward_prefetch=0,
            fsdp_implementation="native",
        )
        fsdp_cfg = FSDPTurboConfig(distributed=DistributedConfig(fully_shard_parallel_size=2, fsdp_plan=plan_cfg))

        dist.barrier()
        set_seed(seed, set_deterministic=True)
        model, opt = cand.setup_model(network, fsdp_cfg, device, rank)
        verify_model_and_optimizer_contract(model, opt, expected_nparams=nparams)
        dist.barrier()

        ga = int(work.get("grad_accum", 1))
        torch.npu.empty_cache()
        torch.accelerator.reset_peak_memory_stats()

        losses: list[float] = []
        step_ms_list: list[float] = []
        checkpoints: list[dict[str, Any]] = []

        for step in range(1, steps + 1):
            torch.accelerator.synchronize()
            t0 = time.perf_counter()

            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            for micro_idx in range(ga):
                ids = batches[(step - 1) * ga + micro_idx]
                x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
                loss = cand.compute_loss(model, x, y)
                (loss / ga if ga > 1 else loss).backward()
                total_loss = total_loss + loss.detach().float() / ga

            need_norm = (step <= 5) or (step % log_every == 0) or (step == steps)
            norm = cand.clip_and_step(model, opt, 1.0, need_norm)

            torch.accelerator.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            dt_t = torch.tensor([dt_ms], device=device, dtype=torch.float32)
            dist.all_reduce(dt_t, op=dist.ReduceOp.MAX)
            step_dt = float(dt_t.item())

            avg_loss = total_loss.clone()
            dist.all_reduce(avg_loss)
            loss_val = float(avg_loss.item() / 2.0)
            losses.append(loss_val)
            if step > warmup:
                step_ms_list.append(step_dt)

            if step == 1 or step % log_every == 0 or step == steps:
                peak_gib = torch.accelerator.max_memory_allocated() / (2**30)
                pk_t = torch.tensor([peak_gib], device=device, dtype=torch.float32)
                dist.all_reduce(pk_t, op=dist.ReduceOp.MAX)
                checkpoints.append({
                    "step": step,
                    "loss": round(loss_val, 6),
                    "grad_norm": round(float(norm), 4),
                    "step_ms": round(step_dt, 2),
                    "peak_gib": round(float(pk_t.item()), 3),
                })
                if rank == 0:
                    print(
                        f"[v3:long:{arm_name}] step {step:3d}/{steps} loss={loss_val:.5f} "
                        f"ms={step_dt:.1f} peak={pk_t.item():.2f}GiB",
                        flush=True,
                    )

        fp = compute_state_fingerprint_v3(model, opt, rank=rank)
        peak_alloc = torch.accelerator.max_memory_allocated() / (2**30)
        peak_res = torch.npu.max_memory_reserved() / (2**30) if hasattr(torch.npu, "max_memory_reserved") else 0.0
        mem_t = torch.tensor([peak_alloc, peak_res], device=device, dtype=torch.float32)
        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)

        steady_ms = statistics.median(step_ms_list)
        global_tokens = 2 * int(work["batch"]) * ga * int(work["seq"])
        fpt = qwen3_flops_per_token(work=work, nparams=nparams)
        sol = compute_mfu_and_sol(step_ms=steady_ms, global_tokens_per_step=global_tokens, world_size=2, flops_per_token=fpt)

        return {
            "code_file": code_path.name,
            "nparams": nparams,
            "steps": steps,
            "steady_ms": round(steady_ms, 3),
            "tokens_s": sol["tokens_s"],
            "mfu_pct": sol["mfu_pct"],
            "peak_gib": round(float(mem_t[0].item()), 3),
            "reserved_gib": round(float(mem_t[1].item()), 3),
            "final_loss": round(losses[-1], 6),
            "losses": [round(x, 6) for x in losses],
            "checkpoints": checkpoints,
            "final_fingerprint": fp,
        }
    finally:
        del model, opt, network
        sys.modules.pop(mod_name, None)
        gc.collect()
        if hasattr(torch, "npu"):
            torch.npu.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend RSI v3 200-step real-corpus convergence comparison")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-code", type=Path, required=True)
    parser.add_argument("--cand-code", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=8123)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--arm", choices=["both", "base", "cand", "merge"], default="both")
    parser.add_argument("--dataset", choices=["synthetic", "corpus"], default="corpus")
    parser.add_argument("--corpus", type=Path, default=None)
    args = parser.parse_args()

    def _merge_and_save(base_res: dict[str, Any], cand_res: dict[str, Any], data_meta: dict[str, Any]) -> None:
        rel_diffs = [
            abs(a - b) / max(abs(b), 1e-12)
            for a, b in zip(cand_res["losses"], base_res["losses"], strict=True)
        ]
        fp_b = base_res["final_fingerprint"]
        fp_c = cand_res["final_fingerprint"]
        p_cos = cosine_similarity(fp_b["global_proj_param"], fp_c["global_proj_param"])
        p_rel = abs(fp_c["global_param_l2"] - fp_b["global_param_l2"]) / max(fp_b["global_param_l2"], 1e-12)
        speedup_pct = 100.0 * (base_res["steady_ms"] / cand_res["steady_ms"] - 1.0)
        final_loss_rel = rel_diffs[-1]
        mean_loss_rel = sum(rel_diffs) / max(1, len(rel_diffs))

        merged_ckpts = []
        for cb, cc in zip(base_res["checkpoints"], cand_res["checkpoints"], strict=True):
            lr = abs(cc["loss"] - cb["loss"]) / max(abs(cb["loss"]), 1e-12)
            merged_ckpts.append({
                "step": cb["step"],
                "base_loss": cb["loss"],
                "cand_loss": cc["loss"],
                "loss_rel_pct": round(100.0 * lr, 3),
                "base_ms": cb["step_ms"],
                "cand_ms": cc["step_ms"],
                "cand_peak_gib": cc["peak_gib"],
            })

        summary = {
            "version": "rsi-v3-long-converge",
            "seed": args.seed,
            "steps": args.steps,
            "batch": args.batch,
            "grad_accum": args.grad_accum,
            "seq": args.seq,
            "dataset": args.dataset,
            "data_meta": data_meta,
            "base_code": args.base_code.name,
            "cand_code": args.cand_code.name,
            "base_steady_ms": base_res["steady_ms"],
            "cand_steady_ms": cand_res["steady_ms"],
            "speedup_pct": round(speedup_pct, 3),
            "base_tokens_s": base_res["tokens_s"],
            "cand_tokens_s": cand_res["tokens_s"],
            "base_mfu_pct": base_res["mfu_pct"],
            "cand_mfu_pct": cand_res["mfu_pct"],
            "base_peak_gib": base_res["peak_gib"],
            "cand_peak_gib": cand_res["peak_gib"],
            "cand_reserved_gib": cand_res["reserved_gib"],
            "base_final_loss": base_res["final_loss"],
            "cand_final_loss": cand_res["final_loss"],
            "final_loss_rel_pct": round(100.0 * final_loss_rel, 4),
            "mean_loss_rel_pct": round(100.0 * mean_loss_rel, 4),
            "final_param_cosine": round(p_cos, 8),
            "final_param_l2_rel": round(p_rel, 8),
            "converged": bool(p_cos >= 0.9999 and p_rel <= 1e-3 and final_loss_rel <= 0.05),
            "checkpoints": merged_ckpts,
        }
        args.out.mkdir(parents=True, exist_ok=True)
        write(args.out / "long_converge.json", summary)
        print(
            f"RSI_V3_LONG_DONE converged={summary['converged']} speedup=+{summary['speedup_pct']:.2f}% "
            f"mfu={summary['base_mfu_pct']:.2f}%->{summary['cand_mfu_pct']:.2f}% "
            f"loss200={summary['base_final_loss']:.5f}/{summary['cand_final_loss']:.5f} "
            f"pcos={summary['final_param_cosine']:.8f} pl2={summary['final_param_l2_rel']:.2e}",
            flush=True,
        )

    if args.arm == "merge":
        b_arm = read(args.out / "long_arm_base.json")
        c_arm = read(args.out / "long_arm_cand.json")
        _merge_and_save(b_arm["res"], c_arm["res"], b_arm.get("data_meta") or {})
        return

    if not os.getenv("NPU_POOL_LEASE") or int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise RuntimeError("rsi_v3.long_converge_v3 requires a two-card npu-run lease and torchrun")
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
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3 import modeling_qwen3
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

        spec = TaskSpec(
            world_size=int(os.environ.get("WORLD_SIZE", "2")),
            batch=args.batch,
            grad_accum=args.grad_accum,
            seq=args.seq,
            seed=args.seed,
            steps=args.steps,
            warmup=args.warmup,
            dataset=args.dataset,
        )
        work = spec.to_work_dict()
        set_seed(args.seed, set_deterministic=True)
        cfg_model = build_hf_model_config(work)
        initial = torch.load(args.initial, weights_only=True, mmap=True, map_location="cpu")
        initial_weights = initial["weights"]
        batches, data_meta = build_batches(work, length=args.steps + 2, rank=rank, device=device, corpus_path=args.corpus)

        orig_rope = modeling_qwen3.apply_rotary_pos_emb
        orig_attn_keys = set(ALL_ATTENTION_FUNCTIONS.keys())

        base_res = None
        cand_res = None
        if args.arm in ("both", "base"):
            base_res = _run_long_arm(
                code_path=args.base_code,
                arm_name="base",
                cfg_model=cfg_model,
                initial_weights=initial_weights,
                batches=batches,
                work=work,
                device=device,
                rank=rank,
                seed=args.seed,
                steps=args.steps,
                warmup=args.warmup,
                log_every=args.log_every,
                orig_rope=orig_rope,
                orig_attn_keys=orig_attn_keys,
            )
            if rank == 0:
                args.out.mkdir(parents=True, exist_ok=True)
                write(args.out / "long_arm_base.json", {"res": base_res, "data_meta": data_meta})
        if args.arm in ("both", "cand"):
            cand_res = _run_long_arm(
                code_path=args.cand_code,
                arm_name="cand",
                cfg_model=cfg_model,
                initial_weights=initial_weights,
                batches=batches,
                work=work,
                device=device,
                rank=rank,
                seed=args.seed,
                steps=args.steps,
                warmup=args.warmup,
                log_every=args.log_every,
                orig_rope=orig_rope,
                orig_attn_keys=orig_attn_keys,
            )
            if rank == 0:
                args.out.mkdir(parents=True, exist_ok=True)
                write(args.out / "long_arm_cand.json", {"res": cand_res, "data_meta": data_meta})

        if rank == 0 and args.arm == "both" and base_res is not None and cand_res is not None:
            _merge_and_save(base_res, cand_res, data_meta)
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
