"""Dual-NPU FSDPTurbo v2 worker supporting:
- High-leverage L2 optimizations (FA2/npu_fusion_attention, npu_rms_norm, npu_swiglu, chunk_ce,
  selective activation recompute, fused AdamW)
- Tiered L1/L2 step-3 early gate & step-6/36 state fingerprinting (SHA-256 + L2 cosine fingerprint)
- Flexible (micro_batch, grad_accum) workload tracks for SOL & MFU ceiling exploration
- Both synthetic and deterministic real-corpus datasets
- Resident process weight reuse across candidates
"""
from __future__ import annotations

import argparse
import copy
import faulthandler
import gc
import hashlib
import os
import sys
import time
from pathlib import Path
from typing import Any

from ascend.task import AUDIT, EIGHT, SPLIT, STAGES
from ascend.worker import local, model_config, observe
from evo8_plan import tree_hash
from evolve import read, write
from rsi_v2.corpus import load_or_build_corpus_tensor
from rsi_v2.dyn_profile import DYN_ACTIVE, DYN_WARMUP, lightweight_trace_ctx
from rsi_v2.gates import compute_state_fingerprint, early_gate_decision
from rsi_v2.ops_npu import fast_clip_grad_norm, merge_qwen3_gate_up_inplace
from rsi_v2.space import (
    NATIVE_V2,
    classify_tier,
    compute_loss_v2,
    install_v2,
    optimizer_step_v2,
    validate_v2,
)


def coordinates_v2(model: Any):
    """Audit coordinates supporting both standard (up_proj) and pre-merged (gate_up_proj) layouts."""
    tail = "embed_tokens.weight" if model.model.config.tie_word_embeddings else "lm_head.weight"
    targets = (
        "layers.0.self_attn.q_proj.weight",
        "layers.3.self_attn.v_proj.weight",
        "layers.5.mlp.up_proj.weight",
        "layers.5.mlp.gate_up_proj.weight",
        "layers.7.mlp.down_proj.weight",
        "layers.7.post_attention_layernorm.weight",
        tail,
    )
    for name, p in model.named_parameters():
        if name.endswith(targets):
            size = local(p).numel()
            yield name, p, (0, size // 3, size - 1)


def make_workload(
    *,
    batch: int = 1,
    grad_accum: int = 1,
    seq: int = 2048,
    seed: int = 7123,
    steps: int = 10,
    warmup: int = 2,
    dataset: str = "synthetic",
) -> dict[str, Any]:
    w = dict(EIGHT, batch=batch, grad_accum=grad_accum, seq=seq, seed=seed, steps=steps, warmup=warmup)
    w["dataset"] = dataset
    return w


def build_batches(
    work: dict[str, Any],
    *,
    length: int,
    rank: int,
    device: Any,
    corpus_path: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    import torch

    ga = int(work.get("grad_accum", 1))
    total_micro = length * ga
    if work.get("dataset") == "corpus":
        fallback = [Path(__file__).resolve().parents[1] / "ascend", Path(__file__).resolve().parents[1] / "README.md"]
        data, meta = load_or_build_corpus_tensor(
            corpus_path,
            length=total_micro,
            world_size=2,
            batch=work["batch"],
            seq=work["seq"],
            vocab_size=work["vocab_size"],
            seed=work["seed"],
            fallback_sources=fallback,
        )
        batches = data[:, rank].contiguous().to(device)
        return batches, meta

    data = torch.randint(
        3,
        work["vocab_size"],
        (total_micro, 2, work["batch"], work["seq"] + 1),
        generator=torch.Generator().manual_seed(work["seed"] + 1),
    )
    batches = data[:, rank].contiguous().to(device)
    return batches, {"mode": "synthetic", "seed": work["seed"], "total_micro": total_micro}


def run_trajectory_v2(
    args: Any,
    device: Any,
    rank: int,
    work: dict[str, Any],
    model: Any,
    nparams: int,
    shard_size: int,
    program: dict[str, Any],
    batches: Any,
    data_meta: dict[str, Any],
) -> None:
    import torch
    import torch.distributed as dist
    from fsdp_turbo.training.clip_grads import clip_grad_norm

    tier = classify_tier(program)
    is_native = program == NATIVE_V2
    ga = int(work.get("grad_accum", 1))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    points = list(coordinates_v2(model))
    if len(points) != 6:
        raise RuntimeError(f"Unexpected Qwen3 parameter layout: {len(points)}")

    torch.npu.empty_cache()
    profile: list[dict[str, float]] = []

    def do_step(step: int, audit_mode: bool, need_norm: bool = True):
        sample = audit_mode and step > SPLIT
        if sample:
            def mark():
                torch.accelerator.synchronize()
                return time.perf_counter()
            begin = mark()

        total_loss = torch.zeros((), device=device, dtype=torch.float32)
        fw_acc = 0.0
        bw_acc = 0.0
        step_hashes = hashlib.sha256()
        tokens_count = 0

        for micro_idx in range(ga):
            row_idx = (step - 1) * ga + micro_idx
            ids = batches[row_idx]
            x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
            tokens_count += y.numel()
            if audit_mode:
                step_hashes.update(x.cpu().numpy().tobytes())
                step_hashes.update(y.cpu().numpy().tobytes())

            # Suppress redundant ReduceScatter on intermediate grad-accum microsteps across all FSDP2 modules
            is_last_micro = micro_idx == ga - 1
            if ga > 1:
                if hasattr(model.model, "set_requires_gradient_sync"):
                    model.model.set_requires_gradient_sync(is_last_micro, recurse=True)
                elif hasattr(model, "set_requires_gradient_sync"):
                    model.set_requires_gradient_sync(is_last_micro)

            if sample:
                t0 = mark()
            loss = compute_loss_v2(model, x, y, program)
            scaled_loss = loss / ga if ga > 1 else loss
            if sample:
                t1 = mark()
                fw_acc += t1 - t0
            scaled_loss.backward()
            if sample:
                t2 = mark()
                bw_acc += t2 - t1
            total_loss = total_loss + loss.detach().float() / ga

        if ga > 1:
            if hasattr(model.model, "set_requires_gradient_sync"):
                model.model.set_requires_gradient_sync(True, recurse=True)
            elif hasattr(model, "set_requires_gradient_sync"):
                model.set_requires_gradient_sync(True)

        if audit_mode:
            before = observe(points, opt, True)
        if sample:
            start_clip = mark()
        if program.get("fast_clip"):
            norm = fast_clip_grad_norm(model, 1.0, return_float=(audit_mode or need_norm))
        else:
            norm = clip_grad_norm(model, 1.0)
        if sample:
            clipped = mark()
        optimizer_step_v2(opt, program)
        opt.zero_grad(set_to_none=True)
        model.on_step_end()
        if sample:
            opt_dt = mark() - clipped
            profile.append(
                dict(zip(STAGES, [fw_acc * 1000, bw_acc * 1000, (clipped - start_clip) * 1000, opt_dt * 1000], strict=True))
            )

        if not audit_mode:
            return total_loss, norm

        after = observe(points, opt, False)
        avg = total_loss.clone()
        dist.all_reduce(avg)
        return {
            "rank": rank,
            "step": step,
            "batch_hash": step_hashes.hexdigest(),
            "tokens": tokens_count,
            "loss": avg.item() / 2.0,
            "grad_norm": float(norm),
            "samples": [dict(name=k, **before[k], **after[k]) for k in before],
        }

    # Optional lightweight 5-step dynamic profiler capture mode (never pollutes normal timed windows)
    dyn_raw = getattr(args, "dyn_profile_raw", None)
    if dyn_raw is not None:
        raw_rank_dir = Path(dyn_raw) / f"rank{rank}"
        with lightweight_trace_ctx(raw_rank_dir, warmup=DYN_WARMUP, active=DYN_ACTIVE) as prof:
            for p_step in range(1, DYN_WARMUP + DYN_ACTIVE + 1):
                do_step(p_step, False, need_norm=False)
                prof.step()
        torch.accelerator.synchronize()
        dist.barrier()
        return

    audit_rows: list[dict[str, Any]] = []
    for step in range(1, AUDIT + 1):
        row = do_step(step, True)
        audit_rows.append(row)
        if rank == 0:
            print(f"[v2:{tier}] audit {step} loss={row['loss']:.7f} norm={row['grad_norm']:.7f}", flush=True)
        if step == SPLIT and getattr(args, "prefix", None) is not None:
            args.out.mkdir(parents=True, exist_ok=True)
            write(args.out / f"prefix{rank}.json", {"rank": rank, "program": program, "seed": work["seed"], "audit": audit_rows})
            dist.barrier()
            vpath = args.out / "verdict.json"
            if rank == 0:
                actual = []
                for rr in (0, 1):
                    actual.extend(read(args.out / f"prefix{rr}.json")["audit"])
                verdict = early_gate_decision(args.prefix, actual, program)
                write(vpath, verdict)
            dist.barrier()
            if read(vpath)["stop"]:
                return

    # State verification checkpoint at step 6 (before timed windows)
    need_sha = (tier == "L1") or is_native
    audit_sha = tree_hash(model, opt) if need_sha else ""
    audit_fp = compute_state_fingerprint(model, opt, rank=rank)

    times = []
    for window in range(args.windows):
        torch.accelerator.synchronize()
        dist.barrier()
        torch.accelerator.reset_peak_memory_stats()
        samples = []
        win_loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        win_loss_n = 0
        begin = time.perf_counter()
        for j in range(work["steps"]):
            if j == work["warmup"]:
                torch.accelerator.synchronize()
                mid = previous = time.perf_counter()
            need_norm = (j == work["steps"] - 1)
            loss, norm = do_step(AUDIT + window * work["steps"] + j + 1, False, need_norm=need_norm)
            if j >= work["warmup"]:
                win_loss_sum = win_loss_sum + loss.detach().float()
                win_loss_n += 1
                torch.accelerator.synchronize()
                stop_t = time.perf_counter()
                samples.append((stop_t - previous) * 1000.0)
                previous = stop_t
        torch.accelerator.synchronize()
        end = time.perf_counter()
        reserved_gib = (
            torch.npu.max_memory_reserved() / (2**30)
            if hasattr(torch, "npu") and hasattr(torch.npu, "max_memory_reserved")
            else 0.0
        )
        stats = torch.tensor(
            [
                (end - mid) * 1000.0 / (work["steps"] - work["warmup"]),
                (end - begin) * 1000.0 / work["steps"],
                torch.accelerator.max_memory_allocated() / (2**30),
                reserved_gib,
                *samples,
            ],
            device=device,
            dtype=torch.float32,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        steady, e2e, peak, peak_reserved, *step_samples = stats.tolist()
        mean_loss = win_loss_sum / max(1, win_loss_n)
        dist.all_reduce(mean_loss)
        times.append(
            {
                "steady_ms": steady,
                "e2e_ms": e2e,
                "peak_gib": peak,
                "reserved_gib": round(peak_reserved, 3),
                "loss": mean_loss.item() / 2.0,
                "norm": float(norm),
                "step_ms": step_samples,
            }
        )
        if rank == 0:
            print(
                f"[v2:{tier}] win {window} steady={steady:.3f}ms peak={peak:.2f}/{peak_reserved:.2f}GiB "
                f"mean_loss={mean_loss.item()/2:.5f}",
                flush=True,
            )

    final_sha = tree_hash(model, opt) if (need_sha and times) else audit_sha
    final_fp = compute_state_fingerprint(model, opt, rank=rank) if times else audit_fp

    props = torch.npu.get_device_properties(rank)
    args.out.mkdir(parents=True, exist_ok=True)
    write(
        args.out / f"rank{rank}.json",
        {
            "version": "rsi-v2",
            "tier": tier,
            "rank": rank,
            "work": work,
            "data_meta": data_meta,
            "program": program,
            "nparams": nparams,
            "shard_size": shard_size,
            "cube_cores": props.cube_core_num,
            "memory_bytes": props.total_memory,
            "device": torch.accelerator.get_device_name(rank),
            "torch": torch.__version__,
            "audit": audit_rows,
            "profile": profile,
            "audit_state_sha256": audit_sha,
            "final_state_sha256": final_sha,
            "audit_fingerprint": audit_fp,
            "final_fingerprint": final_fp,
            "times": times,
        },
    )
    dist.barrier()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--program-queue", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7123)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--windows", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--dataset", choices=["synthetic", "corpus"], default="synthetic")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--fused-gate-up", action="store_true")
    args = parser.parse_args()

    if not os.getenv("NPU_POOL_LEASE") or int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise RuntimeError("rsi_v2.worker requires a two-card npu-run lease and torchrun")
    faulthandler.dump_traceback_later(300, repeat=True)
    if os.environ.get("RSI_DENSE_ONLY", "1") == "1":
        sys.modules["cann_ops_transformer"] = None

    import torch
    import torch.distributed as dist
    import torch_npu
    from transformers import Qwen3ForCausalLM
    from transformers.initialization import no_init_weights
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig
    from fsdp_turbo.utils.device import set_accelerator_compatible
    from fsdp_turbo.utils.random import set_seed

    set_accelerator_compatible(torch.npu)
    rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device(rank)
    dist.init_process_group(backend="cpu:gloo,npu:hccl")

    try:
        device = torch.device("npu", rank)
        work = make_workload(
            batch=args.batch,
            grad_accum=args.grad_accum,
            seq=args.seq,
            seed=args.seed,
            steps=args.steps,
            warmup=args.warmup,
            dataset=args.dataset,
        )
        set_seed(args.seed, set_deterministic=True)
        cfg_model = model_config(work, large=True)

        # Load deterministic CPU initial weights
        with no_init_weights():
            network = Qwen3ForCausalLM(cfg_model)
        initial = torch.load(args.initial, weights_only=True, mmap=True, map_location="cpu")
        network.load_state_dict(initial["weights"], strict=True, assign=True)
        del initial
        if args.fused_gate_up:
            merged = merge_qwen3_gate_up_inplace(network)
            if rank == 0:
                print(f"[v2] pre-merged gate_up_proj across {merged} layers", flush=True)
        network = network.train().to(device)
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
        model = FSDPTurbo(fsdp_cfg, network)
        shard_size = sum(local(p).numel() for p in model.parameters())
        if shard_size * 2 != nparams:
            raise RuntimeError("Expected full 2-rank sharding")

        saved_cpu = [x.detach().to_local().cpu() for x in model.parameters()]
        length = AUDIT + args.windows * work["steps"]
        batches, data_meta = build_batches(work, length=length, rank=rank, device=device, corpus_path=args.corpus)

        folder = args.program_queue
        for idx in range(64):
            jpath = folder / f"job{idx}.json"
            deadline = time.monotonic() + 360
            while not jpath.is_file():
                if time.monotonic() > deadline:
                    raise TimeoutError("controller stopped responding")
                time.sleep(0.2)
            job = read(jpath)
            if job is None:
                break
            plan = validate_v2(job["program"])
            if idx > 0:
                gc.collect()
                torch.npu.empty_cache()
                with torch.no_grad():
                    for param, orig in zip(model.parameters(), saved_cpu, strict=True):
                        param.to_local().copy_(orig, non_blocking=True)
            set_seed(args.seed, set_deterministic=True)
            install_v2(model.model, plan)
            dist.barrier()

            one = copy.copy(args)
            one.out = args.out / job["name"]
            one.prefix = job.get("prefix")
            one.dyn_profile_raw = job.get("dyn_profile_raw")
            if rank == 0:
                tag = "dyn-profile" if one.dyn_profile_raw else f"tier={classify_tier(plan)}"
                print(f"[v2] start {job['name']} {tag} {plan}", flush=True)
            run_trajectory_v2(one, device, rank, work, model, nparams, shard_size, plan, batches, data_meta)
            dist.barrier()
            if rank == 0:
                write(folder / f"done{idx}.json", job["name"])
    finally:
        dist.destroy_process_group()
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
