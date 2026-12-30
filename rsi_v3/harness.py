"""Immutable dual-NPU execution harness for open-ended LLM-authored candidate `.py` code.

Supports two execution modes:
1. One-shot isolated process:
   torchrun --standalone --nproc-per-node=2 -m rsi_v3.harness --code cand.py --out out_dir --initial init.pt ...
2. High-throughput resident queue mode (`--serve-queue <dir>`):
   Initializes torch_npu, HCCL, batches, and mmap-cached initial weights ONCE (~3 min), then
   evaluates each candidate `.py` on a freshly instantiated `Qwen3ForCausalLM` with cloned CPU
   initial weights, restored global monkey-patches (`apply_rotary_pos_emb`, `ALL_ATTENTION_FUNCTIONS`),
   unique module namespace (`_rsi_v3_cand_{idx}`), and full NPU cache flush (~45-60s/candidate).
   Supports inline 5-step dynamic profiling right after timing (0 extra cold startup) and cleanly
   exits on fatal NPU/HCCL corruption so the controller respawns a pristine process.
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
import traceback
from pathlib import Path
from typing import Any

from rsi_v3.io_utils import read_json as read, write_json as write
from rsi_v3.judge import (
    compare_audit_v3,
    compute_state_fingerprint_v3,
    coordinates_v3,
    observe_v3,
    verify_model_and_optimizer_contract,
)
from rsi_v3.microbench import run_kernel_microbench, run_perturbed_weight_probe
from rsi_v3.profiler import DYN_ACTIVE, DYN_WARMUP, lightweight_trace_ctx
from rsi_v3.sandbox import load_candidate_module
from rsi_v3.task_spec import AUDIT_STEPS as AUDIT, EARLY_GATE_SPLIT as SPLIT, TaskSpec, build_hf_model_config, load_task_spec
from rsi_v3.workload import build_batches

V3_STAGES = ("forward_ms", "backward_ms", "clip_step_ms")


def _classify_exception(exc: BaseException) -> str:
    txt = f"{type(exc).__name__}: {exc}".lower()
    if "[probe]" in txt:
        return "probe_failed"
    if "microbench" in txt:
        return "microbench_failed"
    if "outofmemory" in txt or "out of memory" in txt or "memory_allocation_failure" in txt or "err00006" in txt:
        return "npu_oom"
    if "triton" in txt or "compilationerror" in txt or "mlir" in txt or "bisheng" in txt:
        return "triton_compile_error"
    if "contract violation" in txt or "missing required" in txt or "disallowed" in txt:
        return "contract_error"
    if isinstance(exc, (SyntaxError, ImportError, ModuleNotFoundError)):
        return "import_or_syntax_error"
    return "runtime_error"


def _is_fatal_for_resident(exc: BaseException, kind: str) -> bool:
    txt = f"{type(exc).__name__}: {exc}".lower()
    if any(k in txt for k in ("hccl", "err00100", "acl api failed", "ei0006", "timeout", "broken pipe")):
        return True
    if kind in ("probe_failed", "microbench_failed", "triton_compile_error", "contract_error", "import_or_syntax_error"):
        return False
    # OOM or unexpected NPU runtime exceptions may leave allocator/streams dirty -> safer to respawn cleanly
    return kind in ("npu_oom", "runtime_error")


def _write_error(out_dir: Path, rank: int, exc: BaseException) -> str:
    out_dir.mkdir(parents=True, exist_ok=True)
    kind = _classify_exception(exc)
    tb = traceback.format_exc()
    payload = {
        "rank": rank,
        "kind": kind,
        "exc_type": type(exc).__name__,
        "message": str(exc)[:600],
        "traceback": tb[-2400:],
    }
    write(out_dir / f"error_rank{rank}.json", payload)
    return kind


def _run_one_candidate(
    *,
    code_path: Path,
    out_dir: Path,
    prefix_file: Path | None,
    dyn_profile_raw: Path | None,
    inline_dyn_profile_raw: Path | None,
    module_name: str,
    cfg_model: Any,
    initial_weights: dict[str, Any],
    work: dict[str, Any],
    windows: int,
    batches: Any,
    data_meta: dict[str, Any],
    device: Any,
    rank: int,
    seed: int,
) -> None:
    import torch
    import torch.distributed as dist
    from transformers import Qwen3ForCausalLM
    from transformers.initialization import no_init_weights
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig
    from fsdp_turbo.utils.random import set_seed

    model = opt = network = None
    try:
        code_text = code_path.read_text(encoding="utf-8")
        code_sha = hashlib.sha256(code_text.encode("utf-8")).hexdigest()

        # 1. AST-audit & load candidate Python module under isolated unique module name
        cand = load_candidate_module(code_path, module_name=module_name)

        # 2. Fresh Qwen3ForCausalLM bound zero-copy to read-only mmap initial weights
        #    (setup_model moves/copies weights onto NPU without mutating CPU mmap tensors;
        #     verify a fast sentinel checksum before/after to guard against illegal CPU mutation)
        set_seed(seed, set_deterministic=True)
        with no_init_weights():
            network = Qwen3ForCausalLM(copy.deepcopy(cfg_model))
        network.load_state_dict(initial_weights, strict=True, assign=True)
        expected_nparams = sum(p.numel() for p in network.parameters())

        ws = int(work.get("world_size", 2))
        plan_cfg = FSDPPlanConfig(
            apply_modules={"model.layers.{*}": {}},
            param_dtype="bf16",
            reduce_dtype="fp32",
            num_to_forward_prefetch=0,
            num_to_backward_prefetch=0,
            fsdp_implementation="native",
        )
        fsdp_cfg = FSDPTurboConfig(distributed=DistributedConfig(fully_shard_parallel_size=ws, fsdp_plan=plan_cfg))

        # 3. Delegate model wrapping, operator patching, Triton registration & optimizer creation
        dist.barrier()
        set_seed(seed, set_deterministic=True)
        model, opt = cand.setup_model(network, fsdp_cfg, device, rank)
        shard_size = verify_model_and_optimizer_contract(model, opt, expected_nparams=expected_nparams, world_size=ws)
        points = list(coordinates_v3(model))
        dist.barrier()

        ga = int(work.get("grad_accum", 1))
        torch.npu.empty_cache()
        profile_rows: list[dict[str, float]] = []

        def do_step(step: int, audit_mode: bool, need_norm: bool = True):
            sample = audit_mode and step > SPLIT
            if sample:
                def mark():
                    torch.accelerator.synchronize()
                    return time.perf_counter()

            total_loss = torch.zeros((), device=device, dtype=torch.float32)
            fw_acc = 0.0
            bw_acc = 0.0
            step_hashes = hashlib.sha256()
            tokens_count = 0

            for micro_idx in range(ga):
                ids = batches[(step - 1) * ga + micro_idx]
                x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
                tokens_count += y.numel()
                if audit_mode:
                    step_hashes.update(x.cpu().numpy().tobytes())
                    step_hashes.update(y.cpu().numpy().tobytes())

                if sample:
                    t0 = mark()
                loss = cand.compute_loss(model, x, y)
                if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.requires_grad:
                    raise ValueError("contract violation: compute_loss must return a scalar tensor with requires_grad=True")
                scaled_loss = loss / ga if ga > 1 else loss
                if sample:
                    t1 = mark()
                    fw_acc += t1 - t0
                scaled_loss.backward()
                if sample:
                    t2 = mark()
                    bw_acc += t2 - t1
                total_loss = total_loss + loss.detach().float() / ga

            if audit_mode:
                before = observe_v3(points, opt, True)
            if sample:
                t_clip = mark()
            norm = cand.clip_and_step(model, opt, 1.0, (audit_mode or need_norm))
            if sample:
                cs_dt = mark() - t_clip
                profile_rows.append(
                    dict(zip(V3_STAGES, [fw_acc * 1000.0, bw_acc * 1000.0, cs_dt * 1000.0], strict=True))
                )

            if not audit_mode:
                return total_loss, norm

            after = observe_v3(points, opt, False)
            avg = total_loss.clone()
            dist.all_reduce(avg)
            return {
                "rank": rank,
                "step": step,
                "batch_hash": step_hashes.hexdigest(),
                "tokens": tokens_count,
                "loss": avg.item() / float(ws),
                "grad_norm": float(norm),
                "samples": [dict(name=k, **before[k], **after[k]) for k in before],
            }

        # Standalone lightweight 5-step dynamic profiler capture mode
        if dyn_profile_raw is not None:
            raw_rank_dir = dyn_profile_raw / f"rank{rank}"
            with lightweight_trace_ctx(raw_rank_dir, warmup=DYN_WARMUP, active=DYN_ACTIVE) as prof:
                for p_step in range(1, DYN_WARMUP + DYN_ACTIVE + 1):
                    do_step(p_step, False, need_norm=False)
                    prof.step()
            torch.accelerator.synchronize()
            dist.barrier()
            return

        # 4. Audit steps 1..6 with Step-3 early gate
        ref_prefix = read(prefix_file) if (prefix_file and prefix_file.is_file()) else None
        audit_rows: list[dict[str, Any]] = []
        for step in range(1, AUDIT + 1):
            row = do_step(step, True, need_norm=True)
            audit_rows.append(row)
            if rank == 0:
                print(f"[v3] audit {step} loss={row['loss']:.6f} norm={row['grad_norm']:.6f}", flush=True)
            if step == SPLIT and ref_prefix is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                write(out_dir / f"prefix{rank}.json", {"rank": rank, "audit": audit_rows})
                dist.barrier()
                vpath = out_dir / "verdict.json"
                if rank == 0:
                    actual = []
                    for rr in range(ws):
                        actual.extend(read(out_dir / f"prefix{rr}.json")["audit"])
                    try:
                        diff = compare_audit_v3(ref_prefix, actual, world_size=ws)
                        write(vpath, {"stop": False, "diff": diff})
                    except ValueError as exc:
                        write(vpath, {"stop": True, "reason": str(exc)})
                dist.barrier()
                if read(vpath)["stop"]:
                    return

        audit_fp = compute_state_fingerprint_v3(model, opt, rank=rank)

        # 5. Timed steady windows (warmup=3 removes first-compile P95 spikes)
        times = []
        for window in range(windows):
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
            res_gib = (
                torch.npu.max_memory_reserved() / (2**30)
                if hasattr(torch, "npu") and hasattr(torch.npu, "max_memory_reserved")
                else 0.0
            )
            stats = torch.tensor(
                [
                    (end - mid) * 1000.0 / (work["steps"] - work["warmup"]),
                    (end - begin) * 1000.0 / work["steps"],
                    torch.accelerator.max_memory_allocated() / (2**30),
                    res_gib,
                    *samples,
                ],
                device=device,
                dtype=torch.float32,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.MAX)
            steady, e2e, peak, peak_res, *step_samples = stats.tolist()
            mean_loss = win_loss_sum / max(1, win_loss_n)
            dist.all_reduce(mean_loss)
            times.append({
                "steady_ms": steady,
                "e2e_ms": e2e,
                "peak_gib": peak,
                "reserved_gib": round(peak_res, 3),
                "loss": mean_loss.item() / float(ws),
                "norm": float(norm),
                "step_ms": step_samples,
            })
            if rank == 0:
                print(
                    f"[v3] win {window} steady={steady:.3f}ms peak={peak:.2f}/{peak_res:.2f}GiB "
                    f"mean_loss={mean_loss.item()/float(ws):.5f}",
                    flush=True,
                )

        final_fp = compute_state_fingerprint_v3(model, opt, rank=rank)
        props = torch.npu.get_device_properties(rank)
        out_dir.mkdir(parents=True, exist_ok=True)
        write(
            out_dir / f"rank{rank}.json",
            {
                "version": "rsi-v3-code",
                "code_sha256": code_sha,
                "code_file": code_path.name,
                "rank": rank,
                "work": work,
                "data_meta": data_meta,
                "nparams": expected_nparams,
                "shard_size": shard_size,
                "cube_cores": props.cube_core_num,
                "memory_bytes": props.total_memory,
                "device": torch.accelerator.get_device_name(rank),
                "torch": torch.__version__,
                "audit": audit_rows,
                "profile": profile_rows,
                "audit_fingerprint": audit_fp,
                "final_fingerprint": final_fp,
                "times": times,
            },
        )
        dist.barrier()

        # Optional inline 5-step dynamic profiler capture while model is already warm on NPU (~8s)
        if inline_dyn_profile_raw is not None:
            raw_rank_dir = inline_dyn_profile_raw / f"rank{rank}"
            base_step = AUDIT + windows * work["steps"]
            with lightweight_trace_ctx(raw_rank_dir, warmup=DYN_WARMUP, active=DYN_ACTIVE) as prof:
                for p_step in range(1, DYN_WARMUP + DYN_ACTIVE + 1):
                    do_step(base_step + p_step, False, need_norm=False)
                    prof.step()
            torch.accelerator.synchronize()
            dist.barrier()
    finally:
        del model, opt, network
        sys.modules.pop(module_name, None)
        gc.collect()
        if hasattr(torch, "npu"):
            torch.npu.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend RSI v3 immutable dual-NPU candidate harness")
    parser.add_argument("--code", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--serve-queue", type=Path, default=None)
    parser.add_argument("--task", type=Path, default=None)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--prefix-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7123)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--windows", type=int, default=1)
    parser.add_argument("--steps", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--dataset", choices=["synthetic", "corpus"], default="corpus")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--dyn-profile-raw", type=Path, default=None)
    parser.add_argument("--inline-dyn-profile-raw", type=Path, default=None)
    args = parser.parse_args()

    world_size = int(os.environ.get("WORLD_SIZE", "0"))
    if not os.getenv("NPU_POOL_LEASE") or world_size < 1:
        raise RuntimeError("rsi_v3.harness requires an active npu-run lease and torchrun")
    if os.environ.get("RSI_DENSE_ONLY", "1") == "1":
        sys.modules["cann_ops_transformer"] = None
    for cand_root in (
        os.environ.get("FSDPTURBO_ROOT", ""),
        str(Path(__file__).resolve().parents[2] / "FSDPTurbo"),
    ):
        if cand_root and Path(cand_root).is_dir() and cand_root not in sys.path:
            sys.path.insert(0, cand_root)

    faulthandler.dump_traceback_later(1800, repeat=False)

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
        # Warm up HCCL communicator immediately in lockstep before loading 32GB weights
        _probe = torch.ones(1, device=device, dtype=torch.float32)
        dist.all_reduce(_probe)
        torch.accelerator.synchronize()
        if int(round(_probe.item())) != world_size:
            raise RuntimeError(f"HCCL warmup verification failed: got {_probe.item()} != {world_size}")
        del _probe
        if rank == 0:
            print(f"[v3] HCCL communicator warmed up (world_size={world_size})", flush=True)

        spec = load_task_spec(args.task)
        spec.world_size = world_size
        spec.batch = args.batch
        spec.grad_accum = args.grad_accum
        spec.seq = args.seq
        spec.seed = args.seed
        spec.steps = args.steps
        spec.warmup = args.warmup
        spec.dataset = args.dataset
        work = spec.to_work_dict()
        set_seed(args.seed, set_deterministic=True)
        cfg_model = build_hf_model_config(work)
        initial = torch.load(args.initial, weights_only=True, mmap=True, map_location="cpu")
        initial_weights = initial["weights"]
        # Reserve enough batches for audit + windows + optional inline 5-step dynamic profiler
        length = AUDIT + args.windows * work["steps"] + DYN_WARMUP + DYN_ACTIVE + 2
        batches, data_meta = build_batches(work, length=length, rank=rank, device=device, corpus_path=args.corpus)

        if args.serve_queue is None:
            if args.code is None or args.out is None:
                raise ValueError("--code and --out are required when --serve-queue is not set")
            try:
                _run_one_candidate(
                    code_path=args.code,
                    out_dir=args.out,
                    prefix_file=args.prefix_file,
                    dyn_profile_raw=args.dyn_profile_raw,
                    inline_dyn_profile_raw=args.inline_dyn_profile_raw,
                    module_name="_rsi_v3_candidate",
                    cfg_model=cfg_model,
                    initial_weights=initial_weights,
                    work=work,
                    windows=args.windows,
                    batches=batches,
                    data_meta=data_meta,
                    device=device,
                    rank=rank,
                    seed=args.seed,
                )
            except BaseException as exc:
                _write_error(args.out, rank, exc)
                if rank == 0:
                    print(f"[v3] ERROR ({_classify_exception(exc)}): {exc}", flush=True)
                raise
            return

        # Resident queue mode: snapshot global hooks before job 0
        orig_rope = modeling_qwen3.apply_rotary_pos_emb
        orig_attn_keys = set(ALL_ATTENTION_FUNCTIONS.keys())
        probe_cache: dict[str, Any] = {}
        qdir = args.serve_queue
        qdir.mkdir(parents=True, exist_ok=True)
        if rank == 0:
            write(qdir / "ready.json", {"ready": True, "pid": os.getpid()})
            print("[v3:resident] dual-NPU resident harness ready", flush=True)
        dist.barrier()

        for idx in range(256):
            jpath = qdir / f"job{idx}.json"
            deadline = time.monotonic() + 600.0
            while not jpath.is_file():
                if time.monotonic() > deadline:
                    raise TimeoutError("resident harness timed out waiting for controller")
                time.sleep(0.1)
            job = read(jpath)
            if job is None:
                break

            # Restore pristine global module state before every candidate
            modeling_qwen3.apply_rotary_pos_emb = orig_rope
            for extra_k in list(ALL_ATTENTION_FUNCTIONS.keys()):
                if extra_k not in orig_attn_keys:
                    if hasattr(ALL_ATTENTION_FUNCTIONS, "_global_mapping"):
                        ALL_ATTENTION_FUNCTIONS._global_mapping.pop(extra_k, None)
                    if hasattr(ALL_ATTENTION_FUNCTIONS, "_local_mapping"):
                        ALL_ATTENTION_FUNCTIONS._local_mapping.pop(extra_k, None)

            out_dir = Path(job["out"])
            code_path = Path(job["code"])
            prefix_file = Path(job["prefix_file"]) if job.get("prefix_file") else None
            dyn_raw = Path(job["dyn_profile_raw"]) if job.get("dyn_profile_raw") else None
            inline_dyn_raw = Path(job["inline_dyn_profile_raw"]) if job.get("inline_dyn_profile_raw") else None
            job_windows = int(job.get("windows", args.windows))
            mb_scope = job.get("microbench_scope")
            mb_only = bool(job.get("microbench_only", False))
            want_probe = bool(job.get("run_probe", False))

            failed_flag = 0
            fatal_flag = 0
            try:
                # Optional 3-5s micro-bench pre-gate (runs before 8B model load)
                if mb_scope:
                    mb_scope_s = str(mb_scope)
                    if mb_scope_s == "optim":
                        # optim clip_and_step invokes dist.all_reduce -> run lockstep on both ranks
                        dist.barrier()
                        mb_res = run_kernel_microbench(code_path, scope=mb_scope_s, device=device)
                        if rank == 0:
                            out_dir.mkdir(parents=True, exist_ok=True)
                            write(out_dir / "microbench.json", mb_res)
                    else:
                        if rank == 0:
                            mb_res = run_kernel_microbench(code_path, scope=mb_scope_s, device=device)
                            out_dir.mkdir(parents=True, exist_ok=True)
                            write(out_dir / "microbench.json", mb_res)
                    dist.barrier()
                    mb_res = read(out_dir / "microbench.json")
                    if not mb_res.get("ok"):
                        kind_mb = mb_res.get("kind", "microbench_failed")
                        raise RuntimeError(f"microbench ({kind_mb}): {mb_res.get('message', '')}")
                    if mb_only:
                        if rank == 0:
                            write(qdir / f"done{idx}.json", {"ok": True, "fatal": False, "microbench": mb_res})
                        dist.barrier()
                        continue

                # Optional 2-3s 36-layer perturbed-weight probe (catches q_norm/RoPE order & grad bugs)
                if want_probe and dyn_raw is None:
                    probe_res = run_perturbed_weight_probe(
                        code_path,
                        device=device,
                        rank=rank,
                        seed=args.seed,
                        probe_cache=probe_cache,
                        orig_rope=orig_rope,
                        orig_attn_keys=orig_attn_keys,
                    )
                    if rank == 0:
                        out_dir.mkdir(parents=True, exist_ok=True)
                        write(out_dir / "probe.json", probe_res)
                    dist.barrier()

                _run_one_candidate(
                    code_path=code_path,
                    out_dir=out_dir,
                    prefix_file=prefix_file,
                    dyn_profile_raw=dyn_raw,
                    inline_dyn_profile_raw=inline_dyn_raw,
                    module_name=f"_rsi_v3_cand_{idx}",
                    cfg_model=cfg_model,
                    initial_weights=initial_weights,
                    work=work,
                    windows=job_windows,
                    batches=batches,
                    data_meta=data_meta,
                    device=device,
                    rank=rank,
                    seed=args.seed,
                )
            except BaseException as exc:
                kind = _write_error(out_dir, rank, exc)
                failed_flag = 1
                fatal_flag = 1 if _is_fatal_for_resident(exc, kind) else 0
                if rank == 0:
                    print(f"[v3:resident] job{idx} ERROR ({kind}, fatal={fatal_flag}): {exc}", flush=True)
                    if fatal_flag:
                        write(qdir / f"done{idx}.json", {"ok": False, "fatal": True})
                if fatal_flag:
                    break

            # Sync status over CPU Gloo (works cleanly for recoverable Python/Triton/contract errors)
            sync_t = torch.tensor([failed_flag, fatal_flag], dtype=torch.int32)
            dist.all_reduce(sync_t, op=dist.ReduceOp.MAX)
            any_fail, any_fatal = int(sync_t[0].item()), int(sync_t[1].item())
            if rank == 0:
                write(qdir / f"done{idx}.json", {"ok": any_fail == 0, "fatal": any_fatal == 1})
            dist.barrier()
            if any_fatal:
                if rank == 0:
                    print(f"[v3:resident] exiting cleanly after fatal job{idx} for fresh respawn", flush=True)
                break
    finally:
        faulthandler.cancel_dump_traceback_later()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
