"""200-step real-corpus long-horizon convergence alignment verifier on 2x Ascend 950DT.

Compares the runnable baseline vs DeepSeek's holdout-confirmed best L2 config over 200 continuous
training steps on deterministic real-corpus data (seed 8123, batch=2, seq=2048):
- Logs step-1, 10, 20, ..., 200 loss, grad_norm, sustained step_ms, MFU, peak HBM
- Verifies final step-200 layout-isomorphic state fingerprint (param_cosine, param_l2_rel)
- Outputs long_converge.json and long_converge.md
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from ascend.worker import model_config
from evolve import read, write
from rsi_v2.gates import compute_state_fingerprint, cosine_similarity
from rsi_v2.ops_npu import fast_clip_grad_norm, merge_qwen3_gate_up_inplace
from rsi_v2.sol import compute_mfu_and_sol
from rsi_v2.space import (
    NATIVE_V2,
    classify_tier,
    compact_summary,
    compute_loss_v2,
    install_v2,
    optimizer_step_v2,
    validate_v2,
)
from rsi_v2.worker import build_batches, make_workload


def _run_one_arm(
    *,
    label: str,
    prog: dict[str, Any],
    initial_path: Path,
    work: dict[str, Any],
    batches: Any,
    rank: int,
    device: Any,
    total_steps: int,
    log_every: int,
) -> dict[str, Any]:
    import torch
    import torch.distributed as dist
    from transformers import Qwen3ForCausalLM
    from transformers.initialization import no_init_weights
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import DistributedConfig, FSDPPlanConfig, FSDPTurboConfig
    from fsdp_turbo.training.clip_grads import clip_grad_norm
    from fsdp_turbo.utils.random import set_seed

    set_seed(work["seed"], set_deterministic=True)
    cfg_model = model_config(work, large=True)
    with no_init_weights():
        network = Qwen3ForCausalLM(cfg_model)
    initial = torch.load(initial_path, weights_only=True, mmap=True, map_location="cpu")
    network.load_state_dict(initial["weights"], strict=True, assign=True)
    del initial
    if prog.get("fused_gate_up"):
        merge_qwen3_gate_up_inplace(network)
    network = network.train().to(device)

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
    install_v2(model.model, prog)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )

    torch.npu.empty_cache()
    torch.accelerator.reset_peak_memory_stats()
    torch.accelerator.synchronize()
    dist.barrier()

    checkpoints: list[dict[str, Any]] = []
    block_ms: list[float] = []
    steady_ms_all: list[float] = []

    for step in range(1, total_steps + 1):
        t0 = time.perf_counter()
        ids = batches[step - 1]
        x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
        loss = compute_loss_v2(model, x, y, prog)
        loss.backward()
        need_log = (step == 1) or (step % log_every == 0) or (step == total_steps)
        if prog.get("fast_clip"):
            norm = fast_clip_grad_norm(model, 1.0, return_float=need_log)
        else:
            norm = clip_grad_norm(model, 1.0)
        optimizer_step_v2(opt, prog)
        opt.zero_grad(set_to_none=True)
        model.on_step_end()
        torch.accelerator.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        block_ms.append(dt_ms)
        if step > 5:
            steady_ms_all.append(dt_ms)

        if need_log:
            loss_t = loss.detach().float().clone()
            dist.all_reduce(loss_t)
            mean_loss = loss_t.item() / 2.0
            peak_t = torch.tensor(
                [statistics.median(block_ms), torch.accelerator.max_memory_allocated() / (2**30)],
                device=device,
                dtype=torch.float32,
            )
            dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
            med_ms, peak_gib = peak_t.tolist()
            checkpoints.append({
                "step": step,
                "loss": round(mean_loss, 6),
                "grad_norm": round(float(norm), 5),
                "block_median_ms": round(med_ms, 3),
                "peak_gib": round(peak_gib, 3),
            })
            block_ms.clear()
            if rank == 0:
                print(
                    f"[long:{label}] step={step:3d}/{total_steps} loss={mean_loss:.5f} "
                    f"med={med_ms:.2f}ms peak={peak_gib:.2f}GiB",
                    flush=True,
                )

    final_fp = compute_state_fingerprint(model, opt, rank=rank)
    med_t = torch.tensor(
        [statistics.median(steady_ms_all), torch.accelerator.max_memory_allocated() / (2**30)],
        device=device,
        dtype=torch.float32,
    )
    dist.all_reduce(med_t, op=dist.ReduceOp.MAX)
    sustained_ms, max_peak_gib = med_t.tolist()
    global_tokens = 2 * work["batch"] * work["seq"]
    sol = compute_mfu_and_sol(step_ms=sustained_ms, global_tokens_per_step=global_tokens, world_size=2)

    del opt, model, network
    gc.collect()
    torch.npu.empty_cache()
    dist.barrier()

    return {
        "label": label,
        "tier": classify_tier(prog),
        "cfg": compact_summary(prog),
        "program": prog,
        "total_steps": total_steps,
        "sustained_step_ms": round(sustained_ms, 3),
        "sustained_tokens_s": sol["tokens_s"],
        "sustained_mfu_pct": sol["mfu_pct"],
        "peak_gib": round(max_peak_gib, 3),
        "checkpoints": checkpoints,
        "final_fingerprint": final_fp,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    b = report["baseline"]
    c = report["candidate"]
    al = report["alignment"]
    lines = [
        f"# 200-Step Real-Corpus Long-Horizon Convergence Alignment ({report['seed']})",
        "",
        f"- **Baseline**: `{b['cfg']}` → sustained **{b['sustained_step_ms']:.2f} ms/step**, **{b['sustained_tokens_s']:.1f} tok/s**, **{b['sustained_mfu_pct']:.2f}% MFU**, peak **{b['peak_gib']:.2f} GiB**",
        f"- **Candidate**: `{c['cfg']}` → sustained **{c['sustained_step_ms']:.2f} ms/step**, **{c['sustained_tokens_s']:.1f} tok/s**, **{c['sustained_mfu_pct']:.2f}% MFU**, peak **{c['peak_gib']:.2f} GiB**",
        f"- **Sustained Speedup**: **+{al['speedup_pct']:.2f}%** (+{c['sustained_mfu_pct'] - b['sustained_mfu_pct']:.2f} pp MFU over {b['total_steps']} continuous steps)",
        f"- **Step-200 Global Parameter Alignment**: `param_cosine = {al['step_final_param_cosine']:.8f}`, `param_l2_rel = {al['step_final_param_l2_rel']:.3e}`, `exp_avg_cosine = {al['step_final_exp_avg_cosine']:.8f}`",
        f"- **Loss Trajectory Alignment**: mean rel diff = `{al['mean_loss_rel_diff']:.4%}`, max rel diff = `{al['max_loss_rel_diff']:.4%}`, final step loss = `{al['base_final_loss']:.5f}` vs `{al['cand_final_loss']:.5f}`",
        "",
        "| Step | Base Loss | Cand Loss | Rel Diff | Base ms | Cand ms |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for bc, cc in zip(b["checkpoints"], c["checkpoints"], strict=True):
        rel = abs(cc["loss"] - bc["loss"]) / max(abs(bc["loss"]), 1e-12)
        lines.append(
            f"| {bc['step']} | {bc['loss']:.5f} | {cc['loss']:.5f} | {rel:.3%} | "
            f"{bc['block_median_ms']:.2f} | {cc['block_median_ms']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="200-step real-corpus convergence alignment test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--candidate-json", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=8123)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--arm", choices=["both", "baseline", "candidate"], default="both")
    args = parser.parse_args()

    if not os.getenv("NPU_POOL_LEASE") or int(os.environ.get("WORLD_SIZE", "0")) != 2:
        raise RuntimeError("long_converge requires a two-card npu-run lease and torchrun")
    if os.environ.get("RSI_DENSE_ONLY", "1") == "1":
        sys.modules["cann_ops_transformer"] = None

    import torch
    import torch.distributed as dist
    import torch_npu
    from fsdp_turbo.utils.device import set_accelerator_compatible

    set_accelerator_compatible(torch.npu)
    rank = int(os.environ["LOCAL_RANK"])
    torch.accelerator.set_device(rank)
    dist.init_process_group(backend="cpu:gloo,npu:hccl")

    try:
        device = torch.device("npu", rank)
        work = make_workload(batch=args.batch, grad_accum=1, seq=args.seq, seed=args.seed, steps=args.steps, warmup=5, dataset="corpus")
        batches, data_meta = build_batches(work, length=args.steps, rank=rank, device=device, corpus_path=args.corpus)

        base_prog = validate_v2(dict(NATIVE_V2, chunk_ce=512, recompute=18)) if args.batch >= 2 else dict(NATIVE_V2)
        cand_raw = read(args.candidate_json)
        if isinstance(cand_raw, dict) and "program" in cand_raw:
            cand_raw = cand_raw["program"]
        cand_prog = validate_v2(cand_raw)

        base_res = None
        cand_res = None
        if args.arm in ("both", "baseline"):
            base_res = _run_one_arm(
                label="baseline", prog=base_prog, initial_path=args.initial, work=work,
                batches=batches, rank=rank, device=device, total_steps=args.steps, log_every=args.log_every,
            )
            if rank == 0:
                args.out.mkdir(parents=True, exist_ok=True)
                write(args.out / "baseline_arm.json", {"data_meta": data_meta, "result": base_res})
        if args.arm in ("both", "candidate"):
            cand_res = _run_one_arm(
                label="candidate", prog=cand_prog, initial_path=args.initial, work=work,
                batches=batches, rank=rank, device=device, total_steps=args.steps, log_every=args.log_every,
            )
            if rank == 0:
                args.out.mkdir(parents=True, exist_ok=True)
                write(args.out / "candidate_arm.json", {"data_meta": data_meta, "result": cand_res})

        if rank == 0:
            if base_res is None and (args.out / "baseline_arm.json").is_file():
                base_res = read(args.out / "baseline_arm.json")["result"]
            if cand_res is None and (args.out / "candidate_arm.json").is_file():
                cand_res = read(args.out / "candidate_arm.json")["result"]
            if base_res is None or cand_res is None:
                return
            args.out.mkdir(parents=True, exist_ok=True)
            bf = base_res["final_fingerprint"]
            cf = cand_res["final_fingerprint"]
            p_cos = cosine_similarity(bf["global_proj_param"], cf["global_proj_param"])
            m_cos = cosine_similarity(bf["global_proj_exp_avg"], cf["global_proj_exp_avg"])
            p_l2_rel = abs(cf["global_param_l2"] - bf["global_param_l2"]) / max(bf["global_param_l2"], 1e-12)
            loss_rels = [
                abs(c["loss"] - b["loss"]) / max(abs(b["loss"]), 1e-12)
                for b, c in zip(base_res["checkpoints"], cand_res["checkpoints"], strict=True)
            ]
            speedup = 100.0 * (base_res["sustained_step_ms"] / cand_res["sustained_step_ms"] - 1.0)
            report = {
                "seed": args.seed,
                "steps": args.steps,
                "batch": args.batch,
                "seq": args.seq,
                "data_meta": data_meta,
                "baseline": base_res,
                "candidate": cand_res,
                "alignment": {
                    "speedup_pct": round(speedup, 3),
                    "mean_loss_rel_diff": round(sum(loss_rels) / len(loss_rels), 6),
                    "max_loss_rel_diff": round(max(loss_rels), 6),
                    "base_final_loss": base_res["checkpoints"][-1]["loss"],
                    "cand_final_loss": cand_res["checkpoints"][-1]["loss"],
                    "step_final_param_cosine": round(p_cos, 8),
                    "step_final_exp_avg_cosine": round(m_cos, 8),
                    "step_final_param_l2_rel": round(p_l2_rel, 8),
                },
            }
            write(args.out / "long_converge.json", report)
            (args.out / "long_converge.md").write_text(_render_markdown(report), encoding="utf-8")
            print(
                f"LONG_CONVERGE_DONE steps={args.steps} speedup=+{speedup:.2f}% "
                f"mfu={base_res['sustained_mfu_pct']:.2f}%->{cand_res['sustained_mfu_pct']:.2f}% "
                f"pcos={p_cos:.8f} pl2_rel={p_l2_rel:.3e} mean_loss_rel={report['alignment']['mean_loss_rel_diff']:.4%}",
                flush=True,
            )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
