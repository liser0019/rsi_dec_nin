"""Thin CLI entry point for standalone Ascend RSI v3.

All heavy orchestration, prompting, process pooling, ledgering, and verification live in focused
modules (`task_spec.py`, `prompts.py`, `pool.py`, `ledger.py`, `orchestrator.py`, `checkpoint_gate.py`,
`exporter.py`). Re-exports prompt & env helpers for backward compatibility.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from rsi_v3.io_utils import read_json, write_json
from rsi_v3.llm_client import DEFAULT_MODEL
from rsi_v3.orchestrator import RSIv3Orchestrator
from rsi_v3.pool import ResidentHarnessPool, build_harness_env as _build_harness_env, run_holdout_v3
from rsi_v3.prompts import (
    PLATFORM_API_CARD,
    build_code_system_prompt,
    build_platform_api_card,
    extract_code_proposal,
)
from rsi_v3.task_spec import TaskSpec, detect_environment, load_task_spec

CODE_SYSTEM_PROMPT = build_code_system_prompt()

__all__ = [
    "CODE_SYSTEM_PROMPT",
    "PLATFORM_API_CARD",
    "ResidentHarnessPool",
    "_build_harness_env",
    "build_code_system_prompt",
    "build_platform_api_card",
    "extract_code_proposal",
    "run_holdout_v3",
    "run_v3_campaign",
]


def _resolve_spec(args: argparse.Namespace) -> TaskSpec:
    spec = load_task_spec(args.task)
    # Explicit CLI overrides take precedence over task.yaml defaults
    if args.world_size is not None:
        spec.world_size = args.world_size
    if args.batch is not None:
        spec.batch = args.batch
    if args.grad_accum is not None:
        spec.grad_accum = args.grad_accum
    if args.seq is not None:
        spec.seq = args.seq
    if args.seed is not None:
        spec.seed = args.seed
    if args.holdout_seed is not None:
        spec.holdout_seed = args.holdout_seed
    if args.windows is not None:
        spec.windows = args.windows
    if args.steps is not None:
        spec.steps = args.steps
    if args.warmup is not None:
        spec.warmup = args.warmup
    if args.dataset is not None:
        spec.dataset = args.dataset
    return spec


def run_v3_campaign(args: argparse.Namespace) -> dict[str, Any]:
    spec = _resolve_spec(args)
    orch = RSIv3Orchestrator(args, spec)
    return orch.run()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend RSI v3: Standalone Code-Level RSI CLI")
    parser.add_argument("--task", type=Path, default=None, help="Declarative task.yaml / task.json contract")
    parser.add_argument("--doctor", action="store_true", help="Inspect environment & TaskSpec then exit")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed-code", type=Path, default=None)
    parser.add_argument("--initial", type=Path, default=None)
    parser.add_argument("--holdout-initial", type=Path, default=None)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--meta-stages", type=int, default=2)
    parser.add_argument("--max-repairs", type=int, default=1)
    parser.add_argument("--world-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--holdout-seed", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--seq", type=int, default=None)
    parser.add_argument("--windows", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=None)
    parser.add_argument("--dataset", choices=["synthetic", "corpus"], default=None)
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--profile-baseline", action="store_true")
    parser.add_argument("--trace-tmp-dir", type=Path, default=None)
    parser.add_argument("--max-dyn-profiles", type=int, default=2)
    parser.add_argument("--max-wall-minutes", type=float, default=0.0)
    parser.add_argument("--scope", choices=["full", "loss", "optim", "attn", "auto"], default="full")
    parser.add_argument("--microbench", action="store_true")
    parser.add_argument("--max-mb-repairs", type=int, default=3)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--memory-file", type=Path, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted campaign from events.jsonl/campaign_v3.json")
    parser.add_argument("--async-prefetch", action="store_true", help="Overlap background CPU LLM synthesis with NPU eval")
    parser.add_argument("--export-bundle", type=Path, default=None, help="Export standalone delivery bundle (git diff + plugin + unmerge)")
    parser.add_argument("--holdout-only", action="store_true")
    parser.add_argument("--best-code", type=Path, default=None)
    parser.add_argument("--no-dyn-profile", action="store_true")
    parser.add_argument("--model", type=str, default=os.environ.get("RSI_CODE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--no-thinking", action="store_true")
    args = parser.parse_args()
    args.dyn_profile = not args.no_dyn_profile
    args.thinking = bool(args.thinking and not args.no_thinking)

    spec = _resolve_spec(args)
    if args.doctor:
        env = detect_environment()
        import json

        print(json.dumps({"task": spec.to_dict(), "environment": env}, ensure_ascii=False, indent=2))
        return

    if args.out is None:
        parser.error("--out is required unless --doctor is set")
    if args.seed_code is None:
        args.seed_code = Path(spec.seed_code)
    if args.initial is None:
        args.initial = Path(spec.initial_checkpoint)

    if args.holdout_only:
        out_dir = Path(args.out)
        base_code = Path(args.seed_code)
        best_code = Path(args.best_code) if args.best_code else None
        if best_code is None:
            camp = read_json(out_dir / "campaign_v3.json")
            passing = [n for n in camp["nodes"] if n.get("status") in ("baseline", "improved", "passed") and n.get("score") is not None]
            winner = max(passing, key=lambda n: float(n["score"]))
            best_code = out_dir / winner["code_file"]
        confirm = run_holdout_v3(
            out_dir,
            base_code=base_code,
            best_code=best_code,
            initial_holdout=Path(args.holdout_initial or args.initial),
            spec=spec,
            corpus=args.corpus,
            task_path=args.task,
        )
        camp_p = out_dir / "campaign_v3.json"
        if camp_p.is_file():
            camp = read_json(camp_p)
            camp["holdout_confirmation"] = confirm
            write_json(camp_p, camp)
        print(
            f"RSI_V3_HOLDOUT confirmed={confirm['confirmed']} gain=+{confirm['combined_gain_pct']:.2f}% "
            f"mfu={confirm['base_mfu_pct']:.2f}%->{confirm['cand_mfu_pct']:.2f}% "
            f"ms={confirm['base_step_ms']:.2f}->{confirm['cand_step_ms']:.2f}",
            flush=True,
        )
        return

    res = run_v3_campaign(args)
    nodes = res["nodes"]
    passing = [n for n in nodes if n["status"] in ("baseline", "improved", "passed") and n["score"] is not None]
    best = max(passing, key=lambda n: float(n["score"]))
    cost = res.get("cost_accounting") or {}
    print(
        f"RSI_V3_DONE nodes={len(nodes)-1} best={best['id']} score={best['score']:.4f} "
        f"mfu={best['mfu_pct']:.2f}% ms={best['step_ms']:.2f} "
        f"card_h={cost.get('npu_card_hours_total', 0)} overlap_saved_s={cost.get('async_overlap_saved_s', 0)} "
        f"triton={best['ast_meta'].get('triton_kernels', [])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
