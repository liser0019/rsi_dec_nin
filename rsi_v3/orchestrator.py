"""Modular Orchestrator for Ascend RSI v3.

Features:
- Declarative TaskSpec + automatic environment detection + `doctor` cluster-noise calibration
- Crash-safe per-node JSONL event ledger + atomic checkpointing + `--resume` recovery
- Full NPU card-hour + token cost accounting (including failed/repaired trials)
- Optional Async CPU–NPU Prefetch Overlap (`--async-prefetch`) hiding LLM synthesis & AST checks
  behind active NPU candidate evaluation
- Anti-repetition dead-end guard blocking repeated identical probe/verify failures
- Kernel-scoped AST editing + 5s microbench fast self-repair + 36-layer perturbed-weight probe
- Live 5-step dynamic profiler closed-loop + Meta-LLM outer-loop + drift-aware ExperienceMemory
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import random
import re
import time
from pathlib import Path
from typing import Any

from rsi_v3.archive import CodeArchive, CodeNode, code_sha256, compute_unified_diff
from rsi_v3.gates import calibrate_cluster_noise
from rsi_v3.io_utils import read_json, write_json
from rsi_v3.judge import evaluate_code_run
from rsi_v3.ledger import CampaignLedger, load_campaign_checkpoint, save_campaign_checkpoint
from rsi_v3.llm_client import chat_completion
from rsi_v3.memory import ExperienceMemory, platform_bucket_key, workload_bucket_key
from rsi_v3.meta_agent import (
    MetaStrategy,
    compute_stage_telemetry,
    evolve_meta_strategy_llm,
    pareto_judge_meta,
    save_meta_ledger,
)
from rsi_v3.pool import ResidentHarnessPool, run_holdout_v3
from rsi_v3.profiler import DynamicProfilerTrigger, export_and_cleanup_dynamic_trace
from rsi_v3.prompts import (
    build_code_system_prompt,
    build_crossover_prompt,
    build_mutation_prompt,
    build_repair_prompt,
    extract_code_proposal,
)
from rsi_v3.sandbox import splice_scoped_patch, validate_candidate_source
from rsi_v3.sol_metrics import parse_profiler_dir
from rsi_v3.task_spec import TaskSpec, detect_environment


def _err_signature(kind: str, msg: str) -> str:
    s = re.sub(r"-?\d+(?:\.\d+)?", "#", f"{kind}:{msg}".lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s[:96]


class RSIv3Orchestrator:
    """Clean, stateful, crash-recoverable controller for code-level & Triton-Ascend RSI."""

    def __init__(self, args: Any, spec: TaskSpec) -> None:
        self.args = args
        self.spec = spec
        self.out_dir = Path(args.out)
        self.cand_dir = self.out_dir / "candidates"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.cand_dir.mkdir(parents=True, exist_ok=True)

        self.rng = random.Random(spec.seed + 303)
        self.ledger = CampaignLedger(self.out_dir, world_size=spec.world_size)
        self.archive = CodeArchive()
        self.strategy = MetaStrategy(max_repairs=max(1, min(2, args.max_repairs)))
        self.prev_strategy = self.strategy
        self.prev_stage_tel: dict[str, Any] | None = None
        self.dynamic_profiles: list[dict[str, Any]] = []
        self.meta_records: list[dict[str, Any]] = []
        self.doctor_report: dict[str, Any] = {}
        self.env_info: dict[str, Any] = detect_environment()
        self.memory_bank: ExperienceMemory | None = None
        self.memory_prompt_text = ""
        self.p_bucket = ""
        self.w_bucket = ""

        # Anti-repetition dead-end tracker: counts consecutive identical failure signatures
        self._last_fail_sig: str = ""
        self._consec_fail_count: int = 0
        self.banned_patterns: list[str] = []

        self.ev0: dict[str, Any] | None = None
        self.base_ms: float = 0.0
        self.base_mfu: float = 0.0
        self.prefix_file = self.out_dir / "ref_prefix.json"
        self.trace_tmp_root = Path(args.trace_tmp_dir) if args.trace_tmp_dir else (self.out_dir / "_trace_tmp")
        self.dyn_trigger = DynamicProfilerTrigger(
            rel_gain_trigger=0.08,
            mfu_milestones=(40.0, 45.0, 48.0, 50.5, 52.0),
            max_captures=args.max_dyn_profiles,
        )
        self.wall_start = time.monotonic()
        self.wall_budget_s = float(args.max_wall_minutes) * 60.0 if args.max_wall_minutes > 0 else 0.0
        self.start_round = 1
        self.completed_stages = 0

    def _time_exhausted(self, reserve_s: float = 110.0) -> bool:
        return self.wall_budget_s > 0 and (time.monotonic() - self.wall_start) >= (self.wall_budget_s - reserve_s)

    def _round_scope(self, round_idx: int) -> str:
        if self.args.scope != "auto":
            return str(self.args.scope)
        if self.archive.best_node().id == "seed" and self.base_mfu < 42.0:
            return "full"
        cycle = ("loss", "optim", "full")
        return cycle[(round_idx - 1) % len(cycle)]

    def _call_llm(self, messages: list[dict[str, str]], *, temperature: float, thinking: bool) -> tuple[str, dict[str, Any], float]:
        t0 = time.monotonic()
        reply, usage = chat_completion(
            messages,
            model=self.args.model,
            max_tokens=16384 if thinking else 10240,
            temperature=temperature,
            timeout=240,
            disable_thinking=not thinking,
        )
        dt = time.monotonic() - t0
        self.ledger.record_event("llm_call", {"wall_s": round(dt, 3), "tokens": int(usage.get("total_tokens", 0))})
        return reply, usage, dt

    def _build_state_snapshot(self) -> dict[str, Any]:
        best = self.archive.best_node()
        best_mfu = float(best.mfu_pct or self.base_mfu)
        return {
            "version": "rsi-v3-code-evolution-2",
            "task": self.spec.to_dict(),
            "environment": self.env_info,
            "doctor": self.doctor_report,
            "config": {
                "rounds": self.args.rounds,
                "meta_stages": self.args.meta_stages,
                "world_size": self.spec.world_size,
                "batch": self.spec.batch,
                "grad_accum": self.spec.grad_accum,
                "seq": self.spec.seq,
                "dataset": self.spec.dataset,
                "model": self.args.model,
                "thinking": self.args.thinking,
                "scope": self.args.scope,
                "probe": bool(self.args.probe),
                "microbench": bool(self.args.microbench),
                "async_prefetch": bool(getattr(self.args, "async_prefetch", False)),
                "seed_code": str(self.args.seed_code),
                "memory_limit_gib": self.env_info.get("memory_gib", 91.75),
            },
            "cost_accounting": self.ledger.cost_summary(base_mfu_pct=self.base_mfu, best_mfu_pct=best_mfu),
            "strategy_final": self.strategy.to_dict(),
            "meta_evolution": self.meta_records,
            "dynamic_profiles": self.dynamic_profiles,
            "banned_patterns": list(self.banned_patterns),
            "nodes": self.archive.to_list(),
        }

    def _checkpoint(self) -> None:
        save_campaign_checkpoint(self.out_dir, self._build_state_snapshot())

    def _try_resume(self, seed_copy: Path) -> bool:
        if not getattr(self.args, "resume", False):
            return False
        ckpt = load_campaign_checkpoint(self.out_dir)
        base_dir = self.out_dir / "seed"
        if not ckpt or not (base_dir / "rank0.json").is_file():
            return False
        self.ev0 = evaluate_code_run(base_dir, reference=None, world_size=self.spec.world_size, spec=self.spec)
        self.base_ms = self.ev0["metrics"]["step_ms"]
        self.base_mfu = self.ev0["metrics"]["mfu_pct"]
        self.env_info = ckpt.get("environment") or self.env_info
        self.doctor_report = ckpt.get("doctor") or {}
        self.dynamic_profiles = list(ckpt.get("dynamic_profiles") or [])
        self.meta_records = list(ckpt.get("meta_evolution") or [])
        self.banned_patterns = list(ckpt.get("banned_patterns") or [])
        if ckpt.get("strategy_final"):
            self.strategy = MetaStrategy.from_dict(ckpt["strategy_final"])
            self.prev_strategy = self.strategy
        if self.meta_records:
            last_m = self.meta_records[-1]
            if isinstance(last_m.get("telemetry"), dict):
                self.prev_stage_tel = last_m["telemetry"]
            if isinstance(last_m.get("strategy"), dict):
                self.prev_strategy = MetaStrategy.from_dict(last_m["strategy"])
        self.archive = CodeArchive.from_list(ckpt["nodes"])
        self.ledger.load_existing()

        # Determine next uncompleted round index from existing `rXX` node IDs
        max_r = 0
        for n in self.archive.nodes:
            m = re.match(r"^r(\d+)$", n.id)
            if m:
                max_r = max(max_r, int(m.group(1)))
        self.start_round = max_r + 1
        self.completed_stages = len(self.meta_records)
        if not self.prefix_file.is_file():
            write_json(self.prefix_file, [r for r in self.ev0["rows"] if r["step"] <= 3])
        if not seed_copy.is_file():
            seed_copy.write_text(Path(self.args.seed_code).read_text(encoding="utf-8"), encoding="utf-8")
        print(
            f"[v3:resume] restored {len(self.archive.nodes)} nodes, best={self.archive.best_node().id} "
            f"({self.archive.best_node().mfu_pct}% MFU), resuming at round {self.start_round}/{self.args.rounds}",
            flush=True,
        )
        self.ledger.record_event("campaign_resumed", {"start_round": self.start_round, "restored_nodes": len(self.archive.nodes)})
        return True

    def _init_baseline_and_doctor(self, pool: ResidentHarnessPool, seed_copy: Path) -> None:
        seed_src = Path(self.args.seed_code).read_text(encoding="utf-8")
        seed_ast = validate_candidate_source(seed_src)
        seed_copy.write_text(seed_src, encoding="utf-8")

        base_dir = self.out_dir / "seed"
        inline_base_raw = (
            (self.trace_tmp_root / "dyn_seed")
            if (self.args.profile_baseline and not self.args.profile_dir)
            else None
        )
        print(f"[v3] evaluating baseline seed: {self.args.seed_code} (inline_profile={inline_base_raw is not None})", flush=True)
        rc, dt, tail, err = pool.run_job(
            code_path=seed_copy,
            out_dir=base_dir,
            inline_dyn_profile_raw=inline_base_raw,
            timeout_s=480,
        )
        if rc != 0:
            raise RuntimeError(f"baseline seed failed ({err}): {tail[-800:]}")
        self.ev0 = evaluate_code_run(base_dir, reference=None, world_size=self.spec.world_size, spec=self.spec)
        self.base_ms = self.ev0["metrics"]["step_ms"]
        self.base_mfu = self.ev0["metrics"]["mfu_pct"]
        write_json(self.prefix_file, [r for r in self.ev0["rows"] if r["step"] <= 3])

        # Auto-detect full runtime environment using real NPU device properties from worker
        self.env_info = detect_environment(
            device_hint=str(self.ev0["info"].get("device", "")),
            torch_hint=str(self.ev0["info"].get("torch", "")),
            cube_cores=int(self.ev0["info"].get("cube_cores") or 32),
            memory_bytes=int(self.ev0["info"].get("memory_bytes") or 0),
        )

        # Doctor: calibrate cluster step-time noise from baseline steady window samples
        all_base_samples = [s for w in self.ev0["times"] for s in w.get("step_ms", [])]
        noise = calibrate_cluster_noise(all_base_samples)
        self.doctor_report = {
            "environment": self.env_info,
            "baseline_noise": noise,
            "adaptive_gain_floor_pct": noise["adaptive_gain_floor_pct"],
            "nparams": self.ev0["info"]["nparams"],
            "shard_size": self.ev0["info"]["shard_size"],
            "baseline_peak_gib": self.ev0["metrics"]["peak_gib"],
            "baseline_reserved_gib": self.ev0["metrics"]["reserved_gib"],
            "headroom_gib": round(self.env_info["memory_gib"] - self.ev0["metrics"]["reserved_gib"], 2),
        }
        print(
            f"[v3:doctor] device={self.env_info['device']} cann={self.env_info['cann']} "
            f"noise_cv={noise['cv_pct']:.3f}% adaptive_gain_floor=+{noise['adaptive_gain_floor_pct']:.2f}% "
            f"headroom={self.doctor_report['headroom_gib']:.2f}GiB",
            flush=True,
        )

        self.archive.add(
            CodeNode(
                id="seed",
                parent_ids=[],
                op_type="seed",
                stage=0,
                code_file="candidates/seed.py",
                code_sha256=code_sha256(seed_src),
                rationale=f"Immutable baseline seed ({Path(self.args.seed_code).name})",
                diff_vs_parent="",
                ast_meta=seed_ast,
                status="baseline",
                score=1.0,
                step_ms=self.base_ms,
                p95_ms=self.ev0["metrics"]["p95_ms"],
                tokens_s=self.ev0["metrics"]["tokens_s"],
                mfu_pct=self.base_mfu,
                peak_gib=self.ev0["metrics"]["peak_gib"],
                reserved_gib=self.ev0["metrics"]["reserved_gib"],
                stage_ms=self.ev0["metrics"]["stage_ms"],
                eval_wall_s=round(dt, 2),
            )
        )
        self.ledger.record_event("node_eval", {
            "node_id": "seed", "op_type": "seed", "status": "baseline",
            "eval_wall_s": round(dt, 2), "mfu_pct": self.base_mfu, "step_ms": self.base_ms, "tokens_used": 0,
        })
        print(f"[v3] baseline PASS ({dt:.1f}s): ms={self.base_ms:.2f} mfu={self.base_mfu:.2f}% peak={self.ev0['metrics']['peak_gib']:.2f}GiB", flush=True)

        # Initial bottleneck profile (inline or external)
        if self.args.profile_dir and Path(self.args.profile_dir).is_dir():
            p0 = parse_profiler_dir(Path(self.args.profile_dir), top_k_ops=10, world_size=self.spec.world_size)
            p0["captured_at_round"] = "seed"
            p0["captured_mfu_pct"] = round(self.base_mfu, 2)
            self.dynamic_profiles.append(p0)
        elif inline_base_raw is not None:
            t_p0 = time.monotonic()
            try:
                p0 = export_and_cleanup_dynamic_trace(
                    inline_base_raw, self.out_dir / "dyn_profile_seed", world_size=self.spec.world_size, keep_raw=False
                )
                p0["captured_at_round"] = "seed"
                p0["captured_score"] = 1.0
                p0["captured_mfu_pct"] = round(self.base_mfu, 3)
                p0["trigger_reason"] = "baseline_seed_profile"
                write_json(self.out_dir / "dyn_profile_seed" / "dyn_summary.json", p0)
                self.dynamic_profiles.append(p0)
                self.ledger.record_event("dyn_profile", {"round": "seed", "wall_s": round(time.monotonic() - t_p0, 2)})
                print(
                    f"[v3:dyn-profile] baseline trace ready: shares={p0['wall_shares_pct']} "
                    f"top3={[o['op'] for o in p0['top_ops_ms'][:3]]}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[v3:dyn-profile] baseline trace parse warning: {exc}", flush=True)
        self._checkpoint()

    def _init_memory(self) -> None:
        if not self.args.memory_file:
            return
        self.memory_bank = ExperienceMemory(Path(self.args.memory_file))
        self.p_bucket = platform_bucket_key(
            device=str(self.env_info.get("device", "Ascend950DT")),
            cann=str(self.env_info.get("cann", "unknown")),
            torch_ver=str(self.env_info.get("torch", "2.10")),
        )
        self.w_bucket = workload_bucket_key(
            device=str(self.env_info.get("device", "Ascend950DT")),
            cann=str(self.env_info.get("cann", "unknown")),
            model=self.spec.model_name,
            batch=self.spec.batch,
            grad_accum=self.spec.grad_accum,
            seq=self.spec.seq,
        )
        drift_info = self.memory_bank.check_drift(self.p_bucket, current_env_fp=str(self.env_info.get("env_fingerprint", "")))
        if drift_info.get("drifted"):
            print(f"[v3:memory] DRIFT DETECTED on {self.p_bucket}: {drift_info}", flush=True)
            self.ledger.record_event("memory_drift", drift_info)

        q = self.memory_bank.query(self.p_bucket, self.w_bucket)
        self.memory_prompt_text = q["prompt_text"]
        ws_hit = q.get("workload_bucket")
        if ws_hit and ws_hit.get("strategy") and not self.meta_records and not getattr(self.args, "resume", False):
            st_raw = ws_hit["strategy"]
            if st_raw.get("playbook"):
                self.strategy = MetaStrategy(
                    version=0,
                    crossover_prob=float(st_raw.get("crossover_prob", self.strategy.crossover_prob)),
                    max_repairs=max(1, min(2, int(st_raw.get("max_repairs", self.strategy.max_repairs)))),
                    temperature=float(st_raw.get("temperature", self.strategy.temperature)),
                    playbook=str(st_raw["playbook"]),
                    diagnosis=f"warm_from_same_bucket({ws_hit.get('source', 'memory')})",
                )
                self.prev_strategy = self.strategy
        print(
            f"[v3:memory] loaded platform_lessons={len(q['platform_lessons'])} "
            f"same_workload_hit={q['same_workload_hit']} bucket={self.w_bucket}",
            flush=True,
        )

    def _synthesize_candidate(
        self,
        *,
        round_idx: int,
        r_scope: str,
        parent: CodeNode,
        parent_code: str,
        op_type: str,
        crossover_pair: tuple[CodeNode, str, CodeNode, str] | None = None,
    ) -> dict[str, Any] | None:
        """Synthesize + AST-check a single candidate (safe to run on a background CPU thread!)."""
        noise_floor = float(self.doctor_report.get("adaptive_gain_floor_pct", 0.15))
        sys_prompt = build_code_system_prompt(
            spec=self.spec, env_info=self.env_info, scope=r_scope,
        )
        if crossover_pair is not None:
            p1, c1, p2, c2 = crossover_pair
            user_prompt = build_crossover_prompt(
                archive=self.archive, p1=p1, code1=c1, p2=p2, code2=c2,
                strategy=self.strategy, dyn_profiles=self.dynamic_profiles,
                round_idx=round_idx, total_rounds=self.args.rounds,
                memory_text=self.memory_prompt_text, banned_patterns=self.banned_patterns,
            )
            parent_ids = [p1.id, p2.id]
            base_parent_code = c1
        else:
            user_prompt = build_mutation_prompt(
                archive=self.archive, parent=parent, parent_code=parent_code,
                strategy=self.strategy, dyn_profiles=self.dynamic_profiles,
                round_idx=round_idx, total_rounds=self.args.rounds, scope=r_scope,
                memory_text=self.memory_prompt_text, banned_patterns=self.banned_patterns,
                noise_floor_pct=noise_floor,
            )
            parent_ids = [parent.id]
            base_parent_code = parent_code

        for attempt in range(2):
            try:
                reply, usage, llm_dt = self._call_llm(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}],
                    temperature=min(0.6, self.strategy.temperature + 0.1 * attempt),
                    thinking=self.args.thinking,
                )
                rationale, raw_code = extract_code_proposal(reply)
                if r_scope != "full":
                    full_code = splice_scoped_patch(base_parent_code, raw_code, scope=r_scope)
                else:
                    full_code = raw_code
                sha = code_sha256(full_code)
                if self.archive.has_sha(sha):
                    user_prompt += "\n\n注意：刚才生成的代码与已有历史节点完全重复，请换一种新的底层实现方向。"
                    continue
                return {
                    "rationale": rationale,
                    "raw_code": raw_code,
                    "full_code": full_code,
                    "tokens_used": int(usage.get("total_tokens", 0)),
                    "llm_dt": llm_dt,
                    "parent_ids": parent_ids,
                    "base_parent_code": base_parent_code,
                    "op_type": op_type,
                    "scope": r_scope,
                }
            except Exception as exc:
                print(f"[v3] r{round_idx:02d} LLM/splice error (try {attempt + 1}): {exc}", flush=True)
        return None

    def _record_failure_pattern(self, kind: str, msg: str) -> None:
        sig = _err_signature(kind, msg)
        if sig == self._last_fail_sig:
            self._consec_fail_count += 1
        else:
            self._last_fail_sig = sig
            self._consec_fail_count = 1
        if self._consec_fail_count >= 2:
            desc = f"{kind}: {msg[:120]}"
            if desc not in self.banned_patterns:
                self.banned_patterns.append(desc)
                print(f"[v3:guard] dead-end ban activated after {self._consec_fail_count}x repeats: {desc}", flush=True)

    def _reset_failure_streak(self) -> None:
        self._last_fail_sig = ""
        self._consec_fail_count = 0

    def _eval_and_record(
        self,
        *,
        pool: ResidentHarnessPool,
        node_id: str,
        parent_ids: list[str],
        op_type: str,
        stage: int,
        code_text: str,
        parent_code: str,
        rationale: str,
        tokens_used: int,
        microbench_scope: str | None = None,
        microbench_only: bool = False,
    ) -> tuple[CodeNode, str]:
        assert self.ev0 is not None
        code_path = self.cand_dir / f"{node_id}.py"
        code_path.write_text(code_text, encoding="utf-8")
        diff_txt = compute_unified_diff(parent_code, code_text, f"{parent_ids[0]}.py", f"{node_id}.py")
        sha = code_sha256(code_text)

        try:
            ast_meta = validate_candidate_source(code_text)
        except Exception as exc:
            node = CodeNode(
                id=node_id, parent_ids=parent_ids, op_type=op_type, stage=stage,
                code_file=f"candidates/{node_id}.py", code_sha256=sha,
                rationale=rationale, diff_vs_parent=diff_txt, ast_meta={},
                status="sandbox_rejected", error={"kind": "sandbox_rejected", "message": str(exc)},
                tokens_used=tokens_used,
            )
            self.archive.add(node)
            self.ledger.record_event("node_eval", {
                "node_id": node_id, "op_type": op_type, "status": "sandbox_rejected",
                "eval_wall_s": 0.0, "tokens_used": tokens_used,
            })
            self._checkpoint()
            print(f"[v3] {node_id} SANDBOX_REJECTED: {exc}", flush=True)
            return node, str(exc)

        run_dir = self.out_dir / node_id
        rc, dt, tail, err = pool.run_job(
            code_path=code_path,
            out_dir=run_dir,
            prefix_file=self.prefix_file,
            microbench_scope=microbench_scope,
            microbench_only=microbench_only,
            run_probe=bool(self.args.probe and not microbench_only),
            timeout_s=360,
        )
        if rc != 0:
            ekind = (err or {}).get("kind", "runtime_error")
            emsg = (err or {}).get("message", tail[-400:])
            etb = (err or {}).get("traceback", tail[-1600:])
            node = CodeNode(
                id=node_id, parent_ids=parent_ids, op_type=op_type, stage=stage,
                code_file=f"candidates/{node_id}.py", code_sha256=sha,
                rationale=rationale, diff_vs_parent=diff_txt, ast_meta=ast_meta,
                status=ekind, error=err or {"kind": ekind, "message": emsg},
                tokens_used=tokens_used, eval_wall_s=round(dt, 2),
            )
            self.archive.add(node)
            self.ledger.record_event("node_eval", {
                "node_id": node_id, "op_type": op_type, "status": ekind,
                "eval_wall_s": round(dt, 2), "tokens_used": tokens_used,
            })
            self._record_failure_pattern(ekind, emsg)
            self._checkpoint()
            print(f"[v3] {node_id} EXEC_FAIL ({ekind}, {dt:.1f}s): {emsg[:160]}", flush=True)
            return node, etb

        vpath = run_dir / "verdict.json"
        if vpath.is_file() and read_json(vpath).get("stop"):
            reason = read_json(vpath).get("reason", "step-3 early gate failed")
            node = CodeNode(
                id=node_id, parent_ids=parent_ids, op_type=op_type, stage=stage,
                code_file=f"candidates/{node_id}.py", code_sha256=sha,
                rationale=rationale, diff_vs_parent=diff_txt, ast_meta=ast_meta,
                status="verify_failed", error={"kind": "verify_failed", "message": reason},
                tokens_used=tokens_used, eval_wall_s=round(dt, 2),
            )
            self.archive.add(node)
            self.ledger.record_event("node_eval", {
                "node_id": node_id, "op_type": op_type, "status": "verify_failed",
                "eval_wall_s": round(dt, 2), "tokens_used": tokens_used,
            })
            self._record_failure_pattern("verify_failed", reason)
            self._checkpoint()
            print(f"[v3] {node_id} EARLY_GATE_FAIL ({dt:.1f}s): {reason[:160]}", flush=True)
            return node, reason

        try:
            ev = evaluate_code_run(run_dir, reference=self.ev0, world_size=self.spec.world_size, spec=self.spec)
        except Exception as exc:
            node = CodeNode(
                id=node_id, parent_ids=parent_ids, op_type=op_type, stage=stage,
                code_file=f"candidates/{node_id}.py", code_sha256=sha,
                rationale=rationale, diff_vs_parent=diff_txt, ast_meta=ast_meta,
                status="verify_failed", error={"kind": "verify_failed", "message": str(exc)},
                tokens_used=tokens_used, eval_wall_s=round(dt, 2),
            )
            self.archive.add(node)
            self.ledger.record_event("node_eval", {
                "node_id": node_id, "op_type": op_type, "status": "verify_failed",
                "eval_wall_s": round(dt, 2), "tokens_used": tokens_used,
            })
            self._record_failure_pattern("verify_failed", str(exc))
            self._checkpoint()
            print(f"[v3] {node_id} VERIFY_FAIL ({dt:.1f}s): {exc}", flush=True)
            return node, str(exc)

        m = ev["metrics"]
        score = self.base_ms / m["step_ms"]
        prev_best_score = self.archive.best_node().score or 1.0
        noise_floor_ratio = 1.0 + float(self.doctor_report.get("adaptive_gain_floor_pct", 0.15)) / 100.0
        p95_ok = m["p95_ms"] <= self.ev0["metrics"]["p95_ms"] * 1.15
        if not p95_ok:
            status = "p95_warn"
        elif score >= prev_best_score * noise_floor_ratio:
            status = "improved"
        else:
            status = "passed"

        node = CodeNode(
            id=node_id, parent_ids=parent_ids, op_type=op_type, stage=stage,
            code_file=f"candidates/{node_id}.py", code_sha256=sha,
            rationale=rationale, diff_vs_parent=diff_txt, ast_meta=ast_meta,
            status=status, score=round(score, 5), step_ms=m["step_ms"], p95_ms=m["p95_ms"],
            tokens_s=m["tokens_s"], mfu_pct=m["mfu_pct"], peak_gib=m["peak_gib"],
            reserved_gib=m["reserved_gib"], stage_ms=m["stage_ms"],
            verdicts=ev["verdicts"], tokens_used=tokens_used, eval_wall_s=round(dt, 2),
        )
        self.archive.add(node)
        self.ledger.record_event("node_eval", {
            "node_id": node_id, "op_type": op_type, "status": status,
            "eval_wall_s": round(dt, 2), "mfu_pct": m["mfu_pct"], "step_ms": m["step_ms"],
            "tokens_used": tokens_used,
        })
        if status in ("improved", "passed"):
            self._reset_failure_streak()
        self._checkpoint()
        pcos = ev["verdicts"].get("final_state", {}).get("param_cosine", 0.0)
        print(
            f"[v3] {node_id} {status.upper()} ({dt:.1f}s) ms={m['step_ms']:.2f} mfu={m['mfu_pct']:.2f}% "
            f"peak={m['peak_gib']:.2f}/{m['reserved_gib']:.2f}GiB pcos={pcos:.8f} "
            f"triton={ast_meta.get('triton_kernels', [])} | {rationale[:80]}",
            flush=True,
        )
        return node, ""

    def _run_microbench_pregate(
        self,
        *,
        pool: ResidentHarnessPool,
        round_idx: int,
        r_scope: str,
        raw_code: str,
        full_code: str,
        rationale: str,
        tokens_used: int,
        base_parent_code: str,
    ) -> tuple[bool, str, str, int, str, str]:
        """Run 1–5s microbench pre-gate with fast in-gate self-repairs before full 8B eval."""
        cur_raw, cur_full, cur_rat, cur_tok = raw_code, full_code, rationale, tokens_used
        max_mb = max(0, int(self.args.max_mb_repairs))
        sys_prompt = build_code_system_prompt(spec=self.spec, env_info=self.env_info, scope=r_scope)
        for mb_try in range(max_mb + 1):
            mb_code_p = self.cand_dir / f"_mb_r{round_idx:02d}_t{mb_try}.py"
            mb_code_p.write_text(cur_full, encoding="utf-8")
            mb_dir = self.out_dir / f"_mb_r{round_idx:02d}_t{mb_try}"
            try:
                validate_candidate_source(cur_full)
            except Exception as exc:
                mb_err = f"sandbox_rejected: {exc}"
                mb_rc, mb_dt = 1, 0.0
            else:
                mb_rc, mb_dt, mb_tail, mb_e = pool.run_job(
                    code_path=mb_code_p,
                    out_dir=mb_dir,
                    microbench_scope=r_scope,
                    microbench_only=True,
                    timeout_s=120,
                )
                mb_err = (mb_e or {}).get("message", mb_tail[-500:])
            if mb_rc == 0:
                mb_json = read_json(mb_dir / "microbench.json") if (mb_dir / "microbench.json").is_file() else {}
                print(f"[v3:microbench] r{round_idx:02d} ({r_scope}, try {mb_try}) PASS ({mb_dt:.1f}s): {mb_json}", flush=True)
                return True, cur_full, cur_rat, cur_tok, "", ""
            print(f"[v3:microbench] r{round_idx:02d} ({r_scope}, try {mb_try}) FAIL ({mb_dt:.1f}s): {mb_err[:180]}", flush=True)
            if mb_try >= max_mb or self._time_exhausted():
                return False, cur_full, cur_rat, cur_tok, "microbench_failed", mb_err
            rep_prompt = build_repair_prompt(
                failed_code=cur_raw, rationale=cur_rat,
                error_kind="microbench_failed", error_msg=mb_err,
                traceback_tail=mb_err, scope=r_scope, attempt=mb_try + 1,
            )
            try:
                rep_reply, rep_usage, _ = self._call_llm(
                    [{"role": "system", "content": sys_prompt}, {"role": "user", "content": rep_prompt}],
                    temperature=0.2, thinking=self.args.thinking,
                )
                cur_rat, cur_raw = extract_code_proposal(rep_reply)
                cur_full = splice_scoped_patch(base_parent_code, cur_raw, scope=r_scope)
                cur_tok += int(rep_usage.get("total_tokens", 0))
            except Exception as exc:
                print(f"[v3:microbench] r{round_idx:02d} repair error: {exc}", flush=True)
                return False, cur_full, cur_rat, cur_tok, "microbench_failed", f"{mb_err}; repair_exc={exc}"
        return False, cur_full, cur_rat, cur_tok, "microbench_failed", "exhausted microbench retries"

    def _maybe_capture_dynamic_profile(self, pool: ResidentHarnessPool, node: CodeNode) -> None:
        if not self.args.dyn_profile or node.status != "improved":
            return
        should_cap, cap_reason = self.dyn_trigger.should_capture(
            score=float(node.score or 1.0), mfu_pct=float(node.mfu_pct or 0.0),
        )
        if not should_cap:
            return
        print(f"[v3:dyn-profile] triggered at {node.id} ({cap_reason}, mfu={node.mfu_pct}%)", flush=True)
        raw_dir = self.trace_tmp_root / f"dyn_{node.id}"
        t0 = time.monotonic()
        rc_p, _, tail_p, _ = pool.run_job(
            code_path=self.out_dir / node.code_file,
            out_dir=self.out_dir / f"_prof_{node.id}",
            dyn_profile_raw=raw_dir,
            timeout_s=300,
        )
        if rc_p == 0:
            try:
                parsed = export_and_cleanup_dynamic_trace(
                    raw_dir, self.out_dir / f"dyn_profile_{node.id}",
                    world_size=self.spec.world_size, keep_raw=False,
                )
                prev_p = self.dynamic_profiles[-1] if self.dynamic_profiles else None
                enriched = self.dyn_trigger.record_capture(
                    round_id=node.id, score=float(node.score or 1.0),
                    mfu_pct=float(node.mfu_pct or 0.0), summary=parsed, prev_summary=prev_p,
                )
                enriched["trigger_reason"] = cap_reason
                write_json(self.out_dir / f"dyn_profile_{node.id}" / "dyn_summary.json", enriched)
                self.dynamic_profiles.append(enriched)
                node.dyn_profiled = True
                self.ledger.record_event("dyn_profile", {"round": node.id, "wall_s": round(time.monotonic() - t0, 2)})
                self._checkpoint()
                print(
                    f"[v3:dyn-profile] refreshed at {node.id}: shares={enriched['wall_shares_pct']} "
                    f"top3={[o['op'] for o in enriched['top_ops_ms'][:3]]}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[v3:dyn-profile] parse warning at {node.id}: {exc}", flush=True)
        else:
            print(f"[v3:dyn-profile] capture failed at {node.id}: {tail_p[-300:]}", flush=True)

    def _run_meta_stage_boundary(self, stage_idx: int, stage_nodes: list[CodeNode]) -> None:
        stage_tel = compute_stage_telemetry([n.to_dict() for n in stage_nodes], self.base_mfu)
        meta_entry: dict[str, Any] = {
            "stage": stage_idx,
            "strategy": self.strategy.to_dict(),
            "telemetry": stage_tel,
        }
        if self.prev_stage_tel is not None:
            keep, decision = pareto_judge_meta(self.prev_strategy, self.strategy, self.prev_stage_tel, stage_tel)
            meta_entry["pareto_decision"] = decision
            if not keep:
                print(f"[v3:meta] stage={stage_idx} {decision} -> reverting to v{self.prev_strategy.version}", flush=True)
                self.strategy = self.prev_strategy
            else:
                print(f"[v3:meta] stage={stage_idx} {decision}", flush=True)

        if stage_idx < self.args.meta_stages - 1 and not self._time_exhausted():
            self.prev_strategy = self.strategy
            self.prev_stage_tel = stage_tel
            lb = self.archive.leaderboard(4)
            fails = [
                {"id": n.id, "status": n.status, "error": n.error, "rationale": n.rationale[:160]}
                for n in stage_nodes if n.status not in ("baseline", "improved", "passed")
            ]
            try:
                next_strat, meta_info = evolve_meta_strategy_llm(
                    self.strategy,
                    stage_telemetry=stage_tel,
                    leaderboard=lb,
                    failure_lessons=fails,
                    profiler_summary=self.dynamic_profiles[-1] if self.dynamic_profiles else None,
                    llm_call=lambda msgs: self._call_llm(msgs, temperature=0.25, thinking=False)[:2],
                )
                meta_entry["next_strategy"] = next_strat.to_dict()
                meta_entry["meta_usage"] = meta_info.get("usage", {})
                self.strategy = next_strat
                print(
                    f"[v3:meta] stage={stage_idx} LLM evolved v{self.prev_strategy.version}->v{self.strategy.version}: "
                    f"{self.strategy.diagnosis[:120]}",
                    flush=True,
                )
            except Exception as exc:
                meta_entry["meta_error"] = str(exc)
                print(f"[v3:meta] meta-evolution skipped: {exc}", flush=True)

        self.meta_records.append(meta_entry)
        save_meta_ledger(self.out_dir / "meta_ledger.jsonl", meta_entry)
        self._checkpoint()

    def run(self) -> dict[str, Any]:
        seed_copy = self.cand_dir / "seed.py"
        resumed = self._try_resume(seed_copy)

        pool = ResidentHarnessPool(
            work_root=self.out_dir / "_pool",
            initial=Path(self.args.initial),
            spec=self.spec,
            corpus=self.args.corpus,
            task_path=getattr(self.args, "task", None),
        )
        bg_exec = concurrent.futures.ThreadPoolExecutor(max_workers=1) if getattr(self.args, "async_prefetch", False) else None
        prefetch_future: concurrent.futures.Future[dict[str, Any] | None] | None = None
        prefetch_started_at = 0.0
        prefetch_for_round = -1

        try:
            if not resumed:
                self._init_baseline_and_doctor(pool, seed_copy)
            self._init_memory()

            stage_size = max(1, (self.args.rounds + self.args.meta_stages - 1) // self.args.meta_stages)
            stage_nodes: list[CodeNode] = []

            def _submit_prefetch(next_round: int) -> None:
                nonlocal prefetch_future, prefetch_started_at, prefetch_for_round
                if bg_exec is None or next_round > self.args.rounds or self._time_exhausted():
                    return
                next_scope = self._round_scope(next_round)
                p = self.archive.sample_parent(self.rng)
                p_code = (self.out_dir / p.code_file).read_text(encoding="utf-8")
                op_t = f"scoped_{next_scope}" if next_scope != "full" else "mutate"
                prefetch_started_at = time.monotonic()
                prefetch_for_round = next_round
                prefetch_future = bg_exec.submit(
                    self._synthesize_candidate,
                    round_idx=next_round,
                    r_scope=next_scope,
                    parent=p,
                    parent_code=p_code,
                    op_type=op_t,
                    crossover_pair=None,
                )

            for round_idx in range(self.start_round, self.args.rounds + 1):
                if self._time_exhausted():
                    print(f"[v3] wall budget reached before round {round_idx}; finishing cleanly", flush=True)
                    break

                stage_idx = min(self.args.meta_stages - 1, (round_idx - 1) // stage_size)
                r_scope = self._round_scope(round_idx)
                proposal: dict[str, Any] | None = None

                # Consume prefetched CPU candidate if ready for this round (RedRSI-Serve/RL async overlap!)
                if prefetch_future is not None and prefetch_for_round == round_idx:
                    t_wait0 = time.monotonic()
                    try:
                        proposal = prefetch_future.result(timeout=180)
                    except Exception as exc:
                        print(f"[v3:async] prefetch failed for r{round_idx:02d}: {exc}", flush=True)
                        proposal = None
                    wait_s = time.monotonic() - t_wait0
                    if proposal is not None:
                        saved = max(0.0, float(proposal.get("llm_dt", 0.0)) - wait_s)
                        self.ledger.record_event("async_overlap", {"round": round_idx, "saved_s": round(saved, 2)})
                        print(f"[v3:async] r{round_idx:02d} consumed prefetched candidate (saved {saved:.1f}s NPU idle)", flush=True)
                    prefetch_future = None
                    prefetch_for_round = -1

                if proposal is None:
                    use_xover = (
                        r_scope == "full"
                        and len(self.archive.valid_nodes()) >= 2
                        and self.rng.random() < self.strategy.crossover_prob
                    )
                    if use_xover:
                        p1, p2 = self.archive.sample_crossover_pair(self.rng)
                        c1 = (self.out_dir / p1.code_file).read_text(encoding="utf-8")
                        c2 = (self.out_dir / p2.code_file).read_text(encoding="utf-8")
                        proposal = self._synthesize_candidate(
                            round_idx=round_idx, r_scope=r_scope, parent=p1, parent_code=c1,
                            op_type="crossover", crossover_pair=(p1, c1, p2, c2),
                        )
                    else:
                        parent = self.archive.sample_parent(self.rng)
                        parent_code = (self.out_dir / parent.code_file).read_text(encoding="utf-8")
                        op_t = f"scoped_{r_scope}" if r_scope != "full" else "mutate"
                        proposal = self._synthesize_candidate(
                            round_idx=round_idx, r_scope=r_scope, parent=parent, parent_code=parent_code,
                            op_type=op_t,
                        )

                if proposal is None:
                    print(f"[v3] r{round_idx:02d} skipped: unable to synthesize unique parseable code", flush=True)
                    continue

                rationale = proposal["rationale"]
                raw_code = proposal["raw_code"]
                full_code = proposal["full_code"]
                tokens_used = proposal["tokens_used"]
                parent_ids = proposal["parent_ids"]
                base_parent_code = proposal["base_parent_code"]
                op_type = proposal["op_type"]

                # Optional 5s microbench pre-gate
                if self.args.microbench and r_scope in ("loss", "optim"):
                    mb_ok, full_code, rationale, tokens_used, mb_kind, mb_msg = self._run_microbench_pregate(
                        pool=pool, round_idx=round_idx, r_scope=r_scope,
                        raw_code=raw_code, full_code=full_code, rationale=rationale,
                        tokens_used=tokens_used, base_parent_code=base_parent_code,
                    )
                    if not mb_ok:
                        node_id = f"r{round_idx:02d}"
                        cp = self.cand_dir / f"{node_id}.py"
                        cp.write_text(full_code, encoding="utf-8")
                        try:
                            am = validate_candidate_source(full_code)
                        except Exception:
                            am = {}
                        mb_node = CodeNode(
                            id=node_id, parent_ids=parent_ids, op_type=op_type, stage=stage_idx,
                            code_file=f"candidates/{node_id}.py", code_sha256=code_sha256(full_code),
                            rationale=rationale,
                            diff_vs_parent=compute_unified_diff(base_parent_code, full_code, f"{parent_ids[0]}.py", f"{node_id}.py"),
                            ast_meta=am, status=mb_kind, error={"kind": mb_kind, "message": mb_msg[:600]},
                            tokens_used=tokens_used,
                        )
                        self.archive.add(mb_node)
                        stage_nodes.append(mb_node)
                        self.ledger.record_event("node_eval", {
                            "node_id": node_id, "op_type": op_type, "status": mb_kind,
                            "eval_wall_s": 0.0, "tokens_used": tokens_used,
                        })
                        self._record_failure_pattern(mb_kind, mb_msg)
                        self._checkpoint()
                        continue

                # Overlap CPU synthesis of round_idx + 1 while NPU evaluates round_idx!
                if bg_exec is not None and prefetch_future is None and (round_idx % stage_size != 0):
                    _submit_prefetch(round_idx + 1)

                node_id = f"r{round_idx:02d}"
                node, err_tb = self._eval_and_record(
                    pool=pool, node_id=node_id, parent_ids=parent_ids, op_type=op_type, stage=stage_idx,
                    code_text=full_code, parent_code=base_parent_code, rationale=rationale, tokens_used=tokens_used,
                )
                stage_nodes.append(node)

                # Execution-feedback self-repair loop
                cur_node, cur_full, cur_raw, cur_tb = node, full_code, raw_code, err_tb
                repair_idx = 0
                sys_prompt_rep = build_code_system_prompt(spec=self.spec, env_info=self.env_info, scope=r_scope)
                while (
                    cur_node.status not in ("improved", "passed")
                    and repair_idx < self.strategy.max_repairs
                    and not self._time_exhausted()
                ):
                    repair_idx += 1
                    rep_prompt = build_repair_prompt(
                        failed_code=cur_raw if r_scope != "full" else cur_full,
                        rationale=cur_node.rationale,
                        error_kind=cur_node.error.get("kind", cur_node.status),
                        error_msg=cur_node.error.get("message", ""),
                        traceback_tail=cur_tb,
                        scope=r_scope,
                        attempt=repair_idx,
                    )
                    try:
                        rep_reply, rep_usage, _ = self._call_llm(
                            [{"role": "system", "content": sys_prompt_rep}, {"role": "user", "content": rep_prompt}],
                            temperature=0.2, thinking=self.args.thinking,
                        )
                        rep_rat, rep_raw = extract_code_proposal(rep_reply)
                        rep_full = splice_scoped_patch(base_parent_code, rep_raw, scope=r_scope) if r_scope != "full" else rep_raw
                    except Exception as exc:
                        print(f"[v3] {node_id}_fix{repair_idx} LLM repair parse error: {exc}", flush=True)
                        break

                    if self.archive.has_sha(code_sha256(rep_full)):
                        break
                    rep_node, rep_tb = self._eval_and_record(
                        pool=pool, node_id=f"{node_id}_fix{repair_idx}", parent_ids=[cur_node.id],
                        op_type="repair", stage=stage_idx, code_text=rep_full, parent_code=cur_full,
                        rationale=rep_rat, tokens_used=int(rep_usage.get("total_tokens", 0)),
                    )
                    stage_nodes.append(rep_node)
                    cur_node, cur_full, cur_raw, cur_tb = rep_node, rep_full, rep_raw, rep_tb

                # Live Dynamic Profiler refresh on major milestone
                self._maybe_capture_dynamic_profile(pool, cur_node)

                # Outer-Loop Meta-LLM Evolution at stage boundary
                at_stage_end = (round_idx % stage_size == 0) or (round_idx == self.args.rounds)
                if at_stage_end and stage_nodes:
                    self._run_meta_stage_boundary(stage_idx, stage_nodes)
                    stage_nodes = []
        finally:
            if prefetch_future is not None:
                prefetch_future.cancel()
            if bg_exec is not None:
                bg_exec.shutdown(wait=False)
            pool.close()

        result = self._build_state_snapshot()
        save_campaign_checkpoint(self.out_dir, result)

        # Persist drift-aware ExperienceMemory
        if self.memory_bank is not None:
            ing = self.memory_bank.ingest_campaign(
                result,
                source_name=self.out_dir.name,
                device=str(self.env_info.get("device", "Ascend950DT")),
                cann=str(self.env_info.get("cann", "unknown")),
                torch_ver=str(self.env_info.get("torch", "2.10")),
                model=self.spec.model_name,
                env_fingerprint=str(self.env_info.get("env_fingerprint", "")),
            )
            self.memory_bank.save()
            print(f"[v3:memory] persisted {ing} to {self.args.memory_file}", flush=True)

        # Optional independent AB/BA Holdout confirmation
        best = self.archive.best_node()
        if self.args.holdout_initial and Path(self.args.holdout_initial).is_file() and best.id != "seed":
            confirm = run_holdout_v3(
                self.out_dir,
                base_code=seed_copy,
                best_code=self.out_dir / best.code_file,
                initial_holdout=Path(self.args.holdout_initial),
                spec=self.spec,
                corpus=self.args.corpus,
                task_path=getattr(self.args, "task", None),
            )
            result["holdout_confirmation"] = confirm
            save_campaign_checkpoint(self.out_dir, result)

        # Optional standalone delivery bundle export (Git patch + plugin + canonical HF unmerge)
        if getattr(self.args, "export_bundle", None) and best.id != "seed":
            from rsi_v3.exporter import export_delivery_bundle

            bdir = export_delivery_bundle(
                out_dir=Path(self.args.export_bundle),
                base_code=seed_copy,
                best_code=self.out_dir / best.code_file,
                campaign=result,
            )
            print(f"[v3:export] delivery bundle written to {bdir}", flush=True)

        # Auto-render static data-driven acceptance report
        try:
            from rsi_v3.report_v3 import parse_v3_dir, render_v3_html

            parsed = parse_v3_dir(self.out_dir)
            if parsed:
                (self.out_dir / "report.html").write_text(render_v3_html([parsed]), encoding="utf-8")
        except Exception:
            pass

        return result
