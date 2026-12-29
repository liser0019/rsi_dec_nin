"""Production CLI entry point for Ascend RSI v2 (Phase 2).

Unifies:
- Dual-NPU resident worker pool supporting seamless layout switching (unmerged vs pre-merged gate_up_proj)
- High-leverage Ascend 950DT L2 operators: FA2, npu_rms_norm, npu_add_rms_norm, npu_rotary_mul,
  npu_swiglu, pre-merged gate_up_proj, native Triton CCE, fine recompute, sync-free fast_clip, mlp_patch
- Dynamic Profiler Closed-Loop (5-step lightweight Level1 capture on milestone shifts -> live prompt update)
- Dual-tier model & deep-thinking escalation (volcengine/deepseek-v4.1-flash fast vs deep thinking)
- Outer-loop workflow meta-evolution with monotonic Pareto promotion/rollback ledger
- CPU async proposal prefetch overlapping dual-NPU execution
- Hardware/workload-scoped experience bank with RSI-Drift guard
- Independent holdout AB/BA confirmation on fresh seed 8123
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from evolve import read, write
from infra8.model import calibration
from rsi_v2.controller import (
    RSIConfig,
    UnifiedRSIController,
    evaluate_run_v2,
)
from rsi_v2.dyn_profile import DynamicProfilerTrigger, export_and_cleanup_dynamic_trace
from rsi_v2.llm import DEFAULT_MODEL, chat_completion
from rsi_v2.memory import ScopeKey, ScopedExperienceBank
from rsi_v2.meta_evolve import (
    WorkflowSpec,
    evolve_workflow,
    extract_telemetry,
    pareto_accept,
    save_workflow_ledger,
)
from rsi_v2.sol import parse_profiler_dir
from rsi_v2.space import NATIVE_V2, compact_summary, validate_v2
from rsi_v2.surrogate import classify_failure_v2


def _detect_cann_version() -> str:
    home = os.environ.get("ASCEND_TOOLKIT_HOME", "")
    return Path(home).name if home else "unknown"


def _base_program(batch: int) -> dict[str, Any]:
    """Minimal runnable baseline (NATIVE_V2 for batch=1; minimal OOM-free anchor for batch>=2)."""
    if batch >= 2:
        return validate_v2(dict(NATIVE_V2, chunk_ce=512, recompute=18))
    return dict(NATIVE_V2)


class ResidentWorkerManager:
    """Manages one resident dual-NPU worker at a time, switching layout cleanly on fused_gate_up flips."""

    def __init__(
        self,
        *,
        out_dir: Path,
        initial: Path,
        seed: int,
        batch: int,
        grad_accum: int,
        windows: int,
        steps: int,
        warmup: int,
        dataset: str,
        corpus: Path | None,
    ) -> None:
        self.out_dir = out_dir
        self.initial = initial
        self.seed = seed
        self.batch = batch
        self.grad_accum = grad_accum
        self.windows = windows
        self.steps = steps
        self.warmup = warmup
        self.dataset = dataset
        self.corpus = corpus

        self._proc: subprocess.Popen | None = None
        self._qdir: Path | None = None
        self._job_idx = 0
        self._fused_mode: bool | None = None
        self._generation = 0
        self.restarts = 0

    def _start(self, fused_gate_up: bool) -> None:
        self.close()
        self._generation += 1
        qdir = self.out_dir / f"queue_g{self._generation}"
        qdir.mkdir(parents=True, exist_ok=True)
        for f in qdir.glob("*.json"):
            f.unlink()

        env = dict(os.environ, OMP_NUM_THREADS="6", PYTORCH_NPU_ALLOC_CONF="expandable_segments:True", RSI_DENSE_ONLY="1")
        env.pop("OPENMLE_LLM_API_KEY", None)
        cmd = [
            "torchrun", "--standalone", "--nproc-per-node=2",
            "-m", "rsi_v2.worker",
            "--out", str(self.out_dir),
            "--program-queue", str(qdir),
            "--initial", str(self.initial),
            "--seed", str(self.seed),
            "--batch", str(self.batch),
            "--grad-accum", str(self.grad_accum),
            "--windows", str(self.windows),
            "--steps", str(self.steps),
            "--warmup", str(self.warmup),
            "--dataset", self.dataset,
        ]
        if self.corpus:
            cmd.extend(["--corpus", str(self.corpus)])
        if fused_gate_up:
            cmd.append("--fused-gate-up")

        self._proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL)
        self._qdir = qdir
        self._job_idx = 0
        self._fused_mode = fused_gate_up
        if self._generation > 1:
            self.restarts += 1

    def dispatch(
        self,
        name: str,
        prog: dict[str, Any],
        *,
        prefix: list[dict[str, Any]] | None = None,
        dyn_profile_raw: Path | None = None,
        timeout_s: int = 420,
    ) -> float:
        need_fused = bool(prog.get("fused_gate_up", False))
        if self._proc is None or self._proc.poll() is not None or self._fused_mode != need_fused:
            self._start(need_fused)
        assert self._proc is not None and self._qdir is not None

        idx = self._job_idx
        self._job_idx += 1
        payload: dict[str, Any] = {"name": name, "program": prog}
        if prefix is not None:
            payload["prefix"] = prefix
        if dyn_profile_raw is not None:
            payload["dyn_profile_raw"] = str(dyn_profile_raw)
        write(self._qdir / f"job{idx}.json", payload)

        done = self._qdir / f"done{idx}.json"
        t0 = time.monotonic()
        while not done.is_file():
            if self._proc.poll() is not None:
                rc = self._proc.returncode
                self._proc = None
                raise RuntimeError(f"worker died (rc={rc}) during {name}")
            if time.monotonic() - t0 > timeout_s:
                raise TimeoutError(f"job {name} timed out after {timeout_s}s")
            time.sleep(0.3)
        return round(time.monotonic() - t0, 2)

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._qdir is not None:
                write(self._qdir / f"job{self._job_idx}.json", None)
                self._proc.wait(timeout=60)
        except Exception:
            pass
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        self._fused_mode = None


def run_holdout_confirm(
    out_dir: Path,
    *,
    initial_holdout: Path,
    base_prog: dict[str, Any],
    best_prog: dict[str, Any],
    seed: int = 8123,
    batch: int = 1,
    grad_accum: int = 1,
    windows: int = 2,
    steps: int = 10,
    warmup: int = 2,
    dataset: str = "corpus",
    corpus: Path | None = None,
) -> dict[str, Any]:
    """Independent holdout AB/BA confirmation on a fresh seed (handles layout switches seamlessly)."""
    hdir = out_dir / "holdout"
    hdir.mkdir(parents=True, exist_ok=True)
    mgr = ResidentWorkerManager(
        out_dir=hdir,
        initial=initial_holdout,
        seed=seed,
        batch=batch,
        grad_accum=grad_accum,
        windows=windows,
        steps=steps,
        warmup=warmup,
        dataset=dataset,
        corpus=corpus,
    )
    jobs = [("base1", base_prog), ("cand1", best_prog), ("cand2", best_prog), ("base2", base_prog)]
    try:
        for name, prog in jobs:
            mgr.dispatch(name, prog)
    finally:
        mgr.close()

    b1 = evaluate_run_v2(hdir / "base1", base_prog)
    c1 = evaluate_run_v2(hdir / "cand1", best_prog, reference=b1)
    c2 = evaluate_run_v2(hdir / "cand2", best_prog, reference=b1)
    b2 = evaluate_run_v2(hdir / "base2", base_prog, reference=b1)

    fwd_gain = 100.0 * (b1["metrics"]["step_ms"] / c1["metrics"]["step_ms"] - 1.0)
    rev_gain = 100.0 * (b2["metrics"]["step_ms"] / c2["metrics"]["step_ms"] - 1.0)
    base_ms = 0.5 * (b1["metrics"]["step_ms"] + b2["metrics"]["step_ms"])
    cand_ms = 0.5 * (c1["metrics"]["step_ms"] + c2["metrics"]["step_ms"])
    combined_gain = 100.0 * (base_ms / cand_ms - 1.0)
    base_p95 = max(b1["metrics"]["p95_ms"], b2["metrics"]["p95_ms"])
    cand_p95 = max(c1["metrics"]["p95_ms"], c2["metrics"]["p95_ms"])
    confirmed = fwd_gain > 0.0 and rev_gain > 0.0 and cand_p95 <= base_p95 * 1.05

    confirm = {
        "seed": seed,
        "confirmed": confirmed,
        "forward_gain_pct": round(fwd_gain, 3),
        "reverse_gain_pct": round(rev_gain, 3),
        "combined_gain_pct": round(combined_gain, 3),
        "base_step_ms": round(base_ms, 3),
        "cand_step_ms": round(cand_ms, 3),
        "base_tokens_s": round(0.5 * (b1["metrics"]["tokens_s"] + b2["metrics"]["tokens_s"]), 2),
        "cand_tokens_s": round(0.5 * (c1["metrics"]["tokens_s"] + c2["metrics"]["tokens_s"]), 2),
        "base_mfu_pct": round(0.5 * (b1["metrics"]["mfu_pct"] + b2["metrics"]["mfu_pct"]), 3),
        "cand_mfu_pct": round(0.5 * (c1["metrics"]["mfu_pct"] + c2["metrics"]["mfu_pct"]), 3),
        "base_p95_ms": round(base_p95, 3),
        "cand_p95_ms": round(cand_p95, 3),
        "cand_peak_gib": round(max(c1["metrics"]["peak_gib"], c2["metrics"]["peak_gib"]), 3),
        "cand_cfg": compact_summary(best_prog),
        "cand_tier": c1["tier"],
        "cand_verdicts": c1["verdicts"],
    }
    write(hdir / "confirmation.json", confirm)
    return confirm


def run_online_campaign(args: argparse.Namespace) -> dict[str, Any]:
    """Run an end-to-end dual-NPU RSI v2 optimization campaign inside an active npu-run lease."""
    if not os.getenv("NPU_POOL_LEASE"):
        raise RuntimeError("run_online_campaign must execute inside `npu-run submit 2` or `npu-run run`")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    profile_summary = None
    if args.profile_dir and Path(args.profile_dir).is_dir():
        try:
            profile_summary = parse_profiler_dir(Path(args.profile_dir))
        except Exception:
            profile_summary = None

    workflow = WorkflowSpec()
    if args.workflow_in and Path(args.workflow_in).is_file():
        workflow = WorkflowSpec.from_dict(read(Path(args.workflow_in)))

    mgr = ResidentWorkerManager(
        out_dir=out_dir,
        initial=Path(args.initial),
        seed=args.seed,
        batch=args.batch,
        grad_accum=args.grad_accum,
        windows=args.windows,
        steps=args.steps,
        warmup=args.warmup,
        dataset=args.dataset,
        corpus=args.corpus,
    )

    milestones = (42.0, 47.0, 50.5) if args.batch >= 2 else (25.0, 28.0, 32.0)
    dyn_trigger = DynamicProfilerTrigger(mfu_milestones=milestones, max_captures=args.max_dyn_profiles) if args.dyn_profile else None
    trace_tmp_root = Path(args.trace_tmp_dir) if args.trace_tmp_dir else (out_dir / "_dyn_raw_tmp")
    dynamic_profiles: list[dict[str, Any]] = []
    meta_records: list[dict[str, Any]] = []

    try:
        # 1. Calibrate baseline twice (A/A) for noise sigma & reference states
        base_prog = _base_program(args.batch)
        mgr.dispatch("native0", base_prog)
        mgr.dispatch("native1", base_prog)
        ev0 = evaluate_run_v2(out_dir / "native0", base_prog)
        ev1 = evaluate_run_v2(out_dir / "native1", base_prog, reference=ev0)
        noise = calibration(ev0, ev1)
        native_ms = 0.5 * (ev0["metrics"]["step_ms"] + ev1["metrics"]["step_ms"])
        ref_prefix = [r for r in ev0["rows"] if r["step"] <= 3]
        mem_limit = round(ev0["info"]["memory_bytes"] / (2**30), 2)

        init_rows = [
            {
                "id": "native",
                "program": base_prog,
                "score": 1.0,
                "ok": True,
                "feedback": "baseline",
                "metrics": ev0["metrics"],
            }
        ]

        bank = ScopedExperienceBank(Path(args.bank)) if args.bank else None
        scope = ScopeKey(
            device=str(ev0["info"]["device"]),
            cube_cores=int(ev0["info"]["cube_cores"]),
            cann_version=_detect_cann_version(),
            torch_version=str(ev0["info"]["torch"]),
            fsdp_commit="dafb3d2",
            model_shape="Qwen3-8B",
            workload_tokens=2 * args.batch * args.grad_accum * 2048,
            tier="L2" if args.allow_l2 else "L1",
        )

        cfg = RSIConfig(
            rounds=args.rounds,
            allow_l2=args.allow_l2,
            allow_mlp_patch=args.allow_mlp_patch,
            early_stop=args.early_stop,
            adaptive_schedule=args.adaptive,
            async_prefetch=args.async_prefetch,
            fast_model=args.fast_model,
            strong_model=args.strong_model,
            memory_limit_gib=mem_limit,
            batch=args.batch,
            grad_accum=args.grad_accum,
            dataset=args.dataset,
        )

        def _llm_gateway(msgs: list[dict[str, str]], mdl: str, *, disable_thinking: bool = True):
            return chat_completion(
                msgs,
                model=mdl,
                max_tokens=4096 if disable_thinking else 6144,
                disable_thinking=disable_thinking,
            )

        ctrl = UnifiedRSIController(
            cfg,
            noise=noise,
            workload=ev0["work"],
            llm_call=_llm_gateway,
            profile_summary=profile_summary,
            experience_bank=bank,
            scope_key=scope,
            workflow=workflow,
        )

        live_history_ref: list[dict[str, Any]] = list(init_rows)

        def exec_round(r_idx: int, proposal: dict[str, Any]) -> dict[str, Any]:
            name = f"r{r_idx:02d}"
            prog = validate_v2(proposal["program"], allow_l2=args.allow_l2)
            try:
                elapsed = mgr.dispatch(name, prog, prefix=ref_prefix if args.early_stop else None)
            except Exception as exc:
                return {
                    "id": name,
                    "score": None,
                    "ok": False,
                    "feedback": "runtime_error",
                    "elapsed_s": 0.0,
                    "failure": classify_failure_v2(str(exc), prog, live_history_ref),
                }
            jdir = out_dir / name
            vpath = jdir / "verdict.json"
            if vpath.is_file() and read(vpath).get("stop"):
                reason = read(vpath).get("reason", "early_stop")
                return {
                    "id": name,
                    "score": None,
                    "ok": False,
                    "feedback": "numeric_failure",
                    "elapsed_s": elapsed,
                    "failure": classify_failure_v2(reason, prog, live_history_ref),
                }
            try:
                ev = evaluate_run_v2(jdir, prog, reference=ev0)
                score = native_ms / ev["metrics"]["step_ms"]
                p95_ok = ev["metrics"]["p95_ms"] <= ev0["metrics"]["p95_ms"] * cfg.p95_ratio_limit
                out_row = {
                    "id": name,
                    "tier": ev["tier"],
                    "score": round(score, 6),
                    "ok": p95_ok,
                    "feedback": "passed" if p95_ok else "p95_regression",
                    "metrics": ev["metrics"],
                    "sol": ev["sol"],
                    "elapsed_s": elapsed,
                }
                print(
                    f"[v2:round] {name} PASS score={score:.4f} ms={ev['metrics']['step_ms']:.2f} "
                    f"mfu={ev['metrics']['mfu_pct']:.2f}% peak={ev['metrics']['peak_gib']:.2f}GiB "
                    f"think={proposal.get('thinking_enabled')} cfg={compact_summary(prog)}",
                    flush=True,
                )
                live_history_ref.append(dict(out_row, program=prog))
                return out_row
            except Exception as exc:
                print(f"[v2:round] {name} VERIFY_FAIL: {exc}", flush=True)
                return {
                    "id": name,
                    "score": None,
                    "ok": False,
                    "feedback": "verify_failed",
                    "elapsed_s": elapsed,
                    "failure": classify_failure_v2(str(exc), prog, live_history_ref),
                }

        def on_round_done(r_idx: int, proposal: dict[str, Any], outcome: dict[str, Any]) -> bool:
            if dyn_trigger is None:
                return False
            sc = outcome.get("score")
            if sc is None or not outcome.get("ok", True):
                return False
            mfu = float((outcome.get("metrics") or {}).get("mfu_pct", 0.0))
            should, trig_reason = dyn_trigger.should_capture(score=float(sc), mfu_pct=mfu)
            if not should:
                return False
            name = f"r{r_idx:02d}"
            raw_dir = trace_tmp_root / f"dyn_{name}"
            compact_dir = out_dir / f"dyn_profile_{name}"
            try:
                print(f"[v2:dyn-profile] triggered at {name} ({trig_reason}, mfu={mfu:.2f}%)", flush=True)
                mgr.dispatch(f"dyn_{name}", proposal["program"], dyn_profile_raw=raw_dir, timeout_s=300)
                parsed = export_and_cleanup_dynamic_trace(raw_dir, compact_dir, keep_raw=False)
                enriched = dyn_trigger.record_capture(
                    round_id=name,
                    score=float(sc),
                    mfu_pct=mfu,
                    summary=parsed,
                    prev_summary=ctrl.profile_summary,
                )
                enriched["trigger_reason"] = trig_reason
                ctrl.profile_summary = enriched
                dynamic_profiles.append(enriched)
                write(compact_dir / "dyn_summary.json", enriched)
                print(
                    f"[v2:dyn-profile] refreshed bottleneck at {name}: shares={enriched.get('wall_shares_pct')} "
                    f"shift={enriched.get('bottleneck_shift_pct')}",
                    flush=True,
                )
                return True
            except Exception as exc:
                print(f"[v2:dyn-profile] skipped capture at {name}: {exc}", flush=True)
                return False

        # Support 1-stage standard run OR multi-stage outer-loop workflow meta-evolution
        n_stages = max(1, int(args.meta_stages))
        all_history = list(init_rows)
        all_logs: list[dict[str, Any]] = []
        prev_tel: dict[str, Any] | None = None
        active_wf = workflow
        cur_round = 1
        rounds_per_stage = max(1, args.rounds // n_stages)

        for stage_i in range(n_stages):
            stage_rounds = (args.rounds - cur_round + 1) if stage_i == n_stages - 1 else rounds_per_stage
            ctrl.set_workflow(active_wf)
            if args.async_prefetch and ctrl.prefetcher is None:
                from rsi_v2.controller import AsyncProposalPrefetcher
                ctrl.prefetcher = AsyncProposalPrefetcher(ctrl._propose_sync)

            stage_res = ctrl.run_campaign(
                all_history,
                exec_round,
                native_step_ms=native_ms,
                start_round=cur_round,
                num_rounds=stage_rounds,
                on_round_complete=on_round_done,
            )
            # Re-open prefetcher for next stage if needed (run_campaign closes it in finally)
            ctrl.prefetcher = None
            stage_new_rows = stage_res["history"][len(all_history):]
            all_history = stage_res["history"]
            all_logs.extend(stage_res["logs"])
            cur_round += stage_rounds

            stage_campaign_slice = {
                "history": [init_rows[0]] + stage_new_rows,
                "logs": stage_res["logs"],
            }
            tel = extract_telemetry(stage_campaign_slice)
            stage_entry: dict[str, Any] = {
                "stage": stage_i,
                "workflow": active_wf.to_dict(),
                "telemetry": tel,
            }

            if prev_tel is not None:
                accepted, decision = pareto_accept(prev_tel, tel)
                stage_entry["pareto_accepted"] = accepted
                stage_entry["pareto_decision"] = decision
                print(f"[v2:meta] stage={stage_i} {decision}", flush=True)
                if not accepted:
                    # Monotonic rollback to previous winning workflow spec
                    active_wf = WorkflowSpec.from_dict(meta_records[-1]["workflow"])
                else:
                    prev_tel = tel
            else:
                prev_tel = tel

            if stage_i < n_stages - 1 or args.evolve_out:
                next_wf, mutations = evolve_workflow(active_wf, tel)
                stage_entry["next_workflow"] = next_wf.to_dict()
                stage_entry["mutations"] = mutations
                print(f"[v2:meta] stage={stage_i} evolved v{active_wf.version}->v{next_wf.version}: {mutations}", flush=True)
                active_wf = next_wf

            meta_records.append(stage_entry)
            if args.meta_ledger:
                save_workflow_ledger(Path(args.meta_ledger), stage_entry)

        result: dict[str, Any] = {
            "config": stage_res["config"],
            "workflow_final": active_wf.to_dict(),
            "meta_evolution": meta_records,
            "dynamic_profiles": dynamic_profiles,
            "worker_restarts": mgr.restarts,
            "history": all_history,
            "logs": all_logs,
            "prefetch_stats": stage_res.get("prefetch_stats"),
        }
        if args.evolve_out and meta_records:
            write(Path(args.evolve_out), meta_records[-1].get("next_workflow", active_wf.to_dict()))
    finally:
        mgr.close()

    write(out_dir / "campaign_v2.json", result)

    # Optional independent holdout AB/BA confirmation on fresh seed (8123)
    if args.holdout_initial and Path(args.holdout_initial).is_file():
        valid = [r for r in result["history"] if r["id"] != "native" and r.get("score") is not None and r.get("ok", True)]
        if valid:
            best = max(valid, key=lambda r: float(r["score"]))
            confirm = run_holdout_confirm(
                out_dir,
                initial_holdout=Path(args.holdout_initial),
                base_prog=_base_program(args.batch),
                best_prog=best["program"],
                seed=args.holdout_seed,
                batch=args.batch,
                grad_accum=args.grad_accum,
                windows=args.windows,
                steps=args.steps,
                warmup=args.warmup,
                dataset=args.dataset,
                corpus=args.corpus,
            )
            result["holdout_confirmation"] = confirm
            write(out_dir / "campaign_v2.json", result)

    # Automatically render static data-driven acceptance report at <out_dir>/report.html
    try:
        from rsi_v2.report_v2 import parse_campaign_dir, render_html
        parsed_self = parse_campaign_dir(out_dir)
        if parsed_self:
            (out_dir / "report.html").write_text(render_html([parsed_self]), encoding="utf-8")
    except Exception:
        pass

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend RSI v2 Unified Controller CLI (Phase 2)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=7123)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--dataset", choices=["synthetic", "corpus"], default="corpus")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--bank", type=Path, default=None)
    parser.add_argument("--fast-model", type=str, default=os.environ.get("RSI_FAST_MODEL", DEFAULT_MODEL))
    parser.add_argument("--strong-model", type=str, default=os.environ.get("RSI_STRONG_MODEL"))
    parser.add_argument("--l1-only", action="store_true")
    parser.add_argument("--no-mlp-patch", action="store_true")
    parser.add_argument("--no-early-stop", action="store_true")
    parser.add_argument("--no-adaptive", action="store_true")
    parser.add_argument("--no-async", action="store_true")
    parser.add_argument("--no-dyn-profile", action="store_true")
    parser.add_argument("--max-dyn-profiles", type=int, default=2)
    parser.add_argument("--trace-tmp-dir", type=Path, default=None)
    parser.add_argument("--meta-stages", type=int, default=1)
    parser.add_argument("--workflow-in", type=Path, default=None)
    parser.add_argument("--evolve-out", type=Path, default=None)
    parser.add_argument("--meta-ledger", type=Path, default=None)
    parser.add_argument("--holdout-initial", type=Path, default=None)
    parser.add_argument("--holdout-seed", type=int, default=8123)
    args = parser.parse_args()
    args.allow_l2 = not args.l1_only
    args.allow_mlp_patch = not args.no_mlp_patch
    args.early_stop = not args.no_early_stop
    args.adaptive = not args.no_adaptive
    args.async_prefetch = not args.no_async
    args.dyn_profile = not args.no_dyn_profile

    res = run_online_campaign(args)
    valid = [r for r in res["history"] if r.get("score") is not None and r.get("ok", True)]
    best = max(valid, key=lambda r: float(r["score"]))
    print(
        f"RSI_V2_DONE rounds={args.rounds} best={best['id']} score={best['score']:.4f} "
        f"mfu={best['metrics']['mfu_pct']:.2f}% cfg={compact_summary(best['program'])} "
        f"dyn_profiles={len(res.get('dynamic_profiles') or [])} "
        f"meta_stages={len(res.get('meta_evolution') or [])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
