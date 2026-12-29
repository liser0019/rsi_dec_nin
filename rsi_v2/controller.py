"""P2 Unified Configurable RSI Controller with:
- Tiered L1/L2 validation & evaluation
- Risk-aware Bayesian UCB + censored memory surrogate + unified parent selection
- Compact prompt builder + model tiering router
- Scoped experience memory (RSI-Drift guard)
- Lightweight async CPU proposal prefetch overlapping with dual-NPU execution (RedRSI-RL/Serve)
"""
from __future__ import annotations

import json
import math
import statistics
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import adaptive_schedule
from evolve import read, write
from infra8.model import calibration, failure
from rsi_v2.gates import compare_audit_tiered, compare_state_tiered, compare_windows_tiered
from rsi_v2.memory import ScopeKey, ScopedExperienceBank
from rsi_v2.meta_evolve import WorkflowSpec
from rsi_v2.sol import compute_mfu_and_sol
from rsi_v2.space import (
    NATIVE_V2,
    behavior_signature,
    classify_tier,
    compact_summary,
    normalize,
    validate_v2,
)
from rsi_v2.surrogate import (
    ModelRouter,
    RiskAwareSurrogate,
    build_compact_prompt_context,
    select_parent_unified,
)


SYSTEM_PROMPT_V2 = """你在昇腾 950DT 双卡（FSDPTurbo / FSDP2）上优化 Qwen3-8B 训练吞吐和 MFU。
每轮返回 JSON 数组，含 2 到 3 个不同的 {"program": {...}, "hypothesis": "..."} 对象。
program 字段（均需显式给出或相对 parent 修改）：
- f: [int,int,int] 前向三段预取深度 (0..3)；b: [int,int,int] 反向三段预取深度 (0..3)
- retain: 0|1|2|4|8 保留末层完整权重数；sum: bool 梯度 SUM 规约
- opt: "dtensor"|"local"|"packed"|"bulk"|"foreach"|"npu_fused" 优化器实现
- chunks: 1|2|4|8 大矩阵分块数（仅 packed/bulk 可 >1）
- rms: bool 是否启用 torch_npu.npu_rms_norm 融合
- add_rms: bool 是否启用 torch_npu.npu_add_rms_norm 融合残差加+post_attn_layernorm
- rope: bool 是否启用 torch_npu.npu_rotary_mul 融合旋转位置编码
- attn: "sdpa"|"fa2"（fa2 启用 npu_fusion_attention）
- swiglu: bool 是否启用 torch_npu.npu_swiglu 融合 MLP（若提供 mlp_patch 则必须为 false）
- fused_gate_up: bool 预合并 gate_up_proj 权重为单大矩阵 GEMM（配合 swiglu=true 零 torch.cat 拷贝）
- ce_mode: "eager"|"chunk_256"|"chunk_512"|"chunk_1024"|"cce"|"cce_store"
  （"cce" 为原生双流 Triton Cut Cross-Entropy，免重算且省显存；"cce_store" 保留 logits 提速但增显存）
- recompute: 0|3|6|9|12|18|27|36 对前 k 层启用细粒度选择性激活重计算（显存富余时降低可显著提速）
- fast_clip: bool 稳态步零 D2H 同步的批量梯度裁剪
- mlp_patch: （可选字符串，仅当上下文给出 mlp_patch_spec 且 swiglu=false 时使用）白名单 AST 融合补丁
规则：不要重复提交 tried_configs 中已测配置；优先针对 profiler_bottlenecks 与显存余量提出高杠杆改动。只输出纯 JSON 数组。"""


@dataclass
class RSIConfig:
    rounds: int = 10
    allow_l2: bool = True
    allow_mlp_patch: bool = True
    early_stop: bool = True
    adaptive_schedule: bool = True
    async_prefetch: bool = True
    fast_model: str = "volcengine/deepseek-v4.1-flash"
    strong_model: str | None = None
    memory_limit_gib: float = 64.0
    p95_ratio_limit: float = 1.05
    batch: int = 1
    grad_accum: int = 1
    seq: int = 2048
    dataset: str = "synthetic"
    max_api_attempts: int = 4


def evaluate_run_v2(
    run_dir: Path,
    program: dict[str, Any],
    *,
    reference: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Offline evaluation of a dual-rank v2 worker output with L1/L2 tiered verification."""
    p = validate_v2(program)
    tier = classify_tier(p)
    ranks = [read(run_dir / f"rank{r}.json") for r in (0, 1)]
    for i, r in enumerate(ranks):
        if r["rank"] != i or normalize(r["program"]) != p:
            raise ValueError(f"rank {i} program mismatch")
    if ranks[0]["times"] != ranks[1]["times"]:
        raise ValueError("ranks disagree on synchronized timing windows")

    actual_audit = [row for r in ranks for row in r["audit"]]
    hashes = [r["audit_state_sha256"] for r in ranks]
    final_hashes = [r["final_state_sha256"] for r in ranks]
    audit_fps = [r.get("audit_fingerprint") for r in ranks]
    final_fps = [r.get("final_fingerprint") for r in ranks]
    times = ranks[0]["times"]

    verdicts: dict[str, Any] = {"tier": tier}
    if reference is not None:
        verdicts["audit"] = compare_audit_tiered(reference["rows"], actual_audit, tier=tier)
        verdicts["audit_state"] = compare_state_tiered(
            reference["hashes"], hashes, tier=tier,
            ref_fingerprints=reference.get("audit_fps"), act_fingerprints=audit_fps,
            stage_label="audit_step6",
        )
        verdicts["final_state"] = compare_state_tiered(
            reference["final_hashes"], final_hashes, tier=tier,
            ref_fingerprints=reference.get("final_fps"), act_fingerprints=final_fps,
            stage_label="final_step36",
        )
        verdicts["windows"] = compare_windows_tiered(reference["times"], times, tier=tier)

    steady_ms = statistics.median(w["steady_ms"] for w in times)
    all_samples = sorted(s for w in times for s in w["step_ms"])
    p95_idx = min(len(all_samples) - 1, max(0, math.ceil(0.95 * len(all_samples)) - 1))
    p95_ms = all_samples[p95_idx]
    peak_gib = max(w["peak_gib"] for w in times)
    reserved_gib = max(float(w.get("reserved_gib", 0.0)) for w in times)

    work = ranks[0]["work"]
    global_tokens = 2 * int(work["batch"]) * int(work.get("grad_accum", 1)) * int(work["seq"])
    sol = compute_mfu_and_sol(step_ms=steady_ms, global_tokens_per_step=global_tokens, world_size=2)

    stage_ms = {}
    if ranks[0].get("profile"):
        keys = list(ranks[0]["profile"][0].keys())
        for k in keys:
            stage_ms[k] = round(
                statistics.median(max(r["profile"][i][k] for r in ranks) for i in range(len(ranks[0]["profile"]))),
                3,
            )

    return {
        "tier": tier,
        "program": p,
        "info": {k: ranks[0][k] for k in ("nparams", "shard_size", "device", "torch", "cube_cores", "memory_bytes")},
        "work": work,
        "rows": actual_audit,
        "hashes": hashes,
        "final_hashes": final_hashes,
        "audit_fps": audit_fps,
        "final_fps": final_fps,
        "times": times,
        "verdicts": verdicts,
        "metrics": {
            "step_ms": round(steady_ms, 3),
            "p95_ms": round(p95_ms, 3),
            "tokens_s": sol["tokens_s"],
            "mfu_pct": sol["mfu_pct"],
            "peak_gib": round(peak_gib, 3),
            "reserved_gib": round(reserved_gib, 3),
            "stage_ms": stage_ms,
        },
        "sol": sol,
    }


def parse_and_dedup_v2(
    reply_text: str,
    seen_rows: list[dict[str, Any]],
    *,
    allow_l2: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse JSON proposals, validate against v2 schema, and perform partial per-item dedup."""
    cleaned = reply_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else cleaned
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    answers = json.loads(cleaned)
    if not isinstance(answers, list) or not 1 <= len(answers) <= 4:
        raise ValueError("expected a JSON array of 1..4 proposals")

    seen_sigs = {behavior_signature(r["program"]) for r in seen_rows}
    local_sigs = set()
    kept = []
    discarded = []

    for i, item in enumerate(answers):
        if not isinstance(item, dict) or "program" not in item or "hypothesis" not in item:
            raise ValueError(f"proposal {i} missing program or hypothesis")
        hyp = item["hypothesis"]
        if not isinstance(hyp, str) or not 0 < len(hyp.strip()) <= 512:
            raise ValueError(f"proposal {i} invalid hypothesis")
        prog = validate_v2(item["program"], allow_l2=allow_l2)
        sig = behavior_signature(prog)
        if sig in seen_sigs or sig in local_sigs:
            discarded.append({"index": i, "reason": "history" if sig in seen_sigs else "same_reply"})
            continue
        local_sigs.add(sig)
        kept.append({"index": i, "program": prog, "hypothesis": hyp.strip()})

    if not kept:
        raise ValueError("all proposals duplicate previously tested behaviors")
    return kept, discarded


class AsyncProposalPrefetcher:
    """CPU background proposer overlapping next-round LLM synthesis with active NPU training.

    Tags each prefetched bundle with (history_version, parent_id); if the active NPU run improves
    the best score or changes parent_id, the controller marks the prefetch stale and re-generates.
    """

    def __init__(self, propose_fn: Callable[..., dict[str, Any]]) -> None:
        self._propose_fn = propose_fn
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rsi-prefetch")
        self._lock = threading.Lock()
        self._future: Future[dict[str, Any]] | None = None
        self._tag: tuple[int, str] | None = None
        self.stats = {"launched": 0, "hits": 0, "stale_drops": 0, "errors": 0}

    def start_prefetch(self, history_version: int, parent_id: str, *args: Any, **kwargs: Any) -> None:
        with self._lock:
            if self._future is not None and not self._future.done():
                return
            self._tag = (history_version, parent_id)
            self._future = self._pool.submit(self._propose_fn, *args, **kwargs)
            self.stats["launched"] += 1

    def consume_if_fresh(self, expected_version: int, expected_parent: str) -> dict[str, Any] | None:
        with self._lock:
            fut = self._future
            tag = self._tag
            self._future = None
            self._tag = None
        if fut is None or tag is None:
            return None
        if tag != (expected_version, expected_parent):
            fut.cancel()
            self.stats["stale_drops"] += 1
            return None
        try:
            res = fut.result(timeout=120)
            self.stats["hits"] += 1
            return res
        except Exception:
            self.stats["errors"] += 1
            return None

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


class UnifiedRSIController:
    """Single configurable controller replacing fragmented *_ab.py scripts."""

    def __init__(
        self,
        config: RSIConfig,
        *,
        noise: dict[str, Any],
        workload: dict[str, Any],
        llm_call: Callable[..., tuple[str, dict[str, Any]]],
        profile_summary: dict[str, Any] | None = None,
        experience_bank: ScopedExperienceBank | None = None,
        scope_key: ScopeKey | None = None,
        workflow: WorkflowSpec | None = None,
    ) -> None:
        self.config = config
        self.noise = noise
        self.workload = workload
        self.llm_call = llm_call
        self.profile_summary = profile_summary
        self.experience_bank = experience_bank
        self.scope_key = scope_key
        self.workflow = workflow or WorkflowSpec()
        self.router = ModelRouter(
            fast_model=config.fast_model,
            strong_model=config.strong_model,
            escalate_after_stalls=self.workflow.stall_limit,
            strong_thinking_on_escape=self.workflow.strong_thinking_on_escape,
        )
        self.prefetcher = AsyncProposalPrefetcher(self._propose_sync) if config.async_prefetch else None

    def set_workflow(self, workflow: WorkflowSpec) -> None:
        """Hot-swap outer-loop workflow spec between meta-evolution stages."""
        self.workflow = workflow
        self.router.escalate_after_stalls = workflow.stall_limit
        self.router.strong_thinking_on_escape = workflow.strong_thinking_on_escape

    def _invoke_llm(
        self,
        messages: list[dict[str, str]],
        model_name: str,
        *,
        disable_thinking: bool,
    ) -> tuple[str, dict[str, Any]]:
        try:
            return self.llm_call(messages, model_name, disable_thinking=disable_thinking)
        except TypeError:
            # Backward-compatible fallback for 2-arg mocks/callables `(messages, model)`
            return self.llm_call(messages, model_name)

    def _schedule_state(self, rows: list[dict[str, Any]], block: int = 0) -> dict[str, Any]:
        if self.config.adaptive_schedule:
            sched_rows = [
                {"id": r["id"], "block": r.get("block", 0), "score": r.get("score"), "ok": r.get("ok", r.get("score") is not None)}
                for r in rows[1:]  # exclude native baseline row
            ]
            # Thread-safe parameterized adaptive schedule honoring outer-loop WorkflowSpec
            sigma = float(self.noise["sigma_pair"])
            if not math.isfinite(sigma) or sigma < 0:
                raise ValueError("invalid calibration")
            s_cfg = adaptive_schedule.SETTINGS
            threshold = math.exp(max(s_cfg["log_floor"], s_cfg["noise_multiplier"] * sigma))
            current = [r for r in sched_rows if r["block"] == block]
            reference, stalled, reference_id = 1.0, 0, "native"
            warm = [] if block else s_cfg["warm"]
            phase = "refine"
            left = self.workflow.refine_rounds if block else 1
            for i, row in enumerate(current):
                val = row["score"] if row["ok"] else None
                improved = val is not None and val > reference * threshold
                if improved:
                    reference, reference_id, stalled = val, row["id"], 0
                else:
                    stalled += 1
                if i < len(warm):
                    continue
                left = max(0, left - 1)
                if phase == "escape" and (left == 0 or improved):
                    phase, left = "refine", self.workflow.refine_rounds
                elif phase == "refine" and left == 0 and stalled >= self.workflow.stall_limit:
                    phase, left = "escape", self.workflow.escape_rounds
            n = len(current)
            return {
                "mode": warm[n] if n < len(warm) else phase,
                "block": block,
                "stalled": stalled,
                "reference": reference_id,
                "reference_score": reference,
                "threshold": round(threshold, 9),
                "remaining": left if n >= len(warm) else len(warm) - n,
            }
        # Fallback fixed progression
        n = len(rows) - 1
        mode = ("warm", "diversify", "explore")[n] if n < 3 else "refine"
        return {"mode": mode, "stalled": 0, "block": block}

    def _propose_sync(
        self,
        rows: list[dict[str, Any]],
        *,
        block: int = 0,
        native_step_ms: float | None = None,
    ) -> dict[str, Any]:
        sched = self._schedule_state(rows, block=block)
        mode = sched["mode"]
        stalled = int(sched.get("stalled", 0))
        parent_id, parent_audit = select_parent_unified(rows)

        scoped_priors = None
        if self.experience_bank is not None and self.scope_key is not None:
            ret = self.experience_bank.retrieve(
                self.scope_key,
                current_native_ms=native_step_ms,
                sigma_pair=self.noise["sigma_pair"],
            )
            scoped_priors = ret["exact_verified"][:3] + ret["cross_scope_hints"][:1]

        ctx = build_compact_prompt_context(
            rows,
            parent_id,
            mode,
            self.workload,
            self.noise,
            profile_summary=self.profile_summary,
            scoped_priors=scoped_priors,
            strategy_hint=self.workflow.prompt_strategy_hint,
            portfolio_size=self.workflow.portfolio_size,
            allow_mlp_patch=False,
        )

        surrogate = RiskAwareSurrogate(
            rows,
            self.noise["sigma_pair"],
            anchor=NATIVE_V2,
            memory_limit_gib=self.config.memory_limit_gib,
        )

        attempts = []
        error_msg = None
        for attempt in range(self.config.max_api_attempts):
            model_name, disable_thinking, route_reason = self.router.select_model(
                mode=mode,
                stalled=stalled,
                attempt=attempt,
                needs_code_patch=False,
            )
            user_payload = dict(ctx)
            if self.config.allow_mlp_patch and not disable_thinking:
                from rsi_v2.code_patch import PATCH_SPEC
                user_payload["mlp_patch_spec"] = PATCH_SPEC
            if error_msg:
                user_payload["previous_error"] = error_msg
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT_V2},
                {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True)},
            ]
            t0 = time.monotonic()
            reply_text, usage = self._invoke_llm(messages, model_name, disable_thinking=disable_thinking)
            dt = round(time.monotonic() - t0, 3)
            rec = {
                "attempt": attempt,
                "model": model_name,
                "thinking_enabled": not disable_thinking,
                "route_reason": route_reason,
                "elapsed_s": dt,
                "usage": usage,
            }
            try:
                kept, discarded = parse_and_dedup_v2(reply_text, rows, allow_l2=self.config.allow_l2)
                ranked = surrogate.rank(
                    [k["program"] for k in kept],
                    mode=mode,
                    risk_weight=self.workflow.risk_weight,
                    beta_scale=self.workflow.ucb_beta_scale,
                )
                best_i = max(range(len(kept)), key=lambda i: ranked[i]["utility"])
                chosen = kept[best_i]
                attempts.append(rec)
                return {
                    "mode": mode,
                    "stalled": stalled,
                    "workflow_version": self.workflow.version,
                    "parent": parent_id,
                    "parent_audit": parent_audit,
                    "model": model_name,
                    "thinking_enabled": not disable_thinking,
                    "route_reason": route_reason,
                    "program": chosen["program"],
                    "hypothesis": chosen["hypothesis"],
                    "choice": chosen["index"],
                    "kept_indices": [k["index"] for k in kept],
                    "discarded": discarded,
                    "predictions": ranked,
                    "attempts": attempts,
                    "compact_cfg": compact_summary(chosen["program"]),
                }
            except (ValueError, json.JSONDecodeError, KeyError, TypeError) as exc:
                error_msg = str(exc)[:160]
                rec["rejected"] = error_msg
                attempts.append(rec)

        raise RuntimeError(f"failed to obtain valid v2 proposal after {self.config.max_api_attempts} attempts: {error_msg}")

    def run_campaign(
        self,
        rows: list[dict[str, Any]],
        execute_fn: Callable[[int, dict[str, Any]], dict[str, Any]],
        *,
        native_step_ms: float,
        start_round: int = 1,
        num_rounds: int | None = None,
        on_round_complete: Callable[[int, dict[str, Any], dict[str, Any]], bool] | None = None,
    ) -> dict[str, Any]:
        """Execute rounds with optional CPU async prefetch overlapping dual-NPU execution."""
        history = list(rows)
        logs = []
        best_score = max((float(r["score"]) for r in history if r.get("score") is not None), default=1.0)
        hist_version = len(history)
        total_r = self.config.rounds if num_rounds is None else num_rounds
        end_round = start_round + total_r - 1

        try:
            for r_idx in range(start_round, end_round + 1):
                cur_parent, _ = select_parent_unified(history)
                proposal = None
                if self.prefetcher is not None:
                    proposal = self.prefetcher.consume_if_fresh(hist_version, cur_parent)
                if proposal is None:
                    proposal = self._propose_sync(history, native_step_ms=native_step_ms)

                # Launch next-round prefetch opportunistically while execute_fn runs on dual NPUs
                if self.prefetcher is not None and r_idx < end_round:
                    speculative_rows = history + [{
                        "id": f"r{r_idx:02d}_inflight",
                        "program": proposal["program"],
                        "score": None,
                        "ok": False,
                        "feedback": "inflight",
                    }]
                    self.prefetcher.start_prefetch(hist_version + 1, cur_parent, speculative_rows, native_step_ms=native_step_ms)

                outcome = execute_fn(r_idx, proposal)
                outcome.setdefault("id", f"r{r_idx:02d}")
                outcome.setdefault("program", proposal["program"])
                outcome.setdefault("parent", proposal["parent"])
                outcome.setdefault("block", 0)
                history.append(outcome)
                hist_version += 1

                # If outcome improved global best, bump version extra so stale speculative prefetch is dropped
                sc = outcome.get("score")
                if sc is not None and outcome.get("ok", True) and float(sc) > best_score:
                    best_score = float(sc)
                    hist_version += 100

                # Hook for live dynamic profiler refresh (bumps version if profile_summary changed!)
                if on_round_complete is not None:
                    refreshed = on_round_complete(r_idx, proposal, outcome)
                    if refreshed:
                        hist_version += 100

                # Record into scoped experience bank if attached
                if self.experience_bank is not None and self.scope_key is not None:
                    gain_pct = (100.0 * (float(sc) - 1.0)) if (sc is not None and outcome.get("ok", True)) else None
                    peak_gib = (outcome.get("metrics") or {}).get("peak_gib")
                    self.experience_bank.record(
                        self.scope_key,
                        program=proposal["program"],
                        gain_pct=gain_pct,
                        peak_gib=peak_gib,
                        native_step_ms=native_step_ms,
                        status="verified" if (sc is not None and outcome.get("ok", True)) else (outcome.get("feedback") or "failed"),
                        note=proposal["hypothesis"][:120],
                    )

                logs.append({"round": r_idx, "proposal": proposal, "outcome": outcome})
        finally:
            if self.prefetcher is not None:
                self.prefetcher.close()

        return {
            "config": asdict(self.config),
            "workflow": self.workflow.to_dict(),
            "history": history,
            "logs": logs,
            "prefetch_stats": self.prefetcher.stats if self.prefetcher else None,
        }
