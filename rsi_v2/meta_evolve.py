"""Outer-Loop Workflow Meta-Evolution (inspired by RedRSI-RL §3.1/3.4 & RedRSI-Serve §3.4).

Audits inner-loop execution telemetry Psi_t (API rejection rate, duplicate rate, early-stop rate,
token efficiency, exploration vs refinement yield) and evolves the workflow specification W_t -> W_{t+1}
under strict monotonic Pareto acceptance (rolling back regressing workflow variants).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class WorkflowSpec:
    version: int = 0
    stall_limit: int = 2
    escape_rounds: int = 2
    refine_rounds: int = 2
    ucb_beta_scale: float = 1.0
    risk_weight: float = 0.06
    portfolio_size: int = 2
    strong_thinking_on_escape: bool = True
    prompt_strategy_hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WorkflowSpec":
        fields = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**fields)


def extract_telemetry(campaign: dict[str, Any]) -> dict[str, Any]:
    """Compute structured execution telemetry Psi_t from a completed RSI v2 campaign record."""
    logs = campaign.get("logs") or []
    history = campaign.get("history") or []
    cand_rows = [r for r in history if r.get("id") != "native"]

    attempts = [a for lg in logs for a in (lg.get("proposal", {}).get("attempts") or [])]
    total_api = len(attempts)
    rejected_api = sum(1 for a in attempts if "rejected" in a)
    dup_discarded = sum(len(lg.get("proposal", {}).get("discarded") or []) for lg in logs)
    total_tokens = sum(int((a.get("usage") or {}).get("total_tokens", 0)) for a in attempts)

    valid_cands = [r for r in cand_rows if r.get("score") is not None and r.get("ok", True)]
    early_stopped = sum(1 for r in cand_rows if r.get("feedback") == "numeric_failure")
    verify_failed = sum(1 for r in cand_rows if r.get("feedback") == "verify_failed")

    native_row = next((r for r in history if r.get("id") == "native"), None)
    base_mfu = float(((native_row or {}).get("metrics") or {}).get("mfu_pct", 0.0))
    best_mfu = max((float((r.get("metrics") or {}).get("mfu_pct", base_mfu)) for r in valid_cands), default=base_mfu)
    best_score = max((float(r["score"]) for r in valid_cands), default=1.0)
    mfu_gain = max(0.0, best_mfu - base_mfu)

    explore_wins = 0
    refine_wins = 0
    running_best = 1.0
    for lg in logs:
        mode = lg.get("proposal", {}).get("mode", "")
        out = lg.get("outcome") or {}
        sc = out.get("score")
        if sc is not None and out.get("ok", True) and float(sc) > running_best * 1.003:
            running_best = float(sc)
            if mode in ("explore", "escape", "diversify"):
                explore_wins += 1
            else:
                refine_wins += 1

    n_rounds = max(1, len(cand_rows))
    mfu_per_10k_tok = (mfu_gain / (total_tokens / 10000.0)) if total_tokens > 0 else 0.0

    return {
        "rounds": len(cand_rows),
        "valid_rate": round(len(valid_cands) / n_rounds, 4),
        "rejection_rate": round(rejected_api / max(1, total_api), 4),
        "dup_per_round": round(dup_discarded / n_rounds, 4),
        "failure_rate": round((early_stopped + verify_failed) / n_rounds, 4),
        "total_tokens": total_tokens,
        "base_mfu_pct": round(base_mfu, 3),
        "best_mfu_pct": round(best_mfu, 3),
        "mfu_gain_pct": round(mfu_gain, 3),
        "best_speedup": round(best_score, 4),
        "mfu_gain_per_10k_tokens": round(mfu_per_10k_tok, 3),
        "explore_wins": explore_wins,
        "refine_wins": refine_wins,
    }


def evolve_workflow(current: WorkflowSpec, telemetry: dict[str, Any]) -> tuple[WorkflowSpec, list[str]]:
    """Derive W_{t+1} from W_t and execution telemetry Psi_t using bounded, auditable mutations."""
    mutations: list[str] = []
    stall = current.stall_limit
    escape = current.escape_rounds
    refine = current.refine_rounds
    beta_scale = current.ucb_beta_scale
    risk_w = current.risk_weight
    port_sz = current.portfolio_size
    hints = [current.prompt_strategy_hint] if current.prompt_strategy_hint else []

    # 1. High duplicate / rejection rate -> expand portfolio to 3 & bias toward unexplored high-leverage knobs
    if telemetry["rejection_rate"] >= 0.20 or telemetry["dup_per_round"] >= 0.6:
        port_sz = min(3, port_sz + 1)
        beta_scale = round(min(1.4, beta_scale * 1.15), 3)
        h = "避免微调已饱和的预取深度，优先组合未测过的底层融合算子（rope/add_rms/ce_mode/fused_gate_up/fast_clip）与重计算层数。"
        if h not in hints:
            hints.append(h)
        mutations.append(f"high_dup_or_reject({telemetry['rejection_rate']:.2f}) -> portfolio={port_sz}, beta_scale={beta_scale}")

    # 2. High numerical / OOM failure rate -> raise risk_weight & add conservative-step guidance
    if telemetry["failure_rate"] >= 0.30:
        risk_w = round(min(0.15, risk_w + 0.03), 3)
        h = "单轮改动避免同时叠加过多未验证的高风险项，先在已知通过的强父代上增量叠加 1–2 个算子。"
        if h not in hints:
            hints.append(h)
        mutations.append(f"high_failure({telemetry['failure_rate']:.2f}) -> risk_weight={risk_w}")

    # 3. Explore yields most wins while refine stalls -> shift schedule budget toward explore/escape
    if telemetry["explore_wins"] > telemetry["refine_wins"] + 1:
        escape = min(3, escape + 1)
        refine = max(1, refine - 1)
        mutations.append(f"explore_dominant({telemetry['explore_wins']}>{telemetry['refine_wins']}) -> escape={escape}, refine={refine}")
    elif telemetry["refine_wins"] > telemetry["explore_wins"] + 1:
        refine = min(3, refine + 1)
        escape = max(1, escape - 1)
        beta_scale = round(max(0.6, beta_scale * 0.85), 3)
        mutations.append(f"refine_dominant({telemetry['refine_wins']}>{telemetry['explore_wins']}) -> refine={refine}, beta_scale={beta_scale}")

    # 4. If valid_rate is high and memory headroom remains, encourage pushing lower recompute / wider fusion
    if telemetry["valid_rate"] >= 0.75 and telemetry["best_mfu_pct"] >= 40.0 and telemetry["best_mfu_pct"] < 50.0:
        h = "当前已跨过 40% MFU 且通过率高，优先组合 cce/npu_fused/fused_gate_up/rope/add_rms/fast_clip 并适度下探 recompute（如 9/6/3；注意显存逼近上限会触发分配器抖动）冲击 50%+ MFU。"
        if h not in hints:
            hints.append(h)
        mutations.append("mfu_40_to_50_push -> injected headroom & fused-op strategy hint")

    next_wf = WorkflowSpec(
        version=current.version + (1 if mutations else 0),
        stall_limit=stall,
        escape_rounds=escape,
        refine_rounds=refine,
        ucb_beta_scale=beta_scale,
        risk_weight=risk_w,
        portfolio_size=port_sz,
        strong_thinking_on_escape=True,
        prompt_strategy_hint=" ".join(hints[-2:]),
    )
    return next_wf, mutations


def pareto_accept(prev_tel: dict[str, Any], next_tel: dict[str, Any]) -> tuple[bool, str]:
    """Strict monotonic Pareto promotion check over (best_mfu_pct, mfu_gain_per_10k_tokens, valid_rate)."""
    p_mfu, n_mfu = prev_tel["best_mfu_pct"], next_tel["best_mfu_pct"]
    p_eff, n_eff = prev_tel["mfu_gain_per_10k_tokens"], next_tel["mfu_gain_per_10k_tokens"]
    p_val, n_val = prev_tel["valid_rate"], next_tel["valid_rate"]

    # Reject if peak MFU regresses noticeably (> 0.5pp)
    if n_mfu < p_mfu - 0.5:
        return False, f"rollback_mfu_regression({n_mfu:.2f}<{p_mfu:.2f})"
    # Promote if strictly better on MFU OR equal MFU with better token efficiency / valid rate
    if n_mfu > p_mfu + 0.15:
        return True, f"promote_mfu_frontier({p_mfu:.2f}->{n_mfu:.2f})"
    if n_eff > p_eff * 1.05 and n_val >= p_val - 0.05:
        return True, f"promote_efficiency_frontier({p_eff:.2f}->{n_eff:.2f})"
    return False, "rollback_no_pareto_advance"


def save_workflow_ledger(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
