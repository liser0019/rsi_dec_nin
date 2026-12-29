"""True LLM-Driven Outer-Loop Meta-Evolver for Ascend RSI v3 (Hyperagents / RedRSI-RL style).

Instead of hardcoded if-else heuristics, a Meta-LLM audits the actual stage telemetry, code diffs,
failure taxonomy (Triton compile errors, OOM boundaries, AdamW replay errors), and Ascend Profiler
bottleneck shifts, then synthesizes a revised `MetaStrategy` (playbook + search parameters) for
the next stage, subject to strict Pareto promotion/rollback.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable


@dataclass(frozen=True)
class MetaStrategy:
    version: int = 0
    crossover_prob: float = 0.25
    max_repairs: int = 1
    temperature: float = 0.3
    playbook: str = (
        "1. 优先解决 Profiler 占比最高的前两大瓶颈（如未掩盖通信与算子发射碎片）；\n"
        "2. 每次改动保持代码清晰、可验证，避免一次性叠加过多未经验证的复杂自定义 kernel；\n"
        "3. 密切关注 reserved_gib 距离 91.75 GiB 的余量，合理平衡激活重计算与显存占用。"
    )
    diagnosis: str = "initial_strategy"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MetaStrategy":
        fields = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**fields)


META_SYSTEM_PROMPT = """你是昇腾 950DT 自主训练优化系统（Ascend RSI v3）的外层元演化架构师（Meta-Architect）。
你的任务不是直接写训练代码，而是审计上一阶段内循环的真实运行记录（代码演进、编译/校验失败原因、Profiler 瓶颈变化、Token 消耗与 MFU 进展），并演化出下一阶段更高效的搜索策略（MetaStrategy）。

严格返回纯 JSON 对象，字段如下：
{
  "diagnosis": "1-2句客观诊断上一阶段的瓶颈与低效点",
  "crossover_prob": 0.0 到 0.5 之间的浮点数（高多样性探索期调低，存在多个互补强分支时调高）,
  "max_repairs": 1 或 2（若本阶段因微小编译/形状错误失败较多则设为 2，否则设为 1）,
  "temperature": 0.15 到 0.5 之间的浮点数,
  "playbook": "3 到 5 条针对下一阶段代码生成的具体工程指导（引用本阶段真实 Profiler 热点与已踩过的坑，禁止空话）"
}
只输出纯 JSON，不要包含 Markdown 代码块之外的多余文字。"""


def compute_stage_telemetry(stage_nodes: list[dict[str, Any]], base_mfu: float) -> dict[str, Any]:
    cand = [n for n in stage_nodes if n.get("status") != "baseline"]
    n_total = max(1, len(cand))
    passed = [n for n in cand if n.get("status") in ("improved", "passed")]
    improved = [n for n in cand if n.get("status") == "improved"]
    ooms = [n for n in cand if n.get("status") == "npu_oom"]
    compiles = [n for n in cand if n.get("status") in ("triton_compile_error", "sandbox_rejected", "import_or_syntax_error")]
    verifies = [n for n in cand if n.get("status") == "verify_failed"]
    repairs = [n for n in cand if n.get("op_type") == "repair"]
    repairs_fixed = [n for n in repairs if n.get("status") in ("improved", "passed")]
    triton_used = sum(1 for n in cand if (n.get("ast_meta") or {}).get("triton_kernels"))
    total_tok = sum(int(n.get("tokens_used") or 0) for n in cand)
    best_mfu = max((float(n["mfu_pct"]) for n in passed if n.get("mfu_pct") is not None), default=base_mfu)
    mfu_gain = max(0.0, best_mfu - base_mfu)

    return {
        "nodes_evaluated": len(cand),
        "valid_rate": round(len(passed) / n_total, 4),
        "improved_count": len(improved),
        "oom_count": len(ooms),
        "compile_or_syntax_errors": len(compiles),
        "verify_failures": len(verifies),
        "repair_attempts": len(repairs),
        "repair_successes": len(repairs_fixed),
        "triton_kernel_attempts": triton_used,
        "total_tokens": total_tok,
        "best_mfu_pct": round(best_mfu, 3),
        "mfu_gain_pct": round(mfu_gain, 3),
        "mfu_gain_per_10k_tokens": round((mfu_gain / (total_tok / 10000.0)) if total_tok > 0 else 0.0, 3),
    }


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s
        if s.endswith("```"):
            s = s[:-3].strip()
    return s


def evolve_meta_strategy_llm(
    current: MetaStrategy,
    *,
    stage_telemetry: dict[str, Any],
    leaderboard: list[dict[str, Any]],
    failure_lessons: list[dict[str, Any]],
    profiler_summary: dict[str, Any] | None,
    llm_call: Callable[[list[dict[str, str]]], tuple[str, dict[str, Any]]],
) -> tuple[MetaStrategy, dict[str, Any]]:
    """Invoke the Meta-LLM to author an updated MetaStrategy from real execution telemetry."""
    payload = {
        "current_strategy": current.to_dict(),
        "stage_telemetry": stage_telemetry,
        "top_code_nodes": leaderboard[:4],
        "recent_failures": failure_lessons[:6],
        "latest_profiler": profiler_summary,
    }
    messages = [
        {"role": "system", "content": META_SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
    ]
    reply, usage = llm_call(messages)
    raw = json.loads(_strip_json_fences(reply))
    if not isinstance(raw, dict):
        raise ValueError("meta-evolver reply must be a JSON object")

    cp = float(raw.get("crossover_prob", current.crossover_prob))
    cp = round(min(0.5, max(0.0, cp)), 3)
    mr = int(raw.get("max_repairs", current.max_repairs))
    mr = min(2, max(1, mr))
    temp = float(raw.get("temperature", current.temperature))
    temp = round(min(0.5, max(0.15, temp)), 3)
    pb = str(raw.get("playbook", current.playbook)).strip()[:1200]
    diag = str(raw.get("diagnosis", "")).strip()[:400]
    if not pb:
        pb = current.playbook

    changed = (
        cp != current.crossover_prob
        or mr != current.max_repairs
        or temp != current.temperature
        or pb != current.playbook
    )
    nxt = MetaStrategy(
        version=current.version + (1 if changed else 0),
        crossover_prob=cp,
        max_repairs=mr,
        temperature=temp,
        playbook=pb,
        diagnosis=diag or "meta_llm_revision",
    )
    return nxt, {"usage": usage, "changed": changed, "diagnosis": nxt.diagnosis}


def pareto_judge_meta(
    prev_wf: MetaStrategy,
    cur_wf: MetaStrategy,
    prev_tel: dict[str, Any],
    cur_tel: dict[str, Any],
) -> tuple[bool, str]:
    """Honest Pareto verdict: never claims promotion if strategy did not actually mutate."""
    if cur_wf.version == prev_wf.version:
        return True, "unchanged_strategy_continue"
    p_mfu, n_mfu = prev_tel["best_mfu_pct"], cur_tel["best_mfu_pct"]
    p_val, n_val = prev_tel["valid_rate"], cur_tel["valid_rate"]
    if n_mfu < p_mfu - 0.5:
        return False, f"rollback_mfu_regression({n_mfu:.2f}<{p_mfu:.2f})"
    if n_mfu > p_mfu + 0.15:
        return True, f"promote_mfu_frontier({p_mfu:.2f}->{n_mfu:.2f})"
    if n_val > p_val + 0.10:
        return True, f"promote_reliability({p_val:.2f}->{n_val:.2f})"
    return False, "rollback_no_pareto_advance"


def save_meta_ledger(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
