"""Crash-safe per-node JSONL event ledger, full resource cost accounting, and --resume support.

Addresses two core InfraRSI / production-engineering requirements:
1. Every evaluated node, repair, profiler capture, and meta-stage immediately appends to
   `events.jsonl` and atomically checkpoints `campaign_v3.json` so mid-lease interrupts never
   lose progress and `--resume` picks up cleanly at the next round.
2. Tracks full NPU card-seconds (productive vs failed/repaired), LLM wall time, async CPU–NPU
   overlap time saved, and token cost per +1% MFU gain.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from rsi_v3.io_utils import append_jsonl, read_json, read_jsonl, write_json


class CampaignLedger:
    """Append-only JSONL event log + full NPU & token cost accountant."""

    def __init__(self, out_dir: Path, *, world_size: int = 2) -> None:
        self.out_dir = Path(out_dir)
        self.events_path = self.out_dir / "events.jsonl"
        self.world_size = int(world_size)
        self.stats: dict[str, Any] = {
            "world_size": self.world_size,
            "npu_eval_s_total": 0.0,
            "npu_eval_s_productive": 0.0,
            "npu_eval_s_failed": 0.0,
            "npu_profile_s": 0.0,
            "llm_wall_s_total": 0.0,
            "async_overlap_saved_s": 0.0,
            "tokens_total": 0,
            "tokens_failed": 0,
            "eval_count": 0,
            "passed_count": 0,
            "failed_count": 0,
            "microbench_catches": 0,
            "probe_catches": 0,
            "sandbox_rejects": 0,
            "resumed_sessions": 0,
        }

    def load_existing(self) -> list[dict[str, Any]]:
        """Reconstruct cost counters from existing `events.jsonl` on `--resume`."""
        rows = read_jsonl(self.events_path)
        for ev in rows:
            kind = ev.get("event")
            if kind == "node_eval":
                self._accumulate_node_cost(ev)
            elif kind == "dyn_profile":
                self.stats["npu_profile_s"] += float(ev.get("wall_s", 0.0))
            elif kind == "async_overlap":
                self.stats["async_overlap_saved_s"] += float(ev.get("saved_s", 0.0))
            elif kind == "llm_call":
                self.stats["llm_wall_s_total"] += float(ev.get("wall_s", 0.0))
                self.stats["tokens_total"] += int(ev.get("tokens", 0))
        if rows:
            self.stats["resumed_sessions"] = int(self.stats.get("resumed_sessions", 0)) + 1
        return rows

    def _accumulate_node_cost(self, ev: dict[str, Any]) -> None:
        wall = float(ev.get("eval_wall_s", 0.0))
        status = str(ev.get("status", ""))
        tokens = int(ev.get("tokens_used", 0))
        self.stats["eval_count"] += 1
        self.stats["npu_eval_s_total"] += wall
        if status in ("baseline", "improved", "passed"):
            self.stats["passed_count"] += 1
            self.stats["npu_eval_s_productive"] += wall
        else:
            self.stats["failed_count"] += 1
            self.stats["npu_eval_s_failed"] += wall
            self.stats["tokens_failed"] += tokens
            if status == "microbench_failed":
                self.stats["microbench_catches"] += 1
            elif status == "probe_failed":
                self.stats["probe_catches"] += 1
            elif status == "sandbox_rejected":
                self.stats["sandbox_rejects"] += 1

    def record_event(self, event: str, payload: dict[str, Any]) -> None:
        row = {"ts": round(time.time(), 3), "event": event, **payload}
        append_jsonl(self.events_path, row)
        if event == "node_eval":
            self._accumulate_node_cost(row)
        elif event == "dyn_profile":
            self.stats["npu_profile_s"] += float(payload.get("wall_s", 0.0))
        elif event == "async_overlap":
            self.stats["async_overlap_saved_s"] += float(payload.get("saved_s", 0.0))
        elif event == "llm_call":
            self.stats["llm_wall_s_total"] += float(payload.get("wall_s", 0.0))
            self.stats["tokens_total"] += int(payload.get("tokens", 0))

    def cost_summary(self, *, base_mfu_pct: float = 0.0, best_mfu_pct: float = 0.0) -> dict[str, Any]:
        ws = self.world_size
        tot_s = float(self.stats["npu_eval_s_total"]) + float(self.stats["npu_profile_s"])
        prod_s = float(self.stats["npu_eval_s_productive"])
        fail_s = float(self.stats["npu_eval_s_failed"])
        card_hours_total = tot_s * ws / 3600.0
        card_hours_failed = fail_s * ws / 3600.0
        mfu_gain = max(0.0, float(best_mfu_pct) - float(base_mfu_pct))
        return {
            "world_size": ws,
            "npu_card_hours_total": round(card_hours_total, 4),
            "npu_card_hours_productive": round(prod_s * ws / 3600.0, 4),
            "npu_card_hours_failed": round(card_hours_failed, 4),
            "productive_npu_share_pct": round(100.0 * prod_s / max(tot_s, 1e-6), 2),
            "npu_eval_s_total": round(float(self.stats["npu_eval_s_total"]), 2),
            "npu_profile_s": round(float(self.stats["npu_profile_s"]), 2),
            "llm_wall_s_total": round(float(self.stats["llm_wall_s_total"]), 2),
            "async_overlap_saved_s": round(float(self.stats["async_overlap_saved_s"]), 2),
            "tokens_total": int(self.stats["tokens_total"]),
            "tokens_failed": int(self.stats["tokens_failed"]),
            "microbench_catches": int(self.stats["microbench_catches"]),
            "probe_catches": int(self.stats["probe_catches"]),
            "sandbox_rejects": int(self.stats["sandbox_rejects"]),
            "resumed_sessions": int(self.stats["resumed_sessions"]),
            "card_hours_per_1pp_mfu": round(card_hours_total / mfu_gain, 4) if mfu_gain >= 0.05 else None,
            "tokens_per_1pp_mfu": int(round(self.stats["tokens_total"] / mfu_gain)) if mfu_gain >= 0.05 else None,
        }


def save_campaign_checkpoint(out_dir: Path, state: dict[str, Any]) -> None:
    """Atomically write campaign_v3.json after every node so crashes never lose state."""
    write_json(out_dir / "campaign_v3.json", state)


def load_campaign_checkpoint(out_dir: Path) -> dict[str, Any] | None:
    p = Path(out_dir) / "campaign_v3.json"
    if not p.is_file():
        return None
    data = read_json(p)
    return data if isinstance(data, dict) and data.get("nodes") else None
