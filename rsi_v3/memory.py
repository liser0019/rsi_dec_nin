"""Drift-aware two-tier bucketed persistent experience store for Ascend RSI v3 (anti-RSI-Drift).

Separates cross-workload hardware/API lessons from strictly workload-scoped search strategies,
and defends against silent environment drift (`RSI-Drift`, arXiv:2612.21771):
1. Tier 1 (`platform_lessons`, bucketed by device|cann|torch):
   Verified CANN / torch_npu / Triton-Ascend pitfalls and fixes reusable across workloads on the
   same chip + software stack. Each entry tracks `created_at`, `last_verified_at`, `env_fingerprint`,
   `success_count`, and `fail_count`, enabling TTL decay and auto-eviction of stale/harmful rules.
2. Tier 2 (`workload_buckets`, bucketed by device|cann|model|b{B}_ga{GA}_s{S}):
   Strictly shape-matched MetaStrategy & frontier summaries so memory/recompute choices from one
   sequence length or batch size never cause negative transfer on another workload.
3. Silent Drift Detection (`check_drift`):
   Compares stored `env_fingerprint` (hash of device + CANN + torch + torch_npu + triton + transformers)
   against live environment; on mismatch, flags entries `needs_reverify=True` instead of silently trusting them.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from rsi_v3.io_utils import write_json

DEFAULT_LESSON_TTL_DAYS = 30.0
MAX_LESSON_FAIL_RATE = 0.75


def platform_bucket_key(*, device: str = "Ascend950DT", cann: str = "9.2.1", torch_ver: str = "2.10") -> str:
    dev = re.sub(r"[^A-Za-z0-9._-]+", "_", device.strip() or "Ascend950DT")
    c = re.sub(r"[^A-Za-z0-9._-]+", "_", cann.strip() or "unknown")
    tv = ".".join(torch_ver.split(".")[:2]) if torch_ver else "2.10"
    return f"{dev}|cann{c}|torch{tv}"


def workload_bucket_key(
    *,
    device: str = "Ascend950DT",
    cann: str = "9.2.1",
    model: str = "qwen3-8b",
    batch: int = 2,
    grad_accum: int = 1,
    seq: int = 2048,
) -> str:
    dev = re.sub(r"[^A-Za-z0-9._-]+", "_", device.strip() or "Ascend950DT")
    c = re.sub(r"[^A-Za-z0-9._-]+", "_", cann.strip() or "unknown")
    m = re.sub(r"[^A-Za-z0-9._-]+", "_", model.strip().lower() or "qwen3-8b")
    return f"{dev}|cann{c}|{m}|b{int(batch)}_ga{int(grad_accum)}_s{int(seq)}"


def _normalize_sig(text: str) -> str:
    s = re.sub(r"\d+(?:\.\d+)?", "#", text.lower())
    s = re.sub(r"\s+", " ", s).strip()
    return s[:96]


class ExperienceMemory:
    """Persistent JSON-backed, drift-aware two-tier experience bank for RSI v3."""

    def __init__(self, path: Path | None = None, *, ttl_days: float = DEFAULT_LESSON_TTL_DAYS) -> None:
        self.path = Path(path) if path else None
        self.ttl_days = float(ttl_days)
        self.data: dict[str, Any] = {
            "version": "rsi-v3-memory-2",
            "env_fingerprints": {},
            "platform_lessons": {},
            "workload_buckets": {},
        }
        if self.path and self.path.is_file():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self.data["env_fingerprints"] = dict(loaded.get("env_fingerprints") or {})
                self.data["platform_lessons"] = dict(loaded.get("platform_lessons") or {})
                self.data["workload_buckets"] = dict(loaded.get("workload_buckets") or {})

    def save(self, path: Path | None = None) -> None:
        target = Path(path) if path else self.path
        if target is None:
            return
        write_json(target, self.data)

    def check_drift(self, p_key: str, *, current_env_fp: str) -> dict[str, Any]:
        """Detect silent software-stack drift within the same platform bucket."""
        if not current_env_fp:
            return {"drifted": False, "reason": "no_fingerprint"}
        stored_fp = self.data["env_fingerprints"].get(p_key)
        if not stored_fp:
            self.data["env_fingerprints"][p_key] = current_env_fp
            return {"drifted": False, "reason": "initialized"}
        if stored_fp == current_env_fp:
            return {"drifted": False, "reason": "matched", "env_fingerprint": current_env_fp}

        # Silent drift detected (e.g., patch upgrade inside same major/minor bucket)!
        # Mark existing lessons in this bucket as needing re-verification rather than blindly trusting.
        flagged = 0
        for entry in self.data["platform_lessons"].get(p_key, []):
            entry["needs_reverify"] = True
            flagged += 1
        self.data["env_fingerprints"][p_key] = current_env_fp
        return {
            "drifted": True,
            "old_fingerprint": stored_fp,
            "new_fingerprint": current_env_fp,
            "flagged_lessons": flagged,
        }

    def prune_stale_lessons(self, p_key: str, *, now_ts: float | None = None) -> int:
        """Evict expired or repeatedly failing lessons to prevent stale-memory poisoning."""
        now = float(now_ts if now_ts is not None else time.time())
        ttl_s = self.ttl_days * 86400.0
        bucket = self.data["platform_lessons"].get(p_key, [])
        if not bucket:
            return 0
        kept = []
        removed = 0
        for e in bucket:
            last_v = float(e.get("last_verified_at") or e.get("created_at") or now)
            age_s = max(0.0, now - last_v)
            succ = int(e.get("success_count", 0))
            fail = int(e.get("fail_count", 0))
            total_out = succ + fail
            bad_rate = (fail / total_out) if total_out >= 3 else 0.0
            if age_s > ttl_s or bad_rate > MAX_LESSON_FAIL_RATE:
                removed += 1
                continue
            kept.append(e)
        self.data["platform_lessons"][p_key] = kept
        return removed

    def record_lesson_outcome(self, p_key: str, sig: str, *, succeeded: bool, now_ts: float | None = None) -> bool:
        """Record whether a campaign using a platform lesson succeeded or hit regressions."""
        now = float(now_ts if now_ts is not None else time.time())
        for e in self.data["platform_lessons"].get(p_key, []):
            if e.get("sig") == sig:
                if succeeded:
                    e["success_count"] = int(e.get("success_count", 0)) + 1
                    e["last_verified_at"] = round(now, 1)
                    e["needs_reverify"] = False
                else:
                    e["fail_count"] = int(e.get("fail_count", 0)) + 1
                return True
        return False

    def add_platform_lesson(
        self,
        p_key: str,
        *,
        kind: str,
        symptom: str,
        resolution: str,
        source: str,
        env_fingerprint: str = "",
        max_per_bucket: int = 12,
        now_ts: float | None = None,
    ) -> bool:
        now = round(float(now_ts if now_ts is not None else time.time()), 1)
        bucket = self.data["platform_lessons"].setdefault(p_key, [])
        sig = _normalize_sig(f"{kind}:{symptom}")
        for entry in bucket:
            if entry.get("sig") == sig:
                if resolution and len(resolution) > len(entry.get("resolution", "")):
                    entry["resolution"] = resolution[:260]
                entry["hits"] = int(entry.get("hits", 1)) + 1
                entry["last_verified_at"] = now
                entry["needs_reverify"] = False
                if env_fingerprint:
                    entry["env_fingerprint"] = env_fingerprint
                return False
        bucket.append({
            "sig": sig,
            "kind": kind,
            "symptom": symptom[:220],
            "resolution": resolution[:260],
            "source": source,
            "hits": 1,
            "created_at": now,
            "last_verified_at": now,
            "success_count": 1 if resolution else 0,
            "fail_count": 0,
            "needs_reverify": False,
            "env_fingerprint": env_fingerprint,
        })
        if len(bucket) > max_per_bucket:
            bucket.sort(key=lambda e: (1 if e.get("resolution") else 0, int(e.get("hits", 1))), reverse=True)
            del bucket[max_per_bucket:]
        return True

    def update_workload_bucket(
        self,
        w_key: str,
        *,
        best_mfu_pct: float,
        best_step_ms: float,
        peak_gib: float,
        reserved_gib: float,
        strategy: dict[str, Any] | None,
        source: str,
        triton_kernels: list[str] | None = None,
        env_fingerprint: str = "",
        now_ts: float | None = None,
    ) -> bool:
        now = round(float(now_ts if now_ts is not None else time.time()), 1)
        cur = self.data["workload_buckets"].get(w_key)
        improved = cur is None or float(best_mfu_pct) > float(cur.get("best_mfu_pct", 0.0))
        if improved:
            self.data["workload_buckets"][w_key] = {
                "best_mfu_pct": round(float(best_mfu_pct), 3),
                "best_step_ms": round(float(best_step_ms), 3),
                "peak_gib": round(float(peak_gib), 3),
                "reserved_gib": round(float(reserved_gib), 3),
                "strategy": strategy,
                "source": source,
                "triton_kernels": sorted(set(triton_kernels or [])),
                "env_fingerprint": env_fingerprint,
                "last_verified_at": now,
                "runs": int((cur or {}).get("runs", 0)) + 1,
            }
        else:
            assert cur is not None
            cur["runs"] = int(cur.get("runs", 0)) + 1
            cur["last_verified_at"] = now
        return improved

    def ingest_campaign(
        self,
        campaign: dict[str, Any],
        *,
        source_name: str,
        device: str = "Ascend950DT",
        cann: str = "9.2.1",
        torch_ver: str = "2.10",
        model: str = "qwen3-8b",
        env_fingerprint: str = "",
    ) -> dict[str, int]:
        """Distill verified platform pitfalls & workload frontier from a completed campaign_v3 dict."""
        cfg = campaign.get("config") or {}
        env = campaign.get("environment") or {}
        dev = device if device != "Ascend950DT" or not env.get("device") else str(env["device"])
        cn = cann if cann != "9.2.1" or not env.get("cann") else str(env["cann"])
        tv = torch_ver if torch_ver != "2.10" or not env.get("torch") else str(env["torch"])
        efp = env_fingerprint or str(env.get("env_fingerprint", ""))

        p_key = platform_bucket_key(device=dev, cann=cn, torch_ver=tv)
        w_key = workload_bucket_key(
            device=dev,
            cann=cn,
            model=model,
            batch=int(cfg.get("batch", 2)),
            grad_accum=int(cfg.get("grad_accum", 1)),
            seq=int(cfg.get("seq", 2048)),
        )
        if efp:
            self.data["env_fingerprints"][p_key] = efp

        nodes = campaign.get("nodes") or []
        by_id = {n["id"]: n for n in nodes if isinstance(n, dict) and n.get("id")}
        added_lessons = 0

        for n in nodes:
            if n.get("op_type") == "repair" and n.get("status") in ("improved", "passed"):
                pids = n.get("parent_ids") or []
                parent = by_id.get(pids[0]) if pids else None
                if parent and parent.get("error"):
                    err = parent["error"]
                    added = self.add_platform_lesson(
                        p_key,
                        kind=str(err.get("kind", parent.get("status", "error"))),
                        symptom=str(err.get("message", "")),
                        resolution=str(n.get("rationale", "")),
                        source=f"{source_name}:{parent['id']}->{n['id']}",
                        env_fingerprint=efp,
                    )
                    added_lessons += int(added)

        for n in nodes:
            st = n.get("status", "")
            err = n.get("error") or {}
            if st in ("npu_oom", "triton_compile_error", "contract_error", "probe_failed", "verify_failed") and err.get("message"):
                added = self.add_platform_lesson(
                    p_key,
                    kind=str(err.get("kind", st)),
                    symptom=str(err.get("message", "")),
                    resolution="",
                    source=f"{source_name}:{n['id']}",
                    env_fingerprint=efp,
                )
                added_lessons += int(added)

        pruned = self.prune_stale_lessons(p_key)

        passing = [n for n in nodes if n.get("status") in ("baseline", "improved", "passed") and n.get("mfu_pct") is not None]
        updated_frontier = 0
        if passing:
            best = max(passing, key=lambda x: float(x["mfu_pct"]))
            upd = self.update_workload_bucket(
                w_key,
                best_mfu_pct=float(best["mfu_pct"]),
                best_step_ms=float(best["step_ms"]),
                peak_gib=float(best.get("peak_gib") or 0.0),
                reserved_gib=float(best.get("reserved_gib") or 0.0),
                strategy=campaign.get("strategy_final"),
                source=f"{source_name}:{best['id']}",
                triton_kernels=(best.get("ast_meta") or {}).get("triton_kernels") or [],
                env_fingerprint=efp,
            )
            updated_frontier = int(upd)
        return {"added_lessons": added_lessons, "pruned_lessons": pruned, "updated_frontier": updated_frontier}

    def query(self, p_key: str, w_key: str, *, max_lessons: int = 8, now_ts: float | None = None) -> dict[str, Any]:
        """Retrieve drift-checked platform lessons + strictly shape-matched workload bucket."""
        self.prune_stale_lessons(p_key, now_ts=now_ts)
        lessons = list(self.data["platform_lessons"].get(p_key, []))
        # Prefer verified, non-drifted lessons with concrete resolutions
        lessons.sort(
            key=lambda e: (
                0 if e.get("needs_reverify") else 1,
                1 if e.get("resolution") else 0,
                int(e.get("hits", 1)),
            ),
            reverse=True,
        )
        lessons = lessons[:max_lessons]
        wb = self.data["workload_buckets"].get(w_key)

        lines: list[str] = []
        if lessons:
            lines.append(f"=== 同平台历史避坑经验（{p_key}，跨负载复用） ===")
            for i, e in enumerate(lessons, 1):
                tag = "[待复验] " if e.get("needs_reverify") else ""
                res = f" -> 修复: {e['resolution']}" if e.get("resolution") else "（历史反复失败，避免踩坑）"
                lines.append(f"{i}. {tag}[{e['kind']}] {e['symptom'][:140]}{res}")
        if wb:
            lines.append(f"\n=== 同负载历史前沿参考（{w_key}） ===")
            lines.append(
                f"- 历史最优: {wb['best_mfu_pct']:.2f}% MFU ({wb['best_step_ms']:.2f} ms, "
                f"peak={wb['peak_gib']:.2f}/{wb['reserved_gib']:.2f} GiB, source={wb['source']}, "
                f"triton={wb.get('triton_kernels', [])})"
            )
        else:
            lines.append(f"\n=== 负载分桶隔离提示（{w_key}） ===")
            lines.append("- 当前为新负载形状分桶，未复用其他 batch/seq 的显存与重计算策略，请按当前负载实测显存余量独立寻优。")

        return {
            "platform_lessons": lessons,
            "workload_bucket": wb,
            "same_workload_frontier": wb,
            "same_workload_hit": wb is not None,
            "prompt_text": "\n".join(lines),
        }
