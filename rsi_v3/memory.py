"""Two-tier bucketed persistent experience store for Ascend RSI v3 (anti-RSI-Drift).

Separates cross-workload hardware/API lessons from strictly workload-scoped search strategies:
1. Tier 1 (`platform_lessons`, bucketed by device|cann|torch):
   Verified CANN / torch_npu / Triton-Ascend pitfalls and fixes reusable across workloads on the
   same chip + software stack (e.g., npu_apply_adam_w beta^(t-1) semantics, BNSD RoPE broadcast,
   DTensor view+inplace rules, Triton UB tile constraints).
2. Tier 2 (`workload_buckets`, bucketed by device|cann|model|b{B}_ga{GA}_s{S}):
   Strictly shape-matched MetaStrategy & frontier summaries so memory/recompute choices from one
   sequence length or batch size never cause negative transfer (RSI-Drift) on another workload.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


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
    """Persistent JSON-backed two-tier experience bank for RSI v3."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.data: dict[str, Any] = {
            "version": "rsi-v3-memory-1",
            "platform_lessons": {},
            "workload_buckets": {},
        }
        if self.path and self.path.is_file():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self.data["platform_lessons"] = dict(loaded.get("platform_lessons") or {})
                self.data["workload_buckets"] = dict(loaded.get("workload_buckets") or {})

    def save(self, path: Path | None = None) -> None:
        target = Path(path) if path else self.path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(target)

    def add_platform_lesson(
        self,
        p_key: str,
        *,
        kind: str,
        symptom: str,
        resolution: str,
        source: str,
        max_per_bucket: int = 12,
    ) -> bool:
        bucket = self.data["platform_lessons"].setdefault(p_key, [])
        sig = _normalize_sig(f"{kind}:{symptom}")
        for entry in bucket:
            if entry.get("sig") == sig:
                # Prefer keeping richer resolution text if newly repaired
                if resolution and len(resolution) > len(entry.get("resolution", "")):
                    entry["resolution"] = resolution[:260]
                entry["hits"] = int(entry.get("hits", 1)) + 1
                return False
        bucket.append({
            "sig": sig,
            "kind": kind,
            "symptom": symptom[:220],
            "resolution": resolution[:260],
            "source": source,
            "hits": 1,
        })
        if len(bucket) > max_per_bucket:
            # Retain entries with resolved fixes and highest hit count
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
    ) -> bool:
        cur = self.data["workload_buckets"].get(w_key)
        improved = cur is None or float(best_mfu_pct) > float(cur.get("best_mfu_pct", 0.0))
        if improved:
            self.data["workload_buckets"][w_key] = {
                "best_mfu_pct": round(float(best_mfu_pct), 3),
                "best_step_ms": round(float(best_step_ms), 3),
                "peak_gib": round(float(peak_gib), 3),
                "reserved_gib": round(float(reserved_gib), 3),
                "strategy": strategy,
                "triton_kernels": list(triton_kernels or []),
                "source": source,
                "runs": int((cur or {}).get("runs", 0)) + 1,
            }
        else:
            cur["runs"] = int(cur.get("runs", 0)) + 1
        return improved

    def query(
        self,
        *,
        p_key: str,
        w_key: str,
        max_lessons: int = 8,
    ) -> dict[str, Any]:
        """Retrieve cross-workload platform lessons + strictly same-workload strategy."""
        lessons = list(self.data["platform_lessons"].get(p_key) or [])
        lessons.sort(key=lambda e: (1 if e.get("resolution") else 0, int(e.get("hits", 1))), reverse=True)
        compact_lessons = [
            {
                "kind": e["kind"],
                "symptom": e["symptom"],
                "resolution": e.get("resolution", ""),
            }
            for e in lessons[:max_lessons]
        ]
        wb = self.data["workload_buckets"].get(w_key)
        return {
            "platform_bucket": p_key,
            "workload_bucket": w_key,
            "platform_lessons": compact_lessons,
            "same_workload_frontier": (
                {
                    "best_mfu_pct": wb["best_mfu_pct"],
                    "best_step_ms": wb["best_step_ms"],
                    "peak_gib": wb["peak_gib"],
                    "reserved_gib": wb["reserved_gib"],
                    "source": wb["source"],
                    "strategy": wb.get("strategy"),
                }
                if wb
                else None
            ),
        }

    def ingest_campaign(
        self,
        campaign: dict[str, Any],
        *,
        source_name: str,
        device: str = "Ascend950DT",
        cann: str = "9.2.1",
        torch_ver: str = "2.10",
        model: str = "qwen3-8b",
    ) -> dict[str, int]:
        """Extract verified repair lessons and same-workload frontier from a completed campaign_v3.json."""
        cfg = campaign.get("config") or {}
        p_key = platform_bucket_key(device=device, cann=cann, torch_ver=torch_ver)
        w_key = workload_bucket_key(
            device=device,
            cann=cann,
            model=model,
            batch=int(cfg.get("batch", 2)),
            grad_accum=int(cfg.get("grad_accum", 1)),
            seq=int(cfg.get("seq", 2048)),
        )
        nodes = campaign.get("nodes") or []
        by_id = {n["id"]: n for n in nodes}
        added_lessons = 0

        # Extract high-signal failure -> successful repair pairs first
        for n in nodes:
            if n.get("op_type") == "repair" and n.get("status") in ("improved", "passed"):
                pids = n.get("parent_ids") or []
                parent = by_id.get(pids[0]) if pids else None
                if parent and parent.get("error"):
                    err = parent["error"]
                    kind = str(err.get("kind") or parent.get("status") or "runtime_error")
                    msg = str(err.get("message") or "").strip()
                    if msg and "resident worker exited unexpectedly" not in msg:
                        if self.add_platform_lesson(
                            p_key,
                            kind=kind,
                            symptom=msg,
                            resolution=str(n.get("rationale") or ""),
                            source=f"{source_name}:{parent['id']}->{n['id']}",
                        ):
                            added_lessons += 1

        # Also record unresolved contract/verify/triton traps so future runs avoid repeating them
        for n in nodes:
            if n.get("status") in ("triton_compile_error", "contract_error", "verify_failed", "npu_oom"):
                err = n.get("error") or {}
                msg = str(err.get("message") or "").strip()
                if msg and "resident worker exited unexpectedly" not in msg:
                    if self.add_platform_lesson(
                        p_key,
                        kind=str(err.get("kind") or n["status"]),
                        symptom=msg,
                        resolution="",
                        source=f"{source_name}:{n['id']}",
                    ):
                        added_lessons += 1

        passing = [
            n for n in nodes
            if n.get("status") in ("baseline", "improved", "passed") and n.get("mfu_pct") is not None
        ]
        updated_frontier = 0
        if passing:
            best = max(passing, key=lambda x: float(x["mfu_pct"]))
            if self.update_workload_bucket(
                w_key,
                best_mfu_pct=float(best["mfu_pct"]),
                best_step_ms=float(best["step_ms"]),
                peak_gib=float(best.get("peak_gib") or 0.0),
                reserved_gib=float(best.get("reserved_gib") or 0.0),
                strategy=campaign.get("strategy_final"),
                source=f"{source_name}:{best['id']}",
                triton_kernels=(best.get("ast_meta") or {}).get("triton_kernels", []),
            ):
                updated_frontier = 1

        return {"added_lessons": added_lessons, "updated_frontier": updated_frontier}
