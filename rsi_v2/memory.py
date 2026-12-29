"""P2 Hardware- and Workload-Scoped Experience Memory (inspired by RedRSI-Serve & RSI-Drift).

Strict isolation by (device, cube_cores, cann_version, torch_version, fsdp_commit, model_shape,
workload_tokens, tier) prevents silent negative transfer across hardware/software/workload drift.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from rsi_v2.space import classify_tier, compact_summary


@dataclass(frozen=True)
class ScopeKey:
    device: str
    cube_cores: int
    cann_version: str
    torch_version: str
    fsdp_commit: str
    model_shape: str
    workload_tokens: int
    tier: str = "L2"

    def bucket_id(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


class ScopedExperienceBank:
    """Persistent JSONL experience bank partitioned by ScopeKey with drift detection."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: list[dict[str, Any]] = []
        if self.path.is_file():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    self.entries.append(json.loads(line))

    def record(
        self,
        scope: ScopeKey,
        *,
        program: dict[str, Any],
        gain_pct: float | None,
        peak_gib: float | None,
        native_step_ms: float,
        status: str,
        prerequisites: list[str] | None = None,
        note: str = "",
    ) -> dict[str, Any]:
        entry = {
            "bucket_id": scope.bucket_id(),
            "scope": asdict(scope),
            "tier": classify_tier(program),
            "cfg": compact_summary(program),
            "program": program,
            "gain_pct": round(float(gain_pct), 4) if gain_pct is not None else None,
            "peak_gib": round(float(peak_gib), 3) if peak_gib is not None else None,
            "native_step_ms": round(float(native_step_ms), 3),
            "status": status,
            "prerequisites": list(prerequisites or []),
            "note": note,
        }
        self.entries.append(entry)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        return entry

    def check_drift(
        self,
        scope: ScopeKey,
        current_native_ms: float,
        sigma_pair: float,
        *,
        sigma_mult: float = 3.0,
        floor_rel: float = 0.03,
    ) -> dict[str, Any]:
        """Detect silent runtime/environment drift (RSI-Drift guard) against stored baseline."""
        exact = [e for e in self.entries if e["bucket_id"] == scope.bucket_id() and e.get("native_step_ms")]
        if not exact:
            return {"drifted": False, "reason": "no_prior_in_bucket"}
        ref_ms = sum(float(e["native_step_ms"]) for e in exact) / len(exact)
        rel_shift = abs(current_native_ms - ref_ms) / max(ref_ms, 1e-9)
        threshold = max(floor_rel, sigma_mult * max(0.003, float(sigma_pair)))
        drifted = rel_shift > threshold
        return {
            "drifted": drifted,
            "ref_native_ms": round(ref_ms, 3),
            "current_native_ms": round(current_native_ms, 3),
            "rel_shift": round(rel_shift, 6),
            "threshold": round(threshold, 6),
            "status": "stale_needs_reverify" if drifted else "valid",
        }

    def retrieve(
        self,
        scope: ScopeKey,
        *,
        current_native_ms: float | None = None,
        sigma_pair: float = 0.005,
        limit: int = 6,
    ) -> dict[str, Any]:
        """Retrieve exact-scope priors (high trust) and cross-scope hints (explicitly tagged)."""
        bid = scope.bucket_id()
        drift_info = (
            self.check_drift(scope, current_native_ms, sigma_pair)
            if current_native_ms is not None
            else {"drifted": False, "status": "unchecked"}
        )

        exact_ok = [
            e for e in self.entries
            if e["bucket_id"] == bid and e["status"] == "verified" and e["gain_pct"] is not None
        ]
        exact_ok.sort(key=lambda e: float(e["gain_pct"]), reverse=True)

        exact_fail = [
            e for e in self.entries
            if e["bucket_id"] == bid and e["status"] != "verified"
        ]

        # Cross-scope: same model_shape or device, different bucket -> hypothesis-only, never trusted blindly
        cross = [
            e for e in self.entries
            if e["bucket_id"] != bid
            and e["status"] == "verified"
            and e["gain_pct"] is not None
            and (e["scope"]["device"] == scope.device or e["scope"]["model_shape"] == scope.model_shape)
        ]
        cross.sort(key=lambda e: float(e["gain_pct"]), reverse=True)

        def pack(e: dict[str, Any], trust: str) -> dict[str, Any]:
            return {
                "trust": trust,
                "cfg": e["cfg"],
                "gain_pct": e["gain_pct"],
                "peak_gib": e["peak_gib"],
                "prerequisites": e["prerequisites"],
                "note": e["note"],
            }

        trust_label = "stale_reverify_required" if drift_info.get("drifted") else "exact_scope"
        return {
            "bucket_id": bid,
            "drift": drift_info,
            "exact_verified": [pack(e, trust_label) for e in exact_ok[:limit]],
            "exact_failures": [pack(e, "exact_scope_avoid") for e in exact_fail[-limit:]],
            "cross_scope_hints": [pack(e, "cross_scope_hypothesis_only") for e in cross[: max(2, limit // 2)]],
        }
