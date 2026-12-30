"""Code-level evolutionary archive tree for Ascend RSI v3 (Mutation, Crossover, and Repair lineage)."""
from __future__ import annotations

import difflib
import hashlib
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


def compute_unified_diff(parent_code: str, child_code: str, parent_label: str, child_label: str, max_lines: int = 80) -> str:
    lines = list(
        difflib.unified_diff(
            parent_code.splitlines(),
            child_code.splitlines(),
            fromfile=parent_label,
            tofile=child_label,
            n=2,
            lineterm="",
        )
    )
    if len(lines) > max_lines:
        return "\n".join(lines[:max_lines]) + f"\n... ({len(lines) - max_lines} more diff lines truncated)"
    return "\n".join(lines)


def code_sha256(code: str) -> str:
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


@dataclass
class CodeNode:
    id: str
    parent_ids: list[str]
    op_type: str  # seed | mutate | crossover | repair
    code_file: str
    code_sha256: str
    ast_meta: dict[str, Any]
    status: str  # baseline | improved | passed | p95_warn | npu_oom | triton_compile_error | verify_failed | runtime_error | sandbox_rejected
    rationale: str = ""
    diff_vs_parent: str = ""
    score: float | None = None
    step_ms: float | None = None
    p95_ms: float | None = None
    tokens_s: float | None = None
    mfu_pct: float | None = None
    peak_gib: float | None = None
    reserved_gib: float | None = None
    stage_ms: dict[str, float] = field(default_factory=dict)
    verdicts: dict[str, Any] = field(default_factory=dict)
    error: dict[str, Any] = field(default_factory=dict)
    tokens_used: int = 0
    elapsed_s: float = 0.0
    eval_wall_s: float = 0.0
    stage: int = 0
    thinking_enabled: bool = True
    meta_version: int = 0
    dyn_profiled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CodeNode":
        valid = {k: raw[k] for k in cls.__dataclass_fields__ if k in raw}
        return cls(**valid)


class CodeArchive:
    """Manages an evolutionary tree of real Python/Triton candidate implementations."""

    def __init__(self) -> None:
        self.nodes: list[CodeNode] = []
        self._by_id: dict[str, CodeNode] = {}
        self._seen_shas: set[str] = set()

    def add(self, node: CodeNode) -> None:
        self.nodes.append(node)
        self._by_id[node.id] = node
        self._seen_shas.add(node.code_sha256)

    def get(self, node_id: str) -> CodeNode | None:
        return self._by_id.get(node_id)

    def has_code(self, code: str) -> bool:
        return code_sha256(code) in self._seen_shas

    def has_sha(self, sha: str) -> bool:
        return sha in self._seen_shas

    def passing_nodes(self) -> list[CodeNode]:
        return [
            n for n in self.nodes
            if n.score is not None and n.status in ("baseline", "improved", "passed")
        ]

    def valid_nodes(self) -> list[CodeNode]:
        return self.passing_nodes()

    def sample_parent(self, rng: random.Random) -> CodeNode:
        _, parents = self.select_parents(crossover_prob=0.0, seed=rng.randint(0, 10**9))
        return parents[0]

    def sample_crossover_pair(self, rng: random.Random) -> tuple[CodeNode, CodeNode]:
        _, parents = self.select_parents(crossover_prob=1.0, seed=rng.randint(0, 10**9))
        if len(parents) >= 2:
            return parents[0], parents[1]
        p = parents[0]
        return p, p

    def compact_history(self, max_rows: int = 12) -> str:
        lines: list[str] = []
        for n in self.nodes[-max_rows:]:
            if n.status in ("baseline", "improved", "passed"):
                tk = n.ast_meta.get("triton_kernels", [])
                lines.append(
                    f"- {n.id} ({n.op_type}, {n.status}): {n.mfu_pct}% MFU, {n.step_ms}ms, "
                    f"peak={n.peak_gib}GiB, triton={tk} | {n.rationale[:90]}"
                )
            else:
                msg = str((n.error or {}).get("message", ""))[:100]
                lines.append(f"- {n.id} ({n.op_type}, {n.status}): ERR={msg} | {n.rationale[:70]}")
        return "\n".join(lines) if lines else "（尚无历史节点）"

    @classmethod
    def from_list(cls, rows: list[dict[str, Any]]) -> "CodeArchive":
        arc = cls()
        for r in rows:
            arc.add(CodeNode.from_dict(r))
        return arc

    def best_node(self) -> CodeNode:
        passing = self.passing_nodes()
        if not passing:
            return self.nodes[0]
        return max(passing, key=lambda n: float(n.score or 0.0))

    def select_parents(
        self,
        *,
        crossover_prob: float = 0.25,
        seed: int | None = None,
    ) -> tuple[str, list[CodeNode]]:
        """Select parent(s) for next evolutionary step: returns (op_type, [parent1, ...])."""
        passing = self.passing_nodes()
        if not passing:
            return "mutate", [self.nodes[0]]

        rng = random.Random((1337 + len(self.nodes)) if seed is None else seed)
        # Allow 2-parent crossover once >= 2 non-baseline distinct passing branches exist
        non_base = [n for n in passing if n.status != "baseline"]
        if len(non_base) >= 2 and rng.random() < crossover_prob:
            ranked = sorted(non_base, key=lambda n: float(n.score or 0.0), reverse=True)
            p1 = ranked[0]
            # Pick second parent with distinct code lineage (not p1's immediate parent if alternatives exist)
            others = [n for n in ranked[1:] if n.id not in p1.parent_ids] or ranked[1:]
            p2 = others[0]
            return "crossover", [p1, p2]

        # Softmax utility over (score, delta vs parent, novelty = 1/sqrt(children_count + 1))
        scores = [float(n.score or 1.0) for n in passing]
        lo, hi = min(scores), max(scores)
        span = hi - lo if hi > lo else 1.0
        child_counts: dict[str, int] = {n.id: 0 for n in passing}
        for n in self.nodes:
            for pid in n.parent_ids:
                if pid in child_counts:
                    child_counts[pid] += 1

        utils = []
        for n in passing:
            sc = (float(n.score or 1.0) - lo) / span if hi > lo else 0.5
            p0 = self._by_id.get(n.parent_ids[0]) if n.parent_ids else None
            delta = max(0.0, (float(n.score or 1.0) - float(p0.score or 1.0)) / span) if (p0 and p0.score) else 0.0
            nov = 1.0 / math.sqrt(child_counts[n.id] + 1.0)
            utils.append(2.2 * sc + 0.35 * delta + 0.20 * nov)

        max_u = max(utils)
        weights = [math.exp(u - max_u) for u in utils]
        chosen = rng.choices(passing, weights=weights, k=1)[0]
        return "mutate", [chosen]

    def failure_lessons(self, max_items: int = 6) -> list[dict[str, Any]]:
        """Extract concise failure lessons (compiler/OOM/verify bugs) to prevent repeat mistakes."""
        failed = [
            n for n in self.nodes
            if n.status not in ("baseline", "improved", "passed")
        ]
        lessons = []
        for n in failed[-max_items:]:
            err = n.error or {}
            lessons.append({
                "id": n.id,
                "parent": n.parent_ids[0] if n.parent_ids else "",
                "status": n.status,
                "kind": err.get("kind", n.status),
                "message": str(err.get("message", ""))[:220],
                "rationale": n.rationale[:140],
            })
        return lessons

    def leaderboard(self, top_k: int = 5) -> list[dict[str, Any]]:
        passing = sorted(self.passing_nodes(), key=lambda n: float(n.score or 0.0), reverse=True)
        out = []
        for n in passing[:top_k]:
            out.append({
                "id": n.id,
                "parents": n.parent_ids,
                "op_type": n.op_type,
                "mfu_pct": n.mfu_pct,
                "step_ms": n.step_ms,
                "peak_gib": n.peak_gib,
                "reserved_gib": n.reserved_gib,
                "stage_ms": n.stage_ms,
                "triton_kernels": n.ast_meta.get("triton_kernels", []),
                "rationale": n.rationale[:140],
            })
        return out

    def to_list(self) -> list[dict[str, Any]]:
        return [n.to_dict() for n in self.nodes]
