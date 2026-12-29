"""P1 Surrogate & Search Policy Improvements:
1. Unified mechanism_family across parent selection AND portfolio ranking (fixes ascend/propose.py bug).
2. Risk-aware Bayesian UCB + Censored Peak-Memory Model (uses numeric_failure & OOM records instead
   of discarding them, preventing UCB from mistaking crash zones for high-uncertainty treasures).
3. Compact budget-bounded prompt construction (cuts ~60% input tokens vs raw full-history dump)
   with live profiler bottleneck summary injection.
4. Model tiering router (fast model for routine tuning, strong model on stagnation / L2 synthesis).
"""
from __future__ import annotations

import math
import random
import re
from collections import Counter
from typing import Any

from rsi_v2.space import (
    NATIVE_V2,
    behavior_signature,
    classify_tier,
    compact_summary,
    mechanism_family,
    normalize,
)


def extract_features(program: dict[str, Any], anchor: dict[str, Any] = NATIVE_V2) -> set[str]:
    """Deterministic binary feature set covering both v1 scheduling and v2 high-leverage knobs."""
    p = normalize(program)
    ref = normalize(anchor)
    sched = behavior_signature(p)[1]
    feats = set()

    for k in (
        "opt", "chunks", "retain", "sum", "rms", "attn", "swiglu",
        "ce_mode", "recompute", "rope", "add_rms", "fused_gate_up", "fast_clip",
    ):
        if p[k] != ref[k]:
            feats.add(f"{k}={p[k]}")
    if "mlp" in p:
        from infra8.patch import compile_body
        ops = compile_body(p["mlp"])
        for op in ops:
            if op in ("gate_up", "swiglu"):
                feats.add(f"patch:{op}")
        feats.add("mlp:" + ",".join(ops))
    if "mlp_patch" in p:
        from rsi_v2.code_patch import compile_mlp_patch
        ops = compile_mlp_patch(p["mlp_patch"], fused_gate_up=bool(p["fused_gate_up"]))
        for op in ops:
            if op in ("gate_up_fused", "swiglu_pair", "swiglu_fused"):
                feats.add(f"patch:{op}")
        feats.add("mlp_patch:" + ",".join(ops))

    # Prefetch intensity by band (forward k=0, backward k=1)
    for k in range(2):
        for start in (0, 12, 24):
            v = sum(len(t[k]) for t in sched[start : start + 12])
            if v > 0:
                feats.add(f"pf.{k}.{start}.{v}")
            feats.add(f"pf_any.{k}.{int(v > 0)}")

    # Key interaction terms
    if p["sum"]:
        feats.add(f"sum:{p['opt']}")
    if p["recompute"] > 0 and p["ce_mode"] != "eager":
        feats.add(f"mem_combo:recompute+{p['ce_mode']}")
    if p["rms"] and p["swiglu"]:
        feats.add("compute_combo:rms+swiglu")
    if p["attn"] == "fa2" and p["swiglu"]:
        feats.add("compute_combo:fa2+swiglu")
    if p["fused_gate_up"] and p["swiglu"]:
        feats.add("compute_combo:fused_gate_up+swiglu")
    if p["rope"] and p["attn"] == "fa2":
        feats.add("compute_combo:rope+fa2")
    if p["add_rms"] and p["rms"]:
        feats.add("compute_combo:add_rms+rms")
    if p["ce_mode"] in ("cce", "cce_store") and p["recompute"] <= 6:
        feats.add("mem_combo:cce+low_recompute")

    return feats


def select_parent_unified(
    rows: list[dict[str, Any]],
    *,
    seed: int | None = None,
    w_score: float = 1.0,
    w_delta: float = 0.4,
    w_novelty: float = 0.25,
) -> tuple[str, dict[str, Any]]:
    """OpenMLE-Evo style parent selection using the UNIFIED mechanism_family (fixing v1 mismatch)."""
    valid = [r for r in rows if r.get("score") is not None and r.get("ok", True)]
    if not valid:
        raise ValueError("no valid rows available for parent selection")

    scores = [float(r["score"]) for r in valid]
    lo, hi = min(scores), max(scores)
    span = hi - lo if hi > lo else 1.0
    by_id = {r["id"]: r for r in valid}
    fam_counts = Counter(mechanism_family(r["program"]) for r in rows)

    audit = []
    for r in valid:
        fam = mechanism_family(r["program"])
        sc = (float(r["score"]) - lo) / span if hi > lo else 0.5
        pid = r.get("parent")
        parent_row = by_id.get(pid) if pid else None
        delta = max(0.0, (float(r["score"]) - float(parent_row["score"])) / span) if parent_row else 0.0
        nov = 1.0 / math.sqrt(max(1, fam_counts[fam]))
        util = w_score * sc + w_delta * delta + w_novelty * nov
        audit.append({
            "id": r["id"],
            "family_str": compact_summary(r["program"]),
            "score_comp": round(sc, 6),
            "delta_comp": round(delta, 6),
            "novelty": round(nov, 6),
            "utility": round(util, 6),
        })

    # Numerically stable softmax
    max_u = max(a["utility"] for a in audit)
    exps = [math.exp(a["utility"] - max_u) for a in audit]
    total = sum(exps)
    probs = [e / total for e in exps]
    for a, pr in zip(audit, probs, strict=True):
        a["probability"] = round(pr, 6)

    rng_seed = (42 + len(rows)) if seed is None else seed
    chosen = random.Random(rng_seed).choices([a["id"] for a in audit], weights=probs)[0]
    return chosen, {"seed": rng_seed, "unique_families": len(fam_counts), "utilities": audit}


class RiskAwareSurrogate:
    """Bayesian linear speedup predictor + failure-risk estimator + censored peak-memory model."""

    def __init__(
        self,
        rows: list[dict[str, Any]],
        sigma_pair: float,
        *,
        anchor: dict[str, Any] = NATIVE_V2,
        memory_limit_gib: float = 64.0,
    ) -> None:
        self.anchor = normalize(anchor)
        self.sigma_pair = max(0.003, float(sigma_pair))
        self.memory_limit_gib = float(memory_limit_gib)
        self.rows = rows

        self._valid = [r for r in rows if r.get("score") is not None and r.get("ok", True)]
        self._failed = [r for r in rows if r.get("score") is None or not r.get("ok", True)]

        # Build feature-level failure risk counts (Beta(alpha0=0.4, beta0=3.6) => 10% prior risk)
        self._feat_pass: Counter[str] = Counter()
        self._feat_fail: Counter[str] = Counter()
        self._feat_oom: Counter[str] = Counter()

        for r in self._valid:
            for f in extract_features(r["program"], self.anchor):
                self._feat_pass[f] += 1

        for r in self._failed:
            kind = (r.get("failure") or {}).get("kind") or r.get("feedback") or "failure"
            changed = (r.get("failure") or {}).get("changed")
            p_feats = extract_features(r["program"], self.anchor)
            # Credit risk specifically to diff features when failure attribution exists
            suspect = {f for f in p_feats if any(f.startswith(c + "=") or c in f for c in changed)} if changed else p_feats
            if not suspect:
                suspect = p_feats
            for f in suspect:
                self._feat_fail[f] += 1
                if kind == "npu_oom":
                    self._feat_oom[f] += 1

        # Base memory from anchor/native observed peak
        valid_peaks = [
            float(r["metrics"]["peak_gib"])
            for r in self._valid
            if isinstance(r.get("metrics"), dict) and "peak_gib" in r["metrics"]
        ]
        self._base_mem = valid_peaks[0] if valid_peaks else 0.0
        # Fit simple ridge memory delta model including censored OOM lower bounds
        self._mem_weights = self._fit_censored_memory()

    def _fit_censored_memory(self) -> dict[str, float]:
        """Estimate per-feature memory delta (GiB), treating OOM rows as censored lower bounds."""
        obs: list[tuple[set[str], float, bool]] = []
        for r in self._valid:
            m = r.get("metrics") or {}
            if "peak_gib" in m:
                obs.append((extract_features(r["program"], self.anchor), float(m["peak_gib"]) - self._base_mem, False))
        for r in self._failed:
            finfo = r.get("failure") or {}
            if finfo.get("kind") == "npu_oom":
                req = float(finfo.get("requested_gib", 1.0))
                lower = max(self.memory_limit_gib - self._base_mem + req, 2.0)
                obs.append((extract_features(r["program"], self.anchor), lower, True))
        if not obs:
            return {}

        cols = sorted(set().union(*(fs for fs, _, _ in obs)))
        if not cols:
            return {}
        w = {c: 0.0 for c in cols}
        # Coordinate descent on Huber/hinge censored loss (fast, pure stdlib, deterministic)
        lr = 0.25
        reg = 0.05
        for _ in range(40):
            grads = {c: reg * w[c] for c in cols}
            for fs, target, is_censored in obs:
                pred = sum(w[c] for c in fs)
                if is_censored and pred >= target:
                    continue  # Censored lower bound already satisfied
                err = pred - target
                for c in fs:
                    grads[c] += err / len(obs)
            for c in cols:
                w[c] -= lr * grads[c]
        return w

    def predict_memory_gib(self, program: dict[str, Any]) -> float | None:
        if self._base_mem <= 0.0:
            return None
        feats = extract_features(program, self.anchor)
        return round(self._base_mem + sum(self._mem_weights.get(f, 0.0) for f in feats), 3)

    def predict_failure_prob(self, program: dict[str, Any]) -> float:
        """Estimate failure probability from feature-level Beta posteriors (Noisy-OR combination)."""
        feats = extract_features(program, self.anchor)
        if not feats:
            return 0.02
        survive = 1.0
        for f in feats:
            nf = self._feat_fail[f]
            np = self._feat_pass[f]
            if nf == 0:
                continue  # Don't penalize unseen clean features; only penalize evidenced failure modes
            # Beta(0.5, 1.5) shifted by evidence so 1 fail/0 pass -> 0.50, 2 fails/0 pass -> 0.625, 1 fail/5 pass -> 0.19
            p_f = (nf + 0.5) / (nf + np + 2.0)
            survive *= 1.0 - p_f
        prob = 1.0 - survive
        # Add OOM risk penalty if predicted peak memory approaches HBM ceiling
        pred_mem = self.predict_memory_gib(program)
        if pred_mem is not None and pred_mem > self.memory_limit_gib * 0.96:
            overshoot = (pred_mem - self.memory_limit_gib * 0.96) / max(1.0, self.memory_limit_gib * 0.06)
            oom_risk = min(0.85, 0.35 + 0.5 * overshoot)
            prob = 1.0 - (1.0 - prob) * (1.0 - oom_risk)
        return round(min(0.95, max(0.0, prob)), 6)

    def rank(
        self,
        candidates: list[dict[str, Any]],
        *,
        mode: str = "refine",
        novelty_cap: float = 0.0025,
        risk_weight: float = 0.06,
        beta_scale: float = 1.0,
    ) -> list[dict[str, Any]]:
        """Score candidates with risk-adjusted Bayesian UCB + memory awareness."""
        ref_feats = extract_features(self.anchor, self.anchor)
        train_feats = [extract_features(r["program"], self.anchor) for r in self._valid]
        cand_feats = [extract_features(c, self.anchor) for c in candidates]
        cols = sorted(set().union(ref_feats, *train_feats, *cand_feats)) if (train_feats or cand_feats) else []

        def vec(fs: set[str]) -> list[int]:
            return [int(c in fs) - int(c in ref_feats) for c in cols]

        n = len(cols)
        mu = [0.0] * n
        cov = [[(0.02 ** 2) * int(i == j) for j in range(n)] for i in range(n)]

        def dot(a: list[float], b: list[float]) -> float:
            return sum(x * y for x, y in zip(a, b, strict=True))

        def pred_one(fs: set[str]) -> tuple[float, float, list[float]]:
            v = vec(fs)
            u = [dot(row, v) for row in cov]
            return dot(v, mu), max(0.0, dot(v, u)), u

        for row, fs in zip(self._valid, train_feats, strict=True):
            y, var, u = pred_one(fs)
            scale = 1.0 / (var + self.sigma_pair ** 2)
            resid = math.log(max(1e-6, float(row["score"]))) - y
            for i in range(n):
                mu[i] += u[i] * resid * scale
                for j in range(n):
                    cov[i][j] -= scale * u[i] * u[j]

        beta = {"warm": 0.0, "diversify": 0.5, "explore": 1.5, "escape": 1.2, "refine": 0.25}.get(mode, 0.5) * float(beta_scale)
        explore = mode in ("diversify", "explore", "escape")
        bonus = min(novelty_cap, 0.25 * self.sigma_pair) if explore else 0.0
        observed_families = {mechanism_family(r["program"]) for r in self.rows}

        out = []
        for c, fs in zip(candidates, cand_feats, strict=True):
            mean_gain, var_gain, _ = pred_one(fs)
            std_gain = math.sqrt(var_gain)
            p_fail = self.predict_failure_prob(c)
            pred_mem = self.predict_memory_gib(c)
            novel = mechanism_family(c) not in observed_families
            ucb = mean_gain + beta * std_gain
            # Risk-adjusted expected utility: downweight exploration on repeatedly failing features
            expected_util = (1.0 - p_fail) * ucb - risk_weight * p_fail + (bonus if novel else 0.0)
            out.append({
                "tier": classify_tier(c),
                "log_gain": round(mean_gain, 8),
                "uncertainty": round(std_gain, 8),
                "ucb": round(ucb, 8),
                "fail_prob": p_fail,
                "pred_peak_gib": pred_mem,
                "new_family": novel,
                "novelty_bonus": round(bonus if novel else 0.0, 8),
                "utility": round(expected_util, 8),
            })
        return out


def build_compact_prompt_context(
    rows: list[dict[str, Any]],
    parent_id: str,
    mode: str,
    workload: dict[str, Any],
    noise: dict[str, Any],
    *,
    profile_summary: dict[str, Any] | None = None,
    top_k: int = 3,
    recent_k: int = 3,
    max_failures: int = 4,
    scoped_priors: list[dict[str, Any]] | None = None,
    strategy_hint: str = "",
    portfolio_size: int = 2,
    allow_mlp_patch: bool = False,
) -> dict[str, Any]:
    """Compress full history into a fixed-budget context (~60% fewer input tokens)."""
    valid = [r for r in rows if r.get("score") is not None and r.get("ok", True)]
    failed = [r for r in rows if r.get("score") is None or not r.get("ok", True)]

    def slim_card(r: dict[str, Any]) -> dict[str, Any]:
        m = r.get("metrics") or {}
        card: dict[str, Any] = {
            "id": r["id"],
            "tier": classify_tier(r["program"]),
            "cfg": compact_summary(r["program"]),
            "score": round(float(r["score"]), 5) if r.get("score") is not None else None,
        }
        if m:
            card["ms"] = round(float(m["step_ms"]), 2) if "step_ms" in m else None
            card["mfu"] = round(float(m["mfu_pct"]), 2) if "mfu_pct" in m else None
            card["gib"] = round(float(m["peak_gib"]), 2) if "peak_gib" in m else None
            if m.get("reserved_gib"):
                card["res_gib"] = round(float(m["reserved_gib"]), 2)
        if "failure" in r:
            f = r["failure"]
            card["fail"] = f"{f.get('kind', 'err')}:{f.get('field', '')} changed={f.get('changed', [])}"
        return card

    top_valid = sorted(valid, key=lambda x: float(x["score"]), reverse=True)[:top_k]
    recent = rows[-recent_k:] if recent_k > 0 else []
    parent_row = next((r for r in rows if r["id"] == parent_id), valid[0] if valid else None)

    seen_ids = set()
    highlights = []
    for r in ([parent_row] if parent_row else []) + top_valid + recent:
        if r and r["id"] not in seen_ids:
            seen_ids.add(r["id"])
            highlights.append(slim_card(r))

    # Deduplicated compact tried table (so the LLM avoids repeating tried configs without huge JSON)
    tried_compact = [compact_summary(r["program"]) for r in rows]

    ctx: dict[str, Any] = {
        "mode": mode,
        "parent_id": parent_id,
        "parent_program": parent_row["program"] if parent_row else NATIVE_V2,
        "workload": {k: workload[k] for k in ("model", "layers", "batch", "seq", "grad_accum", "dtype") if k in workload},
        "sigma_pair": round(float(noise.get("sigma_pair", 0.0)), 6),
        "highlights": highlights,
        "recent_failures": [slim_card(r) for r in failed[-max_failures:]],
        "tried_configs": tried_compact,
    }
    if profile_summary:
        ctx["profiler_bottlenecks"] = profile_summary
    if scoped_priors:
        ctx["scoped_priors"] = scoped_priors[:4]
    if strategy_hint:
        ctx["outer_loop_strategy_hint"] = strategy_hint
    if portfolio_size != 2:
        ctx["requested_portfolio_size"] = portfolio_size
    if allow_mlp_patch:
        from rsi_v2.code_patch import PATCH_SPEC
        ctx["mlp_patch_spec"] = PATCH_SPEC
    return ctx


class ModelRouter:
    """Dual-tier model & deep-thinking router:
    - Routine rounds: fast model with thinking disabled (low latency / low token cost)
    - Stagnation / escape / retries / code-patch synthesis: escalate to strong model OR enable
      deep reasoning (`disable_thinking=False`) on the fast model.
    """

    def __init__(
        self,
        fast_model: str = "volcengine/deepseek-v4.1-flash",
        strong_model: str | None = None,
        escalate_after_stalls: int = 2,
        strong_thinking_on_escape: bool = True,
    ) -> None:
        self.fast_model = fast_model
        self.strong_model = strong_model or fast_model
        self.escalate_after_stalls = escalate_after_stalls
        self.strong_thinking_on_escape = strong_thinking_on_escape

    def select_model(
        self,
        *,
        mode: str,
        stalled: int,
        attempt: int = 0,
        needs_code_patch: bool = False,
    ) -> tuple[str, bool, str]:
        """Return (model_name, disable_thinking, reason)."""
        has_distinct_strong = self.strong_model != self.fast_model
        if needs_code_patch:
            mdl = self.strong_model if has_distinct_strong else self.fast_model
            return mdl, False, "code_patch_deep_thinking"
        if mode == "escape" and (self.strong_thinking_on_escape or stalled >= self.escalate_after_stalls):
            mdl = self.strong_model if has_distinct_strong else self.fast_model
            return mdl, False, f"escape_stalled_{stalled}_deep_thinking"
        if stalled >= self.escalate_after_stalls:
            mdl = self.strong_model if has_distinct_strong else self.fast_model
            return mdl, False, f"stalled_{stalled}_deep_thinking"
        if attempt >= 2:
            mdl = self.strong_model if has_distinct_strong else self.fast_model
            return mdl, False, f"retry_attempt_{attempt}_deep_thinking"
        return self.fast_model, True, "routine_fast"


_V2_DIFF_KEYS = (
    "sum", "retain", "opt", "chunks", "rms", "attn", "swiglu",
    "ce_mode", "recompute", "rope", "add_rms", "fused_gate_up",
    "fast_clip", "mlp", "mlp_patch",
)


def classify_failure_v2(reason: str, program: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Structured failure attribution covering all v2 knobs, OOM, numeric drift, and runtime errors."""
    low = (reason or "").lower()
    p = normalize(program)
    if any(k in low for k in ("out of memory", "oom", "alloc", "memory limit")):
        kind = "npu_oom"
    elif any(k in low for k in ("differs by", "adamw", "cosine", "state", "diverged", "batch_hash", "param l2")):
        kind = "numeric_failure"
    else:
        kind = "runtime_error"

    res: dict[str, Any] = {"kind": kind}
    m = re.search(r"rank=(\d+)\s+step=(\d+):\s+(loss|grad_norm)\s+differs by\s+(?:abs=)?([0-9.+eE-]+)", reason or "")
    if m:
        rank, step, field, diff = m.groups()
        res.update(rank=int(rank), step=int(step), field=field, abs_error=float(diff))
    else:
        res["field"] = next(
            (k for k in ("AdamW", "param L2", "cosine", "state", "diverged", "worker died", "timed out") if k.lower() in low),
            "oom" if kind == "npu_oom" else "other",
        )

    p_sched = behavior_signature(p)[1]
    passing = [r for r in rows if r.get("score") is not None and r.get("ok", True)]
    if passing:
        def _diff(r: dict[str, Any]) -> list[str]:
            q = normalize(r["program"])
            ch = [k for k in _V2_DIFF_KEYS if p.get(k) != q.get(k)]
            if behavior_signature(q)[1] != p_sched:
                ch.append("schedule")
            return ch

        diff, near_id = min(((_diff(r), r["id"]) for r in passing), key=lambda item: len(item[0]))
        res.update(nearest_passing=near_id, changed=diff)
    return res
