"""Comprehensive offline unit tests for rsi_v2 (gates, space, surrogate, memory, corpus, sol, async controller)."""
from __future__ import annotations

import json
import math
import tempfile
import time
import unittest
from pathlib import Path

from rsi_v2.controller import (
    RSIConfig,
    UnifiedRSIController,
    parse_and_dedup_v2,
)
from rsi_v2.corpus import build_corpus_tokens
from rsi_v2.gates import (
    compare_audit_tiered,
    compare_state_tiered,
    compare_windows_tiered,
    cosine_similarity,
    early_gate_decision,
)
from rsi_v2.memory import ScopeKey, ScopedExperienceBank
from rsi_v2.sol import compute_mfu_and_sol, parse_profiler_dir
from rsi_v2.space import (
    NATIVE_V2,
    behavior_signature,
    classify_tier,
    compact_summary,
    mechanism_family,
    normalize,
    validate_v2,
)
from rsi_v2.surrogate import (
    ModelRouter,
    RiskAwareSurrogate,
    build_compact_prompt_context,
    select_parent_unified,
)


def _make_audit_rows(steps: int = 3, loss_delta: float = 0.0, bad_adamw: bool = False):
    """Build valid 2-rank audit trajectories with exact AdamW math for gate testing."""
    rows = []
    lr, wd, b1, b2, eps = 3e-4, 0.1, 0.9, 0.95, 1e-8
    for rank in (0, 1):
        w, m, v = 0.5 + 0.1 * rank, 0.0, 0.0
        for step in range(1, steps + 1):
            grad = 0.02 * step * (1 if rank == 0 else -1)
            norm = 1.5
            g_clip = grad * min(1.0, 1.0 / (norm + 1e-6))
            m_new = b1 * m + (1.0 - b1) * g_clip
            v_new = b2 * v + (1.0 - b2) * g_clip * g_clip
            delta = lr * (m_new / (1.0 - b1**step)) / (math.sqrt(v_new / (1.0 - b2**step)) + eps)
            w_new = w * (1.0 - lr * wd) - delta
            if bad_adamw and step == 2:
                w_new += 0.05  # inject blatant optimizer cheating
            rows.append({
                "rank": rank,
                "step": step,
                "batch_hash": f"{rank:02x}{step:02x}" + "a" * 60,
                "tokens": 2048,
                "loss": 10.0 - 0.1 * step + loss_delta,
                "grad_norm": norm,
                "samples": [{
                    "name": "layers.0.self_attn.q_proj.weight[0]",
                    "before": w,
                    "after": w_new,
                    "grad": grad,
                    "m0": m,
                    "v0": v,
                    "m": m_new,
                    "v": v_new,
                    "opt_step": step,
                }],
            })
            w, m, v = w_new, m_new, v_new
    return rows


class TestSpaceAndGates(unittest.TestCase):
    def test_v1_upcast_and_tier_classification(self):
        v1 = dict(f=[2, 2, 2], b=[2, 2, 2], retain=2, opt="bulk", chunks=4, sum=True, rms=False)
        p = validate_v2(v1)
        self.assertEqual(classify_tier(p), "L1")
        self.assertEqual(p["attn"], "sdpa")
        self.assertEqual(p["chunk_ce"], 0)

        l2_fa = dict(p, attn="fa2")
        self.assertEqual(classify_tier(l2_fa), "L2")
        with self.assertRaises(ValueError):
            validate_v2(l2_fa, allow_l2=False)

        l2_fused = dict(p, rms=True, swiglu=True, chunk_ce=512, recompute=18, opt="npu_fused", chunks=1)
        self.assertEqual(classify_tier(validate_v2(l2_fused)), "L2")
        self.assertIn("attn=sdpa" not in compact_summary(l2_fused), (True,))
        self.assertIn("chunk_ce=512", compact_summary(l2_fused))

    def test_l1_rejects_bf16_drift_while_l2_accepts_bounded_drift(self):
        ref = _make_audit_rows(steps=3, loss_delta=0.0)
        small_drift = _make_audit_rows(steps=3, loss_delta=0.001)  # 1e-4 relative on loss=10
        big_drift = _make_audit_rows(steps=3, loss_delta=0.2)     # 2% relative -> must fail L2!
        cheat_opt = _make_audit_rows(steps=3, loss_delta=0.0, bad_adamw=True)

        # L1 rejects 1e-3 absolute loss drift (just like v1 rejected npu_swiglu)
        with self.assertRaises(ValueError):
            compare_audit_tiered(ref, small_drift, tier="L1")

        # L2 accepts 1e-4 relative drift
        res = compare_audit_tiered(ref, small_drift, tier="L2")
        self.assertEqual(res["tier"], "L2")

        # L2 strictly rejects 2% divergence AND AdamW cheating
        with self.assertRaises(ValueError):
            compare_audit_tiered(ref, big_drift, tier="L2")
        with self.assertRaises(ValueError):
            compare_audit_tiered(ref, cheat_opt, tier="L2")

        # Early gate decision honors tier automatically
        l1_prog = dict(NATIVE_V2, f=[1, 1, 1])
        l2_prog = dict(NATIVE_V2, swiglu=True)
        self.assertTrue(early_gate_decision(ref, small_drift, l1_prog)["stop"])
        self.assertFalse(early_gate_decision(ref, small_drift, l2_prog)["stop"])
        self.assertTrue(early_gate_decision(ref, big_drift, l2_prog)["stop"])

    def test_state_and_window_tiered_checks(self):
        fp_ref = {
            "steps": [36],
            "param_l2": 100.0,
            "exp_avg_l2": 5.0,
            "exp_avg_sq_l2": 0.5,
            "proj_param": [1.0, -2.0, 3.0, 0.5],
            "proj_exp_avg": [0.1, 0.2, -0.3, 0.4],
        }
        fp_close = dict(fp_ref, param_l2=100.02, proj_param=[1.0005, -2.0002, 2.9998, 0.5001])
        fp_bad = dict(fp_ref, param_l2=105.0, proj_param=[-1.0, 2.0, -3.0, -0.5])

        with self.assertRaises(ValueError):
            compare_state_tiered(["a" * 64, "b" * 64], ["c" * 64, "d" * 64], tier="L1")
        ok = compare_state_tiered(
            ["a" * 64, "b" * 64], ["c" * 64, "d" * 64],
            tier="L2", ref_fingerprints=[fp_ref, fp_ref], act_fingerprints=[fp_close, fp_close],
        )
        self.assertFalse(ok["bit_exact"])
        self.assertGreater(ok["ranks"][0]["param_cosine"], 0.9999)

        with self.assertRaises(ValueError):
            compare_state_tiered(
                ["a" * 64, "b" * 64], ["c" * 64, "d" * 64],
                tier="L2", ref_fingerprints=[fp_ref, fp_ref], act_fingerprints=[fp_bad, fp_bad],
            )
        # Empty SHA-256 hashes (L2-vs-L2 comparison) must NEVER bypass fingerprint verification!
        with self.assertRaises(ValueError):
            compare_state_tiered(
                ["", ""], ["", ""],
                tier="L2", ref_fingerprints=[fp_ref, fp_ref], act_fingerprints=[fp_bad, fp_bad],
            )

        ref_w = [{"steady_ms": 1000.0, "e2e_ms": 1020.0, "peak_gib": 60.0, "loss": 8.0, "norm": 1.2}]
        act_w_ok = [{"steady_ms": 750.0, "e2e_ms": 770.0, "peak_gib": 58.0, "loss": 8.05, "norm": 1.23}]
        act_w_div = [{"steady_ms": 750.0, "e2e_ms": 770.0, "peak_gib": 58.0, "loss": 9.5, "norm": 1.23}]
        self.assertEqual(compare_windows_tiered(ref_w, act_w_ok, tier="L2")["tier"], "L2")
        with self.assertRaises(ValueError):
            compare_windows_tiered(ref_w, act_w_div, tier="L2")


class TestSurrogateMemoryCorpusAndController(unittest.TestCase):
    def test_unified_parent_family_and_risk_aware_ranking(self):
        p0 = dict(NATIVE_V2)
        p1 = dict(NATIVE_V2, f=[2, 2, 2], b=[2, 2, 2], opt="bulk")
        p2 = dict(NATIVE_V2, f=[2, 2, 2], b=[2, 2, 2], opt="bulk", attn="fa2", swiglu=True)
        p_bad = dict(NATIVE_V2, f=[2, 2, 2], b=[2, 2, 2], rms=True, opt="foreach")

        rows = [
            {"id": "native", "program": p0, "score": 1.0, "ok": True, "metrics": {"peak_gib": 67.8, "step_ms": 1110.0, "mfu_pct": 20.1}},
            {"id": "r01", "program": p1, "parent": "native", "score": 1.25, "ok": True, "metrics": {"peak_gib": 67.8, "step_ms": 888.0, "mfu_pct": 25.1}},
            {"id": "r02", "program": p2, "parent": "r01", "score": 1.42, "ok": True, "metrics": {"peak_gib": 64.0, "step_ms": 780.0, "mfu_pct": 28.6}},
            {"id": "r03", "program": p_bad, "parent": "r01", "score": None, "ok": False, "failure": {"kind": "numeric_failure", "changed": ["opt"]}},
        ]

        # Unified parent selection distinguishes 4 families (not collapsed into 1!)
        parent_id, audit = select_parent_unified(rows, seed=7)
        self.assertIn(parent_id, ("native", "r01", "r02"))
        self.assertEqual(audit["unique_families"], 4)

        # Risk-aware surrogate must penalize candidate using repeatedly failing feature (opt='foreach')
        surrogate = RiskAwareSurrogate(rows, sigma_pair=0.004, memory_limit_gib=68.0)
        cand_risky = dict(p1, opt="foreach")
        cand_clean = dict(p1, attn="fa2", chunk_ce=512)
        ranked = surrogate.rank([cand_risky, cand_clean], mode="explore")
        self.assertGreater(ranked[0]["fail_prob"], ranked[1]["fail_prob"])
        self.assertGreater(ranked[1]["utility"], ranked[0]["utility"])

        # Compact prompt context stays bounded and injects profiler summary
        ctx = build_compact_prompt_context(
            rows, parent_id, "refine", {"model": "Qwen3", "layers": 36, "batch": 1, "seq": 2048},
            {"sigma_pair": 0.004}, profile_summary={"wall_shares_pct": {"computing_pct": 55.0}},
        )
        self.assertIn("profiler_bottlenecks", ctx)
        self.assertEqual(len(ctx["tried_configs"]), 4)

        # Model tiering router
        router = ModelRouter(fast_model="volcengine/deepseek-v4.1-flash", strong_model="volcengine/deepseek-r1")
        self.assertEqual(router.select_model(mode="refine", stalled=0)[0], "volcengine/deepseek-v4.1-flash")
        self.assertEqual(router.select_model(mode="escape", stalled=3)[0], "volcengine/deepseek-r1")
        self.assertEqual(router.select_model(mode="refine", stalled=0, needs_code_patch=True)[0], "volcengine/deepseek-r1")

    def test_scoped_experience_bank_and_drift_guard(self):
        with tempfile.TemporaryDirectory() as td:
            bank = ScopedExperienceBank(Path(td) / "bank.jsonl")
            s1 = ScopeKey("Ascend950DT", 24, "9.2.1", "2.10.0", "dafb3d2", "Qwen3-8B", 4096, "L2")
            s2 = ScopeKey("Ascend950DT", 24, "9.3.0", "2.10.0", "dafb3d2", "Qwen3-8B", 4096, "L2")
            p = dict(NATIVE_V2, f=[2, 2, 2], attn="fa2", swiglu=True)
            bank.record(s1, program=p, gain_pct=38.5, peak_gib=61.2, native_step_ms=1110.0, status="verified")

            # Same bucket, no drift
            ret_ok = bank.retrieve(s1, current_native_ms=1112.0, sigma_pair=0.004)
            self.assertFalse(ret_ok["drift"]["drifted"])
            self.assertEqual(ret_ok["exact_verified"][0]["trust"], "exact_scope")

            # Same bucket, 12% baseline shift -> flagged stale!
            ret_drift = bank.retrieve(s1, current_native_ms=1250.0, sigma_pair=0.004)
            self.assertTrue(ret_drift["drift"]["drifted"])
            self.assertEqual(ret_drift["exact_verified"][0]["trust"], "stale_reverify_required")

            # Different CANN version -> strictly isolated to cross_scope_hints
            ret_cross = bank.retrieve(s2, current_native_ms=1110.0, sigma_pair=0.004)
            self.assertEqual(len(ret_cross["exact_verified"]), 0)
            self.assertEqual(ret_cross["cross_scope_hints"][0]["trust"], "cross_scope_hypothesis_only")

    def test_sol_and_profiler_parser(self):
        sol = compute_mfu_and_sol(step_ms=885.0, global_tokens_per_step=4096, world_size=2)
        self.assertGreater(sol["mfu_pct"], 25.0)
        self.assertLess(sol["mfu_pct"], 27.0)
        self.assertLess(sol["target_50_mfu_ms"], sol["target_30_mfu_ms"])

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for r in (0, 1):
                rd = root / f"rank{r}"
                rd.mkdir()
                (rd / "step_trace_time.csv").write_text(
                    "Step,Computing,Communication,Communication(Not Overlapped),Free\n"
                    "1,500000,300000,200000,100000\n"
                    "2,520000,280000,180000,100000\n",
                    encoding="utf-8",
                )
                (rd / "op_statistic.csv").write_text(
                    "OP Type,Total Time(us)\nMatMulV2,600000\nRmsNorm,120000\n",
                    encoding="utf-8",
                )
            parsed = parse_profiler_dir(root)
            self.assertAlmostEqual(parsed["step_trace_ms"]["Computing"], 510.0, places=2)
            self.assertEqual(parsed["top_ops_ms"][0]["op"], "MatMulV2")

    def test_corpus_deterministic_packing(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "sample.txt"
            f.write_text(("Ascend NPU FSDPTurbo training optimization with Qwen3 attention and RMSNorm.\n" * 60), encoding="utf-8")
            s1, m1 = build_corpus_tokens([f], num_tokens=512, vocab_size=151936)
            s2, m2 = build_corpus_tokens([f], num_tokens=512, vocab_size=151936)
            self.assertEqual(s1, s2)
            self.assertEqual(m1["fingerprint"], m2["fingerprint"])
            self.assertLess(m1["unique_tokens"], 50)  # realistic natural-language repetition

    def test_unified_controller_async_prefetch_and_partial_dedup(self):
        proposals_seq = [
            json.dumps([
                {"program": dict(NATIVE_V2, f=[1, 1, 1], b=[1, 1, 1]), "hypothesis": "enable 1-layer prefetch"},
                {"program": dict(NATIVE_V2, f=[2, 2, 2], b=[2, 2, 2], attn="fa2"), "hypothesis": "prefetch + FA2"},
            ]),
            json.dumps([
                # First item duplicates round 1 -> partial dedup keeps second item!
                {"program": dict(NATIVE_V2, f=[1, 1, 1], b=[1, 1, 1]), "hypothesis": "dup"},
                {"program": dict(NATIVE_V2, f=[2, 2, 2], b=[2, 2, 2], attn="fa2", swiglu=True, chunk_ce=512), "hypothesis": "add swiglu + chunk_ce"},
            ]),
            json.dumps([
                {"program": dict(NATIVE_V2, f=[3, 2, 2], b=[2, 2, 3], rms=True, opt="npu_fused"), "hypothesis": "fused rms + adamw"},
            ]),
            json.dumps([
                {"program": dict(NATIVE_V2, f=[3, 2, 2], b=[2, 2, 3], attn="fa2", recompute=9, chunk_ce=512), "hypothesis": "recompute + fa2 + chunk_ce"},
            ]),
            json.dumps([
                {"program": dict(NATIVE_V2, f=[2, 2, 2], b=[2, 2, 2], retain=2, sum=True, opt="bulk"), "hypothesis": "l1 schedule"},
            ]),
        ]
        call_idx = {"n": 0}

        def fake_llm(messages, model):
            i = min(call_idx["n"], len(proposals_seq) - 1)
            call_idx["n"] += 1
            time.sleep(0.02)
            return proposals_seq[i], {"prompt_tokens": 500, "completion_tokens": 120, "total_tokens": 620}

        def fake_exec(r_idx, proposal):
            time.sleep(0.05)
            # Round 1 improves best -> triggers stale drop; round 2 does not improve -> round 3 gets prefetch hit!
            sc = 1.35 if r_idx == 1 else (1.30 if r_idx == 2 else 1.40)
            return {"score": sc, "ok": True, "metrics": {"step_ms": 1000.0 / sc, "peak_gib": 60.0}}

        with tempfile.TemporaryDirectory() as td:
            bank = ScopedExperienceBank(Path(td) / "exp.jsonl")
            scope = ScopeKey("Ascend950DT", 24, "9.2.1", "2.10.0", "dafb3d2", "Qwen3-8B", 4096, "L2")
            cfg = RSIConfig(rounds=3, allow_l2=True, async_prefetch=True, fast_model="volcengine/deepseek-v4.1-flash")
            ctrl = UnifiedRSIController(
                cfg,
                noise={"sigma_pair": 0.003},
                workload={"model": "Qwen3", "layers": 36, "batch": 1, "seq": 2048, "grad_accum": 1, "dtype": "bf16"},
                llm_call=fake_llm,
                experience_bank=bank,
                scope_key=scope,
            )
            init_rows = [{"id": "native", "program": dict(NATIVE_V2), "score": 1.0, "ok": True, "metrics": {"step_ms": 1000.0, "peak_gib": 67.8}}]
            result = ctrl.run_campaign(init_rows, fake_exec, native_step_ms=1000.0)
            self.assertEqual(len(result["logs"]), 3)
            self.assertEqual(result["logs"][0]["proposal"]["model"], "volcengine/deepseek-v4.1-flash")
            self.assertEqual(len(bank.entries), 3)
            self.assertGreaterEqual(result["prefetch_stats"]["launched"], 2)


if __name__ == "__main__":
    unittest.main()
