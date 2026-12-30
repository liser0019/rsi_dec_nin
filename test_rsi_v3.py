"""Offline unit tests for Ascend RSI v3 (code-level sandbox, archive, meta-agent, parser, report)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from rsi_v3.archive import CodeArchive, CodeNode, code_sha256, compute_unified_diff
from rsi_v3.harness import _classify_exception, _is_fatal_for_resident
from rsi_v3.memory import ExperienceMemory, platform_bucket_key, workload_bucket_key
from rsi_v3.meta_agent import (
    MetaStrategy,
    compute_stage_telemetry,
    evolve_meta_strategy_llm,
    pareto_judge_meta,
)
from rsi_v3.report_v3 import parse_v3_dir, render_v3_html
from rsi_v3.run_v3 import _build_harness_env, build_platform_api_card, extract_code_proposal
from rsi_v3.sandbox import extract_scope_view, splice_scoped_patch, validate_candidate_source


class TestRSIv3Core(unittest.TestCase):
    def test_plain_baseline_seed_passes_sandbox(self):
        seed_path = Path(__file__).resolve().parent / "rsi_v3/seeds/plain_baseline.py"
        meta = validate_candidate_source(seed_path.read_text(encoding="utf-8"))
        self.assertGreater(meta["lines"], 40)
        self.assertIn("setup_model", meta["functions"])
        self.assertIn("compute_loss", meta["functions"])
        self.assertIn("clip_and_step", meta["functions"])

    def test_sandbox_allows_triton_and_blocks_malicious_code(self):
        valid_triton = """
import torch
import torch_npu
import triton
import triton.language as tl

@triton.jit
def custom_add_kernel(x_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    x = tl.load(x_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, x, mask=mask)

def setup_model(network, fsdp_cfg, device, rank):
    return network, None

def compute_loss(model, x, y):
    return x.sum()

def clip_and_step(model, opt, max_norm=1.0, return_norm=True):
    return 1.0
"""
        meta = validate_candidate_source(valid_triton)
        self.assertEqual(meta["triton_kernels"], ["custom_add_kernel"])

        # Must block OS/network/timer/eval/fsdp_turbo.ops/rsi_v2 imports
        bad_snippets = [
            "import os\ndef setup_model(*a): pass\ndef compute_loss(*a): pass\ndef clip_and_step(*a): pass",
            "import time\ndef setup_model(*a): pass\ndef compute_loss(*a): pass\ndef clip_and_step(*a): pass",
            "from fsdp_turbo.ops.cce_loss import cce_loss\ndef setup_model(*a): pass\ndef compute_loss(*a): pass\ndef clip_and_step(*a): pass",
            "from rsi_v2.ops_npu import npu_cce_loss\ndef setup_model(*a): pass\ndef compute_loss(*a): pass\ndef clip_and_step(*a): pass",
            "def setup_model(*a): open('/etc/passwd')\ndef compute_loss(*a): pass\ndef clip_and_step(*a): pass",
            "def setup_model(*a): eval('1+1')\ndef compute_loss(*a): pass\ndef clip_and_step(*a): pass",
            "def setup_model(*a): pass\ndef compute_loss(*a): pass",  # missing clip_and_step
        ]
        for bad in bad_snippets:
            with self.assertRaises(ValueError):
                validate_candidate_source(bad)

    def test_extract_code_proposal_json_and_fenced(self):
        j = json.dumps({"rationale": "enable prefetch", "code": "def setup_model(): pass\n"})
        rat, code = extract_code_proposal("```json\n" + j + "\n```")
        self.assertEqual(rat, "enable prefetch")
        self.assertIn("def setup_model", code)

        fenced = "Add Triton kernel\n```python\ndef setup_model():\n    return 1\n```"
        rat2, code2 = extract_code_proposal(fenced)
        self.assertIn("Triton", rat2)
        self.assertIn("return 1", code2)

    def test_archive_lineage_crossover_and_diff(self):
        arch = CodeArchive()
        c0 = "def f():\n    return 1\n"
        c1 = "def f():\n    return 2\n"
        c2 = "def f():\n    return 3\n"
        arch.add(CodeNode("seed", [], "seed", "candidates/seed.py", code_sha256(c0), {}, "baseline", score=1.0, mfu_pct=30.0))
        arch.add(CodeNode("r01", ["seed"], "mutate", "candidates/r01.py", code_sha256(c1), {}, "improved", score=1.4, mfu_pct=42.0))
        arch.add(CodeNode("r02", ["seed"], "mutate", "candidates/r02.py", code_sha256(c2), {}, "improved", score=1.5, mfu_pct=45.0))

        self.assertTrue(arch.has_code(c1))
        self.assertEqual(arch.best_node().id, "r02")
        op, parents = arch.select_parents(crossover_prob=1.0, seed=1)
        self.assertEqual(op, "crossover")
        self.assertEqual([p.id for p in parents], ["r02", "r01"])
        diff = compute_unified_diff(c0, c2, "seed.py", "r02.py")
        self.assertIn("-    return 1", diff)
        self.assertIn("+    return 3", diff)

    def test_meta_llm_evolution_and_honest_pareto(self):
        nodes = [
            {"id": "seed", "status": "baseline", "mfu_pct": 30.0},
            {"id": "r01", "status": "improved", "op_type": "mutate", "mfu_pct": 44.0, "tokens_used": 4000, "ast_meta": {}},
            {"id": "r02", "status": "triton_compile_error", "op_type": "mutate", "tokens_used": 5000, "ast_meta": {"triton_kernels": ["k1"]}},
            {"id": "r02_fix1", "status": "improved", "op_type": "repair", "mfu_pct": 49.5, "tokens_used": 4500, "ast_meta": {"triton_kernels": ["k1"]}},
        ]
        tel0 = compute_stage_telemetry(nodes, base_mfu=30.0)
        self.assertEqual(tel0["repair_successes"], 1)
        self.assertEqual(tel0["triton_kernel_attempts"], 2)

        def fake_meta_llm(msgs):
            return json.dumps({
                "diagnosis": "Triton compile errors recovered via repair; raise max_repairs to 2.",
                "crossover_prob": 0.35,
                "max_repairs": 2,
                "temperature": 0.25,
                "playbook": "1. Focus on ForeachCopy and CCE backward fusion.\n2. Keep recompute>=9.",
            }), {"total_tokens": 900}

        wf0 = MetaStrategy()
        wf1, info = evolve_meta_strategy_llm(
            wf0, stage_telemetry=tel0, leaderboard=[], failure_lessons=[], profiler_summary=None, llm_call=fake_meta_llm,
        )
        self.assertTrue(info["changed"])
        self.assertEqual(wf1.version, 1)
        self.assertEqual(wf1.max_repairs, 2)

        # Unchanged strategy must NOT claim false Pareto promotion!
        ok_same, dec_same = pareto_judge_meta(wf0, wf0, tel0, dict(tel0, best_mfu_pct=51.0))
        self.assertTrue(ok_same)
        self.assertEqual(dec_same, "unchanged_strategy_continue")

        # Mutated strategy improving MFU promotes; regressing rolls back
        self.assertTrue(pareto_judge_meta(wf0, wf1, tel0, dict(tel0, best_mfu_pct=51.0))[0])
        self.assertFalse(pareto_judge_meta(wf0, wf1, tel0, dict(tel0, best_mfu_pct=47.0))[0])

    def test_v3_static_code_diff_report(self):
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "v3_demo"
            (cdir / "candidates").mkdir(parents=True)
            (cdir / "candidates/seed.py").write_text("def setup_model(): pass\n", encoding="utf-8")
            (cdir / "candidates/r01.py").write_text("def setup_model(): return 1\n", encoding="utf-8")
            camp = {
                "version": "rsi-v3-code",
                "config": {"batch": 2, "seq": 2048, "dataset": "corpus", "model": "deepseek", "thinking": True, "memory_limit_gib": 91.75},
                "nodes": [
                    {"id": "seed", "parent_ids": [], "op_type": "seed", "code_file": "candidates/seed.py", "ast_meta": {}, "status": "baseline", "score": 1.0, "step_ms": 1500.0, "tokens_s": 5461.0, "mfu_pct": 30.0, "peak_gib": 67.8},
                    {"id": "r01", "parent_ids": ["seed"], "op_type": "mutate", "code_file": "candidates/r01.py", "ast_meta": {"triton_kernels": ["k_ce"]}, "status": "improved", "score": 1.65, "step_ms": 909.0, "tokens_s": 9012.0, "mfu_pct": 49.5, "peak_gib": 66.8, "diff_vs_parent": "--- seed.py\n+++ r01.py\n-pass\n+return 1\n", "rationale": "fused triton ce", "tokens_used": 3200},
                ],
                "meta_evolution": [],
                "dynamic_profiles": [],
            }
            (cdir / "campaign_v3.json").write_text(json.dumps(camp), encoding="utf-8")
            parsed = parse_v3_dir(cdir)
            self.assertEqual(parsed["winner"]["id"], "r01")
            self.assertEqual(parsed["stats"]["triton_nodes"], 1)
            html = render_v3_html([parsed])
            self.assertIn("RSI v3 代码级自演化验收报告", html)
            self.assertIn("k_ce", html)

    def test_harness_env_security_and_error_classification(self):
        import os

        old_key = os.environ.get("OPENMLE_LLM_API_KEY")
        os.environ["OPENMLE_LLM_API_KEY"] = "secret-should-not-leak"
        try:
            env = _build_harness_env(7123)
            self.assertNotIn("OPENMLE_LLM_API_KEY", env)
            self.assertEqual(env["HCCL_ALGO"], "allgather:mesh;reducescatter:mesh")
            self.assertEqual(env["GLOO_SOCKET_IFNAME"], "lo")
            self.assertEqual(env["RSI_DENSE_ONLY"], "1")
        finally:
            if old_key is None:
                os.environ.pop("OPENMLE_LLM_API_KEY", None)
            else:
                os.environ["OPENMLE_LLM_API_KEY"] = old_key

        oom_exc = RuntimeError("NPU out of memory. Tried to allocate 15.26 GiB")
        self.assertEqual(_classify_exception(oom_exc), "npu_oom")
        self.assertTrue(_is_fatal_for_resident(oom_exc, "npu_oom"))

        ce = ValueError("contract violation: missing gradient")
        self.assertEqual(_classify_exception(ce), "contract_error")
        self.assertFalse(_is_fatal_for_resident(ce, "contract_error"))

        rat, code = extract_code_proposal("RATIONALE: merge qkv\n```python\ndef setup_model(): return 1\n```")
        self.assertEqual(rat, "merge qkv")
        self.assertIn("return 1", code)

    def test_ast_kernel_scoped_extract_and_splice(self):
        r06_path = Path(__file__).resolve().parent / "evidence/v3/track3_frontier/candidates/r06.py"
        if not r06_path.is_file():
            self.skipTest("r06.py fixture not present")
        parent_src = r06_path.read_text(encoding="utf-8")

        view = extract_scope_view(parent_src, "loss")
        self.assertIn("compute_loss", view["editable_names"])
        self.assertIn("def setup_model(network, fsdp_cfg, device, rank)", view["frozen_signatures"])

        patch_src = """
import triton
import triton.language as tl

@triton.jit
def _my_ce_kernel(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    tl.store(out_ptr + offs, tl.load(x_ptr + offs, mask=m), mask=m)

def lm_head_loss(hidden_states, weight, targets):
    return F.cross_entropy(F.linear(hidden_states.reshape(-1, hidden_states.size(-1)), weight).float(), targets.reshape(-1))

def compute_loss(model, x, y):
    lm_head = model.model.lm_head
    if not getattr(lm_head, "_v3_scoped_bound", False):
        orig = lm_head.forward
        def _fwd(h):
            t = getattr(lm_head, "_targets", None)
            return orig(h) if t is None else lm_head_loss(h, lm_head.weight, t)
        lm_head.forward = _fwd
        lm_head._v3_scoped_bound = True
    lm_head._targets = y
    try:
        return model(input_ids=x).logits
    finally:
        if hasattr(lm_head, "_targets"):
            del lm_head._targets
"""
        merged = splice_scoped_patch(parent_src, patch_src, scope="loss")
        meta = validate_candidate_source(merged)
        self.assertEqual(meta["triton_kernels"], ["_my_ce_kernel"])
        self.assertIn("triton", meta["imports"])
        self.assertIn("def setup_model(", merged)
        self.assertIn("def lm_head_loss(", merged)
        self.assertEqual(merged.count("def compute_loss("), 1)

    def test_two_tier_bucketed_experience_memory_and_dynamic_card(self):
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "exp.json"
            mem = ExperienceMemory(mpath)
            camp = {
                "config": {"batch": 2, "grad_accum": 1, "seq": 2048},
                "strategy_final": {"version": 1, "crossover_prob": 0.3, "max_repairs": 2, "temperature": 0.25, "playbook": "p1", "diagnosis": "d1"},
                "nodes": [
                    {"id": "seed", "parent_ids": [], "op_type": "seed", "status": "baseline", "mfu_pct": 30.0, "step_ms": 1500.0},
                    {"id": "r01", "parent_ids": ["seed"], "op_type": "mutate", "status": "runtime_error", "error": {"kind": "runtime_error", "message": "aclnnRotaryPositionEmbeddingV2 shape error"}},
                    {"id": "r01_fix1", "parent_ids": ["r01"], "op_type": "repair", "status": "improved", "mfu_pct": 50.4, "step_ms": 888.0, "peak_gib": 69.8, "reserved_gib": 89.2, "rationale": "transpose to BNSD before RoPE"},
                ],
            }
            ing = mem.ingest_campaign(camp, source_name="demo", device="Ascend950DT", cann="9.2.1", torch_ver="2.10.0")
            self.assertEqual(ing["added_lessons"], 1)
            self.assertEqual(ing["updated_frontier"], 1)
            mem.save()

            mem2 = ExperienceMemory(mpath)
            p_key = platform_bucket_key(device="Ascend950DT", cann="9.2.1", torch_ver="2.10.0")
            w_same = workload_bucket_key(device="Ascend950DT", cann="9.2.1", model="qwen3-8b", batch=2, grad_accum=1, seq=2048)
            w_other = workload_bucket_key(device="Ascend950DT", cann="9.2.1", model="qwen3-8b", batch=1, grad_accum=2, seq=4096)

            q_same = mem2.query(p_key=p_key, w_key=w_same)
            self.assertEqual(len(q_same["platform_lessons"]), 1)
            self.assertIsNotNone(q_same["same_workload_frontier"])

            # Cross-workload query reuses platform lessons but NEVER leaks wrong-shape strategy!
            q_other = mem2.query(p_key=p_key, w_key=w_other)
            self.assertEqual(len(q_other["platform_lessons"]), 1)
            self.assertIsNone(q_other["same_workload_frontier"])

        card = build_platform_api_card(batch=1, grad_accum=2, seq=4096)
        self.assertIn("batch=1, grad_accum=2, seq=4096 (每步双卡 16,384 tokens)", card)
        self.assertIn("禁止在反向中途提前执行", card)

    def test_probe_exception_classification_and_long_converge_report(self):
        p_exc = ValueError("[probe] perturbed-weight q/k norm grad cosine 0.61 < 0.990")
        self.assertEqual(_classify_exception(p_exc), "probe_failed")
        self.assertFalse(_is_fatal_for_resident(p_exc, "probe_failed"))

        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "v3_lc"
            (cdir / "candidates").mkdir(parents=True)
            (cdir / "candidates/seed.py").write_text("def setup_model(): pass\n", encoding="utf-8")
            (cdir / "campaign_v3.json").write_text(json.dumps({
                "version": "rsi-v3-code",
                "config": {"batch": 2, "seq": 2048, "dataset": "corpus", "model": "deepseek", "seed_code": "seed.py"},
                "nodes": [{"id": "seed", "parent_ids": [], "op_type": "seed", "code_file": "candidates/seed.py", "ast_meta": {}, "status": "baseline", "score": 1.0, "step_ms": 1500.0, "tokens_s": 5461.0, "mfu_pct": 30.0, "peak_gib": 67.8}],
            }), encoding="utf-8")
            (cdir / "long_converge.json").write_text(json.dumps({
                "steps": 200, "seed": 8123, "base_code": "seed.py", "cand_code": "r06.py",
                "converged": True, "speedup_pct": 68.5, "base_steady_ms": 1495.0, "cand_steady_ms": 887.0,
                "base_mfu_pct": 29.9, "cand_mfu_pct": 50.4, "final_loss_rel_pct": 0.42, "mean_loss_rel_pct": 1.15,
                "cand_final_loss": 3.45, "final_param_cosine": 0.999995, "final_param_l2_rel": 7.1e-5,
                "checkpoints": [{"step": 200, "base_loss": 3.44, "cand_loss": 3.45, "loss_rel_pct": 0.42, "base_ms": 1495.0, "cand_ms": 887.0, "cand_peak_gib": 69.8}],
            }), encoding="utf-8")
            parsed = parse_v3_dir(cdir)
            self.assertIsNotNone(parsed["long_converge"])
            html = render_v3_html([parsed])
            self.assertIn("真实语料长程收敛复核", html)


if __name__ == "__main__":
    unittest.main()
