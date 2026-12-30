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
        self.assertIn("batch=1, grad_accum=2, seq=4096 (每步全局 16,384 tokens)", card)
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

    def test_rsi_v3_zero_legacy_imports(self):
        import ast

        v3_root = Path(__file__).resolve().parent / "rsi_v3"
        legacy = {"rsi_v2", "ascend", "evolve"}
        violations = []
        for p in sorted(v3_root.rglob("*.py")):
            tree = ast.parse(p.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.split(".")[0] in legacy:
                            violations.append((p.name, a.name))
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.split(".")[0] in legacy:
                        violations.append((p.name, node.module))
        self.assertEqual(violations, [])

    def test_task_spec_yaml_and_doctor_noise_calibration(self):
        from rsi_v3.gates import calibrate_cluster_noise
        from rsi_v3.task_spec import detect_environment, load_task_spec

        yaml_path = Path(__file__).resolve().parent / "rsi_v3" / "tasks" / "qwen3_8b_2npu.yaml"
        spec = load_task_spec(yaml_path)
        self.assertEqual(spec.name, "qwen3_8b_2npu")
        self.assertEqual(spec.layers, 36)
        self.assertIsInstance(spec.lr, float)
        self.assertAlmostEqual(spec.lr, 3e-4)
        self.assertAlmostEqual(spec.eps, 1e-8)
        self.assertEqual(spec.global_tokens_per_step, 8192)

        env = detect_environment(device_hint="Ascend950DT_9582", torch_hint="2.10.0")
        self.assertEqual(env["peak_tflops_per_card"], 432.0)
        self.assertEqual(len(env["env_fingerprint"]), 16)

        quiet = calibrate_cluster_noise([888.0, 888.2, 887.9, 888.1, 888.3, 888.0])
        noisy = calibrate_cluster_noise([850.0, 910.0, 870.0, 930.0, 860.0, 920.0])
        self.assertLess(quiet["adaptive_gain_floor_pct"], noisy["adaptive_gain_floor_pct"])
        self.assertGreaterEqual(quiet["adaptive_gain_floor_pct"], 0.15)
        self.assertLessEqual(noisy["adaptive_gain_floor_pct"], 2.0)

    def test_crash_safe_ledger_cost_accounting_and_resume(self):
        from rsi_v3.ledger import CampaignLedger, load_campaign_checkpoint, save_campaign_checkpoint

        with tempfile.TemporaryDirectory() as td:
            od = Path(td)
            led = CampaignLedger(od, world_size=2)
            led.record_event("node_eval", {"node_id": "seed", "op_type": "seed", "status": "baseline", "eval_wall_s": 60.0, "tokens_used": 0})
            led.record_event("node_eval", {"node_id": "r01", "op_type": "mutate", "status": "probe_failed", "eval_wall_s": 5.0, "tokens_used": 12000})
            led.record_event("node_eval", {"node_id": "r01_fix1", "op_type": "repair", "status": "improved", "eval_wall_s": 55.0, "tokens_used": 10000})
            led.record_event("async_overlap", {"round": 2, "saved_s": 14.5})
            led.record_event("llm_call", {"wall_s": 22.0, "tokens": 22000})

            cost = led.cost_summary(base_mfu_pct=30.0, best_mfu_pct=50.0)
            self.assertEqual(cost["probe_catches"], 1)
            self.assertAlmostEqual(cost["async_overlap_saved_s"], 14.5)
            self.assertGreater(cost["productive_npu_share_pct"], 90.0)
            self.assertIsNotNone(cost["card_hours_per_1pp_mfu"])

            # Simulate crash & reload from JSONL + checkpoint
            save_campaign_checkpoint(od, {"nodes": [{"id": "seed", "parent_ids": [], "op_type": "seed", "code_file": "candidates/seed.py", "code_sha256": "abc", "ast_meta": {}, "status": "baseline", "score": 1.0, "mfu_pct": 30.0}]})
            ckpt = load_campaign_checkpoint(od)
            self.assertIsNotNone(ckpt)
            arc = CodeArchive.from_list(ckpt["nodes"])
            self.assertEqual(arc.best_node().id, "seed")
            led2 = CampaignLedger(od, world_size=2)
            rows = led2.load_existing()
            self.assertEqual(len(rows), 5)
            self.assertEqual(led2.stats["resumed_sessions"], 1)
            self.assertAlmostEqual(led2.stats["async_overlap_saved_s"], 14.5)

    def test_drift_aware_experience_memory_decay_and_eviction(self):
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "exp_drift.json"
            mem = ExperienceMemory(mpath, ttl_days=10.0)
            pk = platform_bucket_key(device="Ascend950DT", cann="9.2.1", torch_ver="2.10")
            wk = workload_bucket_key(device="Ascend950DT", cann="9.2.1", model="qwen3-8b", batch=2, grad_accum=1, seq=2048)

            # Initialize env fingerprint & add two lessons
            d0 = mem.check_drift(pk, current_env_fp="fp_v1")
            self.assertFalse(d0["drifted"])
            mem.add_platform_lesson(pk, kind="runtime_error", symptom="old stale bug", resolution="old fix", source="s1", now_ts=1_000.0)
            mem.add_platform_lesson(pk, kind="runtime_error", symptom="fresh verified bug", resolution="good fix", source="s2", now_ts=1_000_000.0)

            # Simulate silent environment drift (same bucket string, different env_fingerprint!)
            d1 = mem.check_drift(pk, current_env_fp="fp_v2")
            self.assertTrue(d1["drifted"])
            self.assertEqual(d1["flagged_lessons"], 2)

            # Prune at t = 1_000_000 + 100s -> old lesson (age > 10 days) is evicted, fresh kept!
            pruned = mem.prune_stale_lessons(pk, now_ts=1_000_100.0)
            self.assertEqual(pruned, 1)
            q = mem.query(pk, wk, now_ts=1_000_100.0)
            self.assertEqual(len(q["platform_lessons"]), 1)
            self.assertTrue(q["platform_lessons"][0]["needs_reverify"])

            # Repeated failures also evict a bad lesson
            sig = q["platform_lessons"][0]["sig"]
            for _ in range(4):
                mem.record_lesson_outcome(pk, sig, succeeded=False, now_ts=1_000_200.0)
            self.assertEqual(mem.prune_stale_lessons(pk, now_ts=1_000_300.0), 1)

    def test_canonical_hf_unmerge_and_delivery_bundle_export(self):
        from rsi_v3.checkpoint_gate import map_canonical_moments_to_candidate, unmerge_to_canonical_hf_state_dict
        from rsi_v3.exporter import export_delivery_bundle

        class _FakeTensor:
            def __init__(self, rows):
                self._rows = list(rows)
                self.shape = (len(self._rows), len(self._rows[0]))
            def __getitem__(self, sl):
                return _FakeTensor(self._rows[sl])
            def contiguous(self):
                return self

        def _fake_cat(tensors, dim=0):
            rows = []
            for t in tensors:
                rows.extend(t._rows)
            return _FakeTensor(rows)

        # Tiny Qwen3 shape: num_heads=4, num_kv_heads=2, head_dim=2 -> q=8, k=4, v=4 (qkv=16), gate_up=12
        merged_sd = {
            "model.model.layers.0.self_attn.qkv_proj.weight": _FakeTensor([[i] for i in range(16)]),
            "model.model.layers.0.mlp.gate_up_proj.weight": _FakeTensor([[100 + i] for i in range(12)]),
            "model.model.norm.weight": _FakeTensor([[1.0]]),
        }
        canon, rules = unmerge_to_canonical_hf_state_dict(merged_sd, num_heads=4, num_kv_heads=2, head_dim=2)
        self.assertEqual(set(rules), {"qkv_proj->q_proj+k_proj+v_proj", "gate_up_proj->gate_proj+up_proj"})
        self.assertEqual(canon["model.layers.0.self_attn.q_proj.weight"].shape, (8, 1))
        self.assertEqual(canon["model.layers.0.self_attn.k_proj.weight"].shape, (4, 1))
        self.assertEqual(canon["model.layers.0.self_attn.v_proj.weight"].shape, (4, 1))
        self.assertEqual(canon["model.layers.0.mlp.gate_proj.weight"].shape, (6, 1))
        self.assertEqual(canon["model.layers.0.mlp.up_proj.weight"].shape, (6, 1))

        remapped = map_canonical_moments_to_candidate(canon, list(merged_sd.keys()), concat_fn=_fake_cat)
        self.assertEqual(remapped["model.model.layers.0.self_attn.qkv_proj.weight"]._rows, merged_sd["model.model.layers.0.self_attn.qkv_proj.weight"]._rows)
        self.assertEqual(remapped["model.model.layers.0.mlp.gate_up_proj.weight"]._rows, merged_sd["model.model.layers.0.mlp.gate_up_proj.weight"]._rows)

        # Test delivery bundle export & checkpoint_gate report rendering
        with tempfile.TemporaryDirectory() as td:
            base_p = Path(td) / "base.py"
            best_p = Path(td) / "best.py"
            base_p.write_text("def setup_model(): return 1\n", encoding="utf-8")
            best_p.write_text("def setup_model(): return 2\n", encoding="utf-8")
            camp = {
                "version": "rsi-v3-code-evolution-2",
                "config": {"world_size": 2, "batch": 2, "grad_accum": 1, "seq": 2048, "dataset": "corpus"},
                "cost_accounting": {"npu_card_hours_total": 0.5, "productive_npu_share_pct": 80.0, "async_overlap_saved_s": 25.0},
                "doctor": {"adaptive_gain_floor_pct": 0.25},
                "nodes": [{"id": "r01", "status": "improved", "score": 1.6, "mfu_pct": 50.5, "step_ms": 885.0, "tokens_s": 9250.0, "peak_gib": 70.0, "ast_meta": {"triton_kernels": ["_k"]}, "rationale": "ok"}],
            }
            cg = {"code": "best.py", "save_step": 4, "resume_step": 5, "canonical_hf_strict_load": True, "unmerge_rules": rules, "ref_next_loss": 8.0, "resumed_next_loss": 8.0, "loss_rel_diff": 0.0, "ref_next_grad_norm": 5.0, "resumed_next_grad_norm": 5.0, "grad_norm_rel_diff": 0.0, "post_resume_param_cosine": 1.0, "post_resume_param_l2_rel": 0.0, "passed": True}
            bdir = export_delivery_bundle(out_dir=Path(td) / "bundle", base_code=base_p, best_code=best_p, campaign=camp, checkpoint_gate=cg)
            self.assertTrue((bdir / "optimization.patch").is_file())
            self.assertTrue((bdir / "ascend_rsi_plugin.py").is_file())
            self.assertTrue((bdir / "reproduce.sh").is_file())
            manifest = json.loads((bdir / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["verifications"]["checkpoint_gate_passed"])
            self.assertIn("export_canonical_hf_state_dict", (bdir / "ascend_rsi_plugin.py").read_text(encoding="utf-8"))

            cdir = Path(td) / "camp_cg"
            (cdir / "candidates").mkdir(parents=True)
            (cdir / "candidates/r01.py").write_text("def setup_model(): return 2\n", encoding="utf-8")
            camp["nodes"][0]["code_file"] = "candidates/r01.py"
            (cdir / "campaign_v3.json").write_text(json.dumps(camp), encoding="utf-8")
            (cdir / "checkpoint_gate.json").write_text(json.dumps(cg), encoding="utf-8")
            parsed = parse_v3_dir(cdir)
            html = render_v3_html([parsed])
            self.assertIn("Checkpoint 保存恢复与 HF 权重兼容门禁", html)
            self.assertIn("异步重叠节省", html)

    def test_orchestrator_scoped_synthesis_and_dead_end_ban(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from rsi_v3.orchestrator import RSIv3Orchestrator
        from rsi_v3.task_spec import TaskSpec

        with tempfile.TemporaryDirectory() as td:
            args = SimpleNamespace(
                out=Path(td), rounds=3, meta_stages=1, max_repairs=1, scope="loss",
                microbench=True, max_mb_repairs=2, probe=True, async_prefetch=True,
                profile_baseline=False, profile_dir=None, trace_tmp_dir=None, max_dyn_profiles=1,
                max_wall_minutes=0.0, memory_file=None, resume=False, holdout_initial=None,
                export_bundle=None, corpus=None, task=None, dyn_profile=False,
                seed_code=Path("rsi_v3/seeds/plain_baseline.py"), initial=Path("init.pt"),
                model="volcengine/deepseek-v4.1-flash", thinking=False,
            )
            orch = RSIv3Orchestrator(args, TaskSpec())
            parent_src = Path("rsi_v3/seeds/plain_baseline.py").read_text(encoding="utf-8")
            pnode = CodeNode(
                id="seed", parent_ids=[], op_type="seed", code_file="candidates/seed.py",
                code_sha256=code_sha256(parent_src), ast_meta={}, status="baseline",
                score=1.0, step_ms=1500.0, mfu_pct=30.0, peak_gib=68.0, reserved_gib=85.0,
            )
            orch.archive.add(pnode)
            fake_reply = json.dumps({
                "rationale": "triton loss test",
                "code": (
                    "import triton\nimport triton.language as tl\n"
                    "@triton.jit\ndef _t_loss(p): pass\n"
                    "def lm_head_loss(h, w, y): return (h.sum() + w.sum() + y.sum())\n"
                    "def compute_loss(model, x, y): return model(input_ids=x).logits\n"
                ),
            })
            with patch("rsi_v3.orchestrator.chat_completion", return_value=(fake_reply, {"total_tokens": 123})):
                prop = orch._synthesize_candidate(
                    round_idx=1, r_scope="loss", parent=pnode, parent_code=parent_src, op_type="scoped_loss",
                )
            self.assertIsNotNone(prop)
            self.assertIn("def _t_loss(", prop["full_code"])
            self.assertIn("def setup_model(", prop["full_code"])

            # Verify dead-end ban activates after 2 consecutive identical failures
            orch._record_failure_pattern("probe_failed", "q_norm cosine -0.16 on layer 32")
            self.assertEqual(len(orch.banned_patterns), 0)
            orch._record_failure_pattern("probe_failed", "q_norm cosine -0.48 on layer 19")
            self.assertEqual(len(orch.banned_patterns), 1)
            orch._reset_failure_streak()
            self.assertEqual(orch._consec_fail_count, 0)


if __name__ == "__main__":
    unittest.main()
