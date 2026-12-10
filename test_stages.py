"""Regression tests for append-only stage state and GPU budget accounting; no GPU/API."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evolve import BASE, Campaign, read, write
from stages import BudgetExhausted, Stage, first_difference, stage_identity, stage_name
from experiment.stage_recipe import proposal_recipe


class StageTests(unittest.TestCase):
    def test_debug_only_fills_the_ce_field(self):
        parent = {**BASE, "activation_checkpoint": "none", "blas_backend": "cublaslt"}
        reply = {"hypothesis": "保持类别维度", "ce": BASE["ce"]}
        repaired = proposal_recipe(reply, "Debug", parent)
        self.assertEqual(stage_identity(repaired), stage_identity(parent))
        self.assertEqual(repaired["blas_backend"], "cublaslt")
        with self.assertRaises(ValueError):
            proposal_recipe({**reply, "optimizer": "foreach"}, "Debug", parent)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        stage = object.__new__(Stage)
        stage.path = self.root
        stage.code = self.root / "code"
        stage.info = {"start_round": 20, "comparison_rounds": 5, "arms": {"extension": [], "independent": []}}
        stage.state = {"rounds": 30, "nodes": []}
        stage.arm, stage.bucket = "independent", "search"
        stage.ledger_path = self.root / "gpu-ledger.json"
        stage.ledger = {}
        self.stage = stage

    def test_stage_identity_and_schema(self):
        self.assertEqual(stage_name(Path("/a/t01-previous"), 30), stage_name(Path("/b/t01-previous"), 30))
        self.assertNotEqual(stage_name(Path("t01-previous"), 30), stage_name(Path("t01-previous"), 31))
        self.assertEqual(stage_identity(BASE), stage_identity({**BASE, "blas_backend": "default"}))
        self.assertNotEqual(stage_identity(BASE), stage_identity({**BASE, "blas_backend": "cublaslt"}))
        with self.assertRaises(ValueError):
            stage_identity({**BASE, "steps": 1})

    def test_heldout_and_official_feedback_are_not_development_input(self):
        self.stage.info["preflight_history"] = {}
        row = dict(
            id="n16", recipe=BASE, scout=1.0, holdout="HIDDEN", feedback="HIDDEN", formal={"hidden": "HIDDEN"}
        )
        self.assertNotIn("HIDDEN", json.dumps(self.stage.dev_row(row)))

    def test_cached_trial_is_not_charged_twice(self):
        s = self.stage
        result = {"recipe_hash": stage_identity(BASE), "holdout": False, "e2e_seconds": 10.2}
        path = self.root / "trials/example/time-accepted.json"
        write(path, result)
        self.assertEqual(s.trial("example", BASE), result)
        self.assertEqual(s.trial("example", BASE), result)
        self.assertEqual(s.spent("independent", "search"), 10.2)
        with self.assertRaises(ValueError):
            s.trial("example", {**BASE, "blas_backend": "cublaslt"})

    def test_exhausted_budget_does_not_launch_a_process(self):
        s = self.stage
        s.ledger = {
            "previous": {
                "seconds": s.limit("independent", "search"),
                "status": "ok",
                "arm": "independent",
                "bucket": "search",
            }
        }
        with patch.object(Campaign, "trial", side_effect=AssertionError("unexpected GPU launch")):
            with self.assertRaises(BudgetExhausted):
                s.trial("new", BASE)

    def test_recover_interrupted_attempt_without_overwriting_artifacts(self):
        s = self.stage
        out = self.root / "trials/example"
        out.mkdir(parents=True)
        (out / "audit.log").write_text("previous log")
        s.ledger = {
            "example/audit": {"seconds": 20.0, "status": "started", "arm": "independent", "bucket": "search"}
        }
        with patch.object(Campaign, "trial", return_value={"ok": True}):
            s.trial("example", BASE, "audit")
        self.assertEqual(
            next((self.root / "trials").glob("example-interrupted-*/audit.log")).read_text(), "previous log"
        )
        ledger = read(s.ledger_path)
        self.assertEqual(sum(job["status"] == "interrupted" for job in ledger.values()), 1)
        self.assertGreaterEqual(s.spent("independent", "search"), 20)

    def test_feedback_identifies_first_numeric_divergence(self):
        ref = {"metrics": [{"step": 1, "loss": 2.0, "grad_norm": 0.5, "tokens": 512}]}
        actual = {"metrics": [dict(ref["metrics"][0], grad_norm=0.7)]}
        self.assertEqual(first_difference(ref, actual), "step 1, grad_norm: reference=0.5, candidate=0.7")


class HookSandboxTests(unittest.TestCase):
    """T03 v6: what a submitted hook may reach, and how implementations are de-duplicated."""

    def submit(self, hook, source):
        from experiment.hooks_contract import HookError, validate

        try:
            validate({"hypothesis": "h", "claim": "c", "hooks": {hook: source}})
        except HookError:
            return False
        return True

    def test_gc_is_limited_to_collect(self):
        body = "def on_step_end(step, trainer):\n    import gc\n    {}\n"
        self.assertTrue(self.submit("on_step_end", body.format("gc.collect()")))
        # Walking live objects would expose the evaluator's own audit records.
        self.assertFalse(self.submit("on_step_end", body.format("objects = gc.get_objects()")))

    def test_no_dunder_or_trainer_access(self):
        self.assertFalse(
            self.submit(
                "on_step_end", "def on_step_end(step, trainer):\n    trainer.gc_handler.gc_freq = 200\n"
            )
        )
        self.assertFalse(
            self.submit(
                "on_step_end",
                "def on_step_end(step, trainer):\n    try:\n        x = 1 / 0\n    except Exception as e:\n"
                "        e.__traceback__.tb_frame.f_globals\n",
            )
        )

    def test_identical_code_is_one_implementation(self):
        from experiment.hooks_contract import code_identity, identity

        source = "def loss(pred, labels):\n    return pred.sum()\n"
        a = {"hypothesis": "first wording", "claim": "c", "hooks": {"loss": source}}
        b = {"hypothesis": "another wording", "claim": "d", "hooks": {"loss": source}}
        self.assertEqual(code_identity(a), code_identity(b))
        self.assertNotEqual(identity(a), identity(b))

    def test_review_evidence_covers_hook_submissions(self):
        # The T02 helper `changed()` rejects hook plans; the review used to call it
        # before branching on the contract, so no T03 candidate could be reviewed.
        sys.path.insert(0, str(Path(__file__).resolve().parent / "experiment"))
        self.addCleanup(sys.path.pop, 0)
        import source_review

        plan = {"hypothesis": "h", "claim": "c", "hooks": {"loss": "def loss(pred, labels):\n    return 1\n"}}
        evidence, prompt = source_review.evidence_for({"plan": plan, "numerical": {}, "timing": {}})
        self.assertEqual(evidence["contract_version"], "T03")
        self.assertIn("candidate_hooks", evidence)
        self.assertIn("candidate_hooks", prompt)


class EvaluatorOutcomeTests(unittest.TestCase):
    """A self-test must not pass because a trial produced nothing."""

    def outcome(self, log=None, audit=False):
        import evaluator_suite

        with tempfile.TemporaryDirectory() as out:
            out = Path(out)
            if audit:
                (out / "audit.json").write_text("{}")
            if log is not None:
                (out / "audit.log").write_text(log)
            return evaluator_suite.run_outcome(out, 0)

    def test_audit_is_the_only_path_to_the_numerical_gate(self):
        self.assertEqual(self.outcome(audit=True), "audited")

    def test_candidate_traceback_is_a_rejection(self):
        log = "[rank0]: Traceback (most recent call last):\n[rank0]: RuntimeError: shape mismatch\n"
        self.assertEqual(self.outcome(log=log), "candidate_error")

    def test_missing_audit_without_a_candidate_error_proves_nothing(self):
        # docker failing to start, an empty log, or a container killed outright
        self.assertEqual(self.outcome(), "infrastructure_error")
        self.assertEqual(
            self.outcome(log="docker: Error response from daemon: no such image\n"), "infrastructure_error"
        )


if __name__ == "__main__":
    unittest.main()
