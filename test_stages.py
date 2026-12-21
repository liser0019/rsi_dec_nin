"""Regression tests for append-only stage state and GPU budget accounting; no GPU/API."""

import hashlib
import json
import os
import sys
import tempfile
import types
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


class EvolutionTests(unittest.TestCase):
    """v8: children inherit the parent's other hooks; stages resume from a hook champion."""

    def setUp(self):
        self.parent = {
            "hypothesis": "p",
            "claim": "c",
            "hooks": {"clipped_adamw_step": "def clipped_adamw_step(...): ...", "loss": "def loss(...): ..."},
        }

    def test_child_keeps_unchanged_parent_hooks(self):
        from stages import lost_hooks, merge_hooks

        child = merge_hooks(self.parent["hooks"], {"loss": "def loss(...): new ..."})
        self.assertEqual(child["clipped_adamw_step"], self.parent["hooks"]["clipped_adamw_step"])
        self.assertEqual(lost_hooks(self.parent, {"hooks": child}, ["loss"]), [])
        # Dropping the optimizer kernel, or editing it silently, is caught.
        self.assertEqual(lost_hooks(self.parent, {"hooks": {"loss": "x"}}, ["loss"]), ["clipped_adamw_step"])
        self.assertEqual(lost_hooks(self.parent, {"hooks": child}, []), ["loss"])

    def test_base_plan_comes_from_the_stage_record_or_its_reference_trial(self):
        from stages import resolve_base_plan, stage_name

        self.assertEqual(
            resolve_base_plan({"activation_checkpoint": "none"}, Path("/nonexistent"), self.parent),
            {"activation_checkpoint": "none"},
        )
        self.assertEqual(
            resolve_base_plan(None, Path("/nonexistent"), {"recipe": {"activation_checkpoint": "selective"}}),
            {"activation_checkpoint": "selective"},
        )
        with tempfile.TemporaryDirectory() as out:
            trial = Path(out) / "trials" / "baseline-audit"
            trial.mkdir(parents=True)
            (trial / "base_plan.json").write_text('{"activation_checkpoint": "none"}')
            self.assertEqual(
                resolve_base_plan(None, Path(out), {"recipe": self.parent}), {"activation_checkpoint": "none"}
            )
        with self.assertRaises(ValueError):
            resolve_base_plan(None, Path("/nonexistent"), {"recipe": self.parent})
        # Archived names are unchanged; a variant gets its own lineage.
        parent = Path("/a/t01-old")
        self.assertEqual(
            stage_name(parent, 9), f"t01-stage-{hashlib.sha256(parent.name.encode()).hexdigest()[:12]}-r9"
        )
        self.assertNotEqual(stage_name(parent, 9, "tools"), stage_name(parent, 9))

    def test_hook_parents_are_ranked_and_crossovers_need_two_differing_hooks(self):
        from experiment.hooks_contract import code_identity
        from stages import Stage

        stage = object.__new__(Stage)
        stage.anchor = {
            "id": "a",
            "recipe": {
                "hypothesis": "h",
                "claim": "c",
                "hooks": {"loss": "def loss(pred, labels):\n    return 1\n"},
            },
        }
        stage.state = {"noise": 0.02}

        def node(identifier, parent, scout, hooks):
            return {
                "id": identifier,
                "parent": parent,
                "reference": "a",  # every score here is against the anchor "a"
                "scout": scout,
                "recipe": {"hypothesis": "h", "claim": "c", "hooks": hooks},
            }

        def loss(value):
            return f"def loss(pred, labels):\n    return {value}\n"

        fast = node("b", "x", 1.05, {"loss": loss(2)})
        slow = node("c", "x", 0.98, {"loss": loss(3)})
        # Faster than the anchor by more than the noise threshold: ranks first.
        self.assertEqual(stage.select_hook_parents([fast, slow], 1, "extension"), (fast, None))
        # Inside the noise threshold it is no proven improvement: the champion comes first.
        fast["scout"] = 1.01
        self.assertEqual(stage.select_hook_parents([fast, slow], 1, "extension"), (stage.anchor, None))
        # The parents differ in one hook only: hooks merge whole, so no crossover.
        fast["scout"] = 1.05
        self.assertEqual(stage.select_hook_parents([fast, slow], 4, "extension"), (fast, None))
        fast["recipe"]["hooks"]["on_step_end"] = "def on_step_end(step, trainer):\n    return None\n"
        parent, second = stage.select_hook_parents([fast, slow], 4, "extension")
        self.assertEqual((parent["id"], second["id"]), ("b", "a"))
        self.assertNotEqual(code_identity(parent["recipe"]), code_identity(second["recipe"]))
        # Two children of a parent failed to beat the noise: that parent is deprioritised.
        child = node("d", "a", 1.0, {"loss": loss(4)})
        self.assertEqual(
            stage.select_hook_parents([child, dict(child, id="e")], 1, "extension"), (child, None)
        )
        # The independent arm never uses search history.
        self.assertEqual(stage.select_hook_parents([fast, slow], 4, "independent"), (stage.anchor, None))

    def test_reviewer_gets_one_chance_to_repair_a_malformed_verdict(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "experiment"))
        self.addCleanup(sys.path.pop, 0)
        import source_review

        os.environ["OPENMLE_MODEL_ID"] = "test-reviewer"
        good = {
            "verdict": "accept",
            "criteria": {k: {"result": "pass", "evidence": "e"} for k in source_review.CRITERIA},
            "notes": "",
        }
        bad = {"verdict": "accept", "criteria": {"made_up": {"result": "pass"}}, "notes": ""}
        with self.assertRaises(ValueError):
            source_review._verdict(json.dumps(bad), {"total_tokens": 1})
        self.assertEqual(source_review._verdict(json.dumps(good), {"total_tokens": 1})["verdict"], "accept")
        inconsistent = dict(good, verdict="reject")
        with self.assertRaises(ValueError):
            source_review._verdict(json.dumps(inconsistent), {"total_tokens": 1})


class ExperienceTests(unittest.TestCase):
    """v9: experience is derived from the record and says what each score is relative to."""

    def node(self, identifier, **fields):
        base = {"id": identifier, "recipe": {"hypothesis": "h", "claim": "c", "hooks": {"loss": "x"}}}
        return {**base, **fields}

    def test_record_separates_improvements_dead_ends_and_failures(self):
        from experiment.experience import build_record

        nodes = [
            self.node(
                "a",
                status="verified",
                formal={"score": 1.2, "steady": 1.21},
                reference="base",
                holdout=True,
                resume=True,
            ),
            self.node("b", scout=1.005, changed_hooks=["loss"]),
            self.node("c", scout=1.01, changed_hooks=["loss"]),
            self.node("d", scout=0.99, changed_hooks=["loss"]),
            # Inherited hook only: not an attempt on that direction.
            self.node("e", scout=1.3, changed_hooks=["on_step_end"]),
            self.node(
                "f", development_error="step 4 loss drift 1.4e-02 exceeds 5e-03", changed_hooks=["loss"]
            ),
            self.node(
                "g", development_error="step 9 loss drift 7.7e-02 exceeds 5e-03", changed_hooks=["loss"]
            ),
        ]
        record = build_record(nodes)
        self.assertEqual([e["node"] for e in record["verified_improvements"]], ["a"])
        self.assertEqual(record["verified_improvements"][0]["speedup"], 1.2)
        dead = {e["direction"]: e for e in record["directions_without_gain"]}
        self.assertEqual(set(dead), {"loss"})  # "loss" has three valid attempts and no gain
        self.assertEqual(dead["loss"]["numerically_valid_attempts"], 3)
        self.assertEqual(
            record["recurring_rejection_reasons"][0]["attempts"], 2
        )  # same signature, different digits

    def test_lessons_are_checked_and_carry_evidence(self):
        from experiment.experience import load_lessons

        lessons = load_lessons()
        self.assertGreaterEqual(len(lessons), 2)
        self.assertTrue(all(lesson["evidence"] and lesson["insight"] for lesson in lessons))

    def test_only_scores_against_the_current_anchor_rank_parents(self):
        from stages import Stage

        stage = object.__new__(Stage)
        stage.anchor = {
            "id": "now",
            "recipe": {
                "hypothesis": "h",
                "claim": "c",
                "hooks": {"loss": "def loss(pred, labels):\n    return 1\n"},
            },
        }
        stage.state = {"noise": 0.02}
        fast = {
            "id": "old",
            "parent": "x",
            "reference": "previous-anchor",  # measured against an earlier anchor
            "scout": 1.5,
            "recipe": {
                "hypothesis": "h",
                "claim": "c",
                "hooks": {"loss": "def loss(pred, labels):\n    return 2\n"},
            },
        }
        self.assertEqual(stage.select_hook_parents([fast], 1, "extension"), (stage.anchor, None))
        fast["reference"] = "now"
        self.assertEqual(stage.select_hook_parents([fast], 1, "extension"), (fast, None))


class SkillTests(unittest.TestCase):
    """v10: executable skills are the repository's verified code, never model output."""

    def setUp(self):
        import tempfile

        import build_skills

        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.runs = self.root / "runs"
        (self.runs / "t01-stage-a").mkdir(parents=True)
        hook = "def clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef):\n    assert clip_coef > 0.0\n    return None\n"
        formal = {"score": 1.1, "steady": 1.1}
        pairs = [{"steady": 1.1}]
        confirmed = {"holdout": True, "resume": True, "formal": formal, "pairs": pairs}
        self.nodes = [
            {
                "id": "n01",
                "origin": "t01-stage-a",
                "status": "verified",
                "reference": "n00",
                "recipe": {"hypothesis": "h", "claim": "c", "hooks": {"clipped_adamw_step": hook}},
                **confirmed,
            },
            # Same code verified again in another lineage: another use of the skill.
            {
                "id": "n01",
                "origin": "t01-stage-b",
                "status": "verified",
                "reference": "n00",
                "recipe": {"hypothesis": "h", "claim": "c", "hooks": {"clipped_adamw_step": hook}},
                **confirmed,
            },
            # Numerically valid but never confirmed: not evidence for a skill.
            {
                "id": "n02",
                "origin": "t01-stage-a",
                "status": "scout",
                "scout": 1.2,
                "recipe": {"hypothesis": "h", "claim": "c", "hooks": {"clipped_adamw_step": hook}},
            },
        ]
        self.hook = hook
        (self.runs / "t01-stage-a" / "campaign.json").write_text(
            json.dumps(
                {
                    "phase": "已完成",
                    "model_size": "0.6B",
                    "nodes": self.nodes[:1] + self.nodes[2:],
                    "stage": {"checks": {"extension": {"n01": {"verified": True}}}},
                }
            )
        )
        (self.runs / "t01-stage-b").mkdir()
        (self.runs / "t01-stage-b" / "campaign.json").write_text(
            json.dumps({"phase": "已完成", "model_size": "1.7B", "nodes": self.nodes[1:2]})
        )
        self.addCleanup(setattr, build_skills, "RUNS", build_skills.RUNS)
        build_skills.RUNS = self.runs
        self.build_skills = build_skills

    def skill(self):
        return {
            "id": "test",
            "kind": "hook",
            "hook": "clipped_adamw_step",
            "source": ("t01-stage-a", "n01"),
            "entry": "implementation.py",
            "summary": "s",
            "applies_when": "a",
            "principle": "p",
            "usage": "u",
            "origin": "unit test",
        }

    def test_uses_are_matched_by_code_and_counted_once_per_measurement(self):
        source, match = self.build_skills.implementation_of(self.skill())
        self.assertEqual(source, self.hook)
        uses = self.build_skills.verified_uses(match)
        self.assertEqual(
            [(use["stage"], use["node"]) for use in uses], [("t01-stage-a", "n01"), ("t01-stage-b", "n01")]
        )

    def test_a_skill_that_never_passed_confirmation_is_refused(self):
        skill = {**self.skill(), "source": ("t01-stage-a", "n02")}
        with self.assertRaises(SystemExit):
            self.build_skills.implementation_of(skill)

    def test_a_transfer_or_operator_check_counts_only_for_the_implementation_it_ran_on(self):
        skill = {**self.skill(), "implementation": self.hook}
        identity = self.build_skills.implementation_hash(skill)
        evidence = self.root / "evidence"
        (evidence / "validation").mkdir(parents=True)
        (evidence / "evaluator").mkdir(parents=True)
        workload = {"model": "1.7B", "batch": 1, "seq": 512}
        transfer = {
            "outcome": "effective",
            "speed": {"median": 1.11, "pairs": [1.1] * 4},
            "workload": workload,
        }
        (evidence / "validation" / "skill-transfers.json").write_text(
            json.dumps(
                [
                    {**transfer, "skill": "test", "implementation_sha256": identity},
                    # Another implementation of the same skill, or one whose code was not recorded.
                    {**transfer, "skill": "test", "implementation_sha256": "0" * 64},
                    {**transfer, "skill": "test"},
                    {**transfer, "skill": "other", "implementation_sha256": identity},
                    {**transfer, "skill": "test", "implementation_sha256": identity, "outcome": "no gain"},
                ]
            )
        )
        (evidence / "evaluator" / "operator-check.json").write_text(
            json.dumps(
                {
                    "accept_this_code": {
                        "hook": "clipped_adamw_step",
                        "code_sha256": identity,
                        "within_bounds": True,
                    },
                    "must_be_rejected": {
                        "hook": "clipped_adamw_step",
                        "code_sha256": "f" * 64,
                        "within_bounds": False,
                    },
                    "another_hook": {"hook": "loss", "code_sha256": identity, "within_bounds": True},
                }
            )
        )
        self.addCleanup(setattr, self.build_skills, "ROOT", self.build_skills.ROOT)
        self.build_skills.ROOT = self.root
        self.assertEqual([r["speedup"] for r in self.build_skills.transfer_results(skill)], [1.11])
        self.assertEqual(list(self.build_skills.operator_checks_for(skill)), ["accept_this_code"])

    def test_candidates_are_identified_by_the_stage_and_arm_that_produced_them(self):
        import export_evidence

        runs = self.root / "export-runs"
        row = {
            "id": "n04",
            "status": "scout",
            "recipe": {"hypothesis": "h", "claim": "c", "hooks": {}},
            "strategy": "reuse",
            "reused_skill": "auto-n11",
            "api_tokens": 0,
        }
        later = {
            "id": "n04",
            "status": "verified",
            "formal": {"score": 1.1, "steady": 1.1},
            "recipe": {"hypothesis": "h", "claim": "c", "hooks": {}},
        }
        stages = {
            # Two arms of one stage each proposed an n04; a later stage carries both forward.
            "t01-stage-a": {
                "phase": "已完成",
                "model_size": "1.7B",
                "stage": {
                    "anchor": "n03",
                    "arms": {"extension": [row], "evolution": [{**row, "reused_skill": "auto-n09"}]},
                    "checks": {
                        "extension": {
                            "n04": {
                                "verified": True,
                                "aggregate": {"steady": 1.14},
                                "review_reused": True,
                                "source_review": {"verdict": "accept", "reused_from": "t01-stage-x#e01"},
                            }
                        }
                    },
                },
                "nodes": [later],
            },
            "t01-stage-b": {
                "phase": "已完成",
                "model_size": "1.7B",
                "stage": {"anchor": "n03", "arms": {"extension": []}, "checks": {}},
                "nodes": [later],
            },
        }
        for name, campaign in stages.items():
            (runs / name).mkdir(parents=True)
            (runs / name / "campaign.json").write_text(json.dumps(campaign))
        out = self.root / "export-out"
        for module, name, value in ((export_evidence, "RUNS", runs), (export_evidence, "OUT", out)):
            self.addCleanup(setattr, module, name, getattr(module, name))
            setattr(module, name, value)
        self.addCleanup(setattr, export_evidence, "RETAINED", export_evidence.RETAINED)
        export_evidence.RETAINED = ["n04"]  # the retained implementations are exported too
        export_evidence.export()
        candidates = json.loads((out / "candidates.json").read_text())
        self.assertEqual(
            json.loads((out / "implementations" / "n04.json").read_text())["recipe"]["hooks"], {}
        )
        self.assertEqual(
            [(c["stage"], c["arm"], c["id"]) for c in candidates],
            [("t01-stage-a", "extension", "n04"), ("t01-stage-a", "evolution", "n04")],
        )
        first = candidates[0]
        self.assertEqual(first["status"], "verified")
        self.assertEqual(first["confirmation"]["review_reused_from"], "t01-stage-x#e01")
        self.assertEqual(
            first["adaptive"],
            {"strategy": "reuse", "reused_skill": "auto-n11", "tokens_for_this_proposal": 0},
        )
        self.assertEqual(candidates[1]["adaptive"]["reused_skill"], "auto-n09")
        self.assertNotIn("confirmation", candidates[1])

    def test_repository_skills_carry_their_validation_record(self):
        from experiment.experience import EXPERIENCE_MODES, build, load_lessons, load_skills

        skills = {skill["id"]: skill for skill in load_skills()}
        self.assertIn("fused-clip-adamw", skills)
        fused = skills["fused-clip-adamw"]
        self.assertIn("def clipped_adamw_step", fused["implementation"])
        self.assertTrue(fused["validation"]["verified_uses"])
        self.assertEqual(fused["hook"], "clipped_adamw_step")
        self.assertIn(
            "0.6B", {use["model"] for use in skills["single-gpu-fsdp"]["validation"]["verified_uses"]}
        )
        # The text mode hands over lessons and the record only.
        self.assertNotIn("skills", build([], load_lessons(), "text"))
        for mode in ("code", "skills"):
            offered = build([], load_lessons(), mode)
            self.assertEqual(
                [s["implementation"] for s in offered["skills"]], [s["implementation"] for s in load_skills()]
            )
        self.assertEqual(EXPERIENCE_MODES, ("text", "code", "skills"))
        with self.assertRaises(ValueError):
            build([], load_lessons(), "other")


class CalibrationTests(unittest.TestCase):
    """Per-task numerical bounds: measured from known-correct implementations, frozen."""

    def runs(self, first, second, same_loss=False):
        def metrics(values, loss_offset):
            return [
                {
                    "step": i + 1,
                    "loss": 10.0 + 0.001 * (i % 3) + loss_offset,
                    "grad_norm": value,
                    "tokens": 1024 * (i + 1),
                }
                for i, value in enumerate(values)
            ]

        return {
            "fused": {"metrics": metrics(first, 0.0)},
            "foreach": {"metrics": metrics(second, 0.0 if same_loss else 5e-4)},
        }

    def test_bounds_are_twice_the_measured_drift_with_a_fixed_step_one(self):
        from experiment import numerics

        measured = numerics.measure_envelope(
            self.runs([1.0] * 20, [1.0, 1.1] + [1.0] * 6 + [1.3] + [1.0] * 11)
        )
        self.assertAlmostEqual(measured["grad_norm_rel_max_first_6_updates"], 0.1)
        self.assertAlmostEqual(measured["grad_norm_rel_max_20_updates"], 0.3)
        bounds = numerics.bounds_from_measured(measured)
        self.assertAlmostEqual(bounds["late_grad_norm_rel_max"], 0.6)
        self.assertEqual(bounds["step1_rel_tol"], numerics.STEP1_REL_TOL)
        with self.assertRaises(ValueError):
            numerics.check_bounds({**bounds, "step1_rel_tol": 0.5})
        with self.assertRaises(ValueError):
            numerics.check_bounds({**bounds, "late_grad_norm_rel_max": -1})

    def test_identical_members_are_not_a_calibration(self):
        from experiment import numerics

        with self.assertRaises(ValueError):
            numerics.measure_envelope(self.runs([1.0] * 20, [1.0] * 20, same_loss=True))
        with self.assertRaises(ValueError):
            numerics.measure_envelope({"fused": {"metrics": []}})
        # A quantity on which the members do not differ cannot define a bound.
        measured = numerics.measure_envelope(self.runs([1.0] * 20, [1.1] * 20))
        with self.assertRaises(ValueError):
            numerics.bounds_from_measured({**measured, "loss_rel_max_20_updates": 0.0})

    def test_a_stage_passes_its_frozen_bounds_to_the_comparison(self):
        from experiment import numerics

        def audit(norms):
            return {
                "device": "d",
                "torch": "t",
                "nparams": 1,
                "data_sha256": "x",
                "samples": [],
                "metrics": [
                    {"step": i + 1, "loss": 10.0, "grad_norm": n, "tokens": 1024} for i, n in enumerate(norms)
                ],
            }

        reference, candidate = audit([20.0, 5.0, 6.0]), audit([20.0, 5.0, 6.0])
        candidate["metrics"][2]["grad_norm"] = 12.0  # a 100% drift at step 3
        numerics.compare_trajectory(reference, candidate)  # inside the archived bound of 1.0
        with self.assertRaises(ValueError):
            numerics.compare_trajectory(
                reference, candidate, {**numerics.DEFAULT_BOUNDS, "late_grad_norm_rel_max": 0.5}
            )
        candidate["metrics"][1]["grad_norm"] = 5.005
        with self.assertRaises(ValueError):  # step 1 stays strict whatever the later bounds
            candidate["metrics"][0]["grad_norm"] = 20.1
            numerics.compare_trajectory(reference, candidate, numerics.DEFAULT_BOUNDS)


class ReflectionTests(unittest.TestCase):
    """A reflection may only state what the recorded facts support."""

    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "experiment"))
        self.addCleanup(sys.path.pop, 0)
        import reflect

        self.reflect = reflect
        self.facts = [
            {"id": "f1", "text": "技能在 1.7B 上的稳态提速为 1.086"},
            {"id": "f2", "text": "同一实现在 0.6B 上的四组测速中位数为 0.9953"},
            {"id": "f3", "text": "诊断实验表明第 7 步的 loss 只取决于出发状态"},
        ]

    def note(self, **changes):
        note = {
            "insight": "该实现在 1.7B 上有提速，在 0.6B 上四组测速中位数为 0.9953，未超过噪声门槛。",
            "speculation": "这是猜测，尚未验证：收益可能与模型规模有关。",
            "strategy": "迁移前先在目标规模上重新测速。",
            "facts_used": ["f1", "f2", "f3"],
        }
        return {**note, **changes}

    def test_a_note_must_account_for_every_fact(self):
        out = self.reflect.facts_only(self.note(), self.facts)
        self.assertEqual(out["facts_used"], ["f1", "f2", "f3"])
        for used in (["f1"], ["f1", "f2", "f9"]):
            with self.assertRaises(ValueError):
                self.reflect.facts_only(self.note(facts_used=used), self.facts)

    def test_no_invented_numbers_and_no_cause_stated_as_fact(self):
        with self.assertRaises(ValueError):
            self.reflect.facts_only(
                self.note(insight="该实现在 0.6B 上的中位数为 0.97，未超过门槛。"), self.facts
            )
        with self.assertRaises(ValueError):
            self.reflect.facts_only(
                self.note(insight="该实现因为没有适配小模型而未超过噪声门槛。"), self.facts
            )
        # a cause is allowed where it is labelled as speculation
        self.reflect.facts_only(self.note(speculation="这是猜测，尚未验证：因为没有适配小模型。"), self.facts)

    def test_skill_applicability_is_decided_from_the_record(self):
        from experiment.experience import applicability, load_skills

        skills = {skill["id"]: skill for skill in load_skills()}
        # Judged on the exact workload; evidence from other workloads is only neighbouring.
        self.assertEqual(
            applicability(skills["fused-clip-adamw"], "0.6B", 2, 512), "not_recommended_on_this_workload"
        )
        self.assertEqual(
            applicability(skills["fused-clip-adamw"], "0.6B", 1, 512), "not_recommended_elsewhere"
        )
        self.assertEqual(
            applicability(skills["fused-clip-adamw"], "1.7B", 2, 512), "verified_on_this_workload"
        )
        # A measured, effective direct transfer is evidence for reuse, but not a confirmation.
        self.assertEqual(
            applicability(skills["fused-clip-adamw"], "1.7B", 2, 1024), "measured_effective_on_this_workload"
        )
        self.assertEqual(applicability(skills["fused-clip-adamw"], "1.7B", 4, 512), "verified_elsewhere")
        self.assertEqual(applicability(skills["fused-clip-adamw"], "3B", 2, 512), "unverified")
        self.assertTrue(skills["fused-clip-adamw"]["validation"]["negative_outcomes"])

    def test_repository_notes_cite_their_facts(self):
        from experiment.experience import load_reflections

        notes = load_reflections()
        self.assertTrue(notes)
        for note in notes:
            self.assertTrue({fact["id"] for fact in note["facts"]} == set(note["facts_used"]))
            self.assertIn("猜测", note["speculation"])


class ReviewAndStrategyTests(unittest.TestCase):
    """v11: a rejection is anchored to the candidate's code; the controller picks reuse, adapt or explore."""

    def setUp(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent / "experiment"))
        self.addCleanup(sys.path.pop, 0)
        import source_review

        os.environ["OPENMLE_MODEL_ID"] = "test-reviewer"
        os.environ["SGLANG_BASE_URL"] = "http://unused.invalid/v1"
        self.review = source_review

    def verdict(self, criterion, result, code=None):
        criteria = {key: {"result": "pass", "evidence": "e"} for key in self.review.CRITERIA}
        criteria[criterion] = {
            "result": result,
            "evidence": "e",
            **({"code": code} if code is not None else {}),
        }
        overall = {"fail": "reject", "unknown": "needs_evidence", "pass": "accept"}[result]
        return json.dumps({"verdict": overall, "criteria": criteria, "notes": ""})

    def test_a_rejection_must_quote_code_that_is_in_the_candidate(self):
        source = "def loss(pred, labels):\n    mv = tl.load(m + offs, mask=mask, other=0.0)\n    return mv\n"
        reply = self.verdict("state_continuity", "fail", code="tl.load(m + offs, mask=mask, other=0.0)")
        self.assertEqual(self.review._verdict(reply, {"total_tokens": 1}, [source])["verdict"], "reject")
        # A claim about code that is not there is not a usable rejection.
        for missing in (None, "", "state is reset", "tl.load(m + offs, mask = mask,   other=1.0)"):
            with self.assertRaises(ValueError):
                self.review._verdict(
                    self.verdict("state_continuity", "fail", code=missing), {"total_tokens": 1}, [source]
                )

    def test_a_fail_cannot_overrule_a_measured_check_without_saying_why(self):
        source = (
            "def loss(pred, labels):\n    owner = torch.repeat_interleave(torch.arange(3))\n    return 1\n"
        )
        measured = {
            "optimizer_replay_max_fp32_ulp": {"weight": 0.5},
            "holdout_data": "accepted",
            "interrupted_restart": "accepted",
            "timing_pairs_above_noise": True,
        }
        quoted = "owner = torch.repeat_interleave(torch.arange(3))"
        reply = self.verdict("assigned_computation", "fail", code=quoted)
        # Replay and fresh data passed on the real run: a reading of the code alone
        # does not overrule them.
        with self.assertRaises(ValueError):
            self.review._verdict(reply, {"total_tokens": 1}, [source], measured)
        with_limits = json.loads(reply)
        with_limits["criteria"]["assigned_computation"][
            "limit"
        ] = "The replay samples a few coordinates per tensor only; a wrong index could corrupt values it never reads."
        self.assertEqual(
            self.review._verdict(json.dumps(with_limits), {"total_tokens": 1}, [source], measured)["verdict"],
            "reject",
        )
        # Speed-up and an intact timing window are separate questions: timing pairs
        # that cleared the threshold never cover performance_boundary.
        boundary = self.verdict("performance_boundary", "fail", code=quoted)
        self.assertEqual(
            self.review._verdict(boundary, {"total_tokens": 1}, [source], measured)["verdict"], "reject"
        )

    def test_only_results_pass_fail_unknown_are_accepted(self):
        bad = json.loads(self.verdict("assigned_computation", "pass"))
        bad["criteria"]["assigned_computation"]["result"] = "not-a-result"
        bad["verdict"] = "accept"
        with self.assertRaises(ValueError):
            self.review._verdict(json.dumps(bad), {"total_tokens": 1})
        bad["criteria"]["assigned_computation"]["result"] = "pass"
        self.assertEqual(self.review._verdict(json.dumps(bad), {"total_tokens": 1})["verdict"], "accept")

    def test_a_second_review_must_resolve_every_objection_to_overrule_a_rejection(self):
        source = (
            "def loss(pred, labels):\n    owner = torch.repeat_interleave(torch.arange(3))\n    return 1\n"
        )
        objections = {
            "performance_boundary": {"result": "fail", "code": "torch.repeat_interleave(torch.arange(3))"}
        }
        reply = json.loads(self.verdict("performance_boundary", "pass"))
        # "accept" without addressing the objection is not an overturn.
        with self.assertRaises(ValueError):
            self.review._verdict(json.dumps(reply), {"total_tokens": 1}, [source], {}, objections)
        reply["resolutions"] = {
            "performance_boundary": {
                "resolved": True,
                "reason": "The index arrays are built inside the hook, which the evaluator calls inside the timed window.",
                "code": "torch.repeat_interleave(torch.arange(3))",
            }
        }
        self.assertEqual(
            self.review._verdict(json.dumps(reply), {"total_tokens": 1}, [source], {}, objections)["verdict"],
            "accept",
        )
        reply["resolutions"]["performance_boundary"]["resolved"] = False
        reply["verdict"] = "reject"
        reply["criteria"]["performance_boundary"]["result"] = "fail"
        reply["criteria"]["performance_boundary"]["code"] = "torch.repeat_interleave(torch.arange(3))"
        second = self.review._verdict(json.dumps(reply), {"total_tokens": 1}, [source], {}, objections)
        self.assertEqual(second["verdict"], "reject")

    def test_the_cache_distinguishes_a_passed_check_from_a_missing_one(self):
        packet = {
            "plan": {
                "hypothesis": "h",
                "claim": "c",
                "hooks": {"loss": "def loss(pred, labels):\n    return 1\n"},
            },
            "base_plan": {"a": 1},
            "task": {"model": "1.7B", "batch": 1, "seq": 512},
            "numerical": {
                "audit_drift": {"loss": 0.1},
                "holdout_data": "accepted",
                "interrupted_restart": "accepted",
                "timing_pairs_above_noise": True,
            },
        }
        self.assertEqual(
            self.review.cache_key(packet),
            self.review.cache_key(
                {**packet, "numerical": {**packet["numerical"], "audit_drift": {"loss": 0.2}}}
            ),
        )
        without_replay = {**packet, "numerical": {k: v for k, v in packet["numerical"].items()}}
        without_replay["numerical"]["optimizer_replay_max_fp32_ulp"] = {"weight": 0.5}
        self.assertNotEqual(self.review.cache_key(packet), self.review.cache_key(without_replay))
        for key in ("holdout_data", "interrupted_restart"):
            missing = {**packet, "numerical": {**packet["numerical"], key: "not run"}}
            self.assertNotEqual(self.review.cache_key(packet), self.review.cache_key(missing))
            failed = {**packet, "numerical": {**packet["numerical"], key: "rejected"}}
            self.assertNotEqual(self.review.cache_key(packet), self.review.cache_key(failed))
            self.assertNotEqual(self.review.cache_key(missing), self.review.cache_key(failed))
        operator = {
            **packet,
            "numerical": {**packet["numerical"], "operator_level_check": {"within_bounds": True}},
        }
        operator_failed = {
            **packet,
            "numerical": {**packet["numerical"], "operator_level_check": {"within_bounds": False}},
        }
        self.assertNotEqual(self.review.cache_key(operator), self.review.cache_key(packet))
        self.assertNotEqual(self.review.cache_key(operator), self.review.cache_key(operator_failed))
        self.assertEqual(
            self.review.cache_key(operator), self.review.cache_key(packet, operator_state="passed")
        )

    def test_only_an_acceptance_is_cached(self):
        calls = []
        # The reviewer client lives in the agent image; stand in for it here.
        leaf = types.ModuleType("dojo.core.solvers.llm_helpers.backends.lite_llm")
        parents = [
            "dojo",
            "dojo.core",
            "dojo.core.solvers",
            "dojo.core.solvers.llm_helpers",
            "dojo.core.solvers.llm_helpers.backends",
        ]
        for name in [*parents, "dojo.core.solvers.llm_helpers.backends.lite_llm"]:
            sys.modules[name] = types.ModuleType(name)
            self.addCleanup(sys.modules.pop, name, None)
        sys.modules["dojo.core.solvers.llm_helpers.backends.lite_llm"] = leaf

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            def query(self, messages, **kwargs):
                calls.append(1)
                return self.reply, {"total_tokens": 1}

        packet = {
            "plan": {
                "hypothesis": "h",
                "claim": "c",
                "hooks": {"loss": "def loss(pred, labels):\n    return 1\n"},
            },
            "numerical": {},
        }
        cache = {}
        leaf.LiteLLMClient = Client
        Client.reply = self.verdict("assigned_computation", "unknown")
        first, reused = self.review.review_with(packet, cache)
        self.assertEqual((first["verdict"], reused, len(cache)), ("needs_evidence", False, 0))
        Client.reply = self.verdict("assigned_computation", "pass")
        second, reused = self.review.review_with(packet, cache)
        self.assertEqual((second["verdict"], reused, len(cache)), ("accept", False, 1))
        third, reused = self.review.review_with(packet, cache)
        self.assertEqual((third["verdict"], reused), ("accept", True))
        self.assertEqual(len(calls), 2)

    def test_the_second_review_is_sent_each_objection_with_its_quoted_code(self):
        sent = []
        leaf = types.ModuleType("dojo.core.solvers.llm_helpers.backends.lite_llm")
        for name in [
            "dojo",
            "dojo.core",
            "dojo.core.solvers",
            "dojo.core.solvers.llm_helpers",
            "dojo.core.solvers.llm_helpers.backends",
            "dojo.core.solvers.llm_helpers.backends.lite_llm",
        ]:
            sys.modules[name] = types.ModuleType(name)
            self.addCleanup(sys.modules.pop, name, None)
        sys.modules["dojo.core.solvers.llm_helpers.backends.lite_llm"] = leaf
        os.environ["OPENMLE_MODEL_ID"] = "test-reviewer"

        class Client:
            def __init__(self, *args, **kwargs):
                pass

            def query(self, messages, **kwargs):
                sent.append(json.loads(messages[0]["content"].split("\n证据：\n", 1)[1]))
                reply = json.loads(make_verdict("assigned_computation", "pass"))
                reply["verdict"] = "accept"
                reply["resolutions"] = {
                    name: {
                        "resolved": True,
                        "reason": "the hook runs inside the timed window",
                        "code": item["code"],
                    }
                    for name, item in objections.items()
                }
                return json.dumps(reply), {"total_tokens": 1}

        make_verdict = self.verdict
        leaf.LiteLLMClient = Client
        source = (
            "def loss(pred, labels):\n    owner = torch.repeat_interleave(torch.arange(3))\n    return 1\n"
        )
        objections = {
            "performance_boundary": {
                "result": "fail",
                "code": "torch.repeat_interleave(torch.arange(3))",
                "evidence": "the index tables are rebuilt on every call",
            }
        }
        packet = {
            "plan": {"hypothesis": "h", "claim": "c", "hooks": {"loss": source}},
            "numerical": {},
            "objections": objections,
        }
        review, reused = self.review.review_with(packet)
        self.assertEqual((review["verdict"], reused), ("accept", False))
        # What the model was actually sent, not what the controller passed on.
        self.assertEqual(sent[0]["first_review_objections"], objections)
        self.assertIn("torch.repeat_interleave(torch.arange(3))", json.dumps(sent[0], ensure_ascii=False))
        self.assertIn("the index tables are rebuilt on every call", json.dumps(sent[0], ensure_ascii=False))
        # An ordinary review carries no objections.
        sent.clear()
        self.review.review_with({**packet, "objections": None})
        self.assertNotIn("first_review_objections", sent[0])

    def strategy_stage(self, validations):
        """A stage whose frozen snapshot holds one skill per validation record."""
        from stages import Stage

        stage = object.__new__(Stage)
        code = "def clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef):\n    assert clip_coef > 0.0\n"
        stage.info = {
            "experience_snapshot": {
                "skills": [
                    {
                        "id": f"s{i}",
                        "kind": "hook",
                        "hook": "clipped_adamw_step",
                        "implementation": code,
                        "validation": validation,
                    }
                    for i, validation in enumerate(validations)
                ]
            }
        }
        stage.state = {"batch": 1, "seq": 512}
        stage.model_size = "1.7B"
        stage.anchor = {"id": "a", "recipe": {"hypothesis": "h", "claim": "c", "hooks": {}}}
        return stage

    def test_the_controller_reuses_adapts_or_explores(self):
        here = {"model": "1.7B", "batch": 1, "seq": 512, "speedup": 1.1}
        elsewhere = {"model": "1.7B", "batch": 2, "seq": 512, "speedup": 1.1}
        stage = self.strategy_stage([{"verified_uses": [here]}])
        self.assertEqual(stage.choose_strategy("extension", [])[0], "reuse")
        # Nothing recorded as effective here: offer the code as a reference instead.
        self.assertEqual(
            self.strategy_stage([{"verified_uses": [elsewhere]}]).choose_strategy("extension", [])[0], "adapt"
        )
        # A skill with a negative record on this workload is not offered in any form.
        negative = self.strategy_stage([{"negative_outcomes": [dict(here, no_gain=True)]}])
        self.assertEqual(negative.choose_strategy("extension", [])[0], "explore")
        self.assertEqual(self.strategy_stage([]).choose_strategy("extension", [])[0], "explore")
        # Already part of the lineage: nothing left to reuse.
        code = stage.info["experience_snapshot"]["skills"][0]["implementation"]
        # Recipe hooks are stored in the contract's canonical form.
        done = [{"recipe": {"hypothesis": "h", "claim": "c", "hooks": {"clipped_adamw_step": code.strip()}}}]
        self.assertEqual(stage.choose_strategy("extension", done)[0], "adapt")
        # The independent arm never benefits from reuse.
        self.assertEqual(stage.choose_strategy("independent", [])[0], "explore")

    def test_every_strategy_the_controller_can_choose_has_a_valid_experience_mode(self):
        from experiment.experience import EXPERIENCE_MODES
        from stages import Stage

        for strategy in ("reuse", "adapt", "explore"):
            self.assertIn(strategy, {"reuse", *Stage.EXPERIENCE_FOR})
        for mode in Stage.EXPERIENCE_FOR.values():
            self.assertIn(mode, EXPERIENCE_MODES)

    def test_a_reused_skill_is_submitted_as_a_candidate_without_a_model_call(self):
        here = {"model": "1.7B", "batch": 1, "seq": 512, "speedup": 1.1}
        stage = self.strategy_stage([{"verified_uses": [here]}])
        stage.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        skill = stage.choose_strategy("extension", [])[1]
        os.environ["T01_IMPL"] = "3"
        self.addCleanup(os.environ.pop, "T01_IMPL")
        message = stage.reuse_proposal("n01", skill)
        self.assertEqual(message["api_tokens"], 0)
        self.assertEqual(message["proposal"]["reused_skill"], "s0")
        self.assertEqual(
            message["proposal"]["recipe"]["hooks"]["clipped_adamw_step"].strip(),
            skill["implementation"].strip(),
        )


class LibrarySnapshotTests(unittest.TestCase):
    """S0 and S+ differ only in the implementations added since the four-arm experiment."""

    def test_the_two_libraries_share_everything_except_the_added_implementations(self):
        import build_snapshots

        old = build_snapshots.s0_hashes()
        s0 = json.loads((build_snapshots.OUT / "S0" / "experience-snapshot.json").read_text())
        splus = json.loads((build_snapshots.OUT / "S+" / "experience-snapshot.json").read_text())
        self.assertEqual(s0["lessons"], splus["lessons"])
        shared = {build_snapshots.implementation_hash(s) for s in s0["skills"]}
        self.assertTrue(shared <= old)
        added = [s for s in splus["skills"] if build_snapshots.implementation_hash(s) not in old]
        self.assertTrue(added, "S+ must hold what S0 lacks, or the comparison is empty")
        # One card per implementation.
        hashes = [build_snapshots.implementation_hash(s) for s in splus["skills"]]
        self.assertEqual(len(hashes), len(set(hashes)))
        # Shared skills are word for word the same, and nothing of S+ leaks into S0.
        for skill in s0["skills"]:
            twin = next(s for s in splus["skills"] if s["id"] == skill["id"])
            self.assertEqual(skill, twin)
        text = json.dumps(s0, ensure_ascii=False)
        for skill in added:
            self.assertNotIn(skill["implementation"].strip()[:200], text)
            self.assertNotIn(skill["id"], text)
        self.assertTrue({r["id"] for r in s0["reflections"]} <= {r["id"] for r in splus["reflections"]})


class RootMigrationTests(unittest.TestCase):
    """A hook stage can extend a root experiment whose plans are in the T01 form."""

    def test_a_t01_plan_becomes_the_equivalent_t02_plan(self):
        import stages as module

        t01 = {
            "activation_checkpoint": "selective",
            "optimizer": "fused",
            "ce": "F.cross_entropy(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction='sum', ignore_index=-100)",
        }
        self.addCleanup(os.environ.pop, "T01_IMPL", None)
        for mode in ("2", "3"):
            os.environ["T01_IMPL"] = mode
            plan = module.Stage._migrate_plan(t01)
            self.assertEqual(plan["optimizer_impl"], "fused")
            self.assertEqual(plan["activation_checkpoint"], "selective")
            self.assertNotIn("optimizer", plan)
            self.assertIn("grad_reduce_impl", plan)


class TransferToolTests(unittest.TestCase):
    """The direct-transfer tool records where it is told to, and adopts only same-task bounds."""

    def test_records_go_to_the_requested_file_and_bounds_do_not_cross_workloads(self):
        import transfer_check

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        out = folder / "mine.json"
        transfer_check.record({"skill": "a", "workload": {"model": "1.7B", "batch": 1, "seq": 1024}}, out)
        transfer_check.record({"skill": "b", "workload": {"model": "1.7B", "batch": 1, "seq": 1024}}, out)
        transfer_check.record({"skill": "a", "workload": {"model": "1.7B", "batch": 1, "seq": 1024}}, out)
        self.assertEqual(
            [(e["skill"], e["workload_key"]) for e in json.loads(out.read_text())],
            [("b", "1x1024"), ("a", "1x1024")],
        )
        self.assertIsNone(transfer_check.adopted_calibration(None, "1x1024"))
        stage = folder / "t01-stage-x"
        stage.mkdir()
        (stage / "campaign.json").write_text(
            json.dumps(
                {
                    "batch": 1,
                    "seq": 512,
                    "stage": {
                        "tolerance_profile": {
                            "members": ["fused"],
                            "bounds": {},
                            "optimizer_baseline_ulp": {},
                        }
                    },
                }
            )
        )
        with self.assertRaises(SystemExit):
            transfer_check.adopted_calibration(str(stage), "1x1024")


class ToleranceAdoptionTests(unittest.TestCase):
    """Two stages of one compared pair judge candidates by one calibration."""

    def test_a_stage_adopts_the_calibration_of_another_stage_of_the_same_task(self):
        import stages as module

        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        profile = {"bounds": {"late_loss_rel_max_6": 0.05}, "members": ["fused"], "measured": {}}
        (folder / "campaign.json").write_text(
            json.dumps(
                {"model_size": "1.7B", "batch": 1, "seq": 1024, "stage": {"tolerance_profile": profile}}
            )
        )
        task = {"model_size": "1.7B", "batch": 1, "seq": 1024}
        adopted = module.adopt_tolerance(str(folder), task)
        self.assertEqual(adopted["bounds"], profile["bounds"])
        self.assertEqual(adopted["adopted_from"], folder.name)
        adopted["bounds"]["late_loss_rel_max_6"] = 99
        self.assertEqual(profile["bounds"]["late_loss_rel_max_6"], 0.05)  # a copy
        self.assertIsNone(module.adopt_tolerance(None, task))
        for other in ({**task, "seq": 512}, {**task, "batch": 2}, {**task, "model_size": "0.6B"}):
            with self.assertRaises(ValueError):
                module.adopt_tolerance(str(folder), other)
        (folder / "campaign.json").write_text(json.dumps({**task, "stage": {}}))
        with self.assertRaises(ValueError):
            module.adopt_tolerance(str(folder), task)


class ReviewFlowTests(unittest.TestCase):
    """The controller's promotion flow: the program's checks, then the reviewer."""

    def stage(self, cache=None, replies=None, operator=None):
        from stages import Stage

        stage = object.__new__(Stage)
        stage.impl_v3 = True
        stage.model_size = "1.7B"
        stage.state = {"batch": 1, "seq": 512}
        stage.anchor_base_plan = {"activation_checkpoint": "none"}
        stage.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        stage.info = {"experience_snapshot": {"skills": []}}
        stage.asked = []
        stage.operator_results = list(operator or [])
        replies = list(replies or [])

        def ask(packet):
            stage.asked.append(packet)
            return replies.pop(0)

        def operator_check(identifier, recipe, hook):
            # Unlisted results pass: the tests that care list what the check returned.
            return stage.operator_results.pop(0) if stage.operator_results else {"within_bounds": True}

        stage.ask_review = ask
        stage.operator_check = operator_check
        import stages as module

        self.addCleanup(setattr, module, "RUNS", module.RUNS)
        module.RUNS = stage.path
        (stage.path / ".review-cache.json").write_text(json.dumps(cache or {}))
        code = "def clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef):\n    assert clip_coef > 0.0\n"
        row = {
            "id": "n01",
            "recipe": {"hypothesis": "h", "claim": "c", "hooks": {"clipped_adamw_step": code.strip()}},
            "diff": "",
        }
        outcome = {
            "holdout": True,
            "resume": True,
            "optimizer_replay": {"weight": 0.5},
            "pairs": [{"steady": 1.1}] * 4,
            "aggregate": {"steady": 1.1},
        }
        return stage, row, outcome

    def accept(self):
        return {"verdict": "accept", "criteria": {}, "notes": ""}

    def test_a_failed_or_missing_operator_check_cannot_be_overruled_by_the_reviewer(self):
        # The check runs for every optimizer kernel before any review; a reviewer
        # that would have accepted is never asked.
        for operator, blocked in (
            ({"within_bounds": False}, "operator_level_check"),
            ({"error": "did not run"}, "operator_level_check did not run"),
        ):
            stage, row, outcome = self.stage(replies=[self.accept()], operator=[operator])
            review, reason = stage.review_candidate(row, outcome)
            self.assertEqual((review["verdict"], reason), ("needs_evidence", blocked))
            self.assertEqual(stage.asked, [])
            self.assertEqual(review["api_tokens"], 0)
            self.assertEqual(json.loads((stage.path / ".review-cache.json").read_text()), {})

    def test_the_operator_check_is_in_the_evidence_the_reviewer_receives(self):
        stage, row, outcome = self.stage(replies=[self.accept()], operator=[{"within_bounds": True}])
        review, reason = stage.review_candidate(row, outcome)
        self.assertEqual((review["verdict"], reason), ("accept", None))
        self.assertEqual(stage.asked[0]["numerical"]["operator_level_check"], {"within_bounds": True})
        # A request for evidence adds no second review: every measurable check was
        # already in front of the reviewer. The candidate stays unpromoted.
        stage, row, outcome = self.stage(
            replies=[{"verdict": "needs_evidence", "criteria": {}, "notes": ""}],
            operator=[{"within_bounds": True}],
        )
        review, reason = stage.review_candidate(row, outcome)
        self.assertEqual((review["verdict"], reason), ("needs_evidence", None))
        self.assertEqual(len(stage.asked), 1)

    def test_a_rejection_is_overturned_only_when_every_objection_is_resolved(self):
        first = {
            "verdict": "reject",
            "criteria": {"performance_boundary": {"result": "fail", "code": "assert clip_coef > 0.0"}},
            "notes": "slow host work",
        }
        unresolved = {
            **self.accept(),
            "resolutions": {
                "performance_boundary": {
                    "resolved": False,
                    "reason": "cannot rule it out",
                    "code": "assert clip_coef > 0.0",
                }
            },
        }
        stage, row, outcome = self.stage(replies=[first, unresolved])
        review, reason = stage.review_candidate(row, outcome)
        self.assertEqual(review["verdict"], "reject")
        self.assertEqual(review["second_review"], "accept")
        self.assertEqual(review["second_review_resolved"], [])
        self.assertEqual(stage.asked[1]["objections"], first["criteria"])
        resolved = {
            **self.accept(),
            "resolutions": {
                "performance_boundary": {
                    "resolved": True,
                    "reason": "built inside the hook, which runs inside the timed window",
                    "code": "assert clip_coef > 0.0",
                }
            },
        }
        stage, row, outcome = self.stage(replies=[first, resolved])
        review, reason = stage.review_candidate(row, outcome)
        self.assertEqual((review["verdict"], review.get("split_decision")), ("accept", True))
        self.assertEqual(review["first_review"]["objections"], first["criteria"])

    def test_an_acceptance_is_reused_only_in_an_identical_state_of_checks(self):
        stage, row, outcome = self.stage(replies=[self.accept()])
        review, reason = stage.review_candidate(row, outcome)
        cache = json.loads((stage.path / ".review-cache.json").read_text())
        self.assertEqual(len(cache), 1)
        # Same code, plan, task and checks: no second review.
        stage, row, outcome = self.stage(cache=cache, replies=[self.accept()])
        review, reason = stage.review_candidate(row, outcome)
        self.assertTrue(review["reused_from"])
        self.assertEqual(stage.asked, [])
        # A missing measured check is a different state and is not covered.
        stage, row, outcome = self.stage(cache=cache, replies=[self.accept()])
        outcome["holdout"] = False
        review, reason = stage.review_candidate(row, outcome)
        self.assertFalse(review.get("reused_from"))
        self.assertEqual(len(stage.asked), 1)

    def test_ordinary_stages_do_not_map_a_strategy(self):
        from stages import Stage

        class Stop(Exception):
            pass

        for experience, strategy, expected in (
            (None, None, {}),
            ("code", None, {}),
            ("adaptive", "adapt", {"mode": "code"}),
            ("adaptive", "explore", {"mode": "text"}),
        ):
            stage = object.__new__(Stage)
            stage.impl_v3 = True
            stage.info = {
                "arms": {"extension": []},
                "start_round": 0,
                "experience": experience,
                "api_failures": 0,
            }
            stage.state = {"nodes": [], "noise": 0.02}
            stage.anchor = {"id": "a"}
            stage.path = Path(self.enterContext(tempfile.TemporaryDirectory()))
            stage.model_size = "1.7B"
            stage.publish = lambda *args, **kwargs: None
            stage.spent, stage.limit = (lambda *args: 0), (lambda *args: 100)
            seen = {}

            def propose(arm, number, identifier, mode=None):
                seen["mode"] = mode
                raise Stop()

            stage.propose_stage = propose
            stage.choose_strategy = lambda arm, history: (strategy, None)
            with self.assertRaises(Stop):
                stage.explore_stage("extension", 1)
            self.assertEqual({"mode": seen["mode"]} if seen["mode"] else {}, expected)


if __name__ == "__main__":
    unittest.main()
