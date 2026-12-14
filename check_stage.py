"""Verify a finished continuation against its immutable parent and raw trial timings."""

import argparse
import hashlib
import json
import os
from pathlib import Path

from evolve import ROOT, read, scores, sha, write
from experiment.stage_recipe import stage_identity


def verify_pairs(folder, pairs, expected, bounds=None):
    if len(pairs) != 4 or [pair["order"] for pair in pairs] != ["BC", "CB", "BC", "CB"]:
        raise ValueError("Expected four alternating pairs")
    measured = []
    for pair in pairs:
        b, c = [
            read((folder / pair[key]).with_name("time-accepted.json")) for key in ("b_artifact", "c_artifact")
        ]
        for run in (b, c):
            if not 0 < run["steady_seconds"] < run["e2e_seconds"]:
                raise ValueError("Invalid timing window")
        # Same calibrated tolerance as the audit: an exact match would reject every
        # correct custom kernel whose timing runs legitimately drift from baseline.
        from experiment import numerics

        numerics.compare_trajectory(b, c, bounds)
        measured.append(
            {"steady": b["steady_seconds"] / c["steady_seconds"], "e2e": b["e2e_seconds"] / c["e2e_seconds"]}
        )
    if scores(measured)["score"] != expected:
        raise ValueError("Published speedup cannot be reconstructed")


def verify_stage(folder):
    s = read(folder / "campaign.json")
    stage = s["stage"]
    # Each stage is audited under the contract it was measured with, never the
    # ambient environment, so archived T01 stages keep verifying after T02 ships.
    saved_impl = os.environ.pop("T01_IMPL", None)
    mode = {"T02": "2", "T03": "3"}.get(stage.get("contract"))
    if mode:
        os.environ["T01_IMPL"] = mode
    # And under the exact contract *version*: if the live contract has since changed
    # (e.g. an option was withdrawn after measurement), validate with the stage's
    # own frozen, hash-checked copy so archived results keep verifying as measured.
    contract = None
    try:
        if mode:
            contract = _contract_for(folder, stage.get("contract"))
        return _verify_stage(folder, s, stage, contract)
    finally:
        os.environ.pop("T01_IMPL", None)
        if saved_impl is not None:
            os.environ["T01_IMPL"] = saved_impl


def _contract_for(folder, kind):
    """The live contract module, or the stage's frozen copy if the live one has changed."""
    import importlib.util

    name = "impl_contract.py" if kind == "T02" else "hooks_contract.py"
    live = ROOT / "experiment" / name
    frozen = folder / "code" / name
    if not frozen.is_file() or sha(frozen) == sha(live):
        return __import__(f"experiment.{name[:-3]}", fromlist=[name])
    spec = importlib.util.spec_from_file_location(f"{name[:-3]}_frozen", frozen)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _v6(stage):
    """True for stages run under T03 contract v6 or later (richer hook context)."""
    version = str(stage.get("contract_version", ""))
    tail = version.rsplit("-v", 1)[-1]
    return version.startswith("T03-") and tail.isdigit() and int(tail) >= 6


def _v8(stage):
    """True for stages run under T03 contract v8 or later (parent implementations are
    passed to the model and children inherit the parent's other hooks)."""
    version = str(stage.get("contract_version", ""))
    tail = version.rsplit("-v", 1)[-1]
    return version.startswith("T03-") and tail.isdigit() and int(tail) >= 8


def _cid(contract, recipe):
    """Identity under the given contract (T01 recipes have no T02 contract)."""
    if contract is None:
        return stage_identity(recipe)
    return contract.identity(recipe)


def _verify_stage(folder, s, stage, contract=None):
    source = ROOT / "runs" / stage["source"]
    prior = read(source / "campaign.json")
    # Integrity is about the *measured data*: the parent's campaign.json must be
    # byte-identical. Its report.html is a derived rendering of that data and is
    # re-generated whenever the dashboard template changes, so it is recorded as
    # provenance rather than enforced; the campaign hash already pins the content.
    if sha(source / "campaign.json") != stage["source_sha256"]:
        raise ValueError("Previous stage snapshot no longer matches")
    if sha(folder / "controller.py") != s["controller_sha256"] or any(
        sha(folder / "code" / name) != digest for name, digest in s["code_sha256"].items()
    ):
        raise ValueError("Stage worker or proposer changed")
    old = prior["nodes"]
    if len(old) != stage["start_round"] + 1:
        raise ValueError("Previous node count changed")
    for a, b in zip(old, s["nodes"]):
        # A T02 stage lifts inherited T01 recipes into the plan schema (optimizer ->
        # optimizer_impl, same semantics). Accept exactly that migration and nothing
        # else: compare the parent's recipe after applying the same mapping.
        expected = dict(a)
        if stage.get("contract") in ("T02", "T03") and isinstance(a.get("recipe"), dict):
            # A stage lifts an inherited T01 recipe into the plan schema (optimizer
            # -> optimizer_impl, the contract's defaults filled in; inherited nodes
            # are never re-measured). A recipe the T02 contract cannot express
            # (a rejected for-loop optimizer, say) stays exactly as recorded.
            # Accept the recipe as recorded or as lifted, and nothing else.
            lifted = dict(a["recipe"])
            if "optimizer" in lifted:
                lifted["optimizer_impl"] = lifted.pop("optimizer")
            if "optimizer_impl" in lifted:
                defaults = stage.get("plan_defaults")
                if defaults is None:
                    from experiment.impl_contract import DEFAULTS

                    defaults = dict(DEFAULTS)
                lifted = {**defaults, **lifted}
            if isinstance(b.get("recipe"), dict) and b["recipe"] in (a["recipe"], lifted):
                expected["recipe"] = b["recipe"]
        extra = set(b) - set(expected)
        if extra and extra != {"origin"}:
            raise ValueError(f"Inherited node {a['id']} gained unexpected fields {sorted(extra)}")
        if "origin" in extra and b["origin"] != stage["source"]:
            raise ValueError(f"Inherited node {a['id']} has a wrong origin")
        if any(b.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Modified inherited node {a['id']}")
    if read(source / "best/identity.json")["node"] != stage["anchor"]:
        raise ValueError("Wrong continuation anchor")
    trace = next((folder / "trials/profile-incumbent").rglob("*trace.json"))
    if sha(trace) != stage["profile"]["trace_sha256"]:
        raise ValueError("Independent trace digest mismatch")
    ledger = read(folder / "gpu-ledger.json")
    if any(j["status"] == "started" for j in ledger.values()):
        raise ValueError("Unfinished GPU reservations")
    profile = stage.get("tolerance_profile")
    if profile and profile.get("adopted_from"):
        # Bounds adopted from another stage of the same task (T03_TOLERANCE_FROM):
        # they must be exactly that stage's, and that stage's own calibration runs
        # were verified with it.
        origin = folder.parent / profile["adopted_from"]
        other = read(origin / "campaign.json")
        if any(other.get(key) != s.get(key) for key in ("model_size", "batch", "seq")):
            raise ValueError("Adopted calibration comes from another task")
        if {k: v for k, v in profile.items() if k != "adopted_from"} != other["stage"].get(
            "tolerance_profile"
        ):
            raise ValueError("Adopted calibration differs from the stage it came from")
        if any(stage["tolerance"].get(key) != value for key, value in profile["bounds"].items()):
            raise ValueError("Published tolerance differs from the adopted bounds")
    elif profile and profile.get("members"):
        # The bounds must be the ones measured on this task and frozen before the
        # search, recomputed here from the calibration runs: twice the largest drift
        # between the recorded members, and the replay budget from their own audits.
        from experiment import numerics

        from verify import adamw_replay as replay

        folder_runs = {}
        for member in profile["members"]:
            accepted = {}
            for mode in ("audit", "time"):
                path = folder / "trials" / f"calibration-{member}" / f"{mode}-accepted.json"
                if not path.is_file():
                    raise ValueError(f"Calibration run {member}/{mode} is missing")
                accepted[mode] = read(path)
            folder_runs[member] = accepted
        runs = {member: run["time"] for member, run in folder_runs.items()}
        if numerics.measure_envelope(runs) != profile["measured"]:
            raise ValueError("Recorded calibration does not match its runs")
        if numerics.bounds_from_measured(profile["measured"]) != profile["bounds"]:
            raise ValueError("Numerical bounds were not derived from the recorded calibration")
        baseline = {
            quantity: max(replay(run["audit"])["max_ulp"][quantity] for run in folder_runs.values())
            for quantity in ("weight", "first_moment", "second_moment")
        }
        if baseline != profile.get("optimizer_baseline_ulp"):
            raise ValueError("Optimizer replay budget was not derived from the recorded calibration")
        if any(stage["tolerance"].get(key) != value for key, value in profile["bounds"].items()):
            raise ValueError("Published tolerance differs from the frozen bounds")
    first = stage["start_round"] + 1
    extra = stage["arms"]["extension"]
    if [r["id"] for r in extra] != [f"n{i:02d}" for i in range(first, first + len(extra))]:
        raise ValueError("Non-contiguous continuation IDs")
    models = set()
    prompts = 0
    debug = []
    total_pairs = 0
    for arm, rows in stage["arms"].items():
        anchor_hash = read(source / "best/identity.json")["recipe_sha256"]
        seen = {anchor_hash}
        if arm == "extension":
            seen.update(n["hash"] for n in old if n.get("hash"))
        for r in rows:
            msg = read(folder / f"proposal-{r['id']}.json")
            if msg["proposal"] is None and not msg["context"]:
                # A wasted round (model/API turn produced no valid proposal): nothing
                # was sent to the GPU, so there is no prompt or recipe to audit.
                if r.get("scout") is not None or r.get("recipe"):
                    raise ValueError(f"Wasted round {r['id']} unexpectedly has a result")
                continue
            if (msg.get("context") or {}).get("strategy") == "reuse":
                # A proposal the controller made by reusing a skill: no prompt was
                # sent. The code must be the frozen snapshot's, verbatim, on top of the
                # anchor, and nothing may have been charged to the model.
                skill = next(
                    (
                        item
                        for item in (stage.get("experience_snapshot") or {}).get("skills") or []
                        if item["id"] == msg["proposal"].get("reused_skill")
                    ),
                    None,
                )
                from experiment.experience import canonical_hook

                hooks = msg["proposal"]["recipe"].get("hooks") or {}
                if (
                    not skill
                    or msg["api_tokens"]
                    or msg["messages"]
                    or skill["hook"] not in hooks
                    or hooks[skill["hook"]] != canonical_hook(skill["hook"], skill["implementation"])
                    or r.get("strategy") != "reuse"
                    or r["operation"] != "Reuse"
                ):
                    raise ValueError(
                        f"{r['id']}: a reused skill must be the snapshot's code, submitted without a model call"
                    )
                seen.add(_cid(contract, msg["proposal"]["recipe"]))
                continue
            encoded = json.dumps(msg["messages"], ensure_ascii=False).encode()
            ctx = msg["context"]
            if (
                hashlib.sha256(encoded).hexdigest() != msg["prompt_sha256"]
                or len(encoded) != msg["prompt_bytes"]
            ):
                raise ValueError("Prompt log mismatch")
            if not set(ctx) <= {
                "operation",
                "parent",
                "second_parent",
                "fields_that_differ",
                "profile_of_start",
                "reference_id",
                "two_scout_comparisons_not_verified",
                "one_failure",
                "history",  # T03: compact summary rows only
                "directions",  # T03 v6+: per-hook attempt / outcome tally
                "parent_implementation",  # T03 v8+: the parent's base plan + hook sources
                "second_parent_implementation",  # T03 v8+ crossovers
                "experience",  # T03 v9+ stages run with T03_EXPERIENCE=1
            }:
                raise ValueError("Unexpected prompt context")
            if "history" in ctx:
                # T03 history must never carry hook source or claims (score/context
                # leakage into the prompt); only the compact summary fields.
                # v6 added each attempt's own `hypothesis` (the model's earlier
                # reasoning, so it can avoid repeating it). No hook source, claim or
                # post-search verdict may ever travel in a history row.
                fields = {"id", "hooks", "scout", "feedback"}
                if _v6(stage):
                    fields.add("hypothesis")
                if _v8(stage):
                    # What the attempt itself changed, and what its score is relative to.
                    fields |= {"changed_hooks", "reference"}
                for h in ctx["history"]:
                    if set(h) - fields:
                        raise ValueError("T03 history rows carry unexpected fields")
            if r["operation"] == "Crossover":
                # Rejected / duplicate Crossover turns carry no merged plan; the
                # inheritance rule applies only once a merged plan exists.
                if r.get("recipe") and "hooks" in r["recipe"]:
                    # Hooks merge whole: a child takes each differing hook from one parent.
                    a = ctx["parent_implementation"]["hooks"]
                    b = ctx["second_parent_implementation"]["hooks"]
                    differing = sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))
                    from_a = [k for k in differing if r["recipe"]["hooks"].get(k) == a.get(k)]
                    from_b = [k for k in differing if r["recipe"]["hooks"].get(k) == b.get(k)]
                    if len(differing) < 2 or not from_a or not from_b:
                        raise ValueError("Crossover did not merge two distinct parents")
                elif r.get("recipe"):
                    a, b, merged = ctx["parent"]["recipe"], ctx["second_parent"]["recipe"], r["recipe"]
                    from_a = any(a.get(k) != b.get(k) and merged.get(k) == a.get(k) for k in a)
                    from_b = any(a.get(k) != b.get(k) and merged.get(k) == b.get(k) for k in b)
                    if (
                        ctx["parent"]["id"] == ctx["second_parent"]["id"]
                        or not from_a
                        or not from_b
                        or _cid(contract, r["recipe"]) in (_cid(contract, a), _cid(contract, b))
                    ):
                        raise ValueError("Crossover did not merge two distinct parents")
            # T02 keeps prompts bounded by forbidding a history block; T03 allows
            # one but caps it at compact summary rows (bounded by the adapter).
            too_long = len(ctx.get("two_scout_comparisons_not_verified", [])) > 2
            if "history" in ctx:
                too_long = too_long or stage.get("contract") != "T03" or len(ctx["history"]) > 12
            if "directions" in ctx and not _v6(stage):
                raise ValueError("Unexpected prompt context")
            for key in ("parent_implementation", "second_parent_implementation"):
                if key in ctx and not _v8(stage):
                    raise ValueError("Unexpected prompt context")
            if "experience" in ctx:
                from experiment.experience import load_lessons

                if not stage.get("experience"):
                    raise ValueError("Unexpected prompt context")
                # The lessons shown must be the repository's own, and every node the
                # record cites must exist in this experiment with the reported result.
                if ctx["experience"].get("lessons") != load_lessons():
                    raise ValueError("Experience lessons differ from the repository's")
                from experiment.experience import canonical_hook, load_reflections, load_skills

                snapshot = stage.get("experience_snapshot")
                if snapshot:
                    # Stages with a frozen snapshot: every proposal must have seen
                    # exactly that snapshot, whatever the repository holds now.
                    shown = ctx["experience"]
                    if (
                        shown.get("lessons") != snapshot["lessons"]
                        or shown.get("reflections") != snapshot["reflections"]
                    ):
                        raise ValueError(
                            "Experience shown to the model differs from the stage's frozen snapshot"
                        )
                    if (shown.get("skills") or []) != snapshot["skills"] and any(
                        {k: v for k, v in skill.items() if k != "applicability"} != saved
                        for skill, saved in zip(shown.get("skills") or [], snapshot["skills"])
                    ):
                        raise ValueError("Skills shown to the model differ from the stage's frozen snapshot")
                else:
                    # Earlier stages: everything shown must be a stored note, unchanged.
                    stored = {note["id"]: note for note in load_reflections()}
                    for note in ctx["experience"].get("reflections") or []:
                        known = stored.get(note.get("id"))
                        if known is None or any(
                            note.get(key) != known.get(key) for key in ("insight", "strategy", "facts_used")
                        ):
                            raise ValueError("A reflection shown to the model differs from the repository's")
                mode = stage.get("experience")
                if mode == "adaptive":
                    # The controller chooses per round; the model is offered code or
                    # text only, never the right to reuse (the controller does that).
                    if ctx["experience"].get("mode") not in ("text", "code"):
                        raise ValueError("Unexpected experience mode in an adaptive stage")
                    mode = ctx["experience"].get("mode")
                if isinstance(mode, str) and stage.get("experience") != "adaptive":
                    # (The first experience stage predates modes and recorded `True`.)
                    if ctx["experience"].get("mode") != mode:
                        raise ValueError("Experience mode differs from the stage record")
                shown = ctx["experience"].get("skills") or []
                if bool(shown) != (mode in ("code", "skills")):
                    raise ValueError("Unexpected skills in the prompt context")
                # Code shown as experience must be the repository's skill code, verbatim.
                # Matched by code, not by id: library ids were renamed once (two different
                # implementations had been given the same id), and what the model saw
                # is the code. Stages with a frozen snapshot were checked against it above.
                repository = {
                    (
                        canonical_hook(item["hook"], item["implementation"])
                        if item.get("hook")
                        else item["implementation"]
                    )
                    for item in load_skills()
                }
                if any(skill["implementation"] not in repository for skill in shown):
                    raise ValueError("Skill code shown to the model differs from the repository's")
                by_id = {n["id"]: n for n in s["nodes"]}
                for entry in ctx["experience"].get("record", {}).get("verified_improvements", []):
                    node = by_id.get(entry["node"])
                    if not node or not node.get("formal") or node["status"] != "verified":
                        raise ValueError("Experience cites a node that is not a verified improvement")
                    if entry["speedup"] != round(node["formal"]["score"], 4):
                        raise ValueError("Experience misreports a verified speedup")
            if "parent_implementation" in ctx:
                # The implementation shown to the model must be exactly the parent
                # node's: its recorded hooks, not some other or edited source.
                shown = ctx["parent_implementation"]
                node = next((n for n in s["nodes"] if n["id"] == shown.get("id")), None)
                # The hook-free anchor is the stored T02 plan with an empty hook set.
                if node is None or (shown.get("hooks") or {}) != (
                    (node.get("recipe") or {}).get("hooks") or {}
                ):
                    raise ValueError("Parent implementation shown to the model differs from the record")
                if shown.get("base_plan") != stage.get("anchor_base_plan"):
                    raise ValueError("Parent base plan shown to the model differs from the record")
            if "second_parent_implementation" in ctx:
                shown = ctx["second_parent_implementation"]
                node = next((n for n in s["nodes"] if n["id"] == shown.get("id")), None)
                if node is None or (shown.get("hooks") or {}) != (
                    (node.get("recipe") or {}).get("hooks") or {}
                ):
                    raise ValueError("Second parent implementation differs from the record")
            if too_long:
                raise ValueError("Unbounded model prompt")
            if arm == "independent":
                # The invariant: an independent proposal sees no search history and
                # always starts from the anchor. T02 expresses this as an exact key
                # set; T03 may carry an (empty) history key, so check the invariant.
                leaked = (
                    ctx.get("history")
                    or ctx.get("two_scout_comparisons_not_verified")
                    or ctx.get("one_failure")
                    or ctx.get("second_parent")
                )
                allowed = {"operation", "parent", "profile_of_start", "reference_id", "history"}
                if _v6(stage):
                    allowed.add("directions")
                if _v8(stage):
                    # The anchor's own implementation is the starting point, not history.
                    allowed.add("parent_implementation")
                if stage.get("experience"):
                    # The experience base is part of the research capability under test,
                    # not this stage's search history; the independent arm gets it too.
                    allowed.add("experience")
                if leaked or set(ctx) - allowed or r["parent"] != stage["anchor"]:
                    raise ValueError("Independent proposal received extra context")
            # T02 records parent inside context; T03 records it on the envelope.
            ctx_parent = (ctx.get("parent") or {}).get("id") or msg.get("parent")
            if ctx_parent != r["parent"] or r["reference"] != stage["anchor"]:
                raise ValueError("Incorrect parent or benchmark reference")
            if r.get("reused_skill"):
                # A reused skill must be the repository's code, submitted unchanged.
                from experiment.experience import canonical_hook, load_skills

                # The record cites the id the library had at the time; the library may
                # since have renamed it, so accept the current id or the former name,
                # and in either case require the row's hook code to be that skill's code.
                name = r["reused_skill"]
                candidates = [
                    item
                    for item in load_skills()
                    if item["id"] == name or item.get("recorded_in_archived_stages_as") == name
                ]
                if not any(
                    item.get("hook")
                    and r.get("recipe", {}).get("hooks", {}).get(item["hook"])
                    == canonical_hook(item["hook"], item["implementation"])
                    for item in candidates
                ):
                    raise ValueError(f"{r['id']}: reused skill differs from the repository's implementation")
            if r.get("recipe") and "hooks" in r["recipe"] and r.get("changed_hooks") is not None:
                # A child keeps every parent hook it did not declare as changed.
                parent = next((n for n in s["nodes"] if n["id"] == r["parent"]), None)
                if parent is None:
                    raise ValueError(f"{r['id']}: unknown parent {r['parent']}")
                for name, text in ((parent.get("recipe") or {}).get("hooks") or {}).items():
                    if name not in r["changed_hooks"] and r["recipe"]["hooks"].get(name) != text:
                        raise ValueError(f"{r['id']}: lost or edited inherited hook '{name}'")
            if r.get("recipe"):
                key = _cid(contract, r["recipe"])
                # T02 only: the worker reports the settings it actually installed;
                # they must equal the plan, so a switch silently ignored is caught.
                audit_path = folder / "trials" / (r["id"] + "-audit") / "audit.json"
                if stage.get("contract") == "T03" and audit_path.exists():
                    # T03: every submitted hook must actually have been invoked by the
                    # worker; a hook that never ran is a no-op and must not count.
                    audit = read(audit_path)
                    installed = set((audit.get("effective") or {}).get("hooks", []))
                    if installed != set(r["recipe"]["hooks"]):
                        raise ValueError(f"{r['id']}: installed hooks {sorted(installed)} != planned")
                    calls = audit.get("hook_calls") or {}
                    expected_key = {
                        "loss": "loss_calls",
                        "transfer_batch": "transfer_calls",
                        "on_step_end": "step_calls",
                        "adamw_step": "adamw_calls",
                        "clipped_adamw_step": "adamw_calls",
                    }
                    for h in installed:
                        if calls.get(expected_key[h], 0) == 0:
                            raise ValueError(f"{r['id']}: hook '{h}' was installed but never called")
                elif stage.get("contract") == "T02" and audit_path.exists():
                    effective = read(audit_path)["effective"]
                    for name, value in r["recipe"].items():
                        if name == "ce":
                            if effective["ce"] != (
                                "custom" if value != stage["plan_defaults"]["ce"] else "reference"
                            ):
                                raise ValueError(f"{r['id']}: ce was not installed as planned")
                        elif name == "blas_backend" and value == "default":
                            # "default" means "leave PyTorch's current backend alone";
                            # the worker reports whatever that is (cublas on this image).
                            if effective.get(name) not in ("cublas", "default"):
                                raise ValueError(f"{r['id']}: default BLAS was not left alone")
                        elif effective.get(name) != value:
                            raise ValueError(
                                f"{r['id']}: {name} planned={value!r} but effective={effective.get(name)!r}"
                            )
                duplicate_rejection = (
                    r["status"] == "rejected"
                    and r["scout"] is None
                    and not (folder / "trials" / (r["id"] + "-audit")).exists()
                )
                if key != r["hash"] or (key in seen and r["status"] != "reused" and not duplicate_rejection):
                    raise ValueError("Recipe identity or deduplication error")
                if r["status"] == "reused":
                    pool = (
                        old if arm == "extension" else [next(n for n in old if n["id"] == stage["anchor"])]
                    ) + rows[: rows.index(r)]
                    origin = next((n for n in pool if n["id"] == r.get("reused_from")), None)
                    if (
                        r["operation"] != "Debug"
                        or not origin
                        or origin.get("hash") != key
                        or origin.get("scout") is None
                        or r["scout"] is not None
                        or not r["preflight"]["ok"]
                        or (folder / "trials" / (r["id"] + "-audit")).exists()
                    ):
                        raise ValueError("Incorrectly reused Debug evidence")
                seen.add(key)
                if r["recipe"].get("blas_backend") and not stage["profile"]["allow_blas"]:
                    raise ValueError("Extra switch used without supporting profile")
            review = r.get("source_review")
            if review is not None:
                # Advisory only: the verdict must be well-formed and must never have
                # influenced the score (score is recomputed from the raw pair above).
                from experiment.source_review import CRITERIA

                if set(review.get("criteria", {})) - set(CRITERIA):
                    raise ValueError(f"{r['id']}: review cites an unknown criterion")
                if review.get("verdict") not in ("accept", "reject", "needs_evidence"):
                    raise ValueError(f"{r['id']}: malformed review verdict")
                if review["verdict"] == "accept" and any(
                    c.get("result") != "pass" for c in review["criteria"].values()
                ):
                    raise ValueError(f"{r['id']}: review accepted with a non-pass criterion")
                if review.get("split_decision"):
                    # A rejection overturned by a second review: the first opinion, the
                    # objections it raised and an explicit, code-anchored resolution of
                    # every one of them must be on record, and only a candidate that
                    # passed every measured check may be promoted this way.
                    objections = (review.get("first_review") or {}).get("objections") or {}
                    resolutions = review.get("resolutions") or {}
                    sources = [" ".join(str(value).split()) for value in r["recipe"]["hooks"].values()]
                    anchored = all(
                        isinstance(resolutions.get(name), dict)
                        and resolutions[name].get("resolved") is True
                        and any(
                            len(" ".join(str(resolutions[name].get("code") or "").split())) >= 4
                            and " ".join(str(resolutions[name]["code"]).split()) in source
                            for source in sources
                        )
                        for name in objections
                    )
                    if (
                        not objections
                        or (review.get("first_review") or {}).get("verdict") != "reject"
                        or not anchored
                        or r["status"] != "verified"
                        or not r.get("holdout")
                        or not r.get("resume")
                    ):
                        raise ValueError(
                            f"{r['id']}: a split review promoted a candidate without resolving every objection"
                        )
                if (stage["checks"].get(arm, {}).get(r["id"], {}) or {}).get("promotion_blocked_by") and r[
                    "status"
                ] == "verified":
                    raise ValueError(
                        f"{r['id']}: promoted although a check run by the program blocked promotion"
                    )
                if review["verdict"] == "reject" and r["status"] == "verified":
                    raise ValueError(
                        f"{r['id']}: a reviewer-rejected candidate was promoted without human review"
                    )
            if (
                r.get("preflight", {}).get("ok") is False
                and (folder / "trials" / (r["id"] + "-audit")).exists()
            ):
                raise ValueError("CPU-rejected submission consumed a GPU audit")
            if r["operation"] == "Debug":
                debug.append({"arm": arm, "parent": r["parent"], "child": r["id"], "feedback": r["feedback"]})
            models.add(msg["model"])
            prompts += 1
        repairs = [r["parent"] for r in rows if r["operation"] == "Debug"]
        if len(set(repairs)) != len(repairs):
            raise ValueError("Repeated Debug for the same parent")
        for bucket, budget in stage["budgets"][arm].items():
            actual = sum(j["seconds"] for j in ledger.values() if j["arm"] == arm and j["bucket"] == bucket)
            if round(actual, 2) != budget["used"]:
                raise ValueError("GPU accounting mismatch")
        for node, check in stage["checks"].get(arm, {}).items():
            if "pairs" in check:
                verify_pairs(
                    folder,
                    check["pairs"],
                    check["aggregate"]["score"],
                    stage.get("tolerance_profile", {}).get("bounds"),
                )
                total_pairs += 4
            if check["verified"] and (
                not check.get("holdout")
                or not check.get("resume")
                or check["aggregate"]["score"] <= 1 + s["noise"]
            ):
                raise ValueError(f"Unverified promotion {node}")
    if len(models) != 1:
        raise ValueError("Arms did not use the same external model")
    if [b["limit"] for b in stage["budgets"]["evolution"].values()] != [
        b["limit"] for b in stage["budgets"]["independent"].values()
    ]:
        raise ValueError("Comparison budgets differ")
    direct = stage["control_direct"]
    caps = stage["control_result"]
    common = min(arm["gpu_seconds"] for arm in caps.values())
    if direct["common_gpu_seconds"] != common:
        raise ValueError("Invalid common GPU time cutoff")
    for arm in ("evolution", "independent"):
        admitted = [
            (cid, c["aggregate"]["score"])
            for cid, c in stage["checks"].get(arm, {}).items()
            if c["verified"] and c["gpu_seconds_at_decision"] <= common
        ]
        cid, score = max(admitted, key=lambda item: item[1], default=(stage["anchor"], 1.0))
        if (caps[arm]["winner_at_cutoff"], caps[arm]["score_at_cutoff"]) != (cid, score) or direct[
            arm
        ] != cid:
            raise ValueError("Unequal-time selection in control comparison")
    if direct["pairs"]:
        verify_pairs(
            folder, direct["pairs"], direct["score"], stage.get("tolerance_profile", {}).get("bounds")
        )
        total_pairs += 4
    baseline = stage.get("baseline_direct")
    if baseline:
        # The champion against the ORIGINAL configuration. The reference side of
        # every pair must have run on the original plan, never on the lineage's.
        from experiment.impl_contract import BASELINE as ORIGINAL_PLAN

        verify_pairs(
            folder, baseline["pairs"], baseline["score"], stage.get("tolerance_profile", {}).get("bounds")
        )
        champion = next(n for n in s["nodes"] if n["id"] == stage["champion"])
        if baseline["candidate"] != stage["champion"] or "hooks" not in champion["recipe"]:
            raise ValueError("Baseline comparison does not measure the champion")
        for pair in baseline["pairs"]:
            if read((folder / pair["b_artifact"]).with_name("base_plan.json")) != ORIGINAL_PLAN:
                raise ValueError("Baseline comparison did not run against the original plan")
        total_pairs += 4
    # The CE preflight replay exists only for T01/T02 contracts (T03 history is hook
    # code, which the CE test cannot exercise and the controller records as empty).
    wrong = (
        [n["id"] for n in old if n.get("recipe") and not stage["preflight_history"][n["id"]]["ok"]]
        if stage["preflight_history"]
        else []
    )
    if any(n.get("scout") is not None and n["id"] in wrong for n in old):
        raise ValueError("Rejected a previously measured valid candidate")
    return dict(
        parent_sha256=stage["source_sha256"],
        profile_sha256=stage["profile"]["trace_sha256"],
        external_model=next(iter(models)),
        prompt_envelopes=prompts,
        debug_nodes=debug,
        preflight_rejected=wrong,
        independent_pairs_reconstructed=total_pairs,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder.resolve()
    result = verify_stage(folder)
    write(folder / "acceptance.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
