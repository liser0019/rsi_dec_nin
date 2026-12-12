"""Research experience: what the experiment record says worked, did not work, and failed.

Two sources, kept apart because they have different trust properties:

  * ``lessons`` -- human-written, each one tied to the archived stage and node that
    support it. They carry the transferable insight (and the engineering detail that
    the records cannot express in a sentence). Nothing is taken from the model's own
    claims about its proposals.
  * ``record``  -- derived mechanically from the experiment's nodes on every use:
    verified improvements, directions with several numerically valid attempts and no
    gain, and the recurring reasons submissions were rejected.

A speedup in the record is always relative to the anchor of the stage in which it
was measured; entries never compare scores across stages.
"""

import json
import re
from pathlib import Path

LESSONS_FILE = Path(__file__).resolve().parent.parent / "experience" / "lessons.json"
SKILLS_DIR = Path(__file__).resolve().parent.parent / "experience" / "skills"
# How much of the experience base a stage hands to the model: the lessons and the
# record only, also the verified implementations as reference code, or the same plus
# the right to reuse a skill unchanged.
EXPERIENCE_MODES = ("text", "code", "skills")
NOISE = 0.02
MIN_VALID_ATTEMPTS = 3
LIMIT = 6


def load_lessons(path=LESSONS_FILE):
    """The curated lessons, each checked for the fields a reader relies on."""
    lessons = json.loads(Path(path).read_text())
    for lesson in lessons:
        missing = {"id", "applies_when", "insight", "evidence", "origin"} - set(lesson)
        if missing:
            raise ValueError(f"lesson {lesson.get('id')} lacks {sorted(missing)}")
        if not lesson["evidence"]:
            raise ValueError(f"lesson {lesson.get('id')} cites no evidence")
    return lessons


def _changed(node):
    """What a verified implementation changed: its hooks, or its non-default switches."""
    recipe = node.get("recipe") or {}
    if recipe.get("hooks"):
        return _own_hooks(node)
    from experiment.impl_contract import BASELINE

    changed = [k for k in recipe if k in BASELINE and k != "ce" and recipe[k] != BASELINE[k]]
    if recipe.get("ce") and recipe["ce"] != BASELINE["ce"]:
        changed.append("ce")
    return changed


def _own_hooks(node):
    """The hooks a candidate actually worked on; inherited hooks are not research."""
    hooks = list((node.get("recipe") or {}).get("hooks") or {})
    return node.get("changed_hooks") or hooks


def _signature(text):
    return re.sub(r"[0-9]+", "#", (text or "")[:90]).strip()


def build_record(nodes, noise=NOISE):
    """Evidence-backed summary of one experiment's nodes. Deterministic."""
    successes, valid, failures = [], {}, {}
    for node in nodes:
        own = _own_hooks(node)
        if node.get("status") == "verified" and node.get("formal"):
            successes.append(
                {
                    "node": node["id"],
                    "changed": _changed(node),
                    "speedup": round(node["formal"]["score"], 4),
                    "steady": round(node["formal"]["steady"], 4),
                    "measured_against": node.get("reference"),
                    "holdout_and_restart_passed": bool(node.get("holdout") and node.get("resume")),
                }
            )
        elif node.get("scout") is not None:
            for hook in own:
                valid.setdefault(hook, []).append((node["scout"], node["id"]))
        elif own:
            reason = node.get("development_error") or node.get("feedback") or ""
            if reason:
                failures.setdefault(
                    _signature(reason), {"reason": reason[:200], "direction": own, "nodes": []}
                )
                failures[_signature(reason)]["nodes"].append(node["id"])
    no_gain = [
        {
            "direction": hook,
            "numerically_valid_attempts": len(attempts),
            "best_speedup": round(max(score for score, _ in attempts), 4),
            "examples": sorted(node for _, node in attempts)[:3],
        }
        for hook, attempts in valid.items()
        if len(attempts) >= MIN_VALID_ATTEMPTS and max(score for score, _ in attempts) <= 1 + noise
    ]
    rejected = sorted(failures.values(), key=lambda item: -len(item["nodes"]))
    return {
        "verified_improvements": successes[-LIMIT:],
        "directions_without_gain": no_gain[:LIMIT],
        "recurring_rejection_reasons": [
            {**item, "attempts": len(item["nodes"]), "nodes": item["nodes"][:3]} for item in rejected[:LIMIT]
        ],
        "note": "speedups are relative to the anchor of the stage where they were measured",
    }


def load_skills(directory=SKILLS_DIR):
    """Executable skills: implementations that passed full confirmation, with the
    conditions they were verified under. Each lives in its own directory."""
    skills = []
    for manifest in sorted(Path(directory).glob("*/manifest.json")) if Path(directory).is_dir() else []:
        entry = json.loads(manifest.read_text())
        missing = {"id", "kind", "summary", "applies_when", "origin", "entry"} - set(entry)
        if missing:
            raise ValueError(f"skill {entry.get('id')} lacks {sorted(missing)}")
        source = manifest.parent / entry["entry"]
        if not source.is_file():
            raise ValueError(f"skill {entry['id']}: missing implementation {entry['entry']}")
        record = manifest.parent / "validation.json"
        skills.append(
            {
                **entry,
                "implementation": source.read_text(),
                "validation": json.loads(record.read_text()) if record.is_file() else None,
            }
        )
    return skills


def build(nodes, lessons, mode="text"):
    """The experience handed to the model for one proposal."""
    if mode not in EXPERIENCE_MODES:
        raise ValueError(f"unknown experience mode {mode!r}")
    out = {"lessons": lessons, "record": build_record(nodes), "mode": mode}
    if mode != "text":
        out["skills"] = load_skills()
        out["skill_use"] = (
            "skills 是通过完整确认的实现及其适用条件。请把它们当作参考代码阅读，"
            "再输出你自己的 hooks（可以改写或组合）。"
            if mode == "code"
            else "skills 是通过完整确认的实现及其适用条件。你可以直接复用其中一个：输出 "
            '{"hypothesis": ..., "claim": ..., "reuse_skill": "<技能 id>"}，系统会把它的实现原样'
            "作为候选提交评测（旧任务的成绩不会被继承，评测会重新进行）；也可以照常输出自己的 hooks。"
        )
    return out
