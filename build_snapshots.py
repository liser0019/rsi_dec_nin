"""Two frozen skill libraries for one question: are the implementations the system
added by itself worth anything on workloads that had no part in selecting them?

S0  -- the library as it stood when the four-arm experiment was run (v12): the
       implementation hashes in the frozen snapshot of its skills arm.
S+  -- S0 plus every implementation extracted automatically since then.

Both get the same lessons, the same text and validation records for the skills
they share, and the same reflections about shared skills. S+ differs only in the
added implementations, their generated descriptions and validation records, and
the reflections written when they were confirmed. Nothing here looks at how any
skill performs on the workloads the experiment will use.

    python3 build_snapshots.py          # writes snapshots/S0, snapshots/S+, inventory

A stage adopts one of them with T03_EXPERIENCE_SNAPSHOT=snapshots/S0/experience-snapshot.json (or S+).
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiment.hooks_contract import code_identity  # noqa: E402

OUT = ROOT / "snapshots"
# The first run of the skills arm of the four-arm experiment: its frozen snapshot is S0.
BEFORE = ROOT / "runs" / "t01-stage-e69185e4948a-r11"


def implementation_hash(skill):
    """Identity of what a skill contributes: its hook code, or (T02 switches) its id."""
    if skill.get("hook"):
        return code_identity(
            {"hypothesis": "h", "claim": "c", "hooks": {skill["hook"]: skill["implementation"]}}
        )
    return "T02:" + skill["id"]


_CAMPAIGNS = None
_IDENTITIES = {}


def hook_identity(hook, source):
    """Validating a hook source costs a fifth of a second; each distinct source once."""
    if (hook, source) not in _IDENTITIES:
        _IDENTITIES[(hook, source)] = code_identity(
            {"hypothesis": "h", "claim": "c", "hooks": {hook: source}}
        )
    return _IDENTITIES[(hook, source)]


def campaigns():
    """Every archived run's campaign record, by directory name."""
    global _CAMPAIGNS
    if _CAMPAIGNS is None:
        _CAMPAIGNS = {}
        for path in sorted((ROOT / "runs").glob("t01-*/campaign.json")):
            try:
                _CAMPAIGNS[path.parent.name] = json.loads(path.read_text())
            except ValueError:
                continue
    return _CAMPAIGNS


def proposals_with_hooks():
    """Every proposal with hooks in every archived run: (directory, arm, row, hook, source)."""
    for name, state in _CAMPAIGNS.items():
        for arm, members in ((state.get("stage") or {}).get("arms") or {}).items():
            for row in members:
                for hook, source in ((row.get("recipe") or {}).get("hooks") or {}).items():
                    yield name, arm, row, hook, source


def s0_hashes(*, require_run=False):
    campaign = BEFORE / "campaign.json"
    if not require_run and not campaign.exists():
        # A source checkout ships the archived inventory, but not runs/. Verify
        # the exact frozen S0 before using its recorded membership for checks.
        archive = ROOT / "evidence/ablation/skills-increment/library-inventory.json"
        inventory = json.loads(archive.read_text())
        frozen = (OUT / "S0/experience-snapshot.json").read_bytes()
        if (inventory["S0_defined_by"].split()[-1] != BEFORE.name
                or hashlib.sha256(frozen).hexdigest() != inventory["snapshot_sha256"]["S0"]):
            raise ValueError("Frozen S0 does not match its archived inventory")
        return {item["implementation_sha256"] for item in inventory["implementations"] if item["in_S0"]}
    snapshot = json.loads(campaign.read_text())["stage"]["experience_snapshot"]
    return {implementation_hash(skill) for skill in snapshot["skills"]}


def s0_reflection_ids(reflections, library, old):
    """Reflections a library holds: those about its own skills, and all general ones."""
    names = {
        skill.get("recorded_in_archived_stages_as") or skill["id"]
        for skill in library
        if implementation_hash(skill) in old
    }
    ids = []
    for note in reflections:
        parts = str(note.get("id", "")).split(":")
        about_a_skill = parts[0] == "skill-confirmed" and len(parts) > 1
        if about_a_skill and parts[1] not in names:
            continue
        ids.append(note["id"])
    return ids


def build():
    from experiment.experience import load_lessons, load_reflections, load_skills

    old = s0_hashes(require_run=True)
    library = load_skills()
    for skill in library:
        # Screening results on other workloads are never part of a snapshot.
        (skill.get("validation") or {}).pop("transfer_results", None)
    lessons = load_lessons()
    reflections = load_reflections()
    libraries = {
        "S0": [skill for skill in library if implementation_hash(skill) in old],
        "S+": list(library),
    }
    OUT.mkdir(exist_ok=True)
    digests = {}
    for name, skills in libraries.items():
        keep = set(s0_reflection_ids(reflections, skills, old))
        snapshot = {
            "lessons": lessons,
            "skills": skills,
            "reflections": [r for r in reflections if r["id"] in keep],
        }
        payload = (json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n").encode()
        folder = OUT / name
        folder.mkdir(exist_ok=True)
        (folder / "experience-snapshot.json").write_bytes(payload)
        digests[name] = hashlib.sha256(payload).hexdigest()
        # What a stage reads when it adopts a snapshot from another directory.
        (folder / "campaign.json").write_text(
            json.dumps(
                {
                    "id": name,
                    "note": "not an experiment: a frozen skill library for T03_EXPERIENCE_SNAPSHOT",
                    "stage": {"experience_snapshot_sha256": digests[name]},
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
    inventory = []
    for skill in library:
        digest = implementation_hash(skill)
        uses = (skill.get("validation") or {}).get("verified_uses") or []
        # Earliest by the time the stage finished, not by its directory name.
        first_use = min(
            uses, key=lambda use: campaigns().get(use["stage"], {}).get("updated", ""), default=None
        )
        rows = []
        for path, arm, row, hook, source in proposals_with_hooks():
            if skill.get("hook") == hook and hook_identity(hook, source) == digest:
                rows.append(
                    {
                        "stage": path,
                        "arm": arm,
                        "candidate": row["id"],
                        "how": row.get("strategy") or row.get("operation"),
                        "recorded": _CAMPAIGNS[path].get("updated", ""),
                    }
                )
        if not skill.get("hook"):
            first = {
                "stage": "curated from earlier verified plans",
                "arm": None,
                "candidate": None,
                "how": None,
            }
        else:
            first = min(rows, key=lambda r: r["recorded"]) if rows else None
        inventory.append(
            {
                "implementation_sha256": digest,
                "hook": skill.get("hook"),
                "skill_id": skill["id"],
                "recorded_in_archived_stages_as": skill.get("recorded_in_archived_stages_as") or skill["id"],
                "origin": "curated" if not skill.get("implementation_sha256") else "extracted automatically",
                "first_appeared_in": first,
                "first_confirmation": (
                    {
                        "stage": first_use["stage"],
                        "candidate": first_use["node"],
                        "workload": [first_use["model"], first_use["batch"], first_use["seq"]],
                    }
                    if first_use
                    else None
                ),
                "in_S0": digest in old,
                "in_S+": True,
            }
        )
    report = {
        "question": "do the implementations the system added by itself help it on workloads that took no part in selecting them?",
        "S0_defined_by": f"implementation hashes in the frozen snapshot of {BEFORE.name}",
        "snapshot_sha256": digests,
        "shared": {
            "lessons": len(lessons),
            "reflections_in_S0": len(
                libraries and json.loads((OUT / "S0" / "experience-snapshot.json").read_text())["reflections"]
            ),
            "reflections_in_S+": len(reflections),
        },
        "implementations": inventory,
        "added_in_S+": [item["skill_id"] for item in inventory if not item["in_S0"]],
        "rule": "S+ holds every implementation the automatic extraction rule produced; none was chosen or dropped for how it does on the experiment's workloads",
    }
    (OUT / "inventory.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    return report


if __name__ == "__main__":
    report = build()
    print(
        json.dumps(
            {k: report[k] for k in ("snapshot_sha256", "shared", "added_in_S+")}, indent=2, ensure_ascii=False
        )
    )
    for item in report["implementations"]:
        print(
            item["in_S0"],
            item["implementation_sha256"][:12],
            item["skill_id"],
            (item["first_appeared_in"] or {}).get("stage"),
            (item["first_confirmation"] or {}).get("stage"),
        )
