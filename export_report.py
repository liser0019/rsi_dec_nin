"""Export a self-contained dashboard suitable for double-clicking on this host."""

import argparse
import difflib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("campaign", type=Path, help="runs/<id>/campaign.json")
args = parser.parse_args()
data = json.loads(args.campaign.read_text())
folder = args.campaign.resolve().parent
verification = folder / "verification.json"
if verification.exists():
    data["verification"] = json.loads(verification.read_text())
if data["phase"] == "已完成":
    if "stage" in data:
        from check_stage import verify_stage
        from evolve import write

        acceptance = verify_stage(folder)
        write(folder / "acceptance.json", acceptance)
        data["stage"]["acceptance"] = acceptance
        data["stage"]["briefs"] = {
            row["id"]: json.loads((folder / f"proposal-{row['id']}.json").read_text())["context"]
            for rows in data["stage"]["arms"].values()
            for row in rows
        }
        best = next(row for row in data["nodes"] if row["id"] == data["stage"]["champion"])
    else:
        best = max(
            (row for row in data["nodes"] if row["status"] == "verified"),
            key=lambda row: row["formal"]["score"],
            default=data["nodes"][0],
        )
    bundle = folder / "best"
    bundle.mkdir(exist_ok=True)
    baseline = data["nodes"][0]["recipe"]

    def canonical(recipe):
        return json.dumps(recipe, indent=2, ensure_ascii=False, sort_keys=True) + "\n"

    (bundle / "baseline.json").write_text(canonical(baseline))
    (bundle / "recipe.json").write_text(canonical(best["recipe"]))
    patch = difflib.unified_diff(
        canonical(baseline).splitlines(True),
        canonical(best["recipe"]).splitlines(True),
        fromfile="a/recipe.json",
        tofile="b/recipe.json",
    )
    (bundle / "implementation.patch").write_text("".join(patch))
    # Hash the incumbent under the stage's own contract. A T02 stage lifts a T01
    # anchor into the plan schema; reusing the node's inherited hash would record
    # the pre-migration identity, which a strict continuation check must reject.
    import os

    contract = data.get("stage", {}).get("contract", "")
    # The incumbent of a T03 stage is the hook-free anchor (a T02 plan the worker
    # applies via base_plan.json) until a hook submission is promoted; afterwards it
    # is a hook plan. Hash it under the contract it was measured with.
    if "hooks" in best["recipe"]:
        os.environ["T01_IMPL"] = "3"
    else:
        os.environ["T01_IMPL"] = "2" if contract == "T03" else {"T02": "2"}.get(contract, "")
    from experiment.stage_recipe import stage_identity

    incumbent_hash = stage_identity(best["recipe"])
    (bundle / "identity.json").write_text(
        json.dumps(
            {
                "node": best["id"],
                "recipe_sha256": incumbent_hash,
                "evaluator": data["evaluator"]["id"],
                "task": data["task"],
                "formal": best.get("formal"),
                "reference": best.get("reference", "baseline"),
            },
            indent=2,
        )
        + "\n"
    )
encoded = json.dumps(data, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
template = (root / "site/index.html").read_text()
page = template.replace(
    "<!-- EMBEDDED_REPORT -->", f'<script type="application/json" id="snapshot">{encoded}</script>'
)
latest = root / "site/data.json"
is_current = not latest.exists() or json.loads(latest.read_text())["id"] == data["id"]
targets = [folder / "report.html"]
if is_current:
    targets.append(root / "site/report.html")
if data["phase"] == "已完成":
    archive = root / "site/archive"
    archive.mkdir(exist_ok=True)
    targets.append(archive / (folder.name + ".html"))
for path in targets:
    temp = path.with_suffix(".new")
    temp.write_text(page)
    temp.replace(path)
    print(path)
if is_current:
    temp = latest.with_suffix(".new")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temp.replace(latest)
if data["phase"] == "已完成":
    index = root / "site/history.json"
    existing = json.loads(index.read_text()) if index.exists() else []
    rows = [item for item in existing if item["id"] != folder.name]
    valid = sum(row["id"] != "baseline" and row.get("scout") is not None for row in data["nodes"])
    rows.append(
        {
            "id": folder.name,
            "rounds": data["rounds"],
            "valid": valid,
            "model_size": data.get("model_size", "0.6B"),
        }
    )
    temp = index.with_suffix(".new")
    temp.write_text(json.dumps(rows, indent=2) + "\n")
    temp.replace(index)
