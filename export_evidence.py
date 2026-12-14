"""Export a small, sanitised evidence pack for the archived experiments.

The full ``runs/`` tree holds checkpoints, profiler traces and logs (tens of GB) and
is not versioned. This script copies only what a reader needs to check the reported
results: every verified speed-up with its four timing pairs, the implementation and
numerical audit of each retained optimisation, a summary of every candidate and why
it was rejected, the profiler summaries, the acceptance record of each stage, and the
evaluator's own self-test.

    python3 export_evidence.py [--gpu-report FILE]

The pack supports review of the recorded measurements. It does not make the
experiments independently reproducible on their own: that needs the Docker images,
the adjacent framework checkouts and the model gateway described in the README.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

from evolve import read, write

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "evidence"
RUNS = ROOT / "runs"
ABLATION = [
    ("no tools", "t01-stage-6f2f0e5391ae-r121"),
    ("tools offered, not required", "t01-stage-fc9eff2810ad-r121"),
    ("at least one investigation required", "t01-stage-d845663aa805-r121"),
]
RETAINED = ["n16", "n87", "n92", "n93", "n111", "n06"]
# The same workload (Qwen3-1.7B, batch 1, sequence length 512) with the experience base
# offered in four forms, plus the skill reused without any model call.
BY_FORM = [
    "t01-stage-52caad9c4d94-r11",
    "t01-stage-054a38eadfb8-r11",
    "t01-stage-a253b09f038a-r11",
    "t01-stage-e69185e4948a-r11",
    # Two repeats of the two forms that found an improvement, in alternating order.
    "t01-stage-10b3d0b7601e-r11",
    "t01-stage-9500da50f8e4-r11",
    "t01-stage-a4f853246ace-r11",
    "t01-stage-ff3309d86493-r11",
]
# The same new workload (Qwen3-0.6B) with and without the experience base.
TRANSFER = [
    ("no experience", "t01-stage-47b828a0822a-r15"),
    ("text experience", "t01-stage-abda7a75ed92-r15"),
    ("text experience and reference code", "t01-stage-3ee8ceb69f67-r15"),
    ("executable skills", "t01-stage-8e275d13f2c9-r15"),
]


def stage_dirs():
    """Every completed experiment, oldest continuation first."""
    found = []
    for path in RUNS.glob("t01-*"):
        record = path / "campaign.json"
        if not record.is_file():
            continue
        state = read(record)
        if state.get("phase") == "已完成":
            found.append(((state.get("stage") or {}).get("start_round", -1), path.name, path))
    return [item[2] for item in sorted(found)]


def candidate_summary(stage_name, arm, node, check=None):
    """One proposed implementation, identified by the stage and arm that produced it.

    Node ids restart in every stage and in every arm (each arm has its own n01,
    n02, ...), and each stage's record carries the nodes of earlier stages forward,
    so the id alone names nothing. Rows are taken from the stage's own arms only;
    nodes carried forward belong to the stage that produced them.
    """
    recipe = node.get("recipe") or {}
    hooks = recipe.get("hooks") or {}
    review = (check or {}).get("source_review") or node.get("source_review") or {}
    summary = {
        "stage": stage_name,
        "arm": arm,
        "id": node["id"],
        "parent": node.get("parent"),
        "operation": node.get("operation"),
        "status": node.get("status"),
        "scout": node.get("scout"),
        "measured_against": node.get("reference"),
        "changed_hooks": node.get("changed_hooks") or (sorted(hooks) if hooks else None),
        "hypothesis": str(node.get("hypothesis") or "")[:300],
        "outcome": str(node.get("development_error") or node.get("feedback") or "")[:300],
        "model": node.get("model"),
        "api_tokens": node.get("api_tokens"),
        "source_investigations": len(node.get("tool_calls") or []),
    }
    if check is not None:
        # An entry in `checks` exists only for candidates put through the full confirmation.
        summary["confirmation"] = {
            "verified": bool(check.get("verified")),
            "steady_speedup": (check.get("aggregate") or {}).get("steady"),
            "review_verdict": check.get("review_verdict") or review.get("verdict"),
            "review_reused_from": review.get("reused_from") if check.get("review_reused") else None,
            "promotion_blocked_by": check.get("promotion_blocked_by"),
            "non_promotion_reason": check.get("reason"),
        }
    if node.get("strategy") is not None or node.get("reused_skill"):
        summary["adaptive"] = {
            "strategy": node.get("strategy"),
            "reused_skill": node.get("reused_skill"),
            "tokens_for_this_proposal": node.get("api_tokens"),
        }
    return summary


def base_plan_of(stage_dir, stage, node):
    if "hooks" not in (node.get("recipe") or {}):
        return None
    if stage.get("anchor_base_plan"):
        return stage["anchor_base_plan"]
    recorded = stage_dir / "trials" / f"{node['id']}-audit" / "base_plan.json"
    if recorded.is_file():
        return read(recorded)
    reference = stage_dir / "trials" / "baseline-audit" / "base_plan.json"
    return read(reference) if reference.is_file() else None


def export(gpu_report=None):
    campaigns = {d.name: read(d / "campaign.json") for d in stage_dirs()}
    manifest = {"generated_by": "export_evidence.py", "stages": []}
    performance = {
        "verified_improvements": [],
        "against_the_original_configuration": [],
        "scout_measurements": [],
    }
    candidates, profiles, ablation = [], [], []
    seen = set()
    for directory in stage_dirs():
        state = campaigns[directory.name]
        # The root experiment has no continuation record; treat it as an empty one.
        stage = state.get("stage") or {"anchor": "baseline", "arms": {"extension": []}, "checks": {}}
        digest = subprocess.run(
            ["sha256sum", str(directory / "campaign.json")], capture_output=True, text=True
        ).stdout.split()[0]
        manifest["stages"].append(
            {
                "stage": directory.name,
                "campaign_sha256": digest,
                "model": state.get("model_size"),
                "contract": stage.get("contract_version") or stage.get("contract") or "T01",
                "anchor": stage["anchor"],
                "champion": stage.get("champion"),
                "rounds_in_stage": len(stage["arms"]["extension"]),
                "investigation_tools": stage.get("tools") or "none",
            }
        )
        if stage.get("profile", {}).get("top_ops"):
            profiles.append(
                {
                    "stage": directory.name,
                    "of_implementation": stage["anchor"],
                    "top_ops": stage["profile"]["top_ops"],
                    "call_sites": stage["profile"].get("call_sites"),
                    "unit": stage["profile"].get("unit"),
                }
            )
        if not state.get("stage"):
            # The root experiment proposed its nodes outside the stage machinery.
            for node in state["nodes"]:
                candidates.append(candidate_summary(directory.name, "root", node))
        else:
            for arm, rows in stage["arms"].items():
                checks = stage.get("checks", {}).get(arm, {})
                for row in rows:
                    key = (directory.name, arm, row["id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    # The arm row is the proposal; the node list holds its final status.
                    node = next((n for n in state["nodes"] if n["id"] == row["id"]), {})
                    candidates.append(
                        candidate_summary(
                            directory.name,
                            arm,
                            {**row, "status": node.get("status", row["status"])},
                            checks.get(row["id"]),
                        )
                    )
        if not state.get("stage"):
            # The root experiment confirmed its winner outside the stage machinery.
            for node in state["nodes"]:
                if node.get("status") == "verified" and node.get("formal") and node.get("pairs"):
                    performance["verified_improvements"].append(
                        {
                            "stage": directory.name,
                            "arm": "root",
                            "node": node["id"],
                            "measured_against": node.get("reference", "baseline"),
                            "passed_full_confirmation": True,
                            "holdout_data_passed": node.get("holdout"),
                            "interrupted_restart_passed": node.get("resume"),
                            "pairs": [
                                {
                                    "order": p["order"],
                                    "steady_speedup": p["steady"],
                                    "end_to_end_speedup": p["e2e"],
                                }
                                for p in node["pairs"]
                            ],
                            "aggregate": node["formal"],
                        }
                    )
        for arm, checks in stage.get("checks", {}).items():
            for node_id, check in checks.items():
                if not check.get("pairs"):
                    continue
                entry = {
                    "stage": directory.name,
                    "arm": arm,
                    "node": node_id,
                    "measured_against": stage["anchor"],
                    "passed_full_confirmation": bool(check.get("verified")),
                    "holdout_data_passed": check.get("holdout"),
                    "interrupted_restart_passed": check.get("resume"),
                    "review": check.get("review_verdict"),
                    "pairs": [
                        {"order": p["order"], "steady_speedup": p["steady"], "end_to_end_speedup": p["e2e"]}
                        for p in check["pairs"]
                    ],
                    "aggregate": check.get("aggregate"),
                }
                if check.get("verified"):
                    performance["verified_improvements"].append(entry)
                else:
                    performance["scout_measurements"].append(entry)
        if stage.get("baseline_direct"):
            performance["against_the_original_configuration"].append(
                {
                    "stage": directory.name,
                    "implementation": stage["baseline_direct"]["candidate"],
                    "pairs": [p["steady"] for p in stage["baseline_direct"]["pairs"]],
                    "steady_median": stage["baseline_direct"]["steady"],
                    "end_to_end": stage["baseline_direct"]["e2e"],
                }
            )
    transfer = []
    for label, name in TRANSFER:
        if name not in campaigns:
            continue
        rows = [r for arm in campaigns[name]["stage"]["arms"].values() for r in arm]
        ledger = read(RUNS / name / "gpu-ledger.json")
        transfer.append(
            {
                "condition": label,
                "stage": name,
                "proposals": len(rows),
                "numerically_correct": sum(1 for r in rows if r.get("scout") is not None),
                "attempts_on_the_fused_optimizer_kernel": sum(
                    1
                    for r in rows
                    if "clipped_adamw_step"
                    in (r.get("changed_hooks") or (r.get("recipe") or {}).get("hooks") or {})
                ),
                "best_scout": max((r["scout"] for r in rows if r.get("scout") is not None), default=None),
                "new_verified_improvement": campaigns[name]["stage"]["champion"]
                != campaigns[name]["stage"]["anchor"],
                "reused_a_skill": sum(1 for r in rows if r.get("reused_skill")),
                "model_tokens": sum(r.get("api_tokens") or 0 for r in rows),
                "gpu_seconds": round(sum(job["seconds"] for job in ledger.values())),
            }
        )
    for label, name in ABLATION:
        if name not in campaigns:
            continue
        rows = [r for arm in campaigns[name]["stage"]["arms"].values() for r in arm]
        ablation.append(
            {
                "condition": label,
                "stage": name,
                "proposals": len(rows),
                "numerically_correct": sum(1 for r in rows if r.get("scout") is not None),
                "source_investigations": sum(len(r.get("tool_calls") or []) for r in rows),
                "best_scout": max((r["scout"] for r in rows if r.get("scout") is not None), default=None),
                "new_verified_improvement": campaigns[name]["stage"]["champion"]
                != campaigns[name]["stage"]["anchor"],
            }
        )
    implementations = {}
    for node_id in RETAINED:
        for directory in stage_dirs():
            state = campaigns[directory.name]
            stage = state.get("stage") or {}
            node = next((n for n in state["nodes"] if n["id"] == node_id), None)
            if node is None or node.get("status") != "verified" or not node.get("formal"):
                continue
            implementations[node_id] = {
                "recipe": node["recipe"],
                "base_plan": base_plan_of(directory, stage, node),
            }
            audit = directory / "trials" / f"{node_id}-audit" / "audit.json"
            if audit.is_file():
                (OUT / "audits").mkdir(parents=True, exist_ok=True)
                write(OUT / "audits" / f"{node_id}-audit.json", read(audit))
            break
    for sub in ("performance", "implementations", "acceptance", "evaluator"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    write(OUT / "manifest.json", manifest)
    write(OUT / "performance" / "summary.json", performance)
    write(OUT / "candidates.json", candidates)
    # The numerical bounds each stage judged its candidates with, and what they were
    # measured from. Stages that predate per-task calibration list no members.
    write(
        OUT / "tolerance-profiles.json",
        [
            {
                "stage": directory.name,
                "model": campaigns[directory.name].get("model_size"),
                **campaigns[directory.name]["stage"]["tolerance_profile"],
            }
            for directory in stage_dirs()
            if campaigns[directory.name].get("stage", {}).get("tolerance_profile")
        ],
    )
    write(OUT / "profiles.json", profiles)
    write(OUT / "ablation" / "investigation-tools.json", ablation)
    write(OUT / "ablation" / "experience-transfer.json", transfer)
    from compare_arms import arm_report

    by_form = [arm_report(RUNS / name) for name in BY_FORM if (RUNS / name / "campaign.json").is_file()]
    from compare_arms import by_strategy

    adaptive = [
        {"stage": name, "by_strategy": by_strategy(RUNS / name)}
        for name in sorted(
            path.name for path in RUNS.glob("t01-stage-*") if (path / "campaign.json").is_file()
        )
        if (json.loads((RUNS / name / "campaign.json").read_text()).get("stage") or {}).get("experience")
        == "adaptive"
        and json.loads((RUNS / name / "campaign.json").read_text()).get("phase") == "已完成"
    ]
    if adaptive:
        write(OUT / "ablation" / "adaptive-strategy.json", adaptive)
    if by_form:
        from compare_arms import by_form as summarise

        write(
            OUT / "ablation" / "experience-by-form.json",
            {
                "workload": by_form[0]["workload"],
                "by_form": summarise(by_form),
                "note": "eight proposals per run; one run for the first two forms, three runs for reference code and skills; read compare_arms.py for what each number means",
                "arms": by_form,
            },
        )
    # The S0/S+ comparison: what was registered, which implementations S+ adds,
    # and the direct-transfer baselines. The results text stays with the experiment.
    comparison = ROOT / "experiments" / "skills-increment"
    if (comparison / "preregistration.json").is_file():
        (OUT / "ablation" / "skills-increment").mkdir(parents=True, exist_ok=True)
        for source, name in (
            (comparison / "preregistration.json", "preregistration.json"),
            (comparison / "direct-transfers.json", "direct-transfers.json"),
            (ROOT / "snapshots" / "inventory.json", "library-inventory.json"),
            (comparison / "RESULTS.md", "RESULTS.md"),
        ):
            if source.is_file():
                target = OUT / "ablation" / "skills-increment" / name
                if source.suffix == ".md":
                    target.write_text(source.read_text())
                else:
                    write(target, read(source))
    for node_id, implementation in implementations.items():
        write(OUT / "implementations" / f"{node_id}.json", implementation)
    for directory in stage_dirs():
        recorded = directory / "acceptance.json"
        if recorded.is_file():
            write(OUT / "acceptance" / f"{directory.name}.json", read(recorded))
    offline = subprocess.run(
        [sys.executable, "-B", "evaluator_suite.py"], capture_output=True, text=True, check=True
    )
    text = offline.stdout
    write(OUT / "evaluator" / "self-test-without-gpu.json", json.loads(text[: text.rindex("}") + 1]))
    if gpu_report and Path(gpu_report).is_file():
        text = Path(gpu_report).read_text()
        report = json.loads(text[: text.rindex("}") + 1])
        write(OUT / "evaluator" / "self-test-with-gpu.json", report)
        if "operator" in report:
            # build_skills.py copies this into the fused-kernel skill's validation record.
            write(OUT / "evaluator" / "operator-check.json", report["operator"])
    return sorted(p for p in OUT.rglob("*") if p.is_file())


def sanitise():
    """Refuse to publish credentials, the gateway address or local user paths."""
    problems = []
    forbidden = [
        re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"),
        re.compile(r"\bsk-[A-Za-z0-9]{16,}"),
    ]
    gateway = ROOT.parent / "我的ai信息.md"
    if gateway.is_file():
        lines = [line.strip() for line in gateway.read_text().splitlines() if line.strip()]
        if "网关" in lines:
            address = lines[lines.index("网关") + 1]
            forbidden.append(re.compile(re.escape(address.split("//")[-1].split("/")[0])))
    for path in OUT.rglob("*"):
        if not path.is_file() or path.name == "manifest.json" and False:
            continue
        text = path.read_text(errors="replace")
        for pattern in forbidden:
            if pattern.search(text):
                problems.append(f"{path.relative_to(ROOT)}: matches a credential or gateway pattern")
        for marker in ("/home/", "我的ai信息"):
            if marker in text:
                problems.append(f"{path.relative_to(ROOT)}: contains {marker!r}")
    return problems


README = """# 实验证据包

这个目录保存已归档实验的关键记录，供核对 README 中报告的结果。由仓库根目录的 `python3 export_evidence.py` 生成，不要手工修改。

## 内容

| 路径 | 内容 |
|---|---|
| `manifest.json` | 收录的实验阶段、各自的记录文件哈希、契约版本和保留的最优方案 |
| `performance/summary.json` | 每次通过完整确认的提速及其四组测速原始数据；当前最优相对最初原版的直接测速；未通过确认的四组复验记录 |
| `implementations/` | 各个被保留的方案的完整配置或 hook 源码，以及它依赖的基础配置 |
| `audits/` | 这些方案的数值审计记录（逐步 loss、梯度范数，以及抽样参数的梯度、权重和优化器状态） |
| `candidates.json` | 全部候选方案的摘要：改了什么、结果如何、为什么被拒绝 |
| `profiles.json` | 各阶段起点的性能热点和按调用位置的分解 |
| `ablation/investigation-tools.json` | 调查工具对照实验的汇总 |
| `ablation/experience-transfer.json` | 在新任务（Qwen3-0.6B）上“有经验库”与“无经验库”的对照实验汇总 |
| `acceptance/` | 每个阶段的验收记录 |
| `tolerance-profiles.json` | 各阶段判定候选时使用的数值容差，以及它是由哪些已知正确的实现测出来的 |
| `evaluator/` | 评测器自检的结果 |
| `validation/` | 更长训练与启动开销的验证结果，由 `validate_long_run.py` 生成（需要显卡） |

## 不包含的内容

- 训练检查点、完整的性能分析原始文件和运行日志（体积很大）。
- 发给外部模型的完整提示词原文（`candidates.json` 里有摘要）。
- 模型网关地址和任何凭据。导出脚本会检查这些内容，发现即中止。

## 能用它做什么

可以核对每一次提速的原始测速数据、数值审计和验收记录。但仅凭这个目录不能独立重跑实验：重跑还需要 README 里说明的 Docker 镜像、相邻的训练框架代码和模型接口。
"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-report", help="output of `evaluator_suite.py --gpu` to include")
    args = parser.parse_args()
    if OUT.exists():
        for stale in OUT.rglob("*"):
            # evidence/validation is written by validate_long_run.py (it needs the GPU).
            if (
                stale.is_file()
                and stale.name != "README.md"
                # validation/ (validate_long_run.py, calibrate_numerics.py) and review/
                # (recheck_review.py) are written by their own tools.
                and not {"validation", "review"} & set(stale.relative_to(OUT).parts)
            ):
                stale.unlink()
    files = export(args.gpu_report)
    (OUT / "README.md").write_text(README)
    issues = sanitise()
    if issues:
        print("\n".join(issues), file=sys.stderr)
        sys.exit("evidence pack contains material that must not be published")
    print(
        f"{len(files) + 1} files, {sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file()) / 2**20:.2f} MiB"
    )
