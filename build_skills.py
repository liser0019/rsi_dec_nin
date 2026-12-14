"""Build the executable skill library from the experiment records.

A skill is an implementation that passed full confirmation, together with the
conditions it was verified under. Two things are kept apart:

  * what a person decided to curate (which implementations are skills, and the text
    explaining them) -- the `CURATED` table below;
  * what the records say (where the implementation was verified, with which speed-up
    against which baseline), which is re-derived here every time and never typed in.

An implementation is matched to a skill by its code, not by a node id, so every later
verified use of the same code -- on another model size, in another lineage -- is added
to the skill's validation record automatically. Nothing is inherited: each entry in
that record is a measurement that passed the full confirmation in its own stage.

    python3 build_skills.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiment.hooks_contract import code_identity  # noqa: E402
from experiment.impl_contract import BASELINE  # noqa: E402

RUNS = ROOT / "runs"
SKILLS = ROOT / "experience" / "skills"
SWITCHES = ("activation_checkpoint", "fsdp_reshard_after_forward", "grad_reduce_impl")

CURATED = [
    {
        "id": "fused-clip-adamw",
        "kind": "hook",
        "hook": "clipped_adamw_step",
        "source": ("t01-stage-dd48a12b3a4e-r115", "n111"),
        "entry": "implementation.py",
        "summary": "把梯度裁剪的缩放并入 AdamW 更新内核，省掉“把全部梯度乘以系数再写回”的一遍内存读写。",
        "applies_when": "训练程序在裁剪时只对梯度乘一个全局系数，且允许替换优化器更新内核（契约 T03 v7 及以上的 clipped_adamw_step）。",
        "principle": (
            "全局范数必须先算完才能确定缩放系数，但缩放本身只是一次乘法。训练程序继续计算并上报梯度范数，"
            "不再改写梯度；内核读入未缩放的梯度和系数，先计算 g = g * clip_coef，再按 AdamW 公式更新。"
            "第一步仍由原生流程完成，用来初始化优化器状态。"
        ),
        "usage": (
            "实现是一个 hook：clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, "
            "weight_decay, clip_coef)。四个列表的元素是各参数张量的本地分片（长度可以不同），必须原地更新。"
            "可以直接复用，也可以改写；改写后必须重新通过数值检查和独立重算。"
        ),
        "origin": "实现由研发模型在人工给出内核写法说明后写出（节点 n111），通过了完整确认；由人工选定并整理为技能。",
    },
    {
        "id": "single-gpu-fsdp",
        "kind": "switches",
        "hook": None,
        "source": ("t01-stage-0f5f5d069dcd-r97", "n93"),
        "entry": "implementation.json",
        "summary": "在单个设备上，去掉为多设备流程保留的两处冗余：反向前的参数重新聚合，以及梯度汇总中的“除以 1”和重复拷贝。",
        "applies_when": "使用 FSDP 的训练流程只在一个设备上运行，且显存足够保留前向聚合后的参数（契约 T02 v4 的两个开关）。",
        "principle": (
            "这两步在多设备上分别用于聚合参数和归约梯度，在单设备上不改变任何数值。"
            "fsdp_reshard_after_forward=never 让反向直接复用前向聚合好的参数；grad_reduce_impl=alias 让梯度汇总只拷贝一次。"
        ),
        "usage": "这是配置开关，不是可复用的代码：在 T02 契约中同时选中这两个开关即可。",
        "origin": "开销由人工定位并实现为契约开关，由研发模型选中并通过完整确认。",
    },
]


def records():
    for record in sorted(RUNS.glob("t01-*/campaign.json")):
        try:
            state = json.loads(record.read_text())
        except ValueError:
            continue
        if state.get("phase") == "已完成":
            yield record.parent.name, state


def verified_uses(match):
    """Every fully confirmed measurement of an implementation, by code."""
    uses = []
    for stage, state in records():
        for node in state["nodes"]:
            # An inherited node keeps the measurement of the stage that made it.
            if node.get("origin", stage) != stage:
                continue
            check = ((state.get("stage") or {}).get("checks") or {}).get("extension", {}).get(node["id"], {})
            confirmed = (
                node.get("status") == "verified"
                and node.get("formal")
                and node.get("holdout")
                and node.get("resume")
                and (check.get("verified") if check else True)
            )
            if confirmed and match(node):
                uses.append(
                    {
                        "stage": stage,
                        "node": node["id"],
                        "model": state.get("model_size", "0.6B"),
                        "batch": state.get("batch", 2),
                        "seq": state.get("seq", 512),
                        "speedup": round(node["formal"]["score"], 4),
                        "steady": round(node["formal"]["steady"], 4),
                        "measured_against": node.get("reference"),
                        "pairs_steady": [round(pair["steady"], 4) for pair in node.get("pairs", [])],
                    }
                )
    return uses


def implementation_of(skill):
    stage, node_id = skill["source"]
    state = json.loads((RUNS / stage / "campaign.json").read_text())
    node = next(n for n in state["nodes"] if n["id"] == node_id)
    if not (
        node.get("status") == "verified" and node.get("formal") and node.get("holdout") and node.get("resume")
    ):
        raise SystemExit(f"{skill['id']}: {stage}/{node_id} did not pass the full confirmation")
    recipe = node["recipe"]
    if skill["kind"] == "hook":
        source = recipe["hooks"][skill["hook"]]
        digest = code_identity({"hypothesis": "skill", "claim": "skill", "hooks": {skill["hook"]: source}})

        def match(other):
            hooks = (other.get("recipe") or {}).get("hooks") or {}
            return (
                skill["hook"] in hooks
                and code_identity(
                    {"hypothesis": "skill", "claim": "skill", "hooks": {skill["hook"]: hooks[skill["hook"]]}}
                )
                == digest
            )

        return source, match
    switches = {key: recipe[key] for key in SWITCHES if key in recipe and recipe[key] != BASELINE[key]}

    def match(other):
        plan = other.get("recipe") or {}
        return bool(switches) and all(plan.get(key) == value for key, value in switches.items())

    return json.dumps(switches, indent=2) + "\n", match


def negative_outcomes(skill):
    """Recorded cases where using the skill brought no speed-up or failed a check.

    Two sources, both measured: attempts to reuse the skill inside a stage, and the
    direct transfer measurement kept in the evidence pack.
    """
    outcomes = []
    if skill["kind"] != "hook":
        return outcomes
    for stage, state in records():
        for arm, rows in ((state.get("stage") or {}).get("arms") or {}).items():
            for row in rows:
                if row.get("reused_skill") != skill["id"]:
                    continue
                outcome = {
                    "model": state.get("model_size", "0.6B"),
                    "batch": state.get("batch", 2),
                    "seq": state.get("seq", 512),
                    "stage": stage,
                    "node": row["id"],
                    "arm": arm,
                    "status": row.get("status"),
                    "speedup": round(row["scout"], 4) if row.get("scout") is not None else None,
                    "source": "reuse of the unchanged skill inside a stage",
                }
                if row.get("development_error"):
                    outcome["outcome"] = str(row["development_error"])[:200]
                outcomes.append(outcome)
    transfers = ROOT / "evidence" / "validation" / "skill-transfers.json"
    if transfers.is_file():
        for transfer in json.loads(transfers.read_text()):
            if transfer.get("skill") == skill["id"] and transfer["outcome"] != "effective":
                workload = transfer["workload"]
                outcomes.append(
                    {
                        "model": workload["model"],
                        "batch": workload["batch"],
                        "seq": workload["seq"],
                        "stage": None,
                        "source": "the implementation transferred unchanged to another workload, without a model call",
                        "speedup": transfer["speed"]["median"],
                        "outcome": transfer["outcome"],
                        "numerics": transfer["numerics"],
                        "no_gain": True,
                    }
                )
    return outcomes


def implementation_hash(skill):
    """Identity of the skill's implementation, in the form the evaluator records it."""
    from experiment.hooks_contract import code_identity

    return code_identity({"hypothesis": "h", "claim": "c", "hooks": {skill["hook"]: skill["implementation"]}})


def transfer_results(skill):
    """Workloads where THIS implementation, unchanged, was measured to pay off.

    A transfer record counts only if it names this skill and carries the hash of
    the implementation it ran; a record without the hash cannot be tied to any
    particular code and is not used. These are measurements, not confirmations.
    """
    transfers = ROOT / "evidence" / "validation" / "skill-transfers.json"
    if skill["kind"] != "hook" or not transfers.is_file():
        return []
    try:
        identity = implementation_hash(skill)
    except (KeyError, ValueError):
        return []
    results = []
    for transfer in json.loads(transfers.read_text()):
        if transfer.get("skill") != skill["id"] or transfer["outcome"] != "effective":
            continue
        if transfer.get("implementation_sha256") != identity:
            continue
        workload = transfer["workload"]
        results.append(
            {
                "model": workload["model"],
                "batch": workload["batch"],
                "seq": workload["seq"],
                "speedup": transfer["speed"]["median"],
                "pairs": transfer["speed"]["pairs"],
                "implementation_sha256": identity,
                "base_plan_sha256": transfer.get("base_plan_sha256"),
                "source": "the implementation transferred unchanged, without a model call; not a full confirmation",
            }
        )
    return results


def operator_checks_for(skill):
    """The evaluator's operator-level check entries that were run on THIS implementation.

    The self-test checks several kernels (one to accept, one that must be caught);
    only an entry whose hook and code hash are this skill's belongs in its record.
    """
    check = ROOT / "evidence" / "evaluator" / "operator-check.json"
    if skill["kind"] != "hook" or not check.is_file():
        return {}
    try:
        identity = implementation_hash(skill)
    except (KeyError, ValueError):
        return {}
    return {
        name: report
        for name, report in json.loads(check.read_text()).items()
        if report.get("hook") == skill["hook"] and report.get("code_sha256") == identity
    }


def write_skill(skill):
    source, match = implementation_of(skill)
    uses = verified_uses(match)
    if not uses:
        raise SystemExit(f"{skill['id']}: no fully confirmed measurement of this implementation")
    folder = SKILLS / skill["id"]
    folder.mkdir(parents=True, exist_ok=True)
    (folder / skill["entry"]).write_text(source)
    validation = {
        "verified_uses": uses,
        "negative_outcomes": negative_outcomes(skill),
        # Direct transfers that did pay off. These are measurements, not confirmations
        # (no hold-out data, restart or review), and they are never shown to the model:
        # a workload is screened with them before a search starts on it.
        "transfer_results": transfer_results({**skill, "implementation": source}),
    }
    operator = operator_checks_for({**skill, "implementation": source})
    if operator:
        validation["operator_level_check"] = {
            "implementation_sha256": implementation_hash({**skill, "implementation": source}),
            "source": "evidence/evaluator/operator-check.json, entries run on this implementation",
            "results": operator,
        }
    (folder / "validation.json").write_text(json.dumps(validation, indent=2, ensure_ascii=False) + "\n")
    manifest = {
        key: skill[key] for key in ("id", "kind", "hook", "summary", "applies_when", "origin", "entry")
    }
    manifest["principle"] = skill["principle"]
    if skill.get("implementation_sha256"):
        manifest["implementation_sha256"] = skill["implementation_sha256"]
        manifest["recorded_in_archived_stages_as"] = skill["recorded_in_archived_stages_as"]
    manifest["usage"] = skill["usage"]
    manifest["interface"] = (
        "T03 hook clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef)"
        if skill["kind"] == "hook"
        else "T02 switches"
    )
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    lines = [
        f"# 技能：{skill['id']}",
        "",
        f"**作用：** {skill['summary']}",
        "",
        f"**适用条件：** {skill['applies_when']}",
        "",
        f"**原理：** {skill['principle']}",
        "",
        f"**用法：** {skill['usage']}",
        "",
        f"**接口：** {manifest['interface']}",
        "",
        "**验证记录**（每次都是在该阶段独立通过完整确认的测量，不继承任何旧成绩）：",
        "",
        "| 阶段 | 方案 | 模型 | 提速 | 稳态提速 | 对比基准 |",
        "|---|---|---|---:|---:|---|",
    ]
    lines += [
        f"| {use['stage']} | {use['node']} | {use['model']} | {use['speedup']:.4f} | {use['steady']:.4f} | {use['measured_against']} |"
        for use in uses
    ]
    negative = validation["negative_outcomes"]
    if negative:
        lines += ["", "**没有收益或未通过检查的记录**（同样是从实验记录中统计的）：", ""]
        for outcome in negative:
            where = outcome.get("stage") or "直接迁移测量"
            if outcome.get("batch") is not None:
                where += f"（batch {outcome['batch']}，seq {outcome['seq']}）"
            detail = (
                f"，方案 {outcome['node']}：{outcome.get('outcome', outcome.get('status'))}"
                if outcome.get("node")
                else ""
            )
            speed = f"，速度比 {outcome['speedup']}" if outcome.get("speedup") is not None else ""
            check = (
                f"，{outcome['trajectory_check_20_updates']}"
                if outcome.get("trajectory_check_20_updates")
                else ""
            )
            lines.append(f"- 模型 {outcome['model']}，{where}{detail}{speed}{check}")
        lines += ["", "在这些条件下，除非方案包含了记录中没有的新机制，否则不建议复用。"]
    lines += [
        "",
        f"**来源：** {skill['origin']}",
        "",
        "本文件由 `build_skills.py` 生成；验证记录每次重新从实验记录中统计。",
    ]
    (folder / "SKILL.md").write_text("\n".join(lines) + "\n")
    return len(uses)


HOOK_SUMMARY = {
    "loss": "改写交叉熵的实现写法：数学定义不变，换一种等价写法减少多余的张量拷贝和类型转换。",
    "adamw_step": "用一个自写的优化器更新内核替换原生实现，公式不变。",
    "clipped_adamw_step": "把梯度裁剪的缩放并入 AdamW 更新内核。",
    "transfer_batch": "改变一批输入数据搬到设备上的方式，数值和顺序不变。",
    "on_step_end": "在每一步更新结束后执行一段宿主侧的回调。",
}


def discover():
    """Verified hook implementations that no curated skill covers, as new skills.

    Only the champion of a stage qualifies, and only with the full confirmation behind
    it. The explanatory text is generated from the record and marked as such: it has
    not been read or written by a person.

    A skill's identity is its implementation. Two stages can each have a champion
    called n04 with different code, so the id carries a short hash of the code;
    the same code found twice yields the same id and is written once.
    """
    covered = set()
    for entry in CURATED:
        if entry["kind"] == "hook":
            source, _ = implementation_of(entry)
            covered.add(
                code_identity({"hypothesis": "skill", "claim": "skill", "hooks": {entry["hook"]: source}})
            )
    found = {}
    for stage, state in records():
        champion = (state.get("stage") or {}).get("champion")
        node = next((n for n in state["nodes"] if n["id"] == champion), None)
        if not node or node.get("origin", stage) != stage:
            continue
        hooks = (node.get("recipe") or {}).get("hooks") or {}
        for hook, source in hooks.items():
            identity = code_identity({"hypothesis": "skill", "claim": "skill", "hooks": {hook: source}})
            if identity in covered or identity in found:
                # Same code as a curated skill, or as a champion of an earlier stage.
                continue
            node_id = node["id"]
            identifier = f"auto-{hook}-{node_id}-{identity[:8]}"
            found[identity] = {
                "id": identifier,
                "kind": "hook",
                "hook": hook,
                "implementation_sha256": identity,
                # The name earlier library versions used; archived stage records cite it.
                "recorded_in_archived_stages_as": f"auto-{hook}-{node_id}",
                "source": (stage, node_id),
                "entry": "implementation.py",
                "summary": HOOK_SUMMARY.get(hook, f"hook {hook} 的一个实现。")
                + f"（自动提取自 {stage} 的 {node_id}）",
                "applies_when": f"契约允许实现 hook {hook}，且训练设置与提取时的条件相近。适用范围尚未经人工确认。",
                "principle": "程序未归纳原理。提出该实现的模型当时的说明："
                + str(node.get("hypothesis") or "")[:400],
                "usage": f"实现是 hook {hook} 的源码，可以直接复用或改写；改写后必须重新通过数值检查和独立重算。",
                "origin": f"自动提取：{stage} 的冠军方案 {node_id} 通过了完整确认。说明文字由程序根据记录生成，未经人工复核。",
            }
    return list(found.values())


if __name__ == "__main__":
    skills = CURATED + discover()
    known = {entry["id"] for entry in skills}
    assert len(known) == len(skills), "duplicate skill id"
    for entry in skills:
        print(f"{entry['id']}: {write_skill(entry)} fully confirmed use(s)")
