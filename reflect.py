"""Collect events worth reflecting on, and write notes about them.

Which events exist is decided from the experiment record by this program; what to
make of an event is written by the research model in the agent container, under the
checks in `experiment/reflect.py` (cite the facts, invent no number, state no cause
as fact). Notes are appended to `experience/reflections.json` and are then handed to
the model as part of the experience base.

    python3 reflect.py            # list pending events
    python3 reflect.py --write    # write a note for each pending event (calls the model)

An event is pending until a note with the same event id exists, so nothing is
reflected twice.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from experiment.experience import NO_GAIN_SPEEDUP, load_reflections, load_skills  # noqa: E402

NOTES = ROOT / "experience" / "reflections.json"


def pending_events():
    """Events the record supports, without a note yet."""
    events = []
    for skill in load_skills():
        validation = skill.get("validation") or {}
        transfers = [o for o in validation.get("negative_outcomes", []) if o.get("no_gain")]
        for transfer in transfers:
            model = transfer.get("model")
            confirmed = sorted({use["model"] for use in validation.get("verified_uses", [])})
            facts = [
                {
                    "id": "f1",
                    "text": "技能 "
                    + skill["id"]
                    + " 的实现已在模型规模 "
                    + "、".join(confirmed)
                    + " 上通过完整确认"
                    + (
                        ""
                        if not validation.get("verified_uses")
                        else f"，其中一次的稳态提速为 {validation['verified_uses'][0]['steady']}（相对 {validation['verified_uses'][0]['measured_against']}）"
                    ),
                },
                {"id": "f2", "text": f"同一份实现原样用于模型规模 {model}，没有调用模型重新生成代码"},
                {
                    "id": "f3",
                    "text": f"在 {model} 上相对该任务当前最优配置的四组交替测速中位数为 {transfer['speedup']}",
                },
                {"id": "f4", "text": "判定提速的噪声门槛为 " + f"{NO_GAIN_SPEEDUP - 1:.0%}"},
            ]
            if transfer.get("trajectory_check_20_updates"):
                facts.append(
                    {
                        "id": "f5",
                        "text": f"在 {model} 上的 20 步数值对比未通过：{transfer['trajectory_check_20_updates']}",
                    }
                )
            if transfer.get("audit_trajectory_check") == "accepted":
                facts.append({"id": "f6", "text": f"同一实现在 {model} 上的 6 步数值审计通过"})
            fork = transfer.get("update_7_from_a_shared_state") or {}
            if fork.get("update_7_loss_and_grad_norm_depend_only_on_the_saved_state"):
                facts.append(
                    {
                        "id": "f7",
                        "text": "诊断实验：分别保存两种实现各运行到第 6 步后的状态，再从同一个状态出发用两种实现各执行第 7 步。"
                        "第 7 步的 loss 和梯度范数只取决于出发时的状态，与第 7 步使用哪种实现无关",
                    }
                )
                facts.append(
                    {
                        "id": "f8",
                        "text": (
                            "从同一状态出发，第 7 步之后两种实现的参数总和的相对差异在百万分之一量级"
                            if abs(
                                fork["runs"]["A-native-to-native"]["parameter_sum_after_update_7"]
                                - fork["runs"]["A-native-to-fused"]["parameter_sum_after_update_7"]
                            )
                            / fork["runs"]["A-native-to-native"]["parameter_sum_after_update_7"]
                            < 1e-5
                            else "从同一状态出发，第 7 步之后两种实现的参数总和不同"
                        ),
                    }
                )
            events.append(
                {
                    "id": f"transfer-without-gain:{skill['id']}:{model}",
                    "event": f"技能 {skill['id']} 迁移到 {model} 后没有提速",
                    "skill": skill["id"],
                    "facts": facts,
                }
            )
    # A skill confirmed on a workload (the first confirmation of a new skill, and
    # every confirmation on a further workload), once per workload.
    for skill in load_skills():
        if skill["kind"] != "hook":
            continue
        uses = (skill.get("validation") or {}).get("verified_uses") or []
        for index, use in enumerate(uses):
            workload = f"{use['model']}（batch {use.get('batch', 2)}，seq {use.get('seq', 512)}）"
            facts = [
                {
                    "id": "c1",
                    "text": f"技能 {skill['id']} 的实现{('' if index == 0 else '在另一个负载上同样')}通过完整确认：{workload}",
                },
                {
                    "id": "c2",
                    "text": f"综合提速 {use['speedup']}，稳定运行阶段提速 {use['steady']}，对比基准是 {use.get('measured_against')}",
                },
                {"id": "c3", "text": "四组交替测速、留出数据重跑和中断后续跑检查全部通过"},
            ]
            event = "通过完整确认" if index == 0 else "迁移到新的负载后通过完整确认"
            if index:
                first = uses[0]
                facts.append(
                    {
                        "id": "c4",
                        "text": f"该技能此前已在 {first['model']}（batch {first.get('batch', 2)}，seq {first.get('seq', 512)}）上通过完整确认",
                    }
                )
            events.append(
                {
                    "id": f"skill-confirmed:{skill['id']}:{use['model']}:{use.get('batch', 2)}x{use.get('seq', 512)}",
                    "event": f"技能 {skill['id']} {event}",
                    "skill": skill["id"],
                    "facts": facts,
                }
            )
    done = {note["id"] for note in load_reflections()}
    # One note per event, however many confirmations of the same skill on the same workload.
    unique = {}
    for event in events:
        unique.setdefault(event["id"], event)
    return [event for key, event in unique.items() if key not in done]


def write(event):
    """Ask the research model for a note; keep it only if it passes the checks."""
    saved = ROOT / "我的ai信息.md"
    config = saved if saved.is_file() else ROOT.parent / "我的ai信息.md"
    command = [
        "docker",
        "run",
        "--rm",
        "-i",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--tmpfs",
        "/tmp:rw,nosuid,nodev,size=512m",
        "-v",
        f"{ROOT / 'experiment'}:/lab:ro",
        "-v",
        f"{config}:/run/secrets/model_config:ro",
        json.loads((ROOT / "runs/t01-stage-dd48a12b3a4e-r115/campaign.json").read_text())["agent"]["id"],
        "python",
        "/lab/reflect.py",
    ]
    reply = subprocess.run(
        command, input=json.dumps(event, ensure_ascii=False), text=True, capture_output=True, timeout=300
    )
    line = next((item for item in reply.stdout.splitlines() if item.startswith("{")), "{}")
    answer = json.loads(line)
    if "note" not in answer:
        return None, answer.get("error", "no note was produced")
    return {**answer["note"], "model": answer["model"]}, None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    events = pending_events()
    if not args.write:
        print(
            json.dumps(
                [{"id": e["id"], "facts": len(e["facts"])} for e in events], indent=2, ensure_ascii=False
            )
        )
        sys.exit(0)
    notes = load_reflections()
    for event in events:
        note, error = write(event)
        if note is None:
            print(f"{event['id']}: no note written ({error})")
            continue
        notes.append(
            {
                **note,
                "id": event["id"],
                "event": event["event"],
                "skill": event["skill"],
                "facts": event["facts"],
                "origin": "由研发模型撰写；所依据的事实来自实验记录，数字和因果表述由可信程序检查",
            }
        )
        print(f"{event['id']}: note written")
        NOTES.write_text(json.dumps(notes, indent=2, ensure_ascii=False) + "\n")
