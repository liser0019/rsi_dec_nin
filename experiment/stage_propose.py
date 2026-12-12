"""Bounded, task-local model input for continuation, Debug and the blind control."""

import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from types import SimpleNamespace

from dojo.core.solvers.llm_helpers.backends.lite_llm import LiteLLMClient
from dojo.solvers.evo.experience import compute_parent_utilities
from contract import BASELINE
from stage_recipe import proposal_recipe, stage_identity, stage_validate


def brief(request):
    rows = request["history"]
    base = request["anchor"]
    rng = random.Random(request["index"] + 42)
    op = request["operation"]
    parent = base
    second = None
    if op == "Debug":
        parent = next(r for r in rows if r["id"] == request["repair"])
    elif op == "Crossover":
        # Two numerically-valid ancestors whose plans differ on at least two fields,
        # so the model has something to take from each. Plans that differ only in
        # the CE expression cannot be merged (one field), so they are never paired.
        # Prefer pairs with at least one *untried* merge: a pair whose every
        # field-wise combination already exists can only produce a duplicate.
        seen = set(request.get("seen", []))
        from stage_recipe import stage_identity

        def mergeable(r):
            diffs = [k for k in r["recipe"] if r["recipe"][k] != base["recipe"].get(k)]
            return r.get("scout") is not None and len(diffs) >= 1

        valid = [r for r in rows if mergeable(r)]
        valid = sorted(valid, key=lambda r: -r["scout"])
        pair = None
        fallback = None
        for i, a in enumerate(valid[:6]):
            for b in valid[i + 1 : 6]:
                differing = [
                    k for k in set(a["recipe"]) | set(b["recipe"]) if a["recipe"].get(k) != b["recipe"].get(k)
                ]
                if len(differing) < 2:
                    continue
                if fallback is None:
                    fallback = (a, b)
                # is at least one field-wise mix of a and b not yet measured?
                untried = False
                for k in differing:
                    for take_a in (True, False):
                        merged = {**a["recipe"]}
                        merged[k] = a["recipe"].get(k) if take_a else b["recipe"].get(k)
                        if stage_identity(merged) not in seen:
                            untried = True
                if untried:
                    pair = (a, b)
                    break
            if pair:
                break
        if pair is None and fallback is not None:
            pair = fallback
        if pair is None:
            op = "Improve"
        else:
            parent, second = pair
    if op == "Improve" and not request["first"]:
        eligible = [base] + [
            r for r in rows if r.get("reference") == base["id"] and r.get("scout") is not None
        ]
        family = {}
        for row in eligible:
            score = 1.0 if row["id"] == base["id"] else row["scout"]
            family[row["id"]] = SimpleNamespace(
                id=row["id"],
                code=row["recipe"]["ce"],
                metric=SimpleNamespace(value=score),
                parents=[family[row["parent"]]] if row.get("parent") in family else [],
            )
        # Exploration knob: novelty weight is lowered (0.25 -> 0.1) so that proven
        # high scorers are reused more often; branches that produced children without
        # any improvement are further down-weighted.
        stale = Counter(
            r.get("parent")
            for r in rows
            if r.get("scout") is not None and r["scout"] <= 1.0 + request.get("noise", 0.02)
        )
        utilities = compute_parent_utilities(
            list(family.values()), lower_is_better=False, weights={"novelty": 0.1}
        )
        for item in utilities:
            if stale.get(item["node_id"], 0) >= 2:
                item["utility"] -= 0.3 * min(stale[item["node_id"]] - 1, 3)
        total = sum(math.exp(u["utility"]) for u in utilities)
        for item in utilities:
            item["probability"] = math.exp(item["utility"]) / total
        selected = rng.choices(
            [x["node_id"] for x in utilities], weights=[x["probability"] for x in utilities]
        )[0]
        parent = next(r for r in eligible if r["id"] == selected)
    packet = {
        "operation": op,
        "parent": {"id": parent["id"], "recipe": parent["recipe"]},
        "profile_of_start": request["profile"],
        "reference_id": base["id"],
    }
    if second is not None:
        packet["second_parent"] = {
            "id": second["id"],
            "recipe": second["recipe"],
            "scout": second.get("scout"),
        }
        # Tell the model exactly which fields differ, so it takes one side of each
        # instead of having to diff two full plans (and instead of copying one whole).
        a, b = parent["recipe"], second["recipe"]
        packet["fields_that_differ"] = {
            k: {"parent": a.get(k), "second_parent": b.get(k)}
            for k in set(a) | set(b)
            if a.get(k) != b.get(k)
        }
    if op != "Independent":
        peers = [r for r in rows if r["id"] != parent["id"] and r.get("scout") is not None]

        def relevance(row):
            distance = sum(
                row["recipe"].get(k) != parent["recipe"].get(k)
                for k in set(row["recipe"]) | set(parent["recipe"])
            )
            return (distance, -row["scout"])

        examples = []
        for r in sorted(peers, key=relevance)[:2]:
            delta = {
                k: r["recipe"].get(k, "default")
                for k in set(parent["recipe"]) | set(r["recipe"])
                if parent["recipe"].get(k) != r["recipe"].get(k)
            }
            examples.append(
                dict(
                    id=r["id"],
                    changes_from_parent=delta,
                    scout=r["scout"],
                    against=r.get("reference", "baseline"),
                )
            )
        packet["two_scout_comparisons_not_verified"] = examples
        failed = parent if op == "Debug" else next((r for r in reversed(rows) if r.get("error")), None)
        if failed:
            packet["one_failure"] = {"id": failed["id"], "error": failed["error"][:400]}
    return parent, packet


# Read-only source made available to the model when T03_SOURCE_TOOLS=1: the training
# framework, the parts of torch that implement FSDP / the optimizer / clipping, and
# the evaluator's own worker. Nothing here can write or reach measurement data.
SOURCE_ROOTS = {"torchtitan": "/src/torchtitan", "torch": "/src/torch", "evaluator": "/lab"}
MAX_TOOL_CALLS = 8
MAX_TOOL_RESULT_CHARS = 6000
_SOURCE_CACHE = {}


def _root(root):
    import pathlib

    base = SOURCE_ROOTS.get(root)
    return pathlib.Path(base) if base and pathlib.Path(base).is_dir() else None


def search_source(query, root):
    """Regex search over the Python sources under one root: "path:line: text"."""
    import re

    base = _root(root)
    if base is None:
        return {
            "error": f"unknown or unavailable root {root!r}; available: {[k for k in SOURCE_ROOTS if _root(k)]}"
        }
    try:
        pattern = re.compile(query)
    except re.error as exc:
        return {"error": f"invalid regular expression: {exc}"}
    matches = []
    for path in sorted(base.rglob("*.py")):
        key = str(path)
        if key not in _SOURCE_CACHE:
            try:
                _SOURCE_CACHE[key] = path.read_text(errors="replace").splitlines()
            except OSError:
                _SOURCE_CACHE[key] = []
        for number, line in enumerate(_SOURCE_CACHE[key], 1):
            if pattern.search(line):
                matches.append(f"/{root}/{path.relative_to(base)}:{number}: {line.strip()[:200]}")
                if len(matches) >= 40:
                    return {"matches": matches, "truncated": True}
    return {"matches": matches, "truncated": False}


def read_source(path, start=1, end=80):
    """Up to 120 lines of one file, addressed as /<root>/<relative path>."""
    root, _, rest = str(path).lstrip("/").partition("/")
    base = _root(root)
    if base is None:
        return {"error": f"unknown or unavailable root {root!r}"}
    target = (base / rest).resolve()
    if not str(target).startswith(str(base.resolve()) + "/") or not target.is_file():
        return {"error": f"no such file under /{root}: {rest}"}
    try:
        start = max(1, int(start))
        end = max(start, int(end))
    except (TypeError, ValueError):
        return {"error": "start and end must be integers"}
    lines = target.read_text(errors="replace").splitlines()
    window = [f"{i}: {lines[i - 1]}" for i in range(start, min(end, start + 119, len(lines)) + 1)]
    return {"path": str(path), "total_lines": len(lines), "lines": window}


def inspect_profile(operator, profile):
    """Where one operator's GPU time is spent, by call site."""
    if not isinstance(operator, str) or not operator:
        return {"error": "args.operator is required, e.g. 'aten::copy_'"}
    sites = (profile.get("call_sites") or {}).get(operator)
    if sites is None:
        return {
            "error": "not a leading operator in this profile",
            "leading": [entry["op"] for entry in profile.get("top_ops", [])],
        }
    top = next((entry for entry in profile.get("top_ops", []) if entry["op"] == operator), {})
    return {
        "op": operator,
        "share_of_kernel_time_pct": top.get("pct"),
        "ms_per_update": round(top.get("ms", 0) / 2, 2),
        "call_sites": sites,
        "unit": profile.get("unit"),
    }


def run_tool(name, arguments, profile):
    arguments = arguments if isinstance(arguments, dict) else {}
    if name == "search_source":
        return search_source(str(arguments.get("query", "")), arguments.get("root", "torch"))
    if name == "read_source":
        return read_source(arguments.get("path", ""), arguments.get("start", 1), arguments.get("end", 80))
    if name == "inspect_profile":
        return inspect_profile(arguments.get("operator"), profile)
    return {
        "error": f"unknown tool {name!r}",
        "available": ["search_source", "read_source", "inspect_profile"],
    }


def research(messages, client, profile, require=False):
    """Let the model investigate before proposing. Each turn is one JSON tool call; a
    reply without a "tool" key ends the investigation and is returned as the proposal.

    With `require`, a proposal offered before any investigation is sent back once with
    a reminder to look first (measured: offered the tools, this model skipped them)."""
    calls, usage_total, reply = [], 0, None
    reminded = False
    for _ in range(MAX_TOOL_CALLS):
        reply, usage = client.query(
            messages,
            max_tokens=2600,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        )
        usage_total += usage["total_tokens"]
        try:
            step = json.loads(reply) if isinstance(reply, str) else reply
        except (TypeError, ValueError):
            step = None
        if not isinstance(step, dict) or "tool" not in step:
            if require and not calls and not reminded:
                reminded = True
                messages.append(
                    {
                        "role": "user",
                        "content": "请先使用工具调查当前实现的剩余开销（至少调用一次 search_source / read_source / "
                        "inspect_profile，建议 2 到 4 次），再根据调查结果提出方案。现在请输出一个工具调用。",
                    }
                )
                reply = None
                continue
            return reply, calls, usage_total
        result = run_tool(step.get("tool"), step.get("args"), profile)
        calls.append(
            {
                "tool": step.get("tool"),
                "args": step.get("args"),
                "status": "error" if "error" in result else "ok",
            }
        )
        messages.append(
            {
                "role": "user",
                "content": json.dumps(
                    {"tool": step.get("tool"), "args": step.get("args"), "result": result}, ensure_ascii=False
                )[:MAX_TOOL_RESULT_CHARS],
            }
        )
        reply = None
    messages.append(
        {
            "role": "user",
            "content": "工具调用次数已用完。请停止调查，直接输出最终方案 JSON（不含 tool 字段）。",
        }
    )
    return reply, calls, usage_total


def run_hooks(req, parent, packet):
    """T03: the model writes hook code. Same model client, same envelope shape, so
    the controller, ledger and dashboard need no special cases."""
    from hooks_contract import HOOK_SPECS, code_identity, validate as validate_hooks

    specs = "\n".join(f"- {k}:\n  {v[0]}" for k, v in HOOK_SPECS.items())
    second = req.get("second_parent")
    crossover = second is not None
    prompt = (
        f"在 GB10 优化固定的 Qwen3-{os.environ['T01_MODEL']} 预训练（batch={os.environ.get('T01_SHAPE', '2x512').replace('x', ', seq=')}）。"
        "你可以实现下面任意一个或多个 hook（函数），系统会在训练的固定位置调用它们：\n" + specs + "\n"
        "硬约束（违反会被拒绝）：可以 import torch、triton 及其子模块和 gc（不能 import其他库）；"
        "可用 torch、F(torch.nn.functional)、gc（仅 gc.collect）、triton、tl(triton.language) 及基础函数；"
        "不能访问 trainer 的任何属性；不能读写文件；"
        "不能改变模型结构、数据顺序、批量、精度、学习率、更新次数、损失与优化器的数学定义。\n"
        "你可以写底层 GPU 内核：用 @triton.jit 定义内核函数（内核里只能用 tl.*），再在 hook 里调用。"
        "Triton 注意事项：内核语言不支持张量的 ** 幂运算，标量幂请用 triton.language.extra.libdevice.pow；"
        "所有指针按一维张量处理，边界必须用 mask（off < n）保护；FSDP2 下参数/梯度/状态是 DTensor，"
        "系统已自动转成本地分片张量，直接当一维张量用即可。\n"
        "若实现 adamw_step 或 clipped_adamw_step：params/grads/exp_avg/exp_avg_sq 是四个列表（第 i 项是第 i 个张量的本地分片，"
        "长度可以不同），step 是整数；必须原地更新这四个列表里的张量，严格实现 m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g; "
        "p-=lr*((m/(1-b1**step))/(sqrt(v/(1-b2**step))+eps)+wd*p)。"
        "使用 clipped_adamw_step 时 grads 是未缩放的梯度，必须先计算 g = g * clip_coef（FP32）；它与 adamw_step 不能同时提交。"
        "验证按三个已知正确实现的实测差异校准：loss 相对偏差需 ≤5e-3 且不单调发散，优化器状态由独立重算核对。\n"
        "训练数学固定，所以 loss 与梯度范数必须与基线一致（允许极小浮点差异）。\n"
        "研发方式（重要）：\n"
        "- parent_implementation 是当前父代的完整实现：base_plan 是它依赖的配置（你不能修改），hooks 是它的全部 hook 源码。"
        "请基于它改进：只输出你要新增或改写的 hook，不必重复没有改动的 hook，系统会自动保留父代其余的 hook。"
        "改写已有 hook 时输出完整的新源码。\n"
        + (
            "- 本次是 Crossover：second_parent_implementation 是另一个数值正确的实现。两个父代在至少两个 hook 上不同，"
            "请从两个父代中各选取至少一个不同的 hook（也可以在其基础上修改），组合成一个新实现；新实现不能与任何一个父代完全相同。\n"
            if crossover
            else ""
        )
        + "- history 是最近的尝试：hypothesis 是当时的思路，changed_hooks 是它实际新增或改写的 hook（其余为继承），"
        "scout 是速度比（null 表示没有通过数值检查），reference 是该成绩的对比基准：只有 reference 等于当前起点的成绩才能直接比较。"
        "feedback 说明被拒绝的原因。不要重复已经失败、且失败原因仍然存在的做法。\n"
        "- directions 按每个方案实际改动的 hook 统计了尝试次数、通过数值检查的次数和最好成绩。某个方向如果已有至少 5 个通过数值检查的实现、"
        "但最好成绩都不超过 1.01，除非你有机制上完全不同的新思路，否则请换一个方向。\n"
        "- profile_of_start 是当前起点的耗时分布，仅供参考：占比高不等于有优化空间。其中 call_sites 给出前几个耗时操作按"
        "调用位置的分解，请结合它判断耗时发生在哪一步。\n"
        "- 如果提供了 experience：lessons 是过往实验沉淀的经验（每条都附有证据），record 是从实验记录自动统计的已确认改进、"
        "没有收益的方向和反复出现的失败原因。请先阅读它们再决定方向；它们描述的是当时的条件，是否适用于当前实现仍需你判断。"
        + req.get("experience", {}).get("skill_use", "")
        + "\n- 如果提供了 reflections：它们是对过往实验事件的复盘笔记，由模型撰写，所依据的事实和数字已由程序核对。"
        "其中标明为猜测的部分尚未验证，不要当作事实使用。\n" + "\n"
        "只输出 JSON：{hypothesis, claim, hooks}（使用了 reuse_skill 时可以省略 hooks）。hypothesis 说明改了什么、为什么可能更快；"
        "claim 说明为什么认为这不改变训练数学；hooks 是 {hook名: 函数源码}，只包含你新增或改写的 hook。\n"
    )
    packet = {"operation": "Crossover" if crossover else "Improve", "reference_id": req["anchor"]["id"]}
    if req.get("profile"):
        packet["profile_of_start"] = req["profile"]

    def implementation(node):
        return {
            "id": node["id"],
            "base_plan": req.get("base_plan"),
            "hooks": (node.get("recipe") or {}).get("hooks", {}),
            "scout": 1.0 if node["id"] == req["anchor"]["id"] else node.get("scout"),
        }

    if req.get("experience"):
        packet["experience"] = req["experience"]
    packet["parent_implementation"] = implementation(parent)
    if crossover:
        packet["second_parent_implementation"] = implementation(second)
    # What the model needs to change DIRECTION, not just its code: each attempt's
    # idea and the reason it was rejected, plus a per-direction tally.
    history = []
    for r in req.get("history", []):
        feedback = (r.get("feedback") or r.get("error") or "")[:300]
        if not (r.get("recipe") or feedback):
            continue
        history.append(
            {
                "id": r["id"],
                "hooks": list((r.get("recipe") or {}).get("hooks", {})),
                # Hooks this attempt added or rewrote; the rest were inherited.
                "changed_hooks": r.get("changed_hooks") or list((r.get("recipe") or {}).get("hooks", {})),
                "reference": r.get("reference"),
                "scout": r.get("scout"),
                "hypothesis": str(r.get("hypothesis") or "")[:200],
                "feedback": feedback,
            }
        )
    packet["history"] = history[-12:]
    tally = {}
    for hook in HOOK_SPECS:
        rows = [r for r in history if hook in r["changed_hooks"]]
        passed = [r["scout"] for r in rows if r.get("scout") is not None]
        tally[hook] = {
            "attempts": len(rows),
            "passed_numerics": len(passed),
            "failed": len(rows) - len(passed),
            "best_speedup": max(passed) if passed else None,
        }
    packet["directions"] = tally
    envelope_text = prompt + json.dumps(packet, ensure_ascii=False)
    messages = [{"role": "user", "content": envelope_text}]
    client = LiteLLMClient(
        SimpleNamespace(
            model_id=os.environ["OPENMLE_MODEL_ID"],
            base_url=os.environ["SGLANG_BASE_URL"],
            provider="openai",
            use_azure_client=False,
        )
    )
    usage_total, candidate, error, calls = 0, None, None, []
    if req.get("tools") and any(_root(k) for k in SOURCE_ROOTS):
        messages.append(
            {
                "role": "user",
                "content": "在提出方案之前，你可以先用只读工具调查（最多 "
                f"{MAX_TOOL_CALLS} 次）。每次只输出一个 JSON 对象：\n"
                '{"tool":"search_source","args":{"query":"<正则表达式>","root":"torchtitan|torch|evaluator"}} 搜索源码；\n'
                '{"tool":"read_source","args":{"path":"/<root>/<相对路径>","start":1,"end":80}} 阅读一个文件（每次最多 120 行）；\n'
                '{"tool":"inspect_profile","args":{"operator":"aten::copy_"}} 查询某个耗时操作发生在哪些调用位置。\n'
                "系统会把结果作为下一条消息返回。调查结束后，直接输出最终方案 JSON（不含 tool 字段）。",
            }
        )
        reply, calls, used = research(
            messages, client, req.get("profile") or {}, require=req.get("tools") == "require"
        )
        usage_total += used
    else:
        reply = None
    seen = set(req.get("seen", []))
    seen_code = set(req.get("seen_code", []))
    parent_hooks = (parent.get("recipe") or {}).get("hooks", {})
    second_hooks = (second or {}).get("recipe", {}).get("hooks", {}) if crossover else {}
    for attempt in range(3):
        if reply is None:
            reply, usage = client.query(
                messages,
                max_tokens=2600,
                response_format={"type": "json_object"},
                extra_body={"thinking": {"type": "disabled"}},
            )
            usage_total += usage["total_tokens"]
        try:
            plan = json.loads(reply) if isinstance(reply, str) else reply
            submitted = dict(plan.get("hooks") or {}) if isinstance(plan, dict) else {}
            reused = plan.get("reuse_skill") if isinstance(plan, dict) else None
            if reused is not None:
                # Executable skill: the implementation comes from the repository's skill
                # library, never from the model's output. It is only a candidate and goes
                # through the same audit, timing and confirmation as any other.
                skill = next(
                    (
                        s
                        for s in (req.get("experience") or {}).get("skills") or []
                        if s["id"] == reused and s.get("hook")
                    ),
                    None,
                )
                if skill is None:
                    raise ValueError(f"不能复用技能 {reused!r}（不存在、不可执行，或本阶段未启用技能）")
                # Applicability is decided by the program from the record, not by the
                # model: a skill with a measured "no gain" or a failed check on this
                # model size is not offered for unchanged reuse.
                if str(skill.get("applicability", "")).startswith("not_recommended"):
                    raise ValueError(
                        f"技能 {reused!r} 在本任务的模型规模上已有“没有提速”或“未通过数值检查”的记录，不能原样复用。"
                        "如果你有记录中没有的新机制，请自己写出完整代码。"
                    )
                submitted = {skill["hook"]: skill["implementation"], **submitted}
            if not submitted:
                raise ValueError("必须至少提交一个要新增或改写的 hook，或用 reuse_skill 复用一个技能")
            # The child is the parent plus whatever the submission adds or rewrites.
            recipe = validate_hooks(
                {
                    "hypothesis": plan.get("hypothesis"),
                    "claim": plan.get("claim"),
                    "hooks": {**parent_hooks, **submitted},
                }
            )
            if stage_identity(recipe) in seen:
                raise ValueError("提交与既有方案完全相同")
            if code_identity(recipe) in seen_code:
                raise ValueError("实现代码与既有方案完全相同（只改说明文字不算新方案）")
            if crossover:
                differing = [
                    k
                    for k in set(parent_hooks) | set(second_hooks)
                    if parent_hooks.get(k) != second_hooks.get(k)
                ]
                from_a = [k for k in differing if recipe["hooks"].get(k) == parent_hooks.get(k)]
                from_b = [k for k in differing if recipe["hooks"].get(k) == second_hooks.get(k)]
                if not from_a or not from_b:
                    raise ValueError(
                        f"Crossover 必须从两个父代各继承至少一个不同的 hook（有差异的 hook: {differing}；"
                        f"取自 parent: {from_a}，取自 second_parent: {from_b}）"
                    )
            candidate = {
                "recipe": recipe,
                "hypothesis": recipe["hypothesis"],
                "changed_hooks": sorted(submitted),
                **({"reused_skill": reused} if reused is not None else {}),
            }
            error = None
            break
        except (ValueError, TypeError, SyntaxError, KeyError) as exc:
            error = f"{type(exc).__name__}: {str(exc)[:220]}"
            if attempt < 2:
                messages = messages[: 2 if calls else 1] + [{"role": "user", "content": envelope_text}]
                messages.append(
                    {"role": "user", "content": f"上一版被拒绝：{error}。请修正后重新输出完整 JSON。"}
                )
            reply = None
    envelope = json.dumps(messages, ensure_ascii=False)
    print(
        json.dumps(
            dict(
                parent=parent["id"],
                operation=packet["operation"],
                proposal=candidate,
                changed_hooks=candidate["changed_hooks"] if candidate else None,
                error=error,
                context=packet,
                tool_calls=calls,
                messages=messages,
                prompt_bytes=len(envelope.encode()),
                prompt_sha256=hashlib.sha256(envelope.encode()).hexdigest(),
                model=os.environ["OPENMLE_MODEL_ID"],
                api_tokens=usage_total,
                api_calls=attempt + 1 + len(calls) + (1 if calls and reply is not None else 0),
            ),
            ensure_ascii=False,
        )
    )


def run():
    req = json.load(sys.stdin)
    if os.environ.get("T01_IMPL") == "3":
        # T03 builds its own history packet; the T02 parent-selection tree in
        # brief() reads recipe["ce"], which hook plans do not have.
        parent = req.get("parent") or {"id": req["anchor"]["id"], "recipe": req["anchor"]["recipe"]}
        return run_hooks(req, parent, {})
    parent, packet = brief(req)
    debug = req["operation"] == "Debug"
    crossover = req["operation"] == "Crossover"
    response_contract = (
        "本次专门修复父代的 CE 错误。只输出两个 JSON 字段：hypothesis（解释错误及修法）和 ce（修复后的表达式）。"
        "不要返回 recipe，也不要选其他开关。即使修复等于一个已知正确实现也可以，系统会复用证据。"
        if debug
        else (
            "本次是 Crossover：parent 与 second_parent 是两个数值正确但设置不同的方案，fields_that_differ 列出了它们在每个字段上的取值。"
            "请生成一个新方案：对每个有差异的字段，从 parent 或 second_parent 中选一个取值，必须两边都至少选中一项；"
            "没有差异的字段保持不变。只输出 JSON: hypothesis(说明选了哪些字段及理由), recipe(完整配置)。"
            "新方案不能与任何一个父代完全相同。"
            if crossover
            else "提出一个未经测试的实现。只输出 JSON: hypothesis(简短中文可检验假设), recipe(完整配置)。"
            "activation_checkpoint 可为 none/selective/full；optimizer 为 fused/foreach/for-loop。"
        )
    )
    if os.environ.get("T01_IMPL") == "2" and not (debug or crossover):
        response_contract += (
            "recipe 的可选字段与取值：activation_checkpoint=none/selective/full；optimizer_impl=fused/foreach；"
            "blas_backend=default/cublaslt；data_transfer=eager/pinned/prefetch；gc_interval=50/200；"
            "fsdp_reshard_after_forward=default/never（never 表示前向后保留已聚合的 bf16 参数，反向不再重新聚合）；"
            "grad_reduce_impl=fsdp/alias（alias 表示单卡时梯度汇总只拷贝一次，省去除以 1 和再拷贝一遍，数值逐位相同）；"
            "ce 为交叉熵表达式。只改动你认为能提速的字段。profile_of_start.call_sites 给出前几个耗时操作"
            "按调用位置的分解：同一个操作名可能来自完全不同的工作（参数聚合、精度转换、数据搬运等），"
            "请先看清耗时发生在哪个位置，再决定改哪个字段；未尝试过的字段与已多次尝试的字段同样值得考虑。"
        )
    prompt = (
        f"在 GB10 优化固定的 Qwen3-{os.environ['T01_MODEL']} 预训练，"
        f"batch=2, seq=512, 数学、精度、数据、更新次数固定。{response_contract}"
        "ce 为 FP32 summed CE 表达式，输入 pred[B,S,V], labels[B,S], ignore_index=-100，"
        "仅可用 F.cross_entropy/log_softmax/nll_loss 和 flatten/view/reshape/float/size/contiguous。"
        "基于 profile 本阶段仅新增一个开关 blas_backend=default 或 cublaslt，不能改变 dtype。"
        "Debug 必须保留父代其它开关，只修复 CE 表达式。初测不等于正式收益。\n"
    )
    messages = [{"role": "user", "content": prompt + json.dumps(packet, ensure_ascii=False)}]
    client = LiteLLMClient(
        SimpleNamespace(
            model_id=os.environ["OPENMLE_MODEL_ID"],
            base_url=os.environ["SGLANG_BASE_URL"],
            provider="openai",
            use_azure_client=False,
        )
    )
    usage_total = 0
    seen = set(req["seen"])
    error = None
    candidate = None
    max_attempts = 1 if req["operation"] == "Debug" else 2
    for attempt in range(max_attempts):
        reply, usage = client.query(
            messages,
            max_tokens=1100,
            response_format={"type": "json_object"},
            extra_body={"thinking": {"type": "disabled"}},
        )
        usage_total += usage["total_tokens"]
        try:
            proposed = json.loads(reply)
            recipe = proposal_recipe(proposed, req["operation"], parent["recipe"])
            hypothesis = proposed["hypothesis"]
            if not isinstance(hypothesis, str) or not hypothesis.strip():
                raise ValueError("需要一句可检验的假设")
            if stage_identity(recipe) in seen and not debug:
                raise ValueError("提交与既有方案完全相同")
            if "blas_backend" in recipe and not req["profile"]["allow_blas"]:
                raise ValueError("本次采样未支持开放 BLAS 选项")
            if crossover:
                a, b = parent["recipe"], packet["second_parent"]["recipe"]
                differing = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
                from_a = [k for k in differing if recipe.get(k) == a.get(k)]
                from_b = [k for k in differing if recipe.get(k) == b.get(k)]
                if stage_identity(recipe) in (stage_identity(a), stage_identity(b)):
                    raise ValueError("Crossover 结果与某个父代完全相同")
                if not from_a or not from_b:
                    raise ValueError(
                        f"Crossover 必须从两个父代各继承至少一项不同的设置（差异数据: {differing}；"
                        f"本次取自 parent: {from_a}，取自 second_parent: {from_b}）"
                    )
            candidate = {"recipe": recipe, "hypothesis": hypothesis[:500]}
            error = None
            break
        except (ValueError, TypeError, SyntaxError, KeyError) as exc:
            error = str(exc)[:200]
            if attempt + 1 < max_attempts:
                # No score/history leakage: only offer unevaluated implementations.
                # Build options from the active contract's defaults so the schema can
                # never go stale (T01 recipes vs T02 plans).
                if os.environ.get("T01_IMPL") == "2":
                    from impl_contract import DEFAULTS as PLAN_DEFAULTS
                else:
                    PLAN_DEFAULTS = {"activation_checkpoint": "selective", "optimizer": "fused"}
                options = []
                for ac in ("none", "selective", "full"):
                    for opt in ("fused", "foreach"):
                        for blas in (
                            ("default", "cublaslt") if req["profile"]["allow_blas"] else ("default",)
                        ):
                            for ce in [
                                BASELINE["ce"],
                                parent["recipe"]["ce"],
                                "F.cross_entropy(pred.float().reshape(-1,pred.size(-1)),labels.reshape(-1),reduction='sum')",
                                "F.nll_loss(F.log_softmax(pred.flatten(0,1).float(),dim=-1),labels.flatten(0,1),reduction='sum')",
                            ]:
                                candidate_plan = {
                                    **PLAN_DEFAULTS,
                                    "activation_checkpoint": ac,
                                    "ce": ce,
                                    "blas_backend": blas,
                                }
                                candidate_plan[
                                    "optimizer_impl" if "optimizer_impl" in PLAN_DEFAULTS else "optimizer"
                                ] = opt
                                entry = stage_validate(candidate_plan)
                                if (
                                    req["operation"] == "Debug"
                                    and {**parent["recipe"], "ce": entry["ce"]} != entry
                                ):
                                    continue
                                if stage_identity(entry) not in seen and entry not in options:
                                    options.append(entry)
                random.Random(req["index"]).shuffle(options)
                if crossover:
                    # Offer only genuine field-wise mixes of the two parents that
                    # have never been measured, so the retry cannot be a duplicate.
                    a, b = parent["recipe"], packet["second_parent"]["recipe"]
                    differing = [k for k in set(a) | set(b) if a.get(k) != b.get(k)]
                    mixes = []
                    for k_from_a in differing:
                        merged = dict(b)
                        merged[k_from_a] = a[k_from_a]
                        # keep at least one field from b too (b is the base here)
                        if stage_identity(merged) not in seen and merged not in mixes:
                            mixes.append(merged)
                    options = mixes + [o for o in options if o not in mixes]
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"{error}。以下是从两个父代各取一部分、且尚未测过的组合，请选择一个或据此写新的合并方案："
                            if crossover
                            else f"{error}。可选择以下未测实现或写新的合法表达式："
                        )
                        + json.dumps(options[:3], ensure_ascii=False),
                    }
                )
    envelope = json.dumps(messages, ensure_ascii=False)
    print(
        json.dumps(
            dict(
                parent=parent["id"],
                operation=req["operation"],
                proposal=candidate,
                error=error,
                context=packet,
                messages=messages,
                prompt_bytes=len(envelope.encode()),
                prompt_sha256=hashlib.sha256(envelope.encode()).hexdigest(),
                model=os.environ["OPENMLE_MODEL_ID"],
                api_tokens=usage_total,
                api_calls=attempt + 1,
            ),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        # Never abort the campaign on one bad model turn. Emit a valid envelope with
        # no proposal so the controller records a wasted round and continues.
        req = {}
        try:
            req = json.load(sys.stdin)
        except Exception:
            pass
        print(
            json.dumps(
                dict(
                    parent=(req.get("anchor") or {}).get("id", "unknown"),
                    operation=req.get("operation", "Improve"),
                    proposal=None,
                    error=f"model turn failed: {type(exc).__name__}: {str(exc)[:200]}",
                    context={},
                    messages=[],
                    prompt_bytes=0,
                    prompt_sha256=hashlib.sha256(b"").hexdigest(),
                    model=os.environ.get("OPENMLE_MODEL_ID", "unknown"),
                    api_tokens=0,
                    api_calls=0,
                ),
                ensure_ascii=False,
            )
        )
