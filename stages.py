#!/usr/bin/env python3
"""Append a versioned search stage without modifying a completed campaign."""

import argparse
import copy
import datetime as dt
import difflib
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from evolve import BASE, Campaign, ROOT, TOKENIZER, read, require_match, scores, sha, write
from experiment import numerics
from experiment.contract import BATCH, SEQ
from experiment.hooks_contract import code_identity
from experiment.stage_recipe import stage_identity, stage_validate
from verify import adamw_replay

RUNS = ROOT / "runs"
TEMPLATE = ROOT / "experiment"
RUNTIME = (
    "contract.py",
    "stage_recipe.py",
    "worker.py",
    "stage_propose.py",
    "preflight.py",
    "impl_contract.py",
    "source_review.py",
    "hooks_contract.py",
    "operator_check.py",  # run by the controller when a review asks for evidence
)


class BudgetExhausted(Exception):
    pass


class CandidateFailure(Exception):
    pass


def call_site(event, annotations):
    """Innermost profiler annotation enclosing a CPU op, e.g. "FSDP::pre_backward".

    The operator name alone ("aten::copy_") does not say WHERE the work happens:
    the same copy is a host-to-device transfer, a dtype cast or a parameter gather.
    The enclosing annotation is what lets a reader (or the model) tell them apart.
    """
    end = event["ts"] + event.get("dur", 0)
    best = None
    for a in annotations:
        if a["ts"] <= event["ts"] and end <= a["ts"] + a["dur"] and (best is None or a["dur"] < best["dur"]):
            best = a
    name = best["name"].split(" (")[0] if best else ""
    if best is None or name.startswith("ProfilerStep#"):
        # Outside every module annotation: model forward/backward, loss, clipping.
        return "step (model forward/backward, loss, clipping)"
    return name
    return best["name"].split(" (")[0]


def profile_summary(trace, result):
    events = read(trace)["traceEvents"]
    cpu = {}
    for e in events:
        if e.get("cat") == "cpu_op":
            cpu.setdefault(e.get("args", {}).get("External id"), e)
    annotations = [e for e in events if e.get("cat") == "user_annotation"]
    times = Counter()
    sites = defaultdict(Counter)
    for event in events:
        if event.get("cat") == "kernel":
            external_id = event.get("args", {}).get("External id")
            operator = cpu.get(external_id, {}).get("name", "unattributed")
            times[operator] += event["dur"]
            if external_id in cpu:
                sites[operator][call_site(cpu[external_id], annotations)] += event["dur"]
    if not times or times.total() <= 0:
        raise ValueError("Profiler recorded no CUDA kernels; no performance advice can be inferred")
    return {
        "updates": [5, 6],
        "kernel_ms": times.total() / 1000,
        "top_ops": [
            {"op": op, "ms": round(us / 1000, 2), "pct": round(100 * us / times.total(), 2)}
            for op, us in times.most_common(8)
        ],
        # Where each leading operator's kernel time is spent, by call site.
        "call_sites": {
            op: [
                {"site": site, "pct_of_op": round(100 * us / times[op], 1)}
                for site, us in sites[op].most_common(3)
            ]
            for op, _ in times.most_common(6)
        },
        "allow_blas": times["aten::mm"] / times.total() >= 0.05,
        "peak_gib": result["peak_bytes"] / 2**30,
        "trace_sha256": sha(trace),
        "unit": "share of summed CUDA kernel duration, not wall time",
    }


def diagnose_hook_error(error: str, hooks) -> str:
    """Turn a raw runtime error from a hook into actionable feedback.

    The r95 run showed the model repeating the same shape mistake 5 times because
    the raw PyTorch message never says what shape the hook receives. Name the
    shapes and the fix explicitly.
    """
    e = error or ""
    hooks = hooks or {}
    if "Expected target size" in e and "loss" in hooks:
        return (
            f"{e}\n诊断：loss hook 收到 pred[B,S,V]=[2,512,151936] 与 labels[B,S]=[2,512]。"
            "F.cross_entropy / F.nll_loss 只接受二维输入，请先展平，例如 "
            "F.cross_entropy(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction='sum', ignore_index=-100)。"
        )
    if "exceeds tolerance" in e and "loss" in hooks:
        return (
            f"{e}\n诊断：loss 的数值与基线不一致（本任务基线用 FP32 计算交叉熵）。最常见的原因是没有先把 pred "
            "转成 FP32：必须在调用 cross_entropy 之前 pred.flatten(0, 1).float()，而不是算完再 .to(float32)。"
            "基线：F.cross_entropy(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction='sum', ignore_index=-100)。"
            "不要用 mean，不要改变归一化方式。"
        )
    if "is not defined" in e:
        m = e.split("name")[-1].split("is not defined")[0].strip(" '")
        return f"{e}\n诊断：hook 运行环境里没有 {m}。可用 torch、F(torch.nn.functional)、gc、triton、tl 及基础函数（dict/len/range/hasattr…），也可 import torch / triton 的子模块。"
    if "illegal memory access" in e or "CUDA error" in e:
        return (
            f"{e}\n诊断：GPU 内核访问了非法内存。最常见的原因是把 FSDP2 下的参数/梯度/优化器状态（DTensor）"
            "直接传给 Triton 内核；系统已自动把它们转成本地分片张量，内核里请按一维张量处理，"
            "边界用 mask（off < n）保护，不要越界读写。"
        )
    if "__pow__" in e:
        return (
            f"{e}\n诊断：Triton 内核语言不支持张量的 ** 幂运算。标量幂请用 "
            "triton.language.extra.libdevice.pow(x, y)。"
        )
    if "CompilationError" in e or "triton.compiler" in e:
        return (
            f"{e}\n诊断：Triton 内核编译失败。最常见的原因是在内核里用 for i in range(n) 遍历或查找张量"
            "（n 是运行期才能确定的值，Triton 不支持）。请在 hook 里（host 端）预先算好 block 到张量的映射"
            "（owner / starts 数组），内核里只用 tl.load(owner + pid) 取张量下标；"
            "并删除所有用不到的内核函数。"
        )
    if "exceeds tolerance" in e and "adamw_step" in hooks:
        return (
            f"{e}\n诊断：adamw_step 的数值偏差超出了已知正确实现的范围（loss 相对偏差 >5e-3 或单调发散）。"
            "公式正确的内核是能通过的；请核对：m=b1*m+(1-b1)*g、v=b2*v+(1-b2)*g*g、"
            "p-=lr*((m/(1-b1**step))/(sqrt(v/(1-b2**step))+eps)+wd*p)，偏差修正用 "
            "triton.language.extra.libdevice.pow，四个列表里的张量都必须原地写回。"
        )
    if "adamw_step" in hooks and any(
        k in e
        for k in (
            "len() of a 0-d",
            "not subscriptable",
            "has no attribute 'numel'",
            "unsupported operand type(s) for -: 'list'",
        )
    ):
        return (
            f"{e}\n诊断：adamw_step 现在**每个参数组只调用一次**，四个入参 params/grads/exp_avg/exp_avg_sq 都是"
            "**列表**（第 i 项是第 i 个张量），step 是整数。请遍历列表或把它们组织成一次 multi-tensor 内核；"
            "不要再按单个张量写。"
        )
    return e


def first_difference(ref, actual):
    for expected, got in zip(ref["metrics"], actual["metrics"]):
        for key in ("loss", "grad_norm", "tokens"):
            if expected[key] != got[key]:
                return f"step {expected['step']}, {key}: reference={expected[key]}, candidate={got[key]}"
    return None


def _measured_contract(parent):
    """The T02 contract the parent stage was MEASURED under.

    Usually the live module. When the live contract has since gained a field, the
    identity of an unchanged plan changes (a new default is part of the hash), so an
    incumbent would stop matching its own recorded identity. In that case validate
    with the stage's own frozen, hash-checked copy -- never relabel old results.
    """
    import importlib.util

    live = ROOT / "experiment" / "impl_contract.py"
    frozen = parent / "code" / "impl_contract.py"
    if frozen.is_file() and sha(frozen) != sha(live):
        spec = importlib.util.spec_from_file_location("impl_contract_frozen", frozen)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    import experiment.impl_contract as module

    return module


def verified_input(parent):
    state = read(parent / "campaign.json")
    if state["id"] != parent.name or state["phase"] != "已完成" or not (parent / "report.html").is_file():
        raise ValueError("Only a completed, exported campaign can be extended")
    best = read(parent / "best/identity.json")
    anchor = next(n for n in state["nodes"] if n["id"] == best["node"])
    # The parent was measured under its own contract; verify with that exact validator
    # before any schema migration, so an incumbent can never be silently relabelled.
    if "hooks" in anchor["recipe"]:
        # A promoted hook submission: validated with the stage's own hook contract.
        from experiment.hooks_contract import validate as _validate
    elif state.get("stage", {}).get("contract") in ("T02", "T03"):
        # A T03 stage's anchor may still be a T02-measured plan (hooks ride on top),
        # in which case it is validated with the T02 contract.
        _validate = _measured_contract(parent).validate
    else:
        from experiment.stage_recipe import _t01_validate as _validate

    saved_impl = os.environ.pop("T01_IMPL", None)
    try:
        parent_hash = hashlib.sha256(
            json.dumps(_validate(anchor["recipe"]), sort_keys=True).encode()
        ).hexdigest()
    finally:
        if saved_impl is not None:
            os.environ["T01_IMPL"] = saved_impl
    if best["recipe_sha256"] != parent_hash or best["evaluator"] != state["evaluator"]["id"]:
        raise ValueError("Incumbent identity mismatch")
    for name, digest in state["tokenizer"]["sha256"].items():
        if sha(TOKENIZER / name) != digest:
            raise ValueError("Tokenizer changed")
    for name in ("agent", "evaluator"):
        subprocess.run(
            ["docker", "image", "inspect", state[name]["id"]], check=True, stdout=subprocess.DEVNULL
        )
    return state, anchor


def stage_name(parent, total, variant=""):
    """Stage directory for continuing `parent` to `total` rounds. A `variant` (e.g. a
    different research strategy under test) gets its own lineage; the default keeps
    every archived name stable."""
    key = parent.name.encode() + (b"#" + variant.encode() if variant else b"")
    return f"t01-stage-{hashlib.sha256(key).hexdigest()[:12]}-r{total}"


def merge_hooks(parent_hooks, submitted):
    """The hooks of a child submission.

    A submission carries only the hooks it adds or rewrites; every other hook of the
    parent is inherited unchanged, so an earlier gain cannot be lost by a candidate
    that happens to work on something else.
    """
    return {**(parent_hooks or {}), **(submitted or {})}


def lost_hooks(parent_recipe, recipe, changed):
    """Parent hooks a candidate dropped or altered without declaring them changed."""
    parent_hooks = (parent_recipe or {}).get("hooks") or {}
    return sorted(
        k for k, v in parent_hooks.items() if k not in set(changed) and recipe.get("hooks", {}).get(k) != v
    )


def adopt_tolerance(source, state):
    """The tolerance profile a stage on the same task froze, or None to calibrate here.

    Raises when the named directory holds no calibration or was measured on another
    model, batch or sequence length: bounds never travel between tasks.
    """
    if not source:
        return None
    origin = Path(source)
    other = read(origin / "campaign.json")
    task = ("model_size", "batch", "seq")
    if any(other.get(key) != state.get(key) for key in task):
        raise ValueError("T03_TOLERANCE_FROM names a stage of another task")
    profile = (other.get("stage") or {}).get("tolerance_profile")
    if not profile or not profile.get("members"):
        raise ValueError("T03_TOLERANCE_FROM names a stage without a calibration on this task")
    return {**copy.deepcopy(profile), "adopted_from": origin.name}


def resolve_base_plan(saved, parent_dir, anchor):
    """The T02 plan a T03 lineage layers its hooks on.

    Saved in the stage record since v8. Older stages that promoted a hook submission
    did not save it: the worker wrote it next to every trial as base_plan.json, and the
    reference audit's copy is the one every pairing in that stage used. A hook-free
    anchor is itself the plan.
    """
    if saved:
        return dict(saved)
    if "hooks" not in anchor["recipe"]:
        return dict(anchor["recipe"])
    recorded = parent_dir / "trials" / "baseline-audit" / "base_plan.json"
    if not recorded.is_file():
        raise ValueError("无法确定该阶段 hook 所依托的基础配置（缺少 base_plan 记录）")
    return json.loads(recorded.read_text())


class Stage(Campaign):
    # What the model is given under each research strategy: explore works from the
    # lessons and the record only, adapt also sees the skills' code as reference.
    EXPERIENCE_FOR = {"explore": "text", "adapt": "code"}
    recipe_identity = staticmethod(stage_identity)

    def contract_meta(self):
        """Describe the implementation contract this stage runs under (surfaced on the dashboard)."""
        if self.impl_v3:
            from experiment.hooks_contract import HOOK_SPECS, VERSION as V3

            return {
                "contract": "T03",
                "contract_version": V3,
                "hooks": {k: v[0].splitlines()[0] for k, v in HOOK_SPECS.items()},
            }
        if not self.impl_v2:
            return {}
        from experiment.impl_contract import DEFAULTS, VERSION

        return {"contract": "T02", "contract_version": VERSION, "plan_defaults": dict(DEFAULTS)}

    @staticmethod
    def _migrate_plan(recipe):
        """Lift a T01 three-switch recipe into the T02 plan schema (same semantics)."""
        plan = dict(recipe)
        if "optimizer" in plan:
            plan["optimizer_impl"] = plan.pop("optimizer")
        if os.environ.get("T01_IMPL") == "3":
            # Under T01_IMPL=3 stage_validate expects hooks; a T02 plan is
            # validated by the T02 contract itself.
            from experiment.impl_contract import validate as validate_plan

            return validate_plan(plan)
        return stage_validate(plan)

    def __init__(self, parent, additional, control_rounds):
        prior, anchor = verified_input(parent)
        self.impl_v2 = os.environ.get("T01_IMPL") == "2"
        self.impl_mode = os.environ.get("T01_IMPL", "")  # "", "2", or "3"
        self.impl_v3 = self.impl_mode == "3"
        start = len(prior["nodes"]) - 1
        self.parent = parent
        # T03_SOURCE_TOOLS=1 offers the read-only investigation tools; =2 also insists
        # on at least one investigation before a proposal.
        variant = {"1": "tools", "2": "tools-require"}.get(os.environ.get("T03_SOURCE_TOOLS"), "")
        experience = {
            "1": "text",
            "text": "text",
            "code": "code",
            "skills": "skills",
            "adaptive": "adaptive",
        }.get(os.environ.get("T03_EXPERIENCE"), "")
        if experience:
            variant = (variant + "-" if variant else "") + "experience-" + experience
        if os.environ.get("T03_REPEAT"):
            # A repeat of an arm is a separate stage with its own directory.
            variant = (variant + "-" if variant else "") + "repeat-" + os.environ["T03_REPEAT"]
        self.path = RUNS / stage_name(parent, start + additional, variant)
        self.code = self.path / "code"
        self.state_path = self.path / "campaign.json"
        if not self.path.exists():
            staging = Path(tempfile.mkdtemp(prefix=".stage-", dir=RUNS))
            try:
                code = staging / "code"
                code.mkdir()
                for name in RUNTIME:
                    shutil.copyfile(TEMPLATE / name, code / name)
                shutil.copyfile(__file__, staging / "controller.py")
                state = {
                    key: copy.deepcopy(prior[key])
                    for key in (
                        "agent",
                        "evaluator",
                        "task",
                        "tokenizer",
                        "steps",
                        "warmup",
                        "batch",
                        "seq",
                        "device",
                        "nparams",
                        "reference_curve",
                        "torch",
                        "dataset_sha256",
                        "nodes",
                        "noise",
                    )
                }
                for n in state["nodes"]:
                    n.setdefault("origin", parent.name)
                    # A T03 stage, like a T02 one, may extend an experiment that
                    # still records its plans in the T01 three-switch form.
                    if (self.impl_v2 or self.impl_v3) and n.get("recipe") and "optimizer" in n["recipe"]:
                        try:
                            n["recipe"] = self._migrate_plan(n["recipe"])
                        except ValueError:
                            # A rejected proposal outside the T02 contract (say, a
                            # for-loop optimizer) stays as recorded. It is never the
                            # incumbent; the incumbent is checked below.
                            pass
                state.update(
                    id=self.path.name,
                    rounds=start + additional,
                    model_size=prior.get("model_size", "0.6B"),
                    phase="初始化追加阶段",
                    aa=[],
                    stage={
                        "source": parent.name,
                        "source_sha256": sha(parent / "campaign.json"),
                        "source_report_sha256": sha(parent / "report.html"),
                        "start_round": start,
                        "anchor": anchor["id"],
                        "champion": anchor["id"],
                        "root": prior.get("stage", {}).get("root", parent.name),
                        "comparison_rounds": control_rounds,
                        "arms": {"extension": [], "evolution": [], "independent": []},
                        "checks": {},
                        "budgets": {},
                        "hold_seed": 1000 + int(hashlib.sha256(self.path.name.encode()).hexdigest()[:7], 16),
                        # A stage run with source-reading tools is a separate lineage.
                        "tools": variant or False,
                        # Whether the model was given the curated lessons and the
                        # record-derived summary (T03_EXPERIENCE=1).
                        "experience": experience or False,
                        **self.contract_meta(),
                    },
                    code_sha256={n: sha(code / n) for n in RUNTIME},
                    controller_sha256=sha(Path(__file__)),
                    host_hashes={
                        n: sha(ROOT / n)
                        for n in (
                            "evolve.py",
                            "verify.py",
                            "experiment/contract.py",
                            "experiment/stage_recipe.py",
                        )
                    },
                )
                if any("optimizer" in n.get("recipe", {}) for n in state["nodes"] if n["id"] == anchor["id"]):
                    raise ValueError("该实验的当前最优方案不是 T02 契约可表达的配置，无法在其上安装 hook")
                write(staging / "campaign.json", state)
                staging.rename(self.path)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        self.state = read(self.state_path)
        self.info = self.state["stage"]
        # The measured data must be byte-identical; the report is a derived
        # rendering (re-generated when the dashboard template changes) and is
        # only recorded, not enforced.
        if self.info["source_sha256"] != sha(parent / "campaign.json"):
            raise ValueError("Previous snapshot changed")
        if self.info["comparison_rounds"] != control_rounds or self.state["rounds"] != start + additional:
            raise ValueError("Resume using the same budgets")
        self.exported = self.state["phase"] == "已完成" and (self.path / "report.html").is_file()
        if self.state["controller_sha256"] != sha(self.path / "controller.py") or any(
            sha(self.code / n) != h for n, h in self.state["code_sha256"].items()
        ):
            raise ValueError("Archived stage code has changed")
        if not self.exported and (
            self.state["controller_sha256"] != sha(Path(__file__))
            or any(sha(ROOT / n) != h for n, h in self.state["host_hashes"].items())
        ):
            # Only the scheduler/proposer may change mid-stage. The frozen measurement
            # code inside /lab (worker + contract) must be byte-identical, otherwise
            # results from two evaluators would be mixed.
            if any(sha(self.code / n) != h for n, h in self.state["code_sha256"].items()):
                raise ValueError("Stage measurement code changed; do not mix results")
            self.info.setdefault("controller_rebinds", []).append(
                {
                    "from": self.state["controller_sha256"],
                    "to": sha(Path(__file__)),
                    "at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
                }
            )
            self.state["controller_sha256"] = sha(Path(__file__))
            shutil.copyfile(__file__, self.path / "controller.py")
            self.state["host_hashes"] = {n: sha(ROOT / n) for n in self.state["host_hashes"]}
            write(self.state_path, self.state)
        self.model_size = self.state["model_size"]
        if (self.state.get("batch"), self.state.get("seq")) != (BATCH, SEQ):
            shape = f"{self.state.get('batch')}x{self.state.get('seq')}"
            raise ValueError(f"该实验的训练负载是 {shape}，请设置 T01_SHAPE={shape} 后继续")
        if self.impl_v3 and self.info.get("experience") and "experience_snapshot" not in self.info:
            self.freeze_experience()
        self.worker_env = (
            "--label",
            f"pretrain.stage={self.path.name}",
            "-e",
            "T01_STAGE=1",
            "-e",
            f"T01_HOLD_SEED={self.info['hold_seed']}",
        )
        if self.impl_v3:
            self.worker_env += ("-e", "T01_IMPL=3")
            os.environ["T01_IMPL"] = "3"
            # T03 starts from the incumbent's *effective* T02 settings expressed as
            # hooks-free defaults; the anchor stays the measured n16 plan, and a
            # submission that provides no hook for a dimension inherits the default.
            from experiment.hooks_contract import HOOK_SPECS

            self.base_plan = {
                "hypothesis": "基线：不安装任何 hook",
                "claim": "与 T02 默认实现等价",
                "hooks": {},
            }
            self.hook_names = list(HOOK_SPECS)
        elif self.impl_v2:
            self.worker_env += ("-e", "T01_IMPL=2")
            # Host-side validation must use the same contract as the container worker.
            os.environ["T01_IMPL"] = "2"
            from experiment.impl_contract import BASELINE as IMPL_BASELINE

            self.base_plan = dict(IMPL_BASELINE)
        else:
            self.base_plan = dict(BASE)
        # Use the migrated (contract-consistent) anchor from state, not the raw T01 copy.
        self.anchor = next(n for n in self.state["nodes"] if n["id"] == anchor["id"])
        if self.impl_v3:
            # Hooks always ride on one T02 plan per lineage, applied by the worker via
            # base_plan.json. Until a hook submission is promoted the anchor is that
            # plan and is exposed to pairings as the hook-free T03 plan ("hooks vs no
            # hooks"). Once a hook submission is the incumbent, the anchor keeps its
            # hooks and pairings measure "candidate hooks vs incumbent hooks".
            self.anchor_base_plan = resolve_base_plan(self.info.get("anchor_base_plan"), parent, self.anchor)
            if "anchor_base_plan" not in self.info:
                self.info["anchor_base_plan"] = self.anchor_base_plan
                write(self.state_path, self.state)
            if "hooks" not in self.anchor["recipe"]:
                self.anchor = {
                    **self.anchor,
                    "recipe": {
                        "hypothesis": "基线：不安装任何 hook",
                        "claim": "当前最优的 T02 设置",
                        "hooks": {},
                    },
                }
        self.ledger_path = self.path / "gpu-ledger.json"
        self.ledger = read(self.ledger_path) if self.ledger_path.exists() else {}
        self.model_file = (ROOT.parent / "我的ai信息.md").resolve(strict=True)
        self.arm = "shared"
        self.bucket = "setup"

    def publish(self, phase=None):
        for arm in ("extension", "evolution", "independent"):
            self.info["budgets"][arm] = {
                b: {"used": round(self.spent(arm, b), 2), "limit": self.limit(arm, b)}
                for b in ("search", "confirmation")
            }
        # Plateau: consecutive extension rounds whose best scout did not clear the
        # noise threshold over the anchor. Purely derived; surfaced on the dashboard.
        recent = self.info["arms"]["extension"]
        streak = 0
        for r in reversed(recent):
            if r.get("scout") is not None and r["scout"] > 1 + self.state.get("noise", 0.02):
                break
            streak += 1
        self.info["plateau"] = {"streak": streak, "suggested": streak >= 5}
        super().publish(phase)

    def limit(self, arm, bucket):
        rounds = (
            self.state["rounds"] - self.info["start_round"]
            if arm == "extension"
            else self.info["comparison_rounds"]
        )
        return 1500 if bucket == "confirmation" else 170 * rounds

    def spent(self, arm, bucket):
        return sum(j["seconds"] for j in self.ledger.values() if j["arm"] == arm and j["bucket"] == bucket)

    def trial(self, name, recipe, mode="time", holdout=False, folder=None, base_plan=None):
        """One worker run. `base_plan` overrides the lineage's T02 plan for this run
        only (used to measure against the original configuration)."""
        saved = getattr(self, "anchor_base_plan", None)
        if base_plan is not None:
            self.anchor_base_plan = dict(base_plan)
        try:
            return self._trial(name, recipe, mode, holdout, folder)
        finally:
            self.anchor_base_plan = saved

    def _trial(self, name, recipe, mode="time", holdout=False, folder=None):
        key = f"{folder or name}/{mode}"
        previous = self.ledger.get(key)
        if previous and previous["status"] == "failed":
            raise CandidateFailure(previous["error"])
        out = self.path / "trials" / (folder or name)
        cached = out / f"{mode}-accepted.json"
        if cached.is_file():
            result = super().trial(name, recipe, mode, holdout, folder)
            if not previous or previous["status"] != "ok":
                self.ledger[key] = dict(
                    arm=self.arm, bucket=self.bucket, status="ok", seconds=result["e2e_seconds"]
                )
                write(self.ledger_path, self.ledger)
            return result
        if previous and previous["status"] == "started":
            # An interrupted attempt retains its reserved budget. Retry in a
            # fresh output directory; a resume trial must retain its input checkpoint.
            self.ledger[key + "-interrupted-" + str(time.time_ns())] = {**previous, "status": "interrupted"}
            del self.ledger[key]
            if mode != "resume" and out.exists():
                out.rename(out.with_name(out.name + "-interrupted-" + str(time.time_ns())))
            write(self.ledger_path, self.ledger)
        remaining = (
            240
            if self.arm == "shared"
            else self.limit(self.arm, self.bucket) - self.spent(self.arm, self.bucket)
        )
        if remaining < 5:
            raise BudgetExhausted(f"{self.arm} {self.bucket} GPU budget exhausted")
        self.gpu_timeout = min(240, int(remaining))
        job = dict(arm=self.arm, bucket=self.bucket, status="started", seconds=self.gpu_timeout)
        self.ledger[key] = job
        write(self.ledger_path, self.ledger)
        then = time.monotonic()
        try:
            result = super().trial(name, recipe, mode, holdout, folder)
        except (subprocess.SubprocessError, ValueError) as exc:
            if isinstance(exc, subprocess.CalledProcessError) and exc.returncode in (125, 126, 127):
                raise RuntimeError(
                    f"Docker runtime unavailable for {name}; resume stage after fixing it"
                ) from exc
            lines = (
                (out / f"{mode}.log").read_text(errors="replace").splitlines()
                if (out / f"{mode}.log").exists()
                else []
            )
            error = next(
                (line[-350:] for line in reversed(lines) if re.search(r"\w+Error:", line)), type(exc).__name__
            )
            job.update(status="failed", error=error)
            raise CandidateFailure(error) from exc
        else:
            job["status"] = "ok"
            return result
        finally:
            job["seconds"] = time.monotonic() - then
            write(self.ledger_path, self.ledger)

    def cpu_tests(self, recipes):
        cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network",
            "none",
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=512m",
            *self.worker_env,
            "-v",
            f"{self.code}:/lab:ro",
            self.state["evaluator"]["id"],
            "python",
            "/lab/preflight.py",
        ]
        return json.loads(subprocess.check_output(cmd, input=json.dumps(recipes), text=True, timeout=90))

    def prepare(self):
        self.arm, self.bucket = "shared", "setup"
        self.publish("独立性能采样与正确性校准")
        p = self.trial("profile-incumbent", self.anchor["recipe"], "profile")
        traces = list((self.path / "trials/profile-incumbent/artifacts").rglob("*trace.json"))
        if len(traces) != 1:
            raise ValueError("Expected one independent profiler trace")
        self.info["profile"] = profile_summary(traces[0], p)
        self.reference = self.trial("baseline-audit", self.base_plan, "audit")
        root_ref = read(RUNS / self.info["root"] / "trials/baseline-audit/audit.json")
        require_match(root_ref, self.reference)
        # The numerical bounds are measured on THIS task, from implementations that
        # are known to be correct, and frozen before the first candidate is judged.
        # They are never adjusted afterwards: a rejected candidate stays rejected.
        profile = self.info.get("tolerance_profile")
        if profile is None and not self.info["arms"]["extension"] and self.impl_mode in ("2", "3"):
            adopted = adopt_tolerance(os.environ.get("T03_TOLERANCE_FROM"), self.state)
            # T03_TOLERANCE_FROM=<stage directory>: the calibration another stage
            # froze for this very task, so two stages compared with each other judge
            # their candidates by one set of numbers.
            profile = adopted or self.calibrate_tolerances()
        elif profile is None:
            # A stage that already judged candidates before per-task calibration
            # existed keeps the bounds it was judged with.
            profile = {
                "bounds": dict(numerics.DEFAULT_BOUNDS),
                "members": [],
                "measured": {},
                "rule": "the calibration measured once on Qwen3-1.7B, before per-task calibration existed",
            }
        self.info["tolerance_profile"] = profile
        self.bounds = profile["bounds"]
        self.baseline_ulp = profile.get("optimizer_baseline_ulp") or adamw_replay(self.reference)["max_ulp"]
        self.info["tolerance"] = {
            **self.bounds,
            "late_loss_rel_max": self.bounds["late_loss_rel_max_6"],
            "calibration": profile["rule"],
            "members": profile["members"],
            "measured": profile["measured"],
            "optimizer_baseline_ulp": self.baseline_ulp,
            "optimizer_factor": numerics.OPTIMIZER_ULP_FACTOR,
        }
        write(self.state_path, self.state)
        # The CPU preflight checks a single CE expression, a T01/T02 concept. Under
        # T03 inherited rows are T02 plans and new rows are hook code, so there is
        # nothing for it to test; inherited rows were already GPU-verified.
        if "preflight_history" not in self.info and not self.impl_v3:
            history = self.state["nodes"][: self.info["start_round"] + 1]
            tested = self.cpu_tests({r["id"]: r["recipe"] for r in history if r.get("recipe")})
            self.info["preflight_history"] = tested
            for row in history:
                test = tested.get(row["id"])
                if test and not test["ok"] and row.get("scout") is not None:
                    raise ValueError(f"Preflight falsely rejected {row['id']}")
        elif self.impl_v3:
            self.info["preflight_history"] = {}
        pairs = self.state["aa"]
        for i in range(len(pairs), 4):
            pairs.append(self.measure_pair(f"shared-AA-{i+1}", self.anchor, self.anchor, i))
            self.publish(f"阶段起点 A/A 校准 {i+1}/4")
        self.state["noise"] = max(0.02, max(abs(scores([p])["score"] - 1) for p in pairs))
        self.publish()

    def _calibration_recipe(self, member):
        """The incumbent's plan with one of PyTorch's own optimizers. `for-loop` is
        not a T02 choice, so it is selected by a validation-only environment variable."""
        if self.impl_v3:
            recipe = {"hypothesis": "基线：不安装任何 hook", "claim": "已知正确的优化器实现", "hooks": {}}
        else:
            recipe = {**self.anchor["recipe"], "optimizer_impl": "fused" if member == "for-loop" else member}
        return recipe

    def calibrate_tolerances(self):
        """How far do known-correct implementations drift from each other on this task?

        Three of PyTorch's own AdamW implementations run under the incumbent's plan,
        for the audit length and for the timing length. The bounds become twice the
        largest drift between them; the optimizer-replay budget becomes the largest
        of their own distances to the exact CPU evaluation. The step-1 tolerance,
        which guards the forward and backward computation, stays fixed.
        """
        members = ("fused", "foreach", "for-loop")
        self.arm, self.bucket = "shared", "setup"
        self.publish("校准数值容差：三个已知正确的优化器实现")
        saved_env = self.worker_env
        audits, timing = {}, {}
        try:
            for member in members:
                if member != "fused":
                    self.worker_env = (*saved_env, "--env", f"T01_VALIDATION_OPTIMIZER={member}")
                else:
                    self.worker_env = saved_env
                recipe = self._calibration_recipe(member)
                audits[member] = self.trial(f"calibration-{member}", recipe, "audit")
                timing[member] = self.trial(f"calibration-{member}", recipe, "time")
        finally:
            self.worker_env = saved_env
        measured = numerics.measure_envelope(timing)
        quantities = ("weight", "first_moment", "second_moment")
        baseline = {
            q: max(adamw_replay(audit)["max_ulp"][q] for audit in audits.values()) for q in quantities
        }
        return {
            "bounds": numerics.bounds_from_measured(measured),
            "members": list(members),
            "measured": measured,
            "optimizer_baseline_ulp": baseline,
            "rule": "measured on this task before the first candidate: bounds are twice the largest drift "
            "between three known-correct PyTorch optimizers (fused, foreach, for-loop) under the incumbent plan; "
            "the step-1 tolerance is fixed; frozen, never adjusted for a candidate",
        }

    def measure_pair(self, name, base, candidate, index, base_plan=None):
        order = "CB" if index % 2 else "BC"
        outputs = {}
        for side in order:
            outputs[side] = self.trial(
                name + "-" + side,
                (base if side == "B" else candidate)["recipe"],
                base_plan=base_plan if side == "B" else None,
            )
        b, c = outputs["B"], outputs["C"]
        # Timing runs are checked with the same calibrated tolerance as audits (an
        # exact match here would reject every correct custom kernel).
        numerics.compare_trajectory(b, c, getattr(self, "bounds", None))
        return dict(
            order=order,
            steady=b["steady_seconds"] / c["steady_seconds"],
            e2e=b["e2e_seconds"] / c["e2e_seconds"],
            b_seconds=b["steady_seconds"],
            c_seconds=c["steady_seconds"],
            b_e2e=b["e2e_seconds"],
            c_e2e=c["e2e_seconds"],
            b_artifact=b["artifact"],
            c_artifact=c["artifact"],
            peak_gib=c["peak_bytes"] / 2**30,
        )

    def dev_row(self, r):
        old_test = self.info["preflight_history"].get(r["id"], {})
        error = r.get("development_error") or old_test.get("error")
        # No post-search verdict, holdout metrics, formal scores or trace paths.
        return dict(
            id=r["id"],
            parent=r.get("parent"),
            recipe=r.get("recipe"),
            scout=r.get("scout"),
            reference=r.get("reference", "baseline"),
            error=error,
            # Development-stage reasons only. For a measured candidate that is the
            # audit / runtime error; for a submission that never became a recipe it
            # is the validation error. A measured row's later `feedback` holds
            # post-search verdicts (holdout, formal result) and must not leak.
            # (The hook prompt reads this key. It used to read it while only
            # `error` was filled, so every rejection reached the model reasonless.)
            feedback=((error or "") if r.get("recipe") else str(r.get("feedback") or ""))[:600],
            hypothesis=str(r.get("hypothesis", ""))[:400],
            changed_hooks=r.get("changed_hooks"),
        )

    def select_hook_parents(self, history, number, arm):
        """(parent, second parent or None) for a hook round.

        Any numerically valid hook implementation in the lineage can be a parent,
        not only the stage's starting point. They are ranked by measured speed, and
        a parent whose children have twice failed to beat the noise threshold is
        deprioritised (each further such child: 4x). Every fourth round the two best
        distinct implementations are offered for a crossover. The independent arm
        always starts from the anchor, as before.
        """
        eligible = {self.anchor["id"]: self.anchor}
        for r in history:
            # A scout is relative to the anchor of the stage that measured it. Only
            # scores against THIS stage's anchor can be ranked against the anchor.
            comparable = r.get("reference") == self.anchor["id"]
            if (r.get("recipe") or {}).get("hooks") and r.get("scout") is not None and comparable:
                eligible.setdefault(r["id"], r)
        if arm == "independent":
            return self.anchor, None
        noise = self.state.get("noise", 0.02)
        stalled = Counter(
            r.get("parent") for r in history if r.get("scout") is not None and r["scout"] <= 1 + noise
        )

        threshold = 1 + noise

        def weight(r):
            if r["id"] == self.anchor["id"]:
                score = 1.0
            elif r["scout"] > threshold:
                score = r["scout"]  # measured faster than the anchor itself
            else:
                # Not a proven improvement over the anchor: the verified champion comes first.
                score = min(r["scout"], 1.0) - 1e-6
            return math.exp((score - 1.0) / 0.01) * 0.25 ** max(0, stalled[r["id"]] - 1)

        ranked = sorted(eligible.values(), key=weight, reverse=True)
        if number % 4 == 0 and len(ranked) >= 2:
            first, second = (r["recipe"].get("hooks") or {} for r in ranked[:2])
            # Hooks merge whole, so a crossover needs two hooks the parents differ on.
            differing = [k for k in set(first) | set(second) if first.get(k) != second.get(k)]
            if len(differing) >= 2:
                return ranked[0], ranked[1]
        return ranked[0], None

    def freeze_experience(self):
        """One frozen copy of the experience base for the whole stage.

        Either the snapshot an earlier stage froze (T03_EXPERIENCE_SNAPSHOT, for
        repeats, taken byte for byte and checked against its recorded digest) or the
        repository's current content. Whatever is added later does not reach a stage
        that has started. Screening results of direct transfers are never included: a
        workload is searched precisely to find out whether the model gets there itself.
        """
        from experiment.experience import load_lessons, load_reflections, load_skills

        adopted = os.environ.get("T03_EXPERIENCE_SNAPSHOT")
        if adopted:
            origin = Path(adopted).parent
            expected = read(origin / "campaign.json")["stage"]["experience_snapshot_sha256"]
            payload = (origin / "experience-snapshot.json").read_bytes()
            if hashlib.sha256(payload).hexdigest() != expected:
                raise ValueError("the snapshot to adopt does not match its recorded digest")
            (self.path / "experience-snapshot.json").write_bytes(payload)
            self.info["experience_snapshot"] = json.loads(payload)
            self.info["experience_snapshot_sha256"] = expected
            self.info["experience_snapshot_adopted_from"] = origin.name
        else:
            skills = load_skills()
            for skill in skills:
                (skill.get("validation") or {}).pop("transfer_results", None)
            snapshot = {"lessons": load_lessons(), "skills": skills, "reflections": load_reflections()}
            payload = (json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n").encode()
            (self.path / "experience-snapshot.json").write_bytes(payload)
            self.info["experience_snapshot"] = snapshot
            self.info["experience_snapshot_sha256"] = hashlib.sha256(payload).hexdigest()
        write(self.state_path, self.state)

    def choose_strategy(self, arm, history):
        """How the next proposal of a T03 round is obtained, decided by the program.

        reuse   -- a skill is recorded as effective on this exact workload and its
                   code is not already in the lineage: the controller submits it
                   unchanged. No model is called.
        adapt   -- skills exist for this model but are unverified here (or not
                   recommended): the model works with their code as reference.
        explore -- nothing relevant to offer: the model works from the lessons and
                   the record alone.
        The independent arm always explores: it is the arm that must not benefit
        from the stage's search history.
        """
        from experiment.experience import applicability, canonical_hook

        skills = [
            {
                **skill,
                "applicability": applicability(
                    skill, self.model_size, self.state.get("batch"), self.state.get("seq")
                ),
            }
            for skill in (self.info.get("experience_snapshot") or {}).get("skills") or []
        ]
        if arm == "independent":
            return "explore", None
        offerable = {"verified_on_this_workload", "measured_effective_on_this_workload"}
        already = set()
        for node in [self.anchor, *history]:
            for hook, source in ((node.get("recipe") or {}).get("hooks") or {}).items():
                already.add((hook, source))
        reusable = [
            skill
            for skill in skills
            if skill.get("applicability") in offerable
            and (skill.get("hook"), canonical_hook(skill["hook"], skill.get("implementation", "")))
            not in already
        ]
        if reusable:
            best = max(reusable, key=lambda skill: self.recorded_speedup(skill))
            return "reuse", best
        if any(
            not str(skill.get("applicability")).startswith("not_recommended") and skill.get("hook")
            for skill in skills
        ):
            return "adapt", None
        return "explore", None

    @staticmethod
    def recorded_speedup(skill):
        validation = skill.get("validation") or {}
        uses = validation.get("verified_uses") or validation.get("transfer_results") or []
        return max((use.get("speedup") or 0) for use in uses) if uses else 0

    def reuse_proposal(self, identifier, skill):
        """A candidate made by the controller: the skill's code, unchanged, on top of
        the anchor. It is only a candidate; it goes through the same audit, timing,
        confirmation and review as any proposal the model writes."""
        recipe = stage_validate(
            {
                "hypothesis": f"直接复用技能 {skill['id']}（{skill['applicability']}）",
                "claim": "实现与技能库中通过确认的代码逐字相同",
                "hooks": {
                    **(self.anchor["recipe"].get("hooks") or {}),
                    skill["hook"]: skill["implementation"],
                },
            }
        )
        context = {
            "operation": "Reuse",
            "reference_id": self.anchor["id"],
            "strategy": "reuse",
            "skill": {"id": skill["id"], "applicability": skill["applicability"], "hook": skill["hook"]},
        }
        envelope = json.dumps([], ensure_ascii=False)
        return {
            "parent": self.anchor["id"],
            "operation": "Reuse",
            "proposal": {
                "recipe": recipe,
                "hypothesis": recipe["hypothesis"],
                "changed_hooks": [skill["hook"]],
                "reused_skill": skill["id"],
            },
            "changed_hooks": [skill["hook"]],
            "error": None,
            "context": context,
            "tool_calls": [],
            "messages": [],
            "prompt_bytes": len(envelope.encode()),
            "prompt_sha256": hashlib.sha256(envelope.encode()).hexdigest(),
            "model": "none: the controller reused a skill without calling the model",
            "api_tokens": 0,
            "api_calls": 0,
        }

    def propose_stage(self, arm, number, identifier, mode=None):
        path = self.path / f"proposal-{identifier}.json"
        if path.exists():
            return read(path)
        arm_rows = self.info["arms"][arm]
        history = self.state["nodes"] if arm == "extension" else arm_rows
        base = self.dev_row(self.anchor)
        base["scout"], base["reference"] = 1.0, base["id"]
        req = dict(
            index=number,
            anchor=base,
            first=not arm_rows,
            operation="Independent" if arm == "independent" else "Improve",
            profile={
                k: self.info["profile"][k]
                for k in ("top_ops", "call_sites", "unit", "allow_blas", "peak_gib")
                if k in self.info["profile"]
            },
        )
        if arm == "independent":
            req["history"] = []
        elif self.impl_v3:
            # A hook submission that failed static validation carries no recipe but
            # does carry the reason; the model needs that reason not to repeat it.
            req["history"] = [d for d in map(self.dev_row, history) if d.get("recipe") or d.get("feedback")]
        else:
            req["history"] = [self.dev_row(r) for r in history if r.get("recipe")]
        req["noise"] = self.state.get("noise", 0.02)
        if self.impl_v3:
            # The lineage's T02 plan (shown to the model as the part it cannot change)
            # and whether this stage runs with the read-only source tools.
            req["base_plan"] = self.anchor_base_plan
            req["tools"] = (
                "require" if self.info.get("tools") == "tools-require" else bool(self.info.get("tools"))
            )
            if self.info.get("experience"):
                from experiment.experience import build as build_experience

                req["experience"] = build_experience(
                    self.state["nodes"],
                    self.info["experience_snapshot"]["lessons"],
                    mode or self.info["experience"],
                    self.model_size,
                    self.state.get("batch"),
                    self.state.get("seq"),
                    skills=self.info["experience_snapshot"]["skills"],
                    reflections=self.info["experience_snapshot"]["reflections"],
                )
        if arm != "independent" and arm_rows and not self.impl_v3:
            already = {r["parent"] for r in history if r.get("operation") == "Debug"}
            local_repairs = sum(r.get("operation") == "Debug" for r in arm_rows)
            # Crossover every 4th round once two distinct numerically-valid nodes exist.
            distinct = {
                r.get("hash") or self.recipe_identity(r["recipe"])
                for r in [self.anchor, *history]
                if r.get("scout") is not None
            }
            if number % 4 == 0 and len(distinct) >= 2:
                req["operation"] = "Crossover"
            for r in reversed(history):
                test = r.get("preflight") or self.info["preflight_history"].get(r["id"])
                if (
                    req["operation"] == "Improve"
                    and test
                    and not test["ok"]
                    and r["id"] not in already
                    and local_repairs < max(1, len(arm_rows) // 4)
                ):
                    req.update(operation="Debug", repair=r["id"])
                    break
        # Inherited rows were measured under their own contract and already carry a
        # hash; re-validating them here (e.g. T02 plans under the T03 hooks contract)
        # would fail. Use the stored hash, and only hash rows native to this stage.
        if self.impl_v3:
            parent, second = self.select_hook_parents(history, number, arm)
            req["parent"] = self.dev_row(parent)
            req["operation"] = "Crossover" if second is not None else req["operation"]
            if second is not None:
                req["second_parent"] = self.dev_row(second)
        req["seen"] = [
            r.get("hash") or self.recipe_identity(r["recipe"])
            for r in [self.anchor, *history]
            if r.get("recipe")
        ]
        if self.impl_v3:
            # The implementation alone: identical hook sources measure identically
            # however the hypothesis is worded.
            req["seen_code"] = [
                code_identity(r["recipe"])
                for r in [self.anchor, *history]
                if (r.get("recipe") or {}).get("hooks")
            ]
        cmd = [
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
            "/tmp:rw,nosuid,nodev,size=1g",
            "-e",
            f"T01_MODEL={self.model_size}",
            "-e",
            f"T01_SHAPE={BATCH}x{SEQ}",
            *(("-e", f"T01_IMPL={self.impl_mode}") if self.impl_mode else ()),
            "-v",
            f"{self.code}:/lab:ro",
            "-v",
            f"{self.model_file}:/run/secrets/model_config:ro",
            self.state["agent"]["id"],
            "python",
            "/lab/stage_propose.py",
        ]
        if self.impl_v3 and req.get("tools"):
            # Read-only source for the investigation tools. Missing directories simply
            # leave the corresponding tool root unavailable.
            titan = ROOT.parent / "learn_torchtitan" / "torchtitan" / "torchtitan"
            torch_src = Path(
                os.environ.get(
                    "T03_TORCH_SRC",
                    Path.home() / "miniconda3/envs/torchtitan/lib/python3.12/site-packages/torch",
                )
            )
            for source, target in [(titan, "torchtitan")] + [
                (torch_src / part, f"torch/{part}")
                for part in ("distributed/fsdp", "distributed/tensor", "optim", "nn/utils")
            ]:
                if source.is_dir():
                    # Options must precede the image: anything after it is passed to
                    # the container as its command.
                    cmd[-3:-3] = ["-v", f"{source}:/src/{target}:ro"]
        try:
            output = subprocess.check_output(
                cmd, input=json.dumps(req), text=True, timeout=420 if req.get("tools") else 125
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            # A model/API hiccup costs one round, never the whole campaign.
            output = json.dumps(
                dict(
                    parent=req["anchor"]["id"],
                    operation=req["operation"],
                    proposal=None,
                    error=f"adapter unavailable: {type(exc).__name__}",
                    context={},
                    messages=[],
                    prompt_bytes=0,
                    prompt_sha256=hashlib.sha256(b"").hexdigest(),
                    model="unavailable",
                    api_tokens=0,
                    api_calls=0,
                )
            )
        msg = json.loads(output.strip().splitlines()[-1])
        write(path, msg)
        return msg

    def explore_stage(self, arm, number):
        rows = self.info["arms"][arm]
        if len(rows) >= number:
            return
        self.arm, self.bucket = arm, "search"
        if self.spent(arm, "search") >= self.limit(arm, "search") - 5:
            return
        index = self.info["start_round"] + number if arm == "extension" else number
        identifier = {"extension": "n", "evolution": "e", "independent": "d"}[arm] + f"{index:02d}"
        self.publish(f"{arm} · {identifier} 提案与验证")
        strategy, skill = None, None
        if self.impl_v3 and self.info.get("experience") == "adaptive":
            strategy, skill = self.choose_strategy(arm, self.state["nodes"] if arm == "extension" else rows)
        if strategy == "reuse":
            msg = self.reuse_proposal(identifier, skill)
            write(self.path / f"proposal-{identifier}.json", msg)
        else:
            # explore works from the lessons and the record only; adapt also sees code.
            if strategy:
                msg = self.propose_stage(arm, number, identifier, mode=Stage.EXPERIENCE_FOR[strategy])
            else:
                msg = self.propose_stage(arm, number, identifier)
        # A gateway/auth outage must not silently burn the whole round budget. Only
        # genuine transport/auth failures count; a rejected *proposal* (validation
        # error) is a normal wasted turn, not an outage.
        err = msg.get("error") or ""
        is_outage = any(
            k in err
            for k in (
                "APIError",
                "adapter unavailable",
                "reviewer unavailable",
                "HTTP 4",
                "HTTP 5",
                "timed out",
                "Connection",
            )
        )
        if msg["proposal"] is None and msg.get("api_calls", 0) == 0 and is_outage:
            self.info["api_failures"] = self.info.get("api_failures", 0) + 1
            if self.info["api_failures"] >= 2:
                raise RuntimeError(f"外部模型接口连续不可用，已暂停以保留预算：{err[:160]}")
        else:
            self.info["api_failures"] = 0
        row = dict(
            id=identifier,
            parent=msg["parent"],
            operation=msg["operation"],
            api_tokens=msg["api_tokens"],
            model=msg["model"],
            reference=self.anchor["id"],
            prompt_bytes=msg["prompt_bytes"],
            status="rejected",
            scout=None,
            feedback=msg.get("error") or "",
            # Read-only source investigations the model made before proposing (v8 tools).
            tool_calls=[call["tool"] for call in msg.get("tool_calls") or []],
            # How this proposal was obtained (adaptive stages): reuse, adapt or explore.
            strategy=strategy,
        )
        if msg["proposal"]:
            recipe = stage_validate(msg["proposal"]["recipe"])
            row.update(
                recipe=recipe,
                hypothesis=msg["proposal"]["hypothesis"],
                hash=self.recipe_identity(recipe),
                origin=self.path.name,
            )
            parents = [self.anchor] + (self.state["nodes"] if arm == "extension" else rows)
            parent = next((r for r in parents if r["id"] == row["parent"]), None)
            changed = msg["proposal"].get("changed_hooks")
            if changed is not None:
                row["changed_hooks"] = sorted(changed)
            if msg["proposal"].get("reused_skill"):
                row["reused_skill"] = msg["proposal"]["reused_skill"]

            def lines(x):
                return (json.dumps(x, sort_keys=True, indent=2) + "\n").splitlines(True)

            row["diff"] = "".join(
                difflib.unified_diff(
                    lines(parent["recipe"] if parent else {}),
                    lines(recipe),
                    fromfile=parent["id"],
                    tofile=identifier,
                )
            )
            try:
                if parent is None:
                    raise CandidateFailure(f"未知父代 {row['parent']}")
                if self.impl_v3:
                    # A child inherits every parent hook it did not declare as changed.
                    lost = lost_hooks(parent["recipe"], recipe, changed if changed is not None else [])
                    if lost:
                        raise CandidateFailure(f"候选丢失或改动了未提交的父代 hook: {lost}")
                if row["operation"] == "Debug" and {**parent["recipe"], "ce": recipe["ce"]} != recipe:
                    raise CandidateFailure("Debug changed an unrelated setting")
                if recipe.get("blas_backend") and not self.info["profile"]["allow_blas"]:
                    raise CandidateFailure("Profile does not justify the extra switch")
                row["preflight"] = self.cpu_tests({identifier: recipe})[identifier]
                if not row["preflight"]["ok"]:
                    raise CandidateFailure(row["preflight"]["error"])
                matches = [r for r in parents if r.get("hash") == row["hash"]]
                if self.impl_v3 and recipe.get("hooks"):
                    # Backstop for the proposer's own check: same code, new wording.
                    code = code_identity(recipe)
                    matches += [
                        r
                        for r in parents
                        if r not in matches
                        and (r.get("recipe") or {}).get("hooks")
                        and code_identity(r["recipe"]) == code
                    ]
                    if len(matches) > 1 or (matches and matches[0].get("hash") != row["hash"]):
                        raise CandidateFailure(f"实现代码与 {matches[0]['id']} 完全相同，不重复占用 GPU")
                if matches:
                    proven = next((r for r in matches if r.get("scout") is not None), None)
                    if row["operation"] != "Debug" or not proven:
                        raise CandidateFailure("Duplicate candidate without reusable repair evidence")
                    row.update(
                        status="reused",
                        reused_from=proven["id"],
                        feedback=f"修复通过 CPU 小考；实现与 {proven['id']} 完全相同，复用其正确性证据，不再计分或占用 GPU",
                    )
                else:
                    actual = self.trial(identifier + "-audit", recipe, "audit")
                    # Tolerant on floating-point rounding (loss, grad norm, sampled
                    # tensors); exact on work performed (inputs, token/update counts).
                    drift = numerics.compare_trajectory(self.reference, actual, getattr(self, "bounds", None))
                    replay = adamw_replay(actual, self.baseline_ulp)["max_fp32_ulp"]
                    row["audit"] = actual["artifact"]
                    row["numerical_drift_ulp"] = drift
                    row["optimizer_replay_fp32_ulp"] = replay
                    pair = self.measure_pair(identifier + "-scout", self.anchor, row, index)
                    row.update(
                        scout=scores([pair])["score"],
                        pair=pair,
                        status="scout",
                        feedback="开发审计通过；单对相对阶段起点测速",
                    )
                    # The advisory source review is not requested here. It used to be
                    # asked as soon as a proposal was numerically valid, with only the
                    # audit drift as evidence, and it then judged optimizer-state
                    # continuity by reading code. It is now requested once, at the
                    # promotion decision, with every measured check in hand.
            except (ValueError, CandidateFailure, BudgetExhausted) as exc:
                message = (
                    diagnose_hook_error(str(exc), (recipe or {}).get("hooks")) if self.impl_v3 else str(exc)
                )
                row.update(development_error=message[:900], feedback=message[:900])
        rows.append(row)
        if arm == "extension":
            self.state["nodes"].append(copy.deepcopy(row))
        self.publish()

    def review_candidate(self, row, outcome):
        """(review, blocked_by) for a candidate that passed every measured check.

        Order of authority, strictest first:
          1. A measured check the program runs (here: the operator-level check on
             identical inputs, run for every optimizer kernel). If it fails or does
             not run, no model opinion promotes the candidate.
          2. The reviewer, with every measured check in the evidence. A rejection
             must quote the candidate's code.
          3. A rejection is put to a second review that receives each objection and
             may overturn it only by resolving every one of them explicitly.
        An acceptance is reused for identical code, plan, task, rules and check
        states; refusals are never reused. The second element names what, if
        anything, blocks promotion independently of the reviewer.
        """
        from experiment.source_review import cache_key, check_states

        numerical = {
            "audit_drift": row.get("numerical_drift_ulp"),
            "optimizer_replay_max_fp32_ulp": outcome.get("optimizer_replay"),
            "holdout_data": "accepted" if outcome.get("holdout") else "not run",
            "interrupted_restart": "accepted" if outcome.get("resume") else "not run",
            "timing_pairs_above_noise": True,
        }
        packet = {
            "plan": row["recipe"],
            "base_plan": None,
            "task": {
                "model": self.model_size,
                "batch": self.state.get("batch"),
                "seq": self.state.get("seq"),
            },
            "diff": row.get("diff", ""),
            "numerical": numerical,
            "timing": {
                "pairs": [pair["steady"] for pair in outcome["pairs"]],
                "aggregate": outcome["aggregate"],
            },
        }
        if self.impl_v3 and self.anchor_base_plan:
            packet["base_plan"] = {k: self.anchor_base_plan[k] for k in sorted(self.anchor_base_plan)}
        hooks = (row.get("recipe") or {}).get("hooks") or {}
        optimizer_hook = next((h for h in ("clipped_adamw_step", "adamw_step") if h in hooks), None)
        cache_path = RUNS / ".review-cache.json"
        cache = read(cache_path) if cache_path.is_file() else {}

        def reused(review):
            return {**review, "reused_from": review.get("origin", "an earlier identical review")}, None

        # 1. The program's own check of an optimizer kernel on identical inputs. It
        #    decides before any opinion is asked for: if it fails or does not run,
        #    the candidate is not promoted and the reviewer is not consulted.
        if optimizer_hook:
            numerical["operator_level_check"] = self.operator_check(row["id"], row["recipe"], optimizer_hook)
            state = check_states(numerical)["operator_level_check"]
            if state != "passed":
                blocked = "operator_level_check" if state == "failed" else "operator_level_check did not run"
                return (
                    {
                        "verdict": "needs_evidence",
                        "criteria": {},
                        "notes": "",
                        "api_tokens": 0,
                        "model": "none: the operator-level check decided; the reviewer was not asked",
                        "advisory_only": True,
                        "blocked_by": blocked,
                        "operator_level_check": numerical["operator_level_check"],
                    },
                    blocked,
                )
        key = cache_key(packet)
        if key in cache:
            return reused(cache[key])

        # 2. The reviewer, with every measured check in the evidence.
        review = self.ask_review(packet)
        # (An optimizer kernel always has the check by now; nothing to add for other hooks.)
        if review["verdict"] == "reject":
            # 3. One session's refusal is not a veto, nor is a second session's
            #    acceptance a rescue. A second, independent review receives each
            #    objection and may overturn the refusal only by resolving every one
            #    of them with the code or a recorded check; otherwise the candidate
            #    stays unpromoted for a person to decide.
            objections = {
                name: criterion
                for name, criterion in (review.get("criteria") or {}).items()
                if criterion.get("result") == "fail"
            }
            second = self.ask_review({**packet, "objections": objections})
            resolved = [
                name for name, item in (second.get("resolutions") or {}).items() if item.get("resolved")
            ]
            if second["verdict"] == "accept" and objections and sorted(resolved) == sorted(objections):
                review = {
                    **second,
                    "split_decision": True,
                    "first_review": {
                        "verdict": "reject",
                        "notes": review.get("notes", ""),
                        "objections": objections,
                        "api_tokens": review.get("api_tokens"),
                    },
                }
            else:
                review = {
                    **review,
                    "second_review": second["verdict"],
                    "second_review_resolved": resolved,
                    "second_review_notes": second.get("notes", ""),
                }
        if review["verdict"] == "accept":
            cache[cache_key(packet)] = {**review, "origin": f"{self.path.name}#{row['id']}"}
            write(cache_path, cache)
        return review, None

    def ask_review(self, packet):
        """One review request in the agent container; never raises into the search."""
        cmd = [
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
            "-e",
            f"T01_MODEL={self.model_size}",
            "-e",
            "T01_IMPL=3",
            "-v",
            f"{self.code}:/lab:ro",
            "-v",
            f"{self.model_file}:/run/secrets/model_config:ro",
            self.state["agent"]["id"],
            "python",
            "/lab/source_review.py",
        ]
        try:
            out = subprocess.run(
                cmd, input=json.dumps(packet, ensure_ascii=False), text=True, capture_output=True, timeout=240
            )
            verdict = (
                json.loads(out.stdout.strip().splitlines()[-1])
                if out.returncode == 0 and out.stdout.strip()
                else None
            )
        except (subprocess.SubprocessError, ValueError):
            verdict = None
        return verdict or {
            "verdict": "needs_evidence",
            "criteria": {},
            "notes": "reviewer unavailable",
            "api_tokens": 0,
            "model": "unavailable",
            "advisory_only": True,
        }

    def operator_check(self, identifier, recipe, hook):
        """The operator-level check (experiment/operator_check.py) on the candidate."""
        out = self.path / "trials" / f"{identifier}-operator"
        out.mkdir(parents=True, exist_ok=True)
        write(out / "plan.json", recipe)
        key = f"{identifier}-operator/check"
        self.ledger[key] = dict(arm=self.arm, bucket=self.bucket, status="started", seconds=60)
        write(self.ledger_path, self.ledger)
        then = time.monotonic()
        cmd = [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--read-only",
            "--device",
            "nvidia.com/gpu=0",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--shm-size",
            "1g",
            "--tmpfs",
            "/tmp:rw,exec,nosuid,nodev,mode=1777,size=2g",
            "-e",
            "TRITON_CACHE_DIR=/tmp/triton",
            "-e",
            "HOME=/tmp",
            "-v",
            f"{self.code}:/lab:ro",
            "-v",
            f"{out}:/out",
            self.state["evaluator"]["id"],
            "python",
            "/lab/operator_check.py",
            "/out/plan.json",
            hook,
        ]
        try:
            with (out / "operator.log").open("w") as log:
                code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=240).returncode
            text = (out / "operator.log").read_text(errors="replace")
            line = next((item for item in text.splitlines() if item.startswith("RESULT ")), "{}")
            result = (
                json.loads(line[len("RESULT ") :]) if code == 0 else {"error": "operator check did not run"}
            )
        except (subprocess.SubprocessError, ValueError, OSError) as exc:
            result = {"error": f"operator check failed: {type(exc).__name__}"}
        self.ledger[key].update(
            status="ok" if "error" not in result else "failed", seconds=time.monotonic() - then
        )
        write(self.ledger_path, self.ledger)
        return result

    def confirm(self, arm, row):
        checks = self.info["checks"].setdefault(arm, {})
        if row["id"] in checks:
            return
        self.arm, self.bucket = arm, "confirmation"
        self.publish(f"{arm} · {row['id']} 对 {self.anchor['id']} 四对直接复验")
        outcome = dict(verified=False)
        prefix = f"gate-{row['id']}"
        try:
            pairs = [self.measure_pair(f"{prefix}-{i+1}", self.anchor, row, i) for i in range(4)]
            agg = scores(pairs)
            outcome.update(aggregate=agg, pairs=pairs)
            if agg["score"] > 1 + self.state["noise"]:
                gold = self.trial(prefix + "-hold-base", self.base_plan, "audit", True)
                actual = self.trial(prefix + "-hold", row["recipe"], "audit", True)
                numerics.compare_trajectory(gold, actual, getattr(self, "bounds", None))
                replay = adamw_replay(actual, self.baseline_ulp)
                p1 = self.trial(prefix + "-save", row["recipe"], "save", True, prefix + "-restart")
                p2 = self.trial(prefix + "-resume", row["recipe"], "resume", True, prefix + "-restart")
                numerics.compare_trajectory(
                    gold,
                    {
                        **p2,
                        "metrics": p1["metrics"] + p2["metrics"],
                        "samples": p1["samples"] + p2["samples"],
                    },
                    getattr(self, "bounds", None),
                )
                outcome.update(holdout=True, resume=True, optimizer_replay=replay["max_fp32_ulp"])
                # Promotion requires the advisory review to accept. The reviewer now
                # sees every measured check; a rejection has to quote the candidate's
                # code, and a request for evidence triggers the operator-level check.
                # A reject or an unavailable reviewer leaves the candidate numerically
                # correct but unpromoted pending human review; it never changes a score.
                review, blocked = self.review_candidate(row, outcome)
                outcome.update(
                    source_review=review,
                    review_reused=bool(review.get("reused_from")),
                    promotion_blocked_by=blocked,
                )
                row["source_review"] = review
                verdict = review["verdict"]
                outcome["review_verdict"] = verdict
                outcome["verified"] = verdict == "accept"
                if verdict != "accept":
                    outcome["reason"] = (
                        f"数值与续训检查通过，但{'算子级检查未通过' if blocked and 'did not run' not in blocked else '算子级检查没有成功运行' if blocked else f'源码审核为 {verdict}'}，"
                        "未自动晋升，待人工复核"
                    )
            else:
                outcome["reason"] = "未超过预设噪声门槛"
        except (CandidateFailure, BudgetExhausted, ValueError) as exc:
            outcome["reason"] = str(exc)[:400]
        outcome["gpu_seconds_at_decision"] = self.spent(arm, "search") + self.spent(arm, "confirmation")
        outcome["rounds_at_decision"] = len(self.info["arms"][arm])
        checks[row["id"]] = outcome
        self.publish()

    def qualifying_first(self, arm):
        checks = self.info["checks"].get(arm, {})
        if not checks:
            first = next(
                (r for r in self.info["arms"][arm] if (r["scout"] or 0) > 1 + self.state["noise"]), None
            )
            if first:
                self.confirm(arm, first)

    def finish_arm(self, arm):
        valid = [r for r in self.info["arms"][arm] if r["scout"] is not None]
        if valid:
            self.confirm(arm, max(valid, key=lambda r: r["scout"]))
        checks = self.info["checks"].get(arm, {})
        promoted = [(k, c) for k, c in checks.items() if c["verified"]]
        best = max(promoted, key=lambda x: x[1]["aggregate"]["score"]) if promoted else None
        return {
            "winner": best[0] if best else self.anchor["id"],
            "score": best[1]["aggregate"]["score"] if best else 1.0,
            "rounds": len(self.info["arms"][arm]),
            "timed": len(valid),
            "first_verified": min((c["gpu_seconds_at_decision"] for _, c in promoted), default=None),
            "first_verified_round": min((c["rounds_at_decision"] for _, c in promoted), default=None),
            "gpu_seconds": self.spent(arm, "search") + self.spent(arm, "confirmation"),
        }

    def measure_against_original(self, champion):
        """Four alternating pairs of the champion against the ORIGINAL configuration.

        Every promotion is measured against the previous incumbent; this is the one
        direct measurement of the accumulated result, so it is never a product of
        per-stage ratios. Only run when the stage actually changed the incumbent.
        """
        if not self.impl_v3:
            return None
        nodes = {n["id"]: n for n in self.state["nodes"]}
        if champion not in nodes or "hooks" not in nodes[champion]["recipe"]:
            return None
        previous = read(RUNS / self.info["source"] / "campaign.json").get("stage", {}).get("baseline_direct")
        if champion == self.anchor["id"] and previous and previous.get("candidate") == champion:
            # Inherited unchanged: the parent stage already measured this implementation.
            return None
        from experiment.impl_contract import BASELINE as ORIGINAL_PLAN

        original = {
            "id": "original",
            "recipe": {
                "hypothesis": "基线：最初原版（TorchTitan 默认配置）",
                "claim": "最初原版",
                "hooks": {},
            },
        }
        self.arm, self.bucket = "shared", "final"
        self.publish(f"{champion} 对最初原版四对直接测速")
        pairs = [
            self.measure_pair(f"original-direct-{i+1}", original, nodes[champion], i, ORIGINAL_PLAN)
            for i in range(4)
        ]
        return {
            **scores(pairs),
            "candidate": champion,
            "basis": "四对独立直接测量（相对最初原版）",
            "pairs": pairs,
        }

    def execute(self):
        self.prepare()
        for i in range(1, self.state["rounds"] - self.info["start_round"] + 1):
            self.explore_stage("extension", i)
            self.qualifying_first("extension")
        extension = self.finish_arm("extension")
        self.info["champion"] = extension["winner"]
        # Independent comparison is a separate, matched experiment: both arms
        # start cold from the SAME incumbent and profile, neither sees old scores.
        for i in range(1, self.info["comparison_rounds"] + 1):
            for arm in (("independent", "evolution") if i % 2 else ("evolution", "independent")):
                self.explore_stage(arm, i)
                self.qualifying_first(arm)
        summary = {arm: self.finish_arm(arm) for arm in ("evolution", "independent")}
        cutoff = min(r["gpu_seconds"] for r in summary.values())
        for arm, stats in summary.items():
            eligible = [
                (k, c)
                for k, c in self.info["checks"].get(arm, {}).items()
                if c["verified"] and c["gpu_seconds_at_decision"] <= cutoff
            ]
            at_cutoff = max(eligible, key=lambda item: item[1]["aggregate"]["score"], default=None)
            stats.update(
                common_gpu_seconds=cutoff,
                winner_at_cutoff=at_cutoff[0] if at_cutoff else self.anchor["id"],
                score_at_cutoff=at_cutoff[1]["aggregate"]["score"] if at_cutoff else 1.0,
            )
        self.arm, self.bucket = "shared", "final"

        def winner(arm):
            return next(
                (r for r in self.info["arms"][arm] if r["id"] == summary[arm]["winner_at_cutoff"]),
                self.anchor,
            )

        left, right = winner("independent"), winner("evolution")
        if self.recipe_identity(left["recipe"]) == self.recipe_identity(right["recipe"]):
            contrast = {"basis": "同一实现", "score": 1.0, "pairs": []}
        else:
            pairs = [self.measure_pair(f"control-direct-{i+1}", left, right, i) for i in range(4)]
            contrast = {**scores(pairs), "basis": "四对独立直接测量", "pairs": pairs}
        contrast.update(independent=left["id"], evolution=right["id"], common_gpu_seconds=cutoff)
        self.info.update(extension_result=extension, control_result=summary, control_direct=contrast)
        self.info["baseline_direct"] = self.measure_against_original(extension["winner"])

        for row in self.state["nodes"][self.info["start_round"] + 1 :]:
            check = self.info["checks"].get("extension", {}).get(row["id"], {})
            if "aggregate" in check:
                if check.get("source_review"):
                    row["source_review"] = check["source_review"]
                row.update(
                    formal=check["aggregate"],
                    pairs=check["pairs"],
                    holdout=check.get("holdout", False),
                    resume=check.get("resume", False),
                    status="verified" if check["verified"] else "inconclusive",
                    feedback="通过直接复验与留出续训" if check["verified"] else check["reason"],
                )
        write(
            self.path / "verification.json",
            {
                "stage_result": extension,
                "matched_control": summary,
                "direct": contrast,
                "baseline_adamw": adamw_replay(self.reference),
            },
        )
        self.publish("已完成")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="source", required=True)
    parser.add_argument("--add", type=int, choices=range(1, 31), default=10)
    parser.add_argument("--control-rounds", type=int, choices=range(1, 11), default=5)
    args = parser.parse_args()
    if not re.fullmatch(r"t01-[a-zA-Z0-9_-]+", args.source):
        parser.error("Expected a local run ID")
    lock_path = RUNS / ".campaign.lock"
    inherited = os.environ.get("PRETRAIN_LOCK_FD")
    lock_file = os.fdopen(int(inherited), "a") if inherited else lock_path.open("a")
    with lock_file as lock:
        if not os.path.samestat(os.fstat(lock.fileno()), lock_path.stat()):
            raise ValueError("Invalid experiment lock")
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stage = Stage(RUNS / args.source, args.add, args.control_rounds)
        if stage.exported:
            print(f"已完成，保留现有快照：{stage.path / 'report.html'}")
            return
        if stage.state["phase"] != "已完成":
            # A host crash can leave a detached docker run. Only stop workers
            # bearing this exact stage label, after acquiring the GPU lock.
            orphans = subprocess.check_output(
                ["docker", "ps", "-q", "--filter", f"label=pretrain.stage={stage.path.name}"], text=True
            ).split()
            if orphans:
                subprocess.run(["docker", "rm", "-f", *orphans], check=True)
            try:
                stage.execute()
            except BaseException as exc:
                stage.publish(f"已中断：{type(exc).__name__}")
                raise
        subprocess.run([sys.executable, str(ROOT / "export_report.py"), str(stage.state_path)], check=True)


if __name__ == "__main__":
    main()
