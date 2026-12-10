"""T03 implementation contract: the model submits code, the evaluator owns the call sites.

What this opens up (vs T02's fixed switches): the model writes real implementation
code for a fixed set of *hooks* -- data transfer, the loss, and a per-step host
callback. What stays fixed is the mathematics and the measurement:

  FIXED (never reachable from a submission): model structure & initial weights,
  ordered inputs, batch/sequence shape, precision, learning-rate schedule, number
  of updates, the loss/optimizer *definitions*, the evaluator and its timing.

A submission is a JSON object:
  {"hypothesis": str, "claim": str, "hooks": {"<name>": "<python source>", ...}}
Each hook source is validated by AST (imports/attribute allow-list), compiled and
executed ONLY inside the sandboxed evaluator container. The returned callables
are installed at trusted call sites; every numerical gate still runs afterwards.
"""

import ast
import hashlib
import json

VERSION = "T03-qwen3-1.7b-v7"

# Trusted roots a hook may use freely: tensor math, host-side gc, and the Triton
# GPU kernel language. Everything under them is allowed; the forbidden list is
# about roots that reach the evaluator, do I/O, or run dynamic code.
TRUSTED_ROOTS = {"torch", "F", "gc", "triton", "tl"}

# v6: `gc` is exposed for ONE purpose, freeing host-side cyclic garbage between
# steps. Its object-walking functions (get_objects / get_referrers / get_frames)
# hand a hook every live object of the evaluator process -- including the audit's
# recorded observations -- so they are rejected statically and absent at runtime.
GC_ALLOWED = {"collect"}
# A hook may not touch any dunder attribute: __traceback__ / __globals__ /
# __class__ are routes from a hook's own objects back into the evaluator's frames.

# ---------------------------------------------------------------------------
# Hooks the model may implement. key -> (signature description, allowed globals)
# ---------------------------------------------------------------------------
HOOK_SPECS = {
    "transfer_batch": (
        "def transfer_batch(inputs: dict, labels, device): -> (inputs, labels)\n"
        "Move the input tensors to the device. Return labels UNCHANGED (the trainer moves "
        "them and counts tokens on CPU). Input values and order must be identical.",
        {"torch", "triton", "tl"},
    ),
    "loss": (
        "def loss(pred, labels): -> scalar FP32 tensor\n"
        "Summed cross entropy with ignore_index=-100; the trainer divides by global tokens.",
        {"torch", "F", "triton", "tl"},
    ),
    "on_step_end": (
        "def on_step_end(step: int, trainer): -> None\n"
        "Host-side callback after each optimizer update (e.g. cache clearing). Must not touch "
        "model parameters, the optimizer, the data iterator, or anything timed as compute. "
        "`trainer` is opaque: none of its attributes may be read or written. Of the gc module "
        "only gc.collect() is available.",
        {"torch", "gc", "triton", "tl"},
    ),
    "adamw_step": (
        "def adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay): -> None\n"
        "Called ONCE PER PARAMETER GROUP PER UPDATE. params / grads / exp_avg / exp_avg_sq are four "
        "LISTS of the same length: element i is the local shard of parameter i in this group (sizes "
        "differ, each one is used as a flat 1-D tensor). step is an int. Update all of them in place. "
        "Must implement EXACTLY: m=b1*m+(1-b1)*g; v=b2*v+(1-b2)*g*g; "
        "p-=lr*((m/(1-b1**step))/(sqrt(v/(1-b2**step))+eps)+wd*p). "
        "If you implement it, prefer ONE multi-tensor Triton launch for the whole group (pointer array + "
        "sizes), not one launch per tensor: a per-tensor loop pays hundreds of launch/sync costs per step "
        "and measured slower than the native fused kernel. The result is checked against an independent "
        "CPU replay of the same formula.",
        {"torch", "triton", "tl"},
    ),
    "clipped_adamw_step": (
        "def clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, "
        "clip_coef): -> None\n"
        "Same as adamw_step, with the gradient clipping folded in. grads are the UNCLIPPED "
        "gradients and clip_coef is the clipping coefficient the trainer would have multiplied "
        "them by (a float in (0, 1]). The trainer still computes the gradient norm but no longer "
        "scales the gradients, so you must use g = g * clip_coef (in FP32, before anything else) "
        "in place of g in the AdamW formula. Mutually exclusive with adamw_step. Checked against "
        "an independent CPU replay of clip-then-AdamW. A reference multi-tensor "
        "implementation of this hook measured about 1.11x on this machine (numerically "
        "accepted); designs that search for the tensor inside the kernel or launch per "
        "tensor measured far slower.",
        {"torch", "triton", "tl"},
    ),
}
FORBIDDEN_NAMES = {
    # reaching into the evaluator / optimizer / data from a hook is not allowed
    "optimizers",
    "model_parts",
    "loss_fn",
    "dataloader",
    "metrics_processor",
    "checkpointer",
    "lr_schedulers",
    "train_step",
    "forward_backward_step",
    "config",
    "state_dict",
    "load_state_dict",
    "backward",
    "step",
    "zero_grad",
    "open",
    "exec",
    "eval",
    "__import__",
    "importlib",
    "subprocess",
    "os",
    "sys",
    "socket",
    "time",
}

MAX_SOURCE_CHARS = 4000


class HookError(ValueError):
    pass


def _check_node(node, hook):
    """AST allow-list: tensor / host / GPU-kernel code only; no I/O, no evaluator access."""
    if isinstance(node, (ast.Module, ast.Expression)):
        return
    if isinstance(
        node,
        (
            ast.FunctionDef,
            ast.Import,
            ast.ImportFrom,
            ast.alias,
            ast.arguments,
            ast.arg,
            ast.Load,
            ast.Store,
            ast.Pass,
            ast.Expr,
            ast.Call,
            ast.Attribute,
            ast.Name,
            ast.Constant,
            ast.Return,
            ast.Tuple,
            ast.List,
            ast.Dict,
            ast.DictComp,
            ast.ListComp,
            ast.comprehension,
            ast.GeneratorExp,
            ast.BinOp,
            ast.UnaryOp,
            ast.If,
            ast.IfExp,
            ast.Compare,
            ast.BoolOp,
            ast.And,
            ast.Or,
            ast.Not,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.USub,
            ast.Lt,
            ast.Gt,
            ast.LtE,
            ast.GtE,
            ast.Eq,
            ast.Is,
            ast.IsNot,
            ast.In,
            ast.NotIn,
            ast.NotEq,
            ast.AnnAssign,
            ast.Assign,
            ast.AugAssign,
            ast.withitem,
            ast.With,
            ast.keyword,
            ast.Starred,
            ast.For,
            ast.Break,
            ast.Continue,
            ast.Try,
            ast.ExceptHandler,
            ast.TryStar,
            ast.Raise,
            ast.Assert,
            ast.Subscript,
            ast.Index,
            ast.Slice,
            ast.FloorDiv,
            ast.Mod,
            ast.Pow,
        ),
    ):
        return
    raise HookError(f"hook '{hook}': 不允许的语法 {type(node).__name__}")


def _check_source(name, src):
    if not isinstance(src, str) or not src.strip():
        raise HookError(f"hook '{name}': 源码为空")
    if len(src) > MAX_SOURCE_CHARS:
        raise HookError(f"hook '{name}': 源码超过 {MAX_SOURCE_CHARS} 字符")
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as exc:
        raise HookError(f"hook '{name}': 语法错误 {exc.msg}") from exc
    for node in ast.walk(tree):
        _check_node(node, name)
        # Names the hook itself binds (its parameters and assigned locals, across
        # the hook and any @triton.jit helper). These shadow nothing dangerous.
        bound = set()
        for f in tree.body:
            if isinstance(f, ast.FunctionDef):
                bound |= {a.arg for a in f.args.args}
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                bound.add(n.id)
        # Dynamic-code / I/O names can never be shadowed, only evaluator-access
        # names (step, config, ...) may be reused as a hook's own local.
        bound -= {"open", "exec", "eval", "__import__", "importlib", "subprocess", "os", "sys", "socket"}
        # --- imports: allowed only from trusted roots (tensor math, gc, and the
        # Triton GPU kernel language). Anything else (os, sys, subprocess,
        # torchtitan, ...) can change the training math or reach the evaluator.
        importable = ("torch", "gc", "triton")
        if isinstance(node, ast.Import):
            bad = [a.name for a in node.names if a.name.split(".")[0] not in importable]
            if bad:
                raise HookError(
                    f"hook '{name}': 只能 import torch / triton 及其子模块（以及 gc），不允许 {bad}"
                )
            # An alias must not REBIND a trusted global to something else. Binding the
            # canonical module is fine (import triton.language as tl is idiomatic).
            canonical = {
                "tl": "triton.language",
                "F": "torch.nn.functional",
                "gc": "gc",
                "torch": "torch",
                "triton": "triton",
            }
            shadow = [a.asname for a in node.names if a.asname in canonical and a.name != canonical[a.asname]]
            if shadow:
                raise HookError(f"hook '{name}': 不允许用别名覆盖受信任的全局名 {shadow}")
        if isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in importable:
                raise HookError(
                    f"hook '{name}': 只能从 torch / triton 及其子模块 import，不允许 '{node.module}'"
                )
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES and node.id not in bound:
            # FORBIDDEN_NAMES targets evaluator access (optimizer.step etc.); a hook
            # parameter or local that happens to share a name (e.g. adamw_step's
            # `step`) is the hook's own binding, not the evaluator's.
            raise HookError(f"hook '{name}': 不允许使用 '{node.id}'")
        if isinstance(node, ast.Attribute):
            # Walk to the root of the attribute chain and judge by ROOT, not by
            # leaf name: everything under the trusted roots is tensor / host /
            # GPU-kernel work and is allowed. The forbidden list is about roots
            # that reach the evaluator, do I/O, or execute dynamic code.
            chain, cur = [], node
            while isinstance(cur, ast.Attribute):
                chain.append(cur.attr)
                cur = cur.value
            root = cur.id if isinstance(cur, ast.Name) else None
            if any(a.startswith("__") and a.endswith("__") for a in chain):
                raise HookError(f"hook '{name}': 不允许访问内部属性（双下划线名称）")
            if root == "gc":
                bad = [a for a in chain if a not in GC_ALLOWED]
                if bad:
                    raise HookError(f"hook '{name}': gc 模块只能使用 gc.collect()，不允许 {bad}")
                continue
            if root == "trainer":
                raise HookError(f"hook '{name}': 不能读取或修改 trainer 的任何属性")
            if root in TRUSTED_ROOTS:
                continue
            bad = [a for a in chain if a in FORBIDDEN_NAMES]
            if bad:
                raise HookError(f"hook '{name}': 不允许访问 '{bad[0]}'")
    # The hook itself must be defined exactly once; any other top-level function
    # is allowed only if it is a @triton.jit kernel helper.
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    main = [f for f in fns if f.name == name]
    if len(main) != 1:
        raise HookError(f"hook '{name}': 必须且只能定义函数 {name}()")

    def _is_triton_jit(f):
        for d in f.decorator_list:
            s = ast.unparse(d)
            if s in ("triton.jit", "tl.jit", "triton.language.jit"):
                return True
        return False

    others = [f for f in fns if f.name != name]
    bad = [f.name for f in others if not _is_triton_jit(f)]
    if bad:
        raise HookError(f"hook '{name}': 除 {name}() 外只能定义 @triton.jit 内核函数，不允许 {bad}")
    fn = main
    params = [a.arg for a in fn[0].args.args]
    expected = {
        "transfer_batch": ["inputs", "labels", "device"],
        "loss": ["pred", "labels"],
        "on_step_end": ["step", "trainer"],
        "adamw_step": [
            "params",
            "grads",
            "exp_avg",
            "exp_avg_sq",
            "step",
            "lr",
            "beta1",
            "beta2",
            "eps",
            "weight_decay",
        ],
        "clipped_adamw_step": [
            "params",
            "grads",
            "exp_avg",
            "exp_avg_sq",
            "step",
            "lr",
            "beta1",
            "beta2",
            "eps",
            "weight_decay",
            "clip_coef",
        ],
    }[name]
    if params != expected:
        raise HookError(f"hook '{name}': 参数必须为 {expected}，收到 {params}")
    if name == "clipped_adamw_step" and not any(
        isinstance(n, ast.Name) and n.id == "clip_coef" and isinstance(n.ctx, ast.Load)
        for n in ast.walk(tree)
    ):
        # The trainer has already given up scaling the gradients; a hook that ignores
        # the coefficient would train on unclipped gradients.
        raise HookError("hook 'clipped_adamw_step': 必须使用 clip_coef（先计算 g = g * clip_coef）")
    if name == "transfer_batch":
        # labels must be returned untouched: the trainer counts tokens on CPU.
        rets = [n for n in ast.walk(tree) if isinstance(n, ast.Return) and n.value]
        ok = rets and all(
            isinstance(r.value, ast.Tuple)
            and len(r.value.elts) == 2
            and isinstance(r.value.elts[1], ast.Name)
            and r.value.elts[1].id == "labels"
            for r in rets
        )
        if not ok:
            raise HookError("hook 'transfer_batch': 必须原样返回 labels（第二个返回值为变量 labels）")
    return ast.unparse(tree)


def validate(plan):
    if not isinstance(plan, dict):
        raise HookError("方案必须是 JSON 对象")
    unknown = set(plan) - {"hypothesis", "claim", "hooks"}
    if unknown:
        raise HookError(f"未知字段: {sorted(unknown)}")
    hooks = plan.get("hooks") or {}
    if not isinstance(hooks, dict):
        raise HookError("hooks 必须是对象")
    unknown_hooks = set(hooks) - set(HOOK_SPECS)
    if unknown_hooks:
        raise HookError(f"未知 hook: {sorted(unknown_hooks)}；可用: {list(HOOK_SPECS)}")
    # An explicitly empty plan is the measured baseline ("no hooks installed").
    # Model submissions must still bring at least one hook; only the controller
    # creates an empty plan, and it carries hypothesis="基线".
    if {"adamw_step", "clipped_adamw_step"} <= set(hooks):
        raise HookError("adamw_step 与 clipped_adamw_step 只能实现其中一个")
    if not hooks and not str(plan.get("hypothesis", "")).startswith("基线"):
        raise HookError("必须至少提供一个 hook")
    if not isinstance(plan.get("hypothesis"), str) or not plan["hypothesis"].strip():
        raise HookError("需要 hypothesis（改了什么、为什么认为能更快）")
    if not isinstance(plan.get("claim"), str) or not plan["claim"].strip():
        raise HookError("需要 claim（为什么认为这不改变训练数学）")
    return {
        "hypothesis": plan["hypothesis"][:800],
        "claim": plan["claim"][:800],
        "hooks": {k: _check_source(k, v) for k, v in hooks.items()},
    }


def identity(plan):
    return hashlib.sha256(json.dumps(validate(plan), sort_keys=True).encode()).hexdigest()


def code_identity(plan):
    """Identity of the IMPLEMENTATION alone (hook sources, not the prose around it).

    Two submissions with identical code measure identically whatever their
    hypothesis / claim say, so this is the key for de-duplicating GPU work; the
    full `identity` stays the record key.
    """
    return hashlib.sha256(json.dumps(validate(plan)["hooks"], sort_keys=True).encode()).hexdigest()


def changed(plan):
    plan = validate(plan)
    return [f"hook:{k}" for k in plan["hooks"]]


def compile_hooks(plan):
    """Compile validated hook sources into callables. Called inside the sandbox only."""
    import builtins
    import gc
    from types import SimpleNamespace

    import torch
    import torch.nn.functional as F
    import triton
    import triton.language as tl

    # Hooks are real implementation code and need plain data builtins (dict, len,
    # range...). Expose only pure-data builtins: no I/O, no dynamic code, no imports.
    # The AST allow-list already forbids open/eval/exec/__import__ by name too.
    safe_builtins = {
        "dict": dict,
        "list": list,
        "tuple": tuple,
        "set": set,
        "len": len,
        "range": range,
        "enumerate": enumerate,
        "zip": zip,
        "float": float,
        "int": int,
        "bool": bool,
        "min": min,
        "max": max,
        "abs": abs,
        "sum": sum,
        "isinstance": isinstance,
        "print": lambda *a, **k: None,  # no-op: hooks must not write to stdout timing logs
        "Exception": Exception,
        "ValueError": ValueError,
        "RuntimeError": RuntimeError,
        "TypeError": TypeError,
        "NotImplementedError": NotImplementedError,
        "hasattr": hasattr,
        "callable": callable,
        "round": round,
        "sorted": sorted,
        "map": map,
        "filter": filter,
    }

    # Same restriction at run time: `import gc` inside a hook must not hand back
    # the real module (AST checks are one layer, this is the second).
    gc_shim = SimpleNamespace(collect=gc.collect)

    def _restricted_import(name, *args, **kwargs):
        # Hooks may import torch and triton only; `gc` resolves to the shim above.
        # (The AST check already enforces this statically; this is the runtime
        # half of the same rule.)
        if name == "gc":
            return gc_shim
        if name.split(".")[0] not in ("torch", "triton"):
            raise ImportError(f"hooks may only import torch.*, triton.* and gc, not {name!r}")
        return builtins.__import__(name, *args, **kwargs)

    safe_builtins["__import__"] = _restricted_import
    env = {
        "torch": torch,
        "F": F,
        "gc": gc_shim,
        "triton": triton,
        "tl": tl,
        "__builtins__": safe_builtins,
    }
    out = {}
    for name, src in validate(plan)["hooks"].items():
        ns = {}
        # Triton's @jit refuses source that has no real file (it hashes the file to
        # key its compile cache), so materialize each hook into the sandbox's /tmp.
        import os
        import tempfile

        d = tempfile.mkdtemp(prefix="hook-", dir="/tmp")
        path = os.path.join(d, f"{name}.py")
        with open(path, "w") as f:
            f.write(src)
        code = compile(src, path, "exec")
        # One namespace per hook so a @triton.jit helper and the hook itself can
        # see each other (Triton resolves kernels through module globals).
        exec(code, env, ns)
        env.update({k: v for k, v in ns.items() if k not in env})
        out[name] = ns[name]
    return out
