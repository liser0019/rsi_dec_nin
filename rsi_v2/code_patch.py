"""Controlled white-listed AST code-patch sandbox for strong-model / deep-thinking synthesis.

Allows the LLM (when escalated to strong reasoning / code-patch mode) to synthesize verified
micro-architecture forward snippets for Qwen3MLP without ever calling exec/eval on arbitrary Python.
Supported operations cover both split (gate, up) and pre-merged (gate_up_fused) MLP weights.
"""
from __future__ import annotations

import ast
from functools import lru_cache
from typing import Any

# Typed micro-IR: op_name -> (input_tags, output_tags, requires_merged_weight)
PATCH_OPS: dict[str, tuple[tuple[str, ...], tuple[str, ...], bool]] = {
    "gate": (("x",), ("g",), False),
    "up": (("x",), ("u",), False),
    "gate_up_fused": (("x",), ("gu",), True),
    "split_gu": (("gu",), ("g", "u"), True),
    "silu": (("g",), ("s",), False),
    "mul": (("s", "u"), ("h",), False),
    "swiglu_pair": (("g", "u"), ("h",), False),
    "swiglu_fused": (("gu",), ("h",), True),
    "down": (("h",), ("y",), False),
}

PATCH_SPEC = """可选 mlp_patch 字符串（受控白名单 AST 补丁，仅允许局部变量赋值与 return）：
- 当 fused_gate_up=true 时，可用：gu = gate_up_fused(x); h = swiglu_fused(gu); y = down(h); return y
  或拆解为 (g, u) = split_gu(gu); s = silu(g); h = mul(s, u); y = down(h); return y
- 当 fused_gate_up=false 时，可用：g = gate(x); u = up(x); h = swiglu_pair(g, u); y = down(h); return y
  或先 up 后 gate 重排计算顺序。禁止 import、循环、条件、属性访问或注释。"""


@lru_cache(maxsize=128)
def compile_mlp_patch(source: str, *, fused_gate_up: bool = False) -> tuple[str, ...]:
    """Statically validate and lower a whitelisted MLP patch string into a verified op sequence."""
    if not isinstance(source, str) or not 1 <= len(source) <= 512 or not source.isascii() or "#" in source:
        raise ValueError("invalid mlp_patch string")
    try:
        stmts = ast.parse(source.strip()).body
    except (SyntaxError, RecursionError, ValueError):
        raise ValueError("invalid mlp_patch syntax") from None
    if not 3 <= len(stmts) <= 6 or not isinstance(stmts[-1], ast.Return):
        raise ValueError("mlp_patch requires 2..5 assignments and final return")

    env: dict[str, str] = {"x": "x"}
    ops: list[str] = []
    for st in stmts[:-1]:
        if not isinstance(st, ast.Assign) or len(st.targets) != 1 or not isinstance(st.value, ast.Call):
            raise ValueError("mlp_patch only allows simple `var = op(args)` assignments")
        call = st.value
        if not isinstance(call.func, ast.Name) or call.func.id not in PATCH_OPS or call.keywords:
            raise ValueError(f"unsupported mlp_patch op: {ast.dump(call.func)}")
        op_name = call.func.id
        in_tags, out_tags, needs_merged = PATCH_OPS[op_name]
        if needs_merged and not fused_gate_up:
            raise ValueError(f"op {op_name} requires fused_gate_up=True")
        if op_name in ("gate", "up") and fused_gate_up:
            raise ValueError(f"op {op_name} unavailable when fused_gate_up=True (use gate_up_fused)")
        if any(not isinstance(a, ast.Name) for a in call.args):
            raise ValueError("mlp_patch arguments must be simple variable names")
        actual_tags = tuple(env.get(a.id) for a in call.args)
        if actual_tags != in_tags:
            raise ValueError(f"op {op_name} expects inputs {in_tags}, got {actual_tags}")

        lhs = st.targets[0]
        dests = lhs.elts if isinstance(lhs, ast.Tuple) else [lhs]
        if len(dests) != len(out_tags):
            raise ValueError(f"op {op_name} output arity mismatch")
        for var, tag in zip(dests, out_tags, strict=True):
            if (
                not isinstance(var, ast.Name)
                or var.id in env
                or var.id in PATCH_OPS
                or tag in env.values()
                or var.id.startswith("_")
            ):
                raise ValueError(f"invalid or duplicate variable in mlp_patch: {ast.dump(var)}")
            env[var.id] = tag
        ops.append(op_name)

    ret = stmts[-1].value
    if not isinstance(ret, ast.Name) or env.get(ret.id) != "y":
        raise ValueError("mlp_patch must return final down() output y")
    return tuple(ops)


def build_patched_mlp_forward(module: Any, ops: tuple[str, ...]):
    """Build a safe callable implementing the validated op tuple on a Qwen3MLP module."""
    import torch

    uses_swiglu = any(op in ("swiglu_pair", "swiglu_fused") for op in ops)
    npu_swiglu = None
    if uses_swiglu:
        from torch_npu import npu_swiglu as _ns
        npu_swiglu = _ns

    def forward(x):
        g = u = gu = s = h = None
        for op in ops:
            if op == "gate":
                g = module.gate_proj(x)
            elif op == "up":
                u = module.up_proj(x)
            elif op == "gate_up_fused":
                gu = module.gate_up_proj(x)
            elif op == "split_gu":
                g, u = gu.chunk(2, dim=-1)
            elif op == "silu":
                s = module.act_fn(g)
            elif op == "mul":
                h = s * u
            elif op == "swiglu_pair":
                h = npu_swiglu(torch.cat((g, u), dim=-1), dim=-1)
            elif op == "swiglu_fused":
                h = npu_swiglu(gu, dim=-1)
            elif op == "down":
                return module.down_proj(h)
        raise RuntimeError("incomplete mlp_patch execution")

    return forward
