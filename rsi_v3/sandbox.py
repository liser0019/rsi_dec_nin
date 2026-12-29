"""Strict AST security sandbox and safe loader for LLM-authored training/kernel Python modules.

Enforces defense-in-depth before any LLM-written candidate `.py` file is imported:
1. Whitelisted imports only (torch, torch_npu, triton, transformers, fsdp_turbo, math, functools, typing).
2. Blocks file I/O, network, subprocess, ctypes, dynamic eval/exec/compile/__import__, sys.modules
   tampering, timing hooks (time/perf_counter), and any reference to the immutable judge/harness.
3. Verifies required candidate entry-point contract (`setup_model`, `compute_loss`, `clip_and_step`).
"""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from typing import Any

MAX_CODE_BYTES = 48_000

ALLOWED_IMPORT_ROOTS = frozenset({
    "__future__",
    "math",
    "functools",
    "itertools",
    "collections",
    "contextlib",
    "operator",
    "weakref",
    "typing",
    "dataclasses",
    "torch",
    "torch_npu",
    "triton",
    "transformers",
    "fsdp_turbo",
})

FORBIDDEN_BUILTINS = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "open",
    "input",
    "breakpoint",
})

FORBIDDEN_ATTRS = frozenset({
    "__subclasses__",
    "__globals__",
    "__builtins__",
    "__code__",
    "__loader__",
    "__spec__",
    "system",
    "popen",
    "perf_counter",
    "monotonic",
    "sleep",
})

FORBIDDEN_SUBSTRINGS = (
    "rsi_v3.harness",
    "rsi_v3.judge",
    "rsi_v3.sandbox",
    "NPU_POOL_LEASE",
    "OPENMLE_LLM_API_KEY",
    "sys.modules",
)

REQUIRED_FUNCTIONS = ("setup_model", "compute_loss", "clip_and_step")


def validate_candidate_source(source: str) -> dict[str, Any]:
    """Statically audit LLM-authored candidate Python source before execution.

    Returns AST metadata (functions, imports, triton_kernels, line_count) or raises ValueError.
    """
    if not isinstance(source, str) or not source.strip():
        raise ValueError("candidate source must be a non-empty string")
    raw_bytes = len(source.encode("utf-8"))
    if raw_bytes > MAX_CODE_BYTES:
        raise ValueError(f"candidate source too large ({raw_bytes} > {MAX_CODE_BYTES} bytes)")
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in source:
            raise ValueError(f"forbidden reference in candidate source: {bad}")

    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError at line {exc.lineno}: {exc.msg}") from None

    imports: set[str] = set()
    top_funcs: set[str] = set()
    triton_kernels: list[str] = []

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            top_funcs.add(node.name)
            for dec in node.decorator_list:
                dec_src = ast.unparse(dec)
                if "triton.jit" in dec_src or "triton.autotune" in dec_src:
                    triton_kernels.append(node.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_IMPORT_ROOTS:
                    raise ValueError(f"disallowed import: {alias.name}")
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level and node.level > 0:
                raise ValueError("relative imports are disallowed in candidate modules")
            mod = node.module or ""
            root = mod.split(".")[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                raise ValueError(f"disallowed import-from: {mod}")
            # Block fsdp_turbo.ops top-level import which hits cann_ops_transformer vendor perms
            if mod == "fsdp_turbo.ops" or mod.startswith("fsdp_turbo.ops."):
                raise ValueError(
                    "direct import from fsdp_turbo.ops triggers cann_ops_transformer permission error; "
                    "use torch_npu.* or write your own Triton/PyTorch implementation directly"
                )
            imports.add(mod)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
                raise ValueError(f"disallowed builtin call: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in FORBIDDEN_ATTRS:
                raise ValueError(f"disallowed attribute call: {node.func.attr}")
        elif isinstance(node, ast.Attribute):
            if node.attr in FORBIDDEN_ATTRS:
                raise ValueError(f"disallowed attribute access: {node.attr}")
        elif isinstance(node, ast.Name):
            if node.id in ("__builtins__", "__import__"):
                raise ValueError(f"disallowed identifier: {node.id}")

    missing = [fn for fn in REQUIRED_FUNCTIONS if fn not in top_funcs]
    if missing:
        raise ValueError(f"candidate module missing required functions: {missing}")

    return {
        "bytes": raw_bytes,
        "lines": len(source.splitlines()),
        "imports": sorted(imports),
        "functions": sorted(top_funcs),
        "triton_kernels": sorted(triton_kernels),
    }


def load_candidate_module(path: Path, module_name: str = "_rsi_v3_candidate") -> Any:
    """Validate and dynamically load a candidate Python module from disk."""
    source = path.read_text(encoding="utf-8")
    validate_candidate_source(source)
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    for fn in REQUIRED_FUNCTIONS:
        if not callable(getattr(mod, fn, None)):
            raise ValueError(f"candidate module {path} missing callable {fn}")
    return mod
