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


SCOPE_TARGETS: dict[str, tuple[str, ...]] = {
    "loss": ("lm_head_loss", "compute_loss"),
    "optim": ("_FUSED_STATE", "_local", "_fused_adamw_step", "_collect_local_grads", "clip_and_step"),
    "attn": ("_get_causal_mask", "_npu_fused_attention", "_FusedRoPE", "_apply_rotary", "_patch_attention"),
}


def _top_level_symbol_name(node: ast.stmt) -> str | None:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        return node.targets[0].id
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _node_span(node: ast.stmt) -> tuple[int, int]:
    start = node.lineno
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.decorator_list:
        start = min(start, *(d.lineno for d in node.decorator_list))
    end = getattr(node, "end_lineno", node.lineno) or node.lineno
    return start, end


def extract_scope_view(source: str, scope: str) -> dict[str, Any]:
    """Extract only the editable hotspot symbols for Kernel-Scoped RSI plus frozen backbone signatures."""
    if scope not in SCOPE_TARGETS:
        raise ValueError(f"unsupported scope {scope!r}; expected one of {sorted(SCOPE_TARGETS)}")
    tree = ast.parse(source)
    lines = source.splitlines()
    target_names = set(SCOPE_TARGETS[scope])

    editable_blocks: list[str] = []
    editable_names: list[str] = []
    frozen_signatures: list[str] = []

    for node in tree.body:
        name = _top_level_symbol_name(node)
        if name is None:
            continue
        is_triton = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
            "triton.jit" in ast.unparse(d) or "triton.autotune" in ast.unparse(d)
            for d in node.decorator_list
        )
        # Include any triton kernel or autograd Function belonging to this scope alongside target symbols
        if name in target_names or (is_triton and (scope in name.lower() or scope == "loss")):
            s, e = _node_span(node)
            editable_blocks.append("\n".join(lines[s - 1 : e]))
            editable_names.append(name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            args_src = ast.unparse(node.args)
            frozen_signatures.append(f"def {node.name}({args_src})")
        elif isinstance(node, ast.ClassDef):
            frozen_signatures.append(f"class {node.name}")

    return {
        "scope": scope,
        "editable_names": editable_names,
        "editable_code": "\n\n\n".join(editable_blocks),
        "frozen_signatures": frozen_signatures,
    }


def splice_scoped_patch(parent_source: str, patch_source: str, *, scope: str) -> str:
    """AST-splice a focused hotspot patch (with optional new imports & @triton.jit helpers) into parent_source.

    Validates the resulting merged source through `validate_candidate_source` before returning.
    """
    if scope not in SCOPE_TARGETS:
        raise ValueError(f"unsupported scope {scope!r}")
    p_tree = ast.parse(parent_source)
    try:
        patch_tree = ast.parse(patch_source)
    except SyntaxError as exc:
        raise ValueError(f"SyntaxError in scoped patch at line {exc.lineno}: {exc.msg}") from None

    p_lines = parent_source.splitlines()
    patch_lines = patch_source.splitlines()

    # Separate imports vs body definitions in patch_source
    existing_import_lines = {
        "\n".join(p_lines[_node_span(n)[0] - 1 : _node_span(n)[1]]).strip()
        for n in p_tree.body
        if isinstance(n, (ast.Import, ast.ImportFrom))
    }
    new_imports: list[str] = []
    patch_defs: list[tuple[str | None, str]] = []
    redefined_names: set[str] = set()

    for node in patch_tree.body:
        s, e = _node_span(node)
        snippet = "\n".join(patch_lines[s - 1 : e])
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            if snippet.strip() not in existing_import_lines and snippet.strip() not in new_imports:
                new_imports.append(snippet.strip())
            continue
        # Ignore standalone module docstring in patch
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            continue
        sym = _top_level_symbol_name(node)
        if sym:
            redefined_names.add(sym)
        patch_defs.append((sym, snippet))

    if not patch_defs:
        raise ValueError("scoped patch contained no function, class, or kernel definitions")

    # Find insertion points in parent_source:
    # 1) After last top-level import for new_imports
    last_import_end = 0
    for node in p_tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            last_import_end = max(last_import_end, _node_span(node)[1])

    # 2) Remove spans of parent symbols redefined by patch (and mark first removed line for splicing)
    target_names = set(SCOPE_TARGETS[scope])
    remove_spans: list[tuple[int, int]] = []
    anchor_line: int | None = None
    for node in p_tree.body:
        sym = _top_level_symbol_name(node)
        if sym and sym in redefined_names:
            sp = _node_span(node)
            remove_spans.append(sp)
            if anchor_line is None:
                anchor_line = sp[0]
        elif sym and sym in target_names and anchor_line is None:
            anchor_line = _node_span(node)[0]

    # Reconstruct merged file line by line
    def _in_removed(lineno: int) -> bool:
        return any(s <= lineno <= e for s, e in remove_spans)

    out_lines: list[str] = []
    inserted_imports = False
    inserted_patch = False
    patch_block = "\n\n\n".join(snip for _, snip in patch_defs)

    for idx, line in enumerate(p_lines, start=1):
        if anchor_line is not None and idx == anchor_line and not inserted_patch:
            out_lines.append(patch_block)
            out_lines.append("")
            inserted_patch = True
        if not _in_removed(idx):
            out_lines.append(line)
        if idx == last_import_end and new_imports and not inserted_imports:
            out_lines.extend(new_imports)
            inserted_imports = True

    if new_imports and not inserted_imports:
        out_lines = new_imports + [""] + out_lines
    if not inserted_patch:
        out_lines.append("")
        out_lines.append(patch_block)

    merged = "\n".join(out_lines).rstrip() + "\n"
    validate_candidate_source(merged)
    return merged
