"""T01: implementation search for single-GPU causal language model pretraining."""

import ast
import hashlib
import json

VERSION = "T01-qwen3-0.6b-v1"
STEPS, WARMUP, BATCH, SEQ = 20, 5, 2, 512
REFERENCE_EXPR = (
    'F.cross_entropy(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction="sum", ignore_index=-100)'
)
BASELINE = {"activation_checkpoint": "selective", "optimizer": "fused", "ce": REFERENCE_EXPR}
METHODS = {"reshape", "view", "flatten", "float", "size", "contiguous"}
FUNCTIONS = {"cross_entropy", "log_softmax", "nll_loss"}
KEYWORDS = {"dim", "reduction", "ignore_index"}


def validate(recipe):
    if not isinstance(recipe, dict) or set(recipe) != set(BASELINE):
        raise ValueError("Expected exactly activation_checkpoint, optimizer and ce")
    if recipe["activation_checkpoint"] not in ("none", "selective", "full"):
        raise ValueError("Invalid activation checkpoint mode")
    if recipe["optimizer"] not in ("fused", "foreach", "for-loop"):
        raise ValueError("Invalid AdamW implementation")
    expr = recipe["ce"]
    if not isinstance(expr, str) or not 1 <= len(expr) <= 600:
        raise ValueError("Expected one bounded tensor expression")
    tree = ast.parse(expr.strip(), mode="eval")
    nodes = list(ast.walk(tree))
    if len(nodes) > 85 or not isinstance(tree.body, ast.Call):
        raise ValueError("Invalid expression complexity")
    for node in nodes:
        if isinstance(node, (ast.Expression, ast.Load, ast.USub)):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            continue
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "F":
                if node.attr in FUNCTIONS:
                    continue
            elif node.attr in METHODS:
                continue
        if isinstance(node, ast.keyword) and node.arg in KEYWORDS:
            continue
        if isinstance(node, ast.Name) and node.id in ("F", "pred", "labels"):
            continue
        if isinstance(node, ast.Constant) and node.value in (0, 1, 2, 100, "sum"):
            continue
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
        ):
            continue
        raise ValueError(f"Operation outside the CE contract: {ast.dump(node)[:80]}")
    return {**recipe, "ce": ast.unparse(tree)}


def identity(recipe):
    return hashlib.sha256(json.dumps(validate(recipe), sort_keys=True).encode()).hexdigest()
