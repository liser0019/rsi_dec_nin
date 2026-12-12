"""T02 implementation contract: what an implementation may change, and what never may.

Fixed by the evaluator (never readable or writable by a proposal): model structure,
initial weights, ordered inputs, batch/sequence shape, loss/optimizer mathematics,
precision, learning-rate schedule, gradient clipping, number of updates, measurement.
"""

import hashlib
import json

VERSION = "T02-qwen3-1.7b-v4"

# name -> (default, allowed values). Every value is applied by the trusted worker.
ENUMS = {
    "activation_checkpoint": ("selective", ("none", "selective", "full")),
    # foreach was withdrawn when an exact-equality gate rejected it. The recalibrated
    # gate (numerics.py) shows fused and foreach are BOTH correct: bit-identical under
    # selective AC, and drifting chaotically by the same order as any legal kernel
    # under AC=none. Restored as a valid choice.
    "optimizer_impl": ("fused", ("fused", "foreach")),
    "blas_backend": ("default", ("default", "cublaslt")),
    "data_transfer": ("eager", ("eager", "pinned", "prefetch")),
    # compile=blocks requires a Triton toolchain missing from the current image; and
    # per-tensor clipping changes floating-point summation order. Neither can be
    # offered until the environment / numerics are re-validated, so neither is listed.
    "compile": ("off", ("off",)),
    "grad_clipping_impl": ("foreach", ("foreach",)),
    "gc_interval": (50, (50, 200)),
    # Memory-for-time trade of the parameter gather, like activation checkpointing.
    # "never" keeps each layer's bf16 parameters unsharded after the forward pass, so
    # backward does not all-gather (cast + copy) them again. Measured on the 1.7B
    # model: bit-identical loss / gradient norm, about 2.5 GiB more peak memory.
    "fsdp_reshard_after_forward": ("default", ("default", "never")),
    # Single-rank gradient reduce. FSDP's default copies the gradients into one
    # buffer, divides that buffer by the divide factor (1.0 here) into a second
    # buffer and copies it into a third. "alias" keeps the first buffer as the
    # result. Measured on the 1.7B model: bit-identical loss / gradient norm.
    "grad_reduce_impl": ("fsdp", ("fsdp", "alias")),
}
CE_METHODS = {"reshape", "view", "flatten", "float", "size", "contiguous"}
CE_FUNCTIONS = {"cross_entropy", "log_softmax", "nll_loss"}
CE_KEYWORDS = {"dim", "reduction", "ignore_index"}


def _check_ce(expr):
    import ast

    if not isinstance(expr, str) or not 1 <= len(expr) <= 600:
        raise ValueError("ce 必须是 1–600 字符的单个表达式")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"ce 不是合法 Python 表达式: {exc.msg}") from exc
    nodes = list(ast.walk(tree))
    if len(nodes) > 85 or not isinstance(tree.body, ast.Call):
        raise ValueError("ce 必须是一个函数调用，且复杂度受限")
    for node in nodes:
        if isinstance(node, (ast.Expression, ast.Load, ast.USub)):
            continue
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            continue
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name) and node.value.id == "F":
                if node.attr in CE_FUNCTIONS:
                    continue
            elif node.attr in CE_METHODS:
                continue
        if isinstance(node, ast.keyword) and node.arg in CE_KEYWORDS:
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
        raise ValueError(f"ce 使用了契约外的操作: {ast.dump(node)[:80]}")
    return ast.unparse(tree)


# Canonical (AST-normalized) form; validate() emits exactly this spelling.
CE_REFERENCE = _check_ce(
    'F.cross_entropy(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction="sum", ignore_index=-100)'
)
DEFAULTS = {name: default for name, (default, _) in ENUMS.items()}
DEFAULTS["ce"] = CE_REFERENCE
BASELINE = dict(DEFAULTS)


def validate(plan):
    """Return the canonical plan or raise ValueError with a model-readable reason."""
    if not isinstance(plan, dict):
        raise ValueError("方案必须是 JSON 对象")
    unknown = set(plan) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"未知字段（不在可优化范围内）: {sorted(unknown)}")
    result = {}
    for name, (default, allowed) in ENUMS.items():
        value = plan.get(name, default)
        if value not in allowed:
            raise ValueError(f"{name} 只能是 {list(allowed)}，收到 {value!r}")
        result[name] = value
    result["ce"] = _check_ce(plan.get("ce", CE_REFERENCE))
    return result


def identity(plan):
    return hashlib.sha256(json.dumps(validate(plan), sort_keys=True).encode()).hexdigest()


def changed(plan):
    """Human-readable list of non-default settings, for logs and dashboards."""
    plan = validate(plan)
    out = [f"{k}={plan[k]}" for k in ENUMS if plan[k] != DEFAULTS[k]]
    if plan["ce"] != CE_REFERENCE:
        out.append("ce=custom")
    return out


_GRAD_REDUCE = "fsdp"


def grad_reduce_mode():
    """The gradient-reduce implementation actually installed (read back for the audit)."""
    return _GRAD_REDUCE


def install_grad_reduce(mode):
    """Install the gradient-reduce implementation. Called once, before the Trainer exists.

    "fsdp" leaves torch untouched. "alias" replaces FSDP's reduce for the case where no
    reduction can change a value: one rank, no all-reduce group, no divide factor and
    no dtype change. Every other case still runs torch's own implementation.
    """
    global _GRAD_REDUCE
    import torch

    _GRAD_REDUCE = mode
    if mode == "fsdp":
        return
    from torch.distributed.fsdp._fully_shard import _fsdp_collectives as fc
    from torch.distributed.fsdp._fully_shard import _fsdp_param_group as pg

    original = pg.foreach_reduce

    def reduce_without_identity_passes(
        fsdp_params,
        unsharded_grads,
        reduce_scatter_group,
        reduce_scatter_stream,
        reduce_scatter_comm,
        orig_dtype,
        reduce_dtype,
        device,
        gradient_divide_factor,
        all_reduce_group,
        all_reduce_stream,
        all_reduce_grads,
        partial_reduce_output,
        all_reduce_hook,
        force_sum_reduction_for_comms=False,
    ):
        dtype = unsharded_grads[0].dtype
        identity = (
            (reduce_scatter_group is None or reduce_scatter_group.size() == 1)
            and all_reduce_group is None
            and all_reduce_hook is None
            and (reduce_dtype or dtype) == orig_dtype
            and gradient_divide_factor in (None, 1.0)
            and not any(p.offload_to_cpu for p in fsdp_params)
        )
        arguments = (
            fsdp_params,
            unsharded_grads,
            reduce_scatter_group,
            reduce_scatter_stream,
            reduce_scatter_comm,
            orig_dtype,
            reduce_dtype,
            device,
            gradient_divide_factor,
            all_reduce_group,
            all_reduce_stream,
            all_reduce_grads,
            partial_reduce_output,
            all_reduce_hook,
            force_sum_reduction_for_comms,
        )
        if not identity:
            return original(*arguments)
        sizes = tuple(fc._get_dim0_padded_size(g.size(), 1) for g in unsharded_grads)
        buffer = reduce_scatter_comm.allocate(
            (sum(s.numel() for s in sizes),), dtype=reduce_dtype or dtype, device=device
        )
        fc.foreach_reduce_scatter_copy_in(unsharded_grads, buffer, 1)
        unsharded_grads.clear()
        handle = fc._get_device_handle(device.type)
        reduce_scatter_stream.wait_stream(handle.current_stream())
        with handle.stream(reduce_scatter_stream):
            reduce_event = reduce_scatter_stream.record_event()
            offset = 0
            for padded_size, fsdp_param in zip(sizes, fsdp_params):
                grad = torch.as_strided(
                    buffer,
                    size=fsdp_param.sharded_size,
                    stride=fsdp_param.contiguous_sharded_stride,
                    storage_offset=offset,
                )
                if fsdp_param.sharded_param.grad is not None:
                    fsdp_param.sharded_param.grad._local_tensor += grad
                else:
                    fsdp_param.sharded_param.grad = fsdp_param.to_sharded_dtensor(grad)
                hooks = getattr(fsdp_param.sharded_param, "_post_accumulate_grad_hooks", {}) or {}
                for hook in hooks.values():
                    hook(fsdp_param.sharded_param)
                offset += padded_size.numel()
            post_reduce_event = reduce_scatter_stream.record_event()
        return buffer, reduce_event, post_reduce_event, None, None, None

    pg.foreach_reduce = reduce_without_identity_passes


def apply(plan, *, trainer, config, device, strict=True):
    """Install a validated plan on a freshly built Trainer. Returns the effective settings
    read back from the live objects, which the audit compares with the plan."""
    import torch
    import torch.nn.functional as F

    effective = {}
    if plan["activation_checkpoint"] != config.activation_checkpoint.mode:
        raise RuntimeError("activation_checkpoint 必须在构建 Trainer 之前应用")
    effective["activation_checkpoint"] = config.activation_checkpoint.mode
    if strict and plan["optimizer_impl"] != config.optimizer.implementation:
        raise RuntimeError("optimizer_impl 必须在构建 Trainer 之前应用")
    # A calibration run (strict=False) executes one of PyTorch's own optimizers in
    # place of the plan's; the audit reports the one that actually ran.
    effective["optimizer_impl"] = config.optimizer.implementation
    if plan["fsdp_reshard_after_forward"] != config.parallelism.fsdp_reshard_after_forward:
        raise RuntimeError("fsdp_reshard_after_forward 必须在构建 Trainer 之前应用")
    effective["fsdp_reshard_after_forward"] = config.parallelism.fsdp_reshard_after_forward
    if plan["grad_reduce_impl"] != grad_reduce_mode():
        raise RuntimeError("grad_reduce_impl 必须在构建 Trainer 之前应用")
    effective["grad_reduce_impl"] = grad_reduce_mode()
    effective["blas_backend"] = torch.backends.cuda.preferred_blas_library(plan["blas_backend"]).name.lower()
    effective["gc_interval"] = trainer.gc_handler.gc_freq = plan["gc_interval"]

    # Data transfer: only changes how tensors reach the device, never their values or order.
    # Audit hashing runs on the raw CPU tensors before this stage, so any value or
    # ordering change would still be caught by the reference comparison.
    if plan["data_transfer"] != "eager":
        original_batch = trainer.batch_generator

        def pinned_batches(data_iterable):
            for inputs, labels in original_batch(data_iterable):
                inputs = {
                    k: (v.pin_memory() if isinstance(v, torch.Tensor) else v) for k, v in inputs.items()
                }
                yield inputs, labels.pin_memory()

        if plan["data_transfer"] == "pinned":
            trainer.batch_generator = pinned_batches
        else:  # prefetch: pin the next batch on a helper thread while this step trains
            import queue
            import threading

            def prefetching_batches(data_iterable):
                source = pinned_batches(data_iterable)
                ahead = queue.Queue(maxsize=1)

                def producer():
                    try:
                        for item in source:
                            ahead.put(item)
                    finally:
                        ahead.put(None)

                threading.Thread(target=producer, daemon=True).start()
                while True:
                    item = ahead.get()
                    if item is None:
                        return
                    yield item

            trainer.batch_generator = prefetching_batches
    effective["data_transfer"] = plan["data_transfer"]

    # compile and grad_clipping_impl are fixed to their validated default for now;
    # their non-default values failed the numeric or environment pre-flight (see ENUMS).
    effective["compile"] = plan["compile"]
    effective["grad_clipping_impl"] = plan["grad_clipping_impl"]

    if plan["ce"] != CE_REFERENCE:
        code = compile(plan["ce"], "<candidate-ce>", "eval")
        trainer.loss_fn.fn = lambda pred, labels: eval(
            code, {"__builtins__": {}}, {"F": F, "pred": pred, "labels": labels}
        )
    effective["ce"] = "custom" if plan["ce"] != CE_REFERENCE else "reference"
    return effective
