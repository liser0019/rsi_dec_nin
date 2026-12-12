"""Trusted TorchTitan instrumentation. Each invocation is one fresh single-GPU process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F
from torchtitan.components.loss import CrossEntropyLoss
from torchtitan.distributed import utils as dist_utils
from torchtitan.models.qwen3 import model_registry
from torchtitan.models.qwen3.config_registry import qwen3_0_6b
from torchtitan.tools.logging import init_logger
from torchtitan.trainer import Trainer

from contract import BASELINE, BATCH, SEQ, STEPS, WARMUP, identity, validate


def sample(tensor):
    if hasattr(tensor, "to_local"):
        tensor = tensor.to_local()
    flat = tensor.detach().reshape(-1)
    return flat[[0, flat.numel() // 3, 2 * flat.numel() // 3, flat.numel() - 1]].float().tolist()


# Hash of the exact tensors the model consumes; reset after each audited step.
data_hash = hashlib.sha256()


def _install_audit_hash(trainer):
    """Wrap the *current* batch generator (hook wrapper if any) so the audit hashes
    exactly the tensors the model consumes. Idempotent."""
    if getattr(trainer.batch_generator, "_audit_hash", False):
        return
    inner = trainer.batch_generator

    def observed_batches(loader):
        for inputs, labels in inner(loader):
            for tensor in (inputs["input"], labels, inputs["positions"]):
                globals()["data_hash"].update(tensor.detach().to("cpu").contiguous().numpy().tobytes())
            yield inputs, labels

    observed_batches._audit_hash = True
    trainer.batch_generator = observed_batches


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("audit", "time", "save", "resume", "profile"), required=True)
    parser.add_argument("--holdout", action="store_true")
    args = parser.parse_args()
    out = Path("/out")
    submitted = json.loads((out / "recipe.json").read_text())
    impl = None
    hooks = None
    base_plan = None
    if os.getenv("T01_IMPL") == "3":
        # T03: the model supplies hook *code*; compiled and installed only here, in
        # the sandbox, at trusted call sites. All numerical gates still run. The
        # T02 plan in base_plan.json (the incumbent) is applied first, so hooks
        # layer on top of the measured best, not on bare defaults.
        from hooks_contract import identity as hook_identity, validate as validate_hooks

        plan = validate_hooks(submitted)
        recipe, recipe_id = plan, hook_identity
        hooks = plan
        base_path = out / "base_plan.json"
        base_plan = json.loads(base_path.read_text()) if base_path.exists() else None
    elif os.getenv("T01_IMPL") == "2":
        # T02: a declaration applied by the trusted worker, never code from the model.
        from impl_contract import identity as impl_identity, validate as validate_impl

        plan = validate_impl(submitted)
        recipe, impl, recipe_id = plan, plan, impl_identity
    else:
        validator, recipe_id = validate, identity
        if os.getenv("T01_STAGE") == "1":
            from stage_recipe import stage_identity, stage_validate

            validator, recipe_id = stage_validate, stage_identity
        recipe = validator(submitted)
    if "blas_backend" in recipe:
        torch.backends.cuda.preferred_blas_library(recipe["blas_backend"])
    if torch.cuda.device_count() != 1:
        raise RuntimeError("T01 requires exactly one CUDA device")
    os.environ.update(LOCAL_RANK="0", RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1", MASTER_PORT="29501")
    init_logger()
    config = qwen3_0_6b()
    # Keep the T01 AdamW schedule, data and precision fixed across sizes.
    model_size = os.getenv("T01_MODEL", "0.6B")
    config.model_spec = model_registry(model_size)
    config.hf_assets_path = "/tokenizer"
    config.loss = CrossEntropyLoss.Config()
    config.training.global_batch_size = config.training.local_batch_size = BATCH
    config.training.seq_len = SEQ
    # Validation only, never part of the search contract: T01_VALIDATION_STEPS runs a
    # longer schedule (same warm-up, learning-rate plan stretched to the new length)
    # to check that an implementation stays correct and fast beyond the 20-step task.
    longer = int(os.environ["T01_VALIDATION_STEPS"]) if os.environ.get("T01_VALIDATION_STEPS") else None
    steps = longer or (STEPS if args.mode == "time" else (3 if args.mode == "save" else 6))
    config.training.steps = steps
    config.lr_scheduler.total_steps = longer or STEPS
    config.debug.seed = int(os.getenv("T01_HOLD_SEED", "73")) if args.holdout else 42
    config.debug.deterministic = True
    config.debug.enable_structured_logging = False
    config.dataloader.dataset = "c4_test"
    if args.holdout:
        # Disjoint document block for the final fresh-seed replay.
        corpus = Path("tests/assets/c4_test/data.json").read_text().splitlines()
        folder = Path("/tmp/holdout")
        folder.mkdir()
        (folder / "data.json").write_text("\n".join(corpus[len(corpus) // 2 :]) + "\n")
        config.dataloader.dataset_path = str(folder)
    config.dump_folder = str(out / "artifacts")
    config.checkpoint.enable = args.mode in ("save", "resume")
    config.checkpoint.last_save_model_only = False
    config.checkpoint.load_only = args.mode == "resume"
    config.checkpoint.load_step = 3 if args.mode == "resume" else -1
    config.activation_checkpoint.mode = (
        base_plan["activation_checkpoint"]
        if (hooks is not None and base_plan)
        else ("selective" if hooks is not None else recipe["activation_checkpoint"])
    )
    config.optimizer.implementation = (
        (base_plan["optimizer_impl"] if base_plan else "fused")
        if hooks is not None
        else (recipe["optimizer"] if impl is None else recipe["optimizer_impl"])
    )
    # Parameter-gather policy (T02 switch; inherited from the incumbent plan under
    # T03). Must be set before the Trainer builds the FSDP modules.
    config.parallelism.fsdp_reshard_after_forward = (
        base_plan.get("fsdp_reshard_after_forward", "default")
        if (hooks is not None and base_plan)
        else recipe.get("fsdp_reshard_after_forward", "default")
    )
    # Validation only, never reachable from a candidate: run one of PyTorch's own
    # optimizers as a calibration member (for-loop is outside the T02 contract).
    override = os.environ.get("T01_VALIDATION_OPTIMIZER")
    if override:
        config.optimizer.implementation = override
    config.metrics.log_freq = 1
    grad_reduce = (
        base_plan.get("grad_reduce_impl", "fsdp")
        if (hooks is not None and base_plan)
        else recipe.get("grad_reduce_impl", "fsdp")
    )
    if grad_reduce != "fsdp":
        from impl_contract import install_grad_reduce

        install_grad_reduce(grad_reduce)
    if args.mode == "profile":
        # Collect updates 5 and 6 after allocator/optimizer initialization.
        config.profiler.enable_profiling = True
        config.profiler.profile_freq = 6
        config.profiler.profiler_warmup = 1
        config.profiler.profiler_active = 2
        config.profiler.profiler_repeat = 1
    trainer = Trainer(config)
    effective = None
    hook_log = None
    audit = args.mode not in ("time", "profile")
    if hooks is not None:
        from hooks_contract import compile_hooks

        # incumbent's CE first (from the T02 base plan), then hooks on top
        if (
            base_plan
            and base_plan.get("ce")
            and base_plan["ce"]
            != "F.cross_entropy(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction='sum', ignore_index=-100)"
        ):
            base_ce = compile(base_plan["ce"], "<base-ce>", "eval")
            trainer.loss_fn.fn = lambda pred, labels: eval(
                base_ce, {"__builtins__": {}}, {"F": F, "pred": pred, "labels": labels}
            )
        callables = compile_hooks(hooks)
        hook_log = {
            "installed": sorted(callables),
            "transfer_calls": 0,
            "loss_calls": 0,
            "step_calls": 0,
            "adamw_calls": 0,
        }
        if "loss" in callables:
            user_loss = callables["loss"]

            def counting_loss(pred, labels):
                hook_log["loss_calls"] += 1
                return user_loss(pred, labels)

            trainer.loss_fn.fn = counting_loss
        if "transfer_batch" in callables:
            # Chain (outer -> inner): audit hash wrapper -> hook wrapper -> real generator.
            # Resolve the real generator once, before any wrapper is assigned, so the
            # wrappers never capture themselves.
            real_generator = trainer.__class__.batch_generator
            user_transfer = callables["transfer_batch"]

            def transferring_batches(loader):
                for inputs, labels in real_generator(trainer, loader):
                    hook_log["transfer_calls"] += 1
                    yield user_transfer(inputs, labels, trainer.device)

            trainer.batch_generator = transferring_batches
            # The audit wrapper hashes AFTER the hook ran, on whatever the hook
            # returned (moved to CPU for hashing). A hook that changed values or
            # order is therefore caught by the input-hash comparison.
            if audit:
                _install_audit_hash(trainer)
        if "on_step_end" in callables:
            user_step = callables["on_step_end"]
            original_train_step = trainer.train_step

            def stepping(iterator):
                result = original_train_step(iterator)
                hook_log["step_calls"] += 1
                user_step(trainer.step, trainer)
                return result

            trainer.train_step = stepping
        fused_clip = "clipped_adamw_step" in callables
        if "adamw_step" in callables or fused_clip:
            # Replace the optimizer's update math with the hook's implementation.
            # The AdamW *definition* is fixed; only the kernel changes. The hook is
            # called once per parameter group with that group's real optimizer state,
            # so the independent AdamW replay still verifies every sampled coordinate.
            #
            # With clipped_adamw_step the trusted trainer still computes (and reports)
            # the gradient norm but stops scaling the gradients itself: the hook gets
            # the clipping coefficient and applies g * clip_coef first, which removes
            # a full read+write pass over every gradient. The first update always
            # runs the native clip and the native optimizer step, which creates the
            # AdamW state the hook then takes over from.
            user_adamw = callables["clipped_adamw_step" if fused_clip else "adamw_step"]
            native_optim_step = trainer.optimizers.step
            hook_log["adamw_calls"] = 0
            coefficient = {"value": 1.0}

            def stepped(closure=None):
                assert closure is None
                # AdamW state is created lazily by the first update. Let the native
                # step run once to initialise exp_avg/exp_avg_sq/step, then take over
                # from the second update so the hook always sees real state.
                if not getattr(trainer.optimizers, "_hook_adamw_ready", False):
                    native_optim_step()
                    trainer.optimizers._hook_adamw_ready = True
                    return

                # ensure the state tensors the audit reads are exactly the ones the
                # hook updated (in-place). Under FSDP2 the parameters/grads/state are
                # DTensors (sharded); a raw kernel needs each shard's local storage,
                # which shares memory with the DTensor so in-place edits are visible.
                def local(t):
                    return t.to_local() if hasattr(t, "to_local") else t

                # ONE call per parameter group per update, carrying the whole group as
                # parallel lists. The earlier per-tensor call forced ~310 launches and
                # a GPU->host sync per tensor per step, which by itself is slower than
                # the native fused kernel; the group form lets a submission launch a
                # single multi-tensor kernel.
                for opt in trainer.optimizers.optimizers:
                    for group in opt.param_groups:
                        lr, b1, b2, eps, wd = (
                            group["lr"],
                            group["betas"][0],
                            group["betas"][1],
                            group["eps"],
                            group["weight_decay"],
                        )
                        params, grads, firsts, seconds, states = [], [], [], [], []
                        for p in group["params"]:
                            if p.grad is None:
                                continue
                            st = opt.state[p]
                            if not st:
                                continue
                            params.append(p)
                            grads.append(p.grad)
                            firsts.append(st["exp_avg"])
                            seconds.append(st["exp_avg_sq"])
                            states.append(st)
                        if not params:
                            continue
                        step_t = states[0]["step"]
                        step = int(step_t.item()) + 1 if torch.is_tensor(step_t) else int(step_t) + 1
                        for st in states:
                            if torch.is_tensor(st["step"]):
                                st["step"].add_(1)
                            else:
                                st["step"] = step
                        arguments = (
                            [local(p) for p in params],
                            [local(g) for g in grads],
                            [local(m) for m in firsts],
                            [local(v) for v in seconds],
                            step,
                            lr,
                            b1,
                            b2,
                            eps,
                            wd,
                        )
                        if fused_clip:
                            user_adamw(*arguments, coefficient["value"])
                        else:
                            user_adamw(*arguments)
                        hook_log["adamw_calls"] += 1

            trainer.optimizers.step = stepped
            if fused_clip:
                real_clip = dist_utils.clip_grad_norm_

                def clip_without_scaling(
                    parameters,
                    max_norm,
                    norm_type=2.0,
                    error_if_nonfinite=False,
                    foreach=None,
                    pp_mesh=None,
                    **keywords,
                ):
                    """The gradient norm exactly as the trainer computes it; scaling is the hook's job."""
                    parameters = list(parameters)
                    # The trainer always passes ep_enabled (False here); only a setting this
                    # fast path does not cover sends it back to the native implementation.
                    extra = dict(keywords, ep_enabled=keywords.get("ep_enabled", False))
                    unsupported = bool(extra["ep_enabled"]) or bool(set(extra) - {"ep_enabled"})
                    if (
                        not getattr(trainer.optimizers, "_hook_adamw_ready", False)
                        or pp_mesh is not None
                        or unsupported
                    ):
                        # Native path: the first update, or a setup this fast path does not
                        # cover. The gradients arrive already clipped, so the coefficient is 1.
                        coefficient["value"] = 1.0
                        return real_clip(
                            parameters, max_norm, norm_type, error_if_nonfinite, foreach, pp_mesh, **extra
                        )
                    with torch.no_grad():
                        grads = [q.grad for q in parameters if q.grad is not None]
                        total_norm = torch.nn.utils.get_total_norm(
                            grads, norm_type, error_if_nonfinite, foreach
                        )
                        if hasattr(total_norm, "full_tensor"):
                            total_norm = total_norm.full_tensor()
                        coefficient["value"] = float(
                            torch.clamp(max_norm / (total_norm + 1e-6), max=1.0).item()
                        )
                    return total_norm

                dist_utils.clip_grad_norm_ = clip_without_scaling
        effective = {"hooks": sorted(callables)}
    elif impl is not None:
        from impl_contract import apply as apply_impl

        effective = apply_impl(
            impl,
            trainer=trainer,
            config=config,
            device=trainer.device,
            strict=not os.environ.get("T01_VALIDATION_OPTIMIZER"),
        )
    elif recipe["ce"] != validate(BASELINE)["ce"]:
        compiled = compile(recipe["ce"], "<candidate-ce>", "eval")
        trainer.loss_fn.fn = lambda pred, labels: eval(
            compiled, {"__builtins__": {}, "F": F}, {"pred": pred, "labels": labels}
        )

    observations, metrics = [], []
    elapsed = None
    peak = 0

    if audit:
        _install_audit_hash(trainer)

    original_log = trainer.metrics_processor.log

    def record_metrics(step, loss, max_loss, grad_norm, extra_metrics):
        nonlocal peak
        peak = max(peak, torch.cuda.max_memory_allocated())
        metrics.append(dict(step=step, loss=loss, grad_norm=grad_norm, tokens=trainer.ntokens_seen))
        original_log(step, loss, max_loss, grad_norm, extra_metrics)

    trainer.metrics_processor.log = record_metrics
    if audit:
        _install_audit_hash(trainer)
        named = list(trainer.model_parts[0].named_parameters())
        selected = [named[(len(named) - 1) * index // 7] for index in range(8)]
        optimizer = trainer.optimizers.optimizers[0]
        original_clip = dist_utils.clip_grad_norm_

        def observed_clip(*arguments, **kwargs):
            # Coordinates sampled immediately before clipping, not from a log message.
            observations.append(
                {
                    "batch_hash": data_hash.hexdigest(),
                    "grads": [sample(p.grad) for _, p in selected],
                }
            )
            return original_clip(*arguments, **kwargs)

        dist_utils.clip_grad_norm_ = observed_clip

    original_step = trainer.train_step
    start = None

    def observed_step(iterator):
        nonlocal start, elapsed
        if trainer.step == WARMUP + 1 and not audit:
            torch.cuda.synchronize()
            start = perf_counter()
        original_step(iterator)
        if audit:
            current = observations[-1]
            current["weights"] = [sample(p) for _, p in selected]
            current["moments"] = [
                [sample(optimizer.state[p][key]) for key in ("exp_avg", "exp_avg_sq")] for _, p in selected
            ]
            current["optimizer_steps"] = [int(optimizer.state[p]["step"].item()) for _, p in selected]
            globals()["data_hash"] = hashlib.sha256()
        elif trainer.step == steps:
            torch.cuda.synchronize()
            elapsed = perf_counter() - start

    trainer.train_step = observed_step
    try:
        trainer.train()
        result = dict(
            model="Qwen3-" + model_size,
            recipe_hash=recipe_id(recipe),
            device=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            nparams=sum(p.numel() for p in trainer.model_parts[0].parameters()),
            data_sha256=hashlib.sha256(Path("tests/assets/c4_test/data.json").read_bytes()).hexdigest(),
            metrics=metrics,
            samples=observations,
            steady_seconds=elapsed,
            peak_bytes=peak,
            effective=effective,
            hook_calls=hook_log,
        )
        (out / f"{args.mode}.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    finally:
        trainer.close()
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    run()
