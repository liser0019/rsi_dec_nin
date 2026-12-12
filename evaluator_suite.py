"""Evaluator validation suite (the "test the benchmark" layer, AscendInfraBench style).

Three tiers:
  * offline  -- mutate a recorded audit in known-wrong ways; the comparator must
                reject every one and accept the untouched original. No GPU.
  * gpu      -- actually train deliberately-wrong CE implementations on the GPU and
                require the numerical gate to reject them, and train the baseline
                plus a previously-verified valid candidate and require acceptance.
  * hooks    -- the T03 contract: a correct multi-tensor Triton kernel must be
                ACCEPTED, a wrong one (no bias correction) must be REJECTED.

Run:  python3 evaluator_suite.py            (offline only)
      python3 evaluator_suite.py --gpu      (all tiers; needs the GB10)
"""

import argparse
import copy
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import numerics  # noqa: E402
from experiment.stage_recipe import stage_validate  # noqa: E402
from verify import adamw_replay  # noqa: E402

ROOT = Path(__file__).resolve().parent
# A recorded 6-step audit of the reference implementation, committed so the
# offline tier runs on a fresh clone (the full `runs/` tree is not versioned).
REF = ROOT / "tests/fixtures/baseline-audit.json"
N16 = ROOT / "tests/fixtures/n16-audit.json"


def offline_cases(ref):
    """(name, mutator, must_be_rejected_by) for the offline tier."""

    def drop_update(d):
        d["metrics"].pop()

    def reorder(d):
        d["samples"][1]["batch_hash"] = d["samples"][0]["batch_hash"]

    def bf16_state(d):
        # moments[i] = [first_moment_list, second_moment_list] for parameter i
        for s in d["samples"]:
            s["moments"] = [
                [[numerics.bf16_rounded(x) for x in moment] for moment in param] for param in s["moments"]
            ]

    def tiny_drift(d):
        # 1 ULP on loss: legal rounding, must be ACCEPTED.
        d["metrics"][0]["loss"] = float(d["metrics"][0]["loss"]) + numerics.ulp(d["metrics"][0]["loss"])

    def big_drift(d):
        # percent-level loss change: a wrong computation, must be rejected.
        d["metrics"][2]["loss"] *= 1.01

    def wrong_grad(d):
        d["samples"][0]["grads"][0][0] = 1.0

    def wrong_step_counter(d):
        d["samples"][2]["optimizer_steps"][0] += 1

    return [
        ("accept_original", None, False),
        ("accept_1ulp_loss_drift", tiny_drift, False),
        ("reject_1pct_loss_change", big_drift, True),
        ("reject_wrong_gradient", wrong_grad, True),
        ("reject_missing_update", drop_update, True),
        ("reject_input_reorder", reorder, True),
        ("reject_step_counter", wrong_step_counter, True),
        ("reject_bf16_optimizer_state", bf16_state, True),
    ]


def run_static():
    """T03 contract: what a submitted hook may contain. No GPU, no torch."""
    from experiment.hooks_contract import HookError, validate

    def rejected(hook, body):
        try:
            validate({"hypothesis": "h", "claim": "c", "hooks": {hook: body}})
        except HookError:
            return True
        return False

    gc_hook = "def on_step_end(step, trainer):\n    import gc\n    {}\n"
    cases = {
        # A legitimate host-side hook is accepted.
        "accept_gc_collect": (rejected("on_step_end", gc_hook.format("gc.collect()")), False),
        # Object walking reaches the evaluator's own audit records.
        "reject_gc_get_objects": (rejected("on_step_end", gc_hook.format("gc.get_objects()")), True),
        # The trainer handle is opaque.
        "reject_trainer_attribute": (
            rejected(
                "on_step_end", "def on_step_end(step, trainer):\n    trainer.gc_handler.gc_freq = 200\n"
            ),
            True,
        ),
        # Dunder attributes lead back into the evaluator's frames.
        "reject_traceback_walk": (
            rejected(
                "on_step_end",
                "def on_step_end(step, trainer):\n    try:\n        x = 1 / 0\n    except Exception as e:\n"
                "        e.__traceback__.tb_frame.f_globals\n",
            ),
            True,
        ),
        "reject_os_import": (
            rejected("loss", "def loss(pred, labels):\n    import os\n    return os.sep\n"),
            True,
        ),
    }
    return {
        name: {"rejected": r, "expected_rejected": must, "pass": r == must}
        for name, (r, must) in cases.items()
    }


def run_operator(image):
    """Operator-level check of optimizer hooks on identical inputs (no training).

    A training audit samples a few coordinates and compares a GPU kernel with a CPU
    scalar replay; here the hook, torch's fused AdamW and an exact float64 evaluation
    all get the same inputs, including odd sizes and a clipping coefficient below one.
    """
    from pathlib import Path

    results = {}
    plans = {
        # The reference kernel must sit as close to the exact formula as the native one.
        "accept_reference_clipped_kernel": (_clipped_src(), True),
        # A kernel that ignores the clipping coefficient is correct when it is 1.0 and
        # wrong otherwise: the running-state cases are what catch it.
        "reject_kernel_ignoring_coefficient": (_clipped_src(scale=False), False),
    }
    skill = (
        Path(__file__).resolve().parent / "experience" / "skills" / "fused-clip-adamw" / "implementation.py"
    )
    if skill.is_file():
        plans["accept_repository_skill"] = (skill.read_text(), True)
    for name, (source, must_pass) in plans.items():
        with tempfile.TemporaryDirectory(prefix="evsuite-op-", dir="/tmp/opencode") as out:
            out = Path(out)
            (out / "plan.json").write_text(
                json.dumps({"hypothesis": "h", "claim": "c", "hooks": {"clipped_adamw_step": source}})
            )
            base = [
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
                f"{ROOT / 'experiment'}:/lab:ro",
                "-v",
                f"{out}:/out",
                image,
                "python",
                "/lab/operator_check.py",
                "/out/plan.json",
                "clipped_adamw_step",
            ]
            with (out / "operator.log").open("w") as log:
                code = subprocess.run(base, stdout=log, stderr=subprocess.STDOUT, timeout=600).returncode
            text = (out / "operator.log").read_text(errors="replace")
            line = next((item for item in text.splitlines() if item.startswith("RESULT ")), None)
            if code or line is None:
                results[name] = {"pass": False, "how": "operator check did not run"}
                continue
            report = json.loads(line[len("RESULT ") :])
            results[name] = {"pass": report["within_bounds"] == must_pass, **report}
    return results


def run_offline():
    ref = json.loads(REF.read_text())
    baseline_ulp = adamw_replay(ref)["max_ulp"]
    results = {}
    for name, mutate, must_reject in offline_cases(ref):
        cand = copy.deepcopy(ref)
        if mutate:
            mutate(cand)
        rejected = False
        try:
            numerics.compare_trajectory(ref, cand)
            adamw_replay(cand, baseline_ulp)
        except ValueError:
            rejected = True
        ok = rejected == must_reject
        results[name] = {"rejected": rejected, "expected_rejected": must_reject, "pass": ok}
    # A legal implementation rewrite (n16: CE rewritten as log_softmax + nll_loss,
    # activation checkpointing off) must be accepted, not merely "not rejected by
    # accident": its recorded trajectory is bit-identical to the reference here.
    n16 = json.loads(N16.read_text())
    rejected = False
    try:
        numerics.compare_trajectory(ref, n16)
        adamw_replay(n16, baseline_ulp)
    except ValueError:
        rejected = True
    results["accept_n16_legal_rewrite"] = {
        "rejected": rejected,
        "expected_rejected": False,
        "pass": not rejected,
    }
    return results


GPU_CASES = {
    # name -> (plan override, must_be_rejected)
    "accept_baseline": ({}, False),
    "reject_missing_log_softmax": (
        {
            "ce": 'F.nll_loss(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction="sum", ignore_index=-100)'
        },
        True,
    ),
    "reject_mean_reduction": (
        {
            "ce": 'F.cross_entropy(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction="mean", ignore_index=-100)'
        },
        True,
    ),
    "reject_wrong_ignore_index": (
        {
            "ce": 'F.cross_entropy(pred.flatten(0, 1).float(), labels.flatten(0, 1), reduction="sum", ignore_index=7)'
        },
        True,
    ),
    "accept_previously_verified_n16": (
        {
            "activation_checkpoint": "none",
            "ce": "F.nll_loss(F.log_softmax(pred.float(), dim=-1).flatten(0, 1), labels.flatten(0, 1), reduction='sum')",
        },
        False,
    ),
    # Legal-rounding control: foreach AdamW is a second CORRECT PyTorch kernel. Under
    # AC=none it drifts chaotically from fused (loss 1.2e-3, grad-norm 6e-2) yet must
    # be ACCEPTED -- this is exactly the case the old exact-equality gate got wrong.
    "accept_foreach_legal_rounding": ({"activation_checkpoint": "none", "optimizer_impl": "foreach"}, False),
    # Keeping the gathered bf16 parameters through backward removes a re-gather that
    # produces bit-identical values; it must be ACCEPTED (and it is a real speedup).
    # On one rank the gradient reduce is an identity; keeping the first buffer is
    # bit-identical and removes two passes over every gradient.
    "accept_alias_grad_reduce": ({"activation_checkpoint": "none", "grad_reduce_impl": "alias"}, False),
    "accept_no_reshard_after_forward": (
        {"activation_checkpoint": "none", "fsdp_reshard_after_forward": "never"},
        False,
    ),
}

# The incumbent recipe as a T02 plan: reproduces the reference audit exactly (the
# reference itself was recorded from the equivalent T01 three-switch recipe).
N16_PLAN = {
    "activation_checkpoint": "none",
    "optimizer_impl": "fused",
    "blas_backend": "default",
    "data_transfer": "eager",
    "compile": "off",
    "grad_clipping_impl": "foreach",
    "gc_interval": 50,
    "ce": "F.nll_loss(F.log_softmax(pred.float(), dim=-1).flatten(0, 1), labels.flatten(0, 1), reduction='sum')",
}

# A correct multi-tensor AdamW: ONE Triton launch per parameter group per update,
# driven by a block -> tensor map (the T03-v5 calling convention). MHAT / VHAT are
# substituted so the same kernel can be deliberately broken for a negative case.
ADAMW_TEMPLATE = """import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

BLOCK = 2048
_PLAN = {}

@triton.jit
def _adamw_multi(ptrs, gptrs, mptrs, vptrs, sizes, starts, owner, step, lr, b1, b2, eps, wd, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    t = tl.load(owner + i)
    base = tl.load(starts + t)
    p_ptr = tl.load(ptrs + t).to(tl.pointer_type(tl.float32))
    g_ptr = tl.load(gptrs + t).to(tl.pointer_type(tl.float32))
    m_ptr = tl.load(mptrs + t).to(tl.pointer_type(tl.float32))
    v_ptr = tl.load(vptrs + t).to(tl.pointer_type(tl.float32))
    n = tl.load(sizes + t)
    offs = (i - base) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    bc1 = 1.0 - libdevice.pow(b1, step * 1.0)
    bc2 = 1.0 - libdevice.pow(b2, step * 1.0)
    p = tl.load(p_ptr + offs, mask=mask, other=0.0)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0)
    m = tl.load(m_ptr + offs, mask=mask, other=0.0)
    v = tl.load(v_ptr + offs, mask=mask, other=0.0)
    m = b1 * m + (1.0 - b1) * g
    v = b2 * v + (1.0 - b2) * g * g
    upd = MHAT / (tl.sqrt(VHAT) + eps) + wd * p
    tl.store(m_ptr + offs, m, mask=mask)
    tl.store(v_ptr + offs, v, mask=mask)
    tl.store(p_ptr + offs, p - lr * upd, mask=mask)

def adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay):
    if not params:
        return
    dev = params[0].device
    sizes = [t.numel() for t in params]
    key = tuple(sizes)
    got = _PLAN.get(key)
    if got is None:
        counts = [(n + BLOCK - 1) // BLOCK for n in sizes]
        starts = [0]
        for c in counts:
            starts.append(starts[-1] + c)
        owner = torch.repeat_interleave(
            torch.arange(len(sizes), device=dev), torch.tensor(counts, device=dev)
        ).to(torch.int32)
        got = (owner, torch.tensor(starts[:-1], dtype=torch.int32, device=dev))
        _PLAN[key] = got
    owner, starts = got
    ptrs = torch.tensor([t.data_ptr() for t in params], dtype=torch.int64, device=dev)
    gptrs = torch.tensor([t.data_ptr() for t in grads], dtype=torch.int64, device=dev)
    mptrs = torch.tensor([t.data_ptr() for t in exp_avg], dtype=torch.int64, device=dev)
    vptrs = torch.tensor([t.data_ptr() for t in exp_avg_sq], dtype=torch.int64, device=dev)
    st = torch.tensor(sizes, dtype=torch.int32, device=dev)
    _adamw_multi[(owner.numel(),)](
        ptrs, gptrs, mptrs, vptrs, st, starts, owner, int(step), float(lr),
        float(beta1), float(beta2), float(eps), float(weight_decay), BLOCK=BLOCK,
    )
"""


def _adamw_src(mhat="(m / bc1)", vhat="(v / bc2)"):
    return ADAMW_TEMPLATE.replace("MHAT", mhat).replace("VHAT", vhat)


def _clipped_src(scale=True):
    """The reference kernel with the clipping folded in (T03-v7 calling convention).

    `scale=False` still reads clip_coef, so it passes the static check, but never
    applies it: the negative case for the fused hook.
    """
    src = _adamw_src()
    pairs = [
        ("b2, eps, wd, BLOCK: tl.constexpr):", "b2, eps, wd, clip_coef, BLOCK: tl.constexpr):"),
        (
            "def adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay):",
            "def clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef):",
        ),
        ("float(weight_decay), BLOCK=BLOCK,", "float(weight_decay), float(clip_coef), BLOCK=BLOCK,"),
    ]
    if scale:
        pairs.append(
            ("    m = b1 * m + (1.0 - b1) * g\n", "    g = g * clip_coef\n    m = b1 * m + (1.0 - b1) * g\n")
        )
    else:
        pairs.append(
            ("    dev = params[0].device\n", "    assert clip_coef > 0.0\n    dev = params[0].device\n")
        )
    for old, new in pairs:
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    return src


HOOK_CASES = {
    # name -> (hook, source, must_be_rejected)
    # The correct multi-tensor kernel must be ACCEPTED: this is what the batched
    # calling convention exists for. A missing bias correction must be REJECTED.
    "accept_multitensor_adamw": ("adamw_step", _adamw_src(), False),
    "reject_adamw_no_bias_correction": ("adamw_step", _adamw_src(mhat="m", vhat="v"), True),
    # The fused hook: the trainer hands over the clipping coefficient instead of
    # scaling the gradients, so a kernel that applies it is ACCEPTED and one that
    # ignores it (unclipped gradients) is REJECTED by the numerical gate.
    "accept_clipped_adamw": ("clipped_adamw_step", _clipped_src(), False),
    "reject_clipped_adamw_ignores_coefficient": ("clipped_adamw_step", _clipped_src(scale=False), True),
}


def _docker_trial(out, image, tokenizer, recipe, mode, impl, base_plan=None):
    (out / "recipe.json").write_text(json.dumps(recipe))
    if base_plan is not None:
        (out / "base_plan.json").write_text(json.dumps(base_plan))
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
        "/tmp:rw,exec,nosuid,nodev,mode=1777,size=3g",
        "-e",
        "TRITON_CACHE_DIR=/tmp/triton",
        "-e",
        "HOME=/tmp",
        "-e",
        "T01_MODEL=1.7B",
        "-e",
        f"T01_IMPL={impl}",
        "-v",
        f"{ROOT / 'experiment'}:/lab:ro",
        "-v",
        f"{tokenizer}:/tokenizer:ro",
        "-v",
        f"{out}:/out",
        image,
        "python",
        "/lab/worker.py",
        "--mode",
        mode,
    ]
    with (out / f"{mode}.log").open("w") as log:
        return subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=600).returncode


def run_outcome(out, code):
    """What a trial proved, judged before any numerical gate.

    'audited'              - the run completed and left an audit for the gate.
    'candidate_error'      - no audit, and the worker log shows the candidate raised.
    'infrastructure_error' - no audit and no candidate traceback (docker, image,
                            a container killed outright): this proves nothing, so a
                            self-test must FAIL on it rather than count it as a
                            rejection -- or, worse, as an acceptance.
    """
    if (out / "audit.json").exists():
        return "audited"
    log = out / "audit.log"
    text = log.read_text(errors="replace") if log.exists() else ""
    if re.search(r"\[rank\d+\]: Traceback", text):
        return "candidate_error"
    return "infrastructure_error"


def run_gpu(ref, image, tokenizer):
    import os

    os.environ["T01_IMPL"] = "2"  # plans are T02; the worker receives the same flag below
    from experiment.impl_contract import BASELINE

    results = {}
    baseline_ulp = adamw_replay(ref)["max_ulp"]
    for name, (override, must_reject) in GPU_CASES.items():
        try:
            plan = stage_validate({**BASELINE, **override})
        except ValueError as exc:
            # Caught by the contract whitelist before any GPU work: an earlier,
            # stronger gate than the numerical comparison.
            results[name] = {"pass": must_reject, "how": f"rejected by contract: {str(exc)[:60]}"}
            if not must_reject:
                results[name]["pass"] = False
            continue
        with tempfile.TemporaryDirectory(prefix="evsuite-", dir="/tmp/opencode") as out:
            out = Path(out)
            code = _docker_trial(out, image, tokenizer, plan, "audit", 2)
            outcome = run_outcome(out, code)
            if outcome != "audited":
                # A crash rejects the candidate; anything else is not evidence.
                results[name] = {
                    "pass": outcome == "candidate_error" and must_reject,
                    "how": outcome,
                    "rejected": outcome == "candidate_error",
                }
                continue
            actual = json.loads((out / "audit.json").read_text())
            rejected = False
            try:
                numerics.compare_trajectory(ref, actual)
                adamw_replay(actual, baseline_ulp)
            except ValueError as exc:
                rejected = True
                results[name] = {"pass": rejected == must_reject, "reason": str(exc)[:160]}
                continue
            results[name] = {"pass": rejected == must_reject, "rejected": rejected}
    return results


def run_hooks(ref, image, tokenizer):
    """T03: the batched calling convention must accept a correct multi-tensor kernel."""
    results = {}
    baseline_ulp = adamw_replay(ref)["max_ulp"]
    for name, (hook, src, must_reject) in HOOK_CASES.items():
        plan = {
            "hypothesis": "multi-tensor AdamW reference kernel",
            "claim": "same AdamW recurrence, in place, one launch per parameter group",
            "hooks": {hook: src},
        }
        with tempfile.TemporaryDirectory(prefix="evsuite-hook-", dir="/tmp/opencode") as out:
            out = Path(out)
            code = _docker_trial(out, image, tokenizer, plan, "audit", 3, base_plan=N16_PLAN)
            outcome = run_outcome(out, code)
            if outcome != "audited":
                results[name] = {
                    "pass": outcome == "candidate_error" and must_reject,
                    "how": outcome,
                    "rejected": outcome == "candidate_error",
                }
                continue
            actual = json.loads((out / "audit.json").read_text())
            rejected = False
            reason = ""
            try:
                numerics.compare_trajectory(ref, actual)
                adamw_replay(actual, baseline_ulp)
            except ValueError as exc:
                rejected, reason = True, str(exc)[:160]
            results[name] = {"pass": rejected == must_reject, "rejected": rejected}
            if reason:
                results[name]["reason"] = reason
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    args = ap.parse_args()
    ref = json.loads(REF.read_text())
    report = {"offline": run_offline(), "static": run_static()}
    if args.gpu:
        import os

        # Default to the locally built image; override with EVALUATOR_IMAGE when the
        # image was tagged differently.
        image = os.environ.get("EVALUATOR_IMAGE", "pretrain-infra/evaluator:local")
        tokenizer = ROOT / "assets/qwen3-tokenizer"
        report["gpu"] = run_gpu(ref, image, tokenizer)
        report["hooks"] = run_hooks(ref, image, tokenizer)
        report["operator"] = run_operator(image)
    passed = all(v["pass"] for tier in report.values() for v in tier.values())
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("EVALUATOR SUITE:", "PASS" if passed else "FAIL")
    sys.exit(0 if passed else 1)
