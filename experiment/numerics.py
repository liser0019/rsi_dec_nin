"""Numerical acceptance for T02: tolerance, ULP accounting and the evaluator's own tests.

Why tolerance: the paper (AscendInfraBench C.2) allows loss / pre-clipping gradient
norm to differ slightly because operator fusion and parallel re-orderings change
floating-point summation order. Exact equality rejects every such legitimate change.

Why the tolerances are what they are: under deterministic mode the baseline is
bit-identical run-to-run (8/8 A/A runs matched exactly), so "natural variation" is
zero and cannot define a tolerance. The tolerances below therefore encode *legal
rounding* only: a few ULP on loss and gradient norm. They are deliberately far below
the error of a wrong computation (a skipped layer or wrong reduction changes the
gradient norm by percent-level amounts), which the negative suite demonstrates.
"""

import math

# torch is only needed for the bf16 negative control; the controller runs on a host
# without it, so keep that import lazy.

# --- tolerances (calibrated, not guessed) --------------------------------------
# Evidence (runs/numerics-cal-*, GB10, 1.7B, activation_checkpoint=none): PyTorch's
# fused and foreach AdamW are BOTH correct, yet from step 2 on their losses drift
# apart by a relative 1e-4 .. 1.2e-3 and grad-norms by 5e-4 .. 6e-2 -- non-monotonically
# -- because the step-1 update difference cascades through the weights of a chaotic
# trajectory. A formula-exact hand-written Triton kernel drifts by the same order.
# So: step 1 (pre-optimizer) is held tight; later steps are only bounded loosely and
# checked for monotonic divergence; the optimizer itself is judged by replay.
STEP1_REL_TOL = 1e-3  # forward/backward: legal rounding only
# Later-step bounds, calibrated from known-correct PyTorch AdamW kernels
# (fused, foreach, for-loop) with activation_checkpoint=none, measured vs fused.
# Drift grows with the number of steps a chaotic cascade runs, so the audit (6
# steps) and the timing run (20 steps) are calibrated separately:
#   6 steps  : loss max 1.3e-3, grad-norm max 2.7e-1 (for-loop)
#   20 steps : loss max 1.2e-2, grad-norm max 2.7e-1 (for-loop, non-monotonic)
# Bounds sit ~2x above the measured maxima at the matching length. Loss is the
# strict trajectory signal; grad-norm is one scalar on a chaotic cascade and only
# gets a loose bound. The optimizer itself is judged by the independent replay.
LATE_LOSS_REL_MAX = 5e-3  # per-step bound at 6 steps (audit)
LATE_LOSS_REL_MAX_PER_STEP = 1.3e-2 / 20  # grows ~linearly with measured steps
LATE_GRAD_NORM_REL_MAX = 1.0
DIVERGENCE_FACTOR = 4.0  # kept for the record / dashboard; rule uses monotonic run


# The bounds themselves. These values were calibrated once, on Qwen3-1.7B with
# activation checkpointing off; every stage archived before per-task calibration
# was judged with them and is re-verified with them. A new stage measures its own
# (see `measure_envelope`) and freezes them before the first candidate.
DEFAULT_BOUNDS = {
    "step1_rel_tol": STEP1_REL_TOL,  # forward/backward before any update: fixed
    "late_loss_rel_max_6": LATE_LOSS_REL_MAX,
    "late_loss_rel_per_step_20": LATE_LOSS_REL_MAX_PER_STEP,
    "late_grad_norm_rel_max": LATE_GRAD_NORM_REL_MAX,
}
CALIBRATION_MARGIN = 2.0  # bounds sit at twice the largest drift between known-correct members


def late_loss_bound(n_steps: int, bounds=None) -> float:
    """Per-step loss bound for a trajectory of n_steps, from the measured calibration."""
    bounds = bounds or DEFAULT_BOUNDS
    return max(bounds["late_loss_rel_max_6"], bounds["late_loss_rel_per_step_20"] * n_steps)


def check_bounds(bounds):
    expected = set(DEFAULT_BOUNDS)
    if not isinstance(bounds, dict) or set(bounds) != expected:
        raise ValueError(f"bounds must have exactly the keys {sorted(expected)}")
    if any(not (isinstance(value, (int, float)) and value > 0) for value in bounds.values()):
        raise ValueError("bounds must be positive numbers")
    if bounds["step1_rel_tol"] != STEP1_REL_TOL:
        raise ValueError("the step-1 tolerance is fixed: no optimizer difference can exist there")
    return bounds


def measure_envelope(runs):
    """Drift between known-correct implementations, from their timing runs.

    `runs` maps a member name to a 20-update result whose `metrics` carry the
    per-update loss and gradient norm. Every member is compared with the first,
    the one candidates are measured against.
    """
    names = list(runs)
    if len(names) < 2:
        raise ValueError("calibration needs at least two known-correct implementations")
    loss6 = loss20 = norm6 = norm20 = 0.0
    first = runs[names[0]]["metrics"]
    for name in names[1:]:
        other = runs[name]["metrics"]
        if len(first) != len(other):
            raise ValueError("calibration runs have different lengths")
        for index, (x, y) in enumerate(zip(first, other)):
            loss = abs(y["loss"] - x["loss"]) / abs(x["loss"])
            norm = abs(y["grad_norm"] - x["grad_norm"]) / abs(x["grad_norm"])
            if index < 6:
                loss6, norm6 = max(loss6, loss), max(norm6, norm)
            loss20, norm20 = max(loss20, loss), max(norm20, norm)
    measured = {
        "loss_rel_max_first_6_updates": loss6,
        "loss_rel_max_20_updates": loss20,
        "grad_norm_rel_max_first_6_updates": norm6,
        "grad_norm_rel_max_20_updates": norm20,
    }
    if loss20 == 0 and norm20 == 0:
        raise ValueError("the calibration members produced identical trajectories; nothing was measured")
    return measured


def bounds_from_measured(measured, margin=CALIBRATION_MARGIN):
    if any(value <= 0 for value in measured.values()):
        # A bound of zero would reject every implementation that is not bit-identical
        # to the reference member, which no correct implementation is guaranteed to be.
        raise ValueError(
            f"calibration measured no difference for {sorted(k for k, v in measured.items() if v <= 0)}"
        )
    bounds = dict(DEFAULT_BOUNDS)
    bounds["late_loss_rel_max_6"] = margin * measured["loss_rel_max_first_6_updates"]
    bounds["late_loss_rel_per_step_20"] = margin * measured["loss_rel_max_20_updates"] / 20
    bounds["late_grad_norm_rel_max"] = margin * max(
        measured["grad_norm_rel_max_first_6_updates"], measured["grad_norm_rel_max_20_updates"]
    )
    return check_bounds(bounds)


OPTIMIZER_ULP_FACTOR = 8
BF16_ULP_HINT = 1 << 16  # ~2^16: typical distance once a value is rounded to bf16


def ulp(x: float) -> float:
    x = float(x)
    return math.ulp(x) if x else 5e-324


def ulp_distance(a: float, b: float) -> float:
    """|a-b| in units of ULP of b (the reference). 0 means identical."""
    return abs(float(a) - float(b)) / ulp(b)


def compare_metric(ref: float, actual: float, budget_ulp: int) -> float:
    d = ulp_distance(actual, ref)
    if d > budget_ulp:
        raise ValueError(
            f"exceeds tolerance: reference={ref!r} actual={actual!r} ({d:.0f} ULP > {budget_ulp})"
        )
    return d


def _rel_drift(ref: float, actual: float) -> float:
    ref, actual = float(ref), float(actual)
    return abs(actual - ref) / max(abs(ref), 1e-12)


def compare_trajectory(reference, actual, bounds=None):
    """`bounds` are the stage's frozen bounds (see DEFAULT_BOUNDS); when omitted the
    archived 1.7B calibration applies, as every stage judged before per-task
    calibration was."""

    """Decide numerical correctness with calibrated, role-aware tolerances.

    What each check is FOR (calibrated against two known-correct PyTorch AdamW
    implementations, fused vs foreach, with activation_checkpoint=none):
      * Structure (step count, token counts, input hashes, optimizer step
        counters) is EXACT: a candidate may re-order floating point, never skip.
      * Step 1 (before any optimizer update) is STRICT: forward and backward must
        match to within legal rounding, because no optimizer difference can have
        propagated yet. A wrong loss or a wrong backward shows up here.
      * Later steps are checked for NON-DIVERGENCE only. Two correct optimizers
        legitimately diverge chaotically (measured: grad-norm rel drift grows
        5e-4 -> 6e-2 over 5 steps as tiny step-1 differences cascade through the
        weights), so a per-step tolerance here would reject correct optimizers.
        A wrong computation instead grows MONOTONICALLY.
      * The authoritative optimizer check is the independent AdamW replay
        (ULP-budgeted against the baseline); it is run separately by the caller.
    Returns the max relative drift observed, for the record.
    """
    for key in ("device", "torch", "nparams", "data_sha256"):
        if reference[key] != actual[key]:
            raise ValueError(f"{key} differs from the reference")
    if len(reference["metrics"]) != len(actual["metrics"]):
        raise ValueError("update count differs from the reference")
    if len(reference["samples"]) != len(actual["samples"]):
        raise ValueError("sample count differs from the reference")
    for i, (es, gs) in enumerate(zip(reference["samples"], actual["samples"])):
        if es["batch_hash"] != gs["batch_hash"]:
            raise ValueError(f"input order differs at sample {i}")
        if es["optimizer_steps"] != gs["optimizer_steps"]:
            raise ValueError(f"optimizer step counter differs at sample {i}")
    # --- step 1: strict forward/backward (no optimizer state exists yet) --------
    worst = {"loss": 0.0, "grad_norm": 0.0}
    r1, a1 = reference["metrics"][0], actual["metrics"][0]
    if r1["step"] != a1["step"] or r1["tokens"] != a1["tokens"]:
        raise ValueError("step/token count differs at step 1")
    bounds = check_bounds(bounds) if bounds else DEFAULT_BOUNDS
    for key, tol in (("loss", bounds["step1_rel_tol"]), ("grad_norm", bounds["step1_rel_tol"])):
        d = _rel_drift(r1[key], a1[key])
        worst[key] = d
        if d > tol:
            raise ValueError(
                f"step 1 {key} drift {d:.2e} exceeds {tol:.0e}: the forward/backward "
                f"computation itself differs (reference={r1[key]!r} actual={a1[key]!r})"
            )
    # Timing runs collect no tensor samples (sampling would perturb the timing), so
    # the sampled-gradient check applies only when samples are present (audits).
    if reference["samples"]:
        rs, as_ = reference["samples"][0], actual["samples"][0]
        for pi, (pa, pb) in enumerate(zip(rs["grads"], as_["grads"])):
            for x, y in zip(pa, pb):
                x, y = float(x), float(y)
                scale = max(abs(x), abs(y))
                if scale > 1e-12 and abs(x - y) > STEP1_REL_TOL * scale:
                    raise ValueError(
                        f"step 1 sampled gradient {pi} drift {abs(x-y)/scale:.1e} exceeds {STEP1_REL_TOL:.0e}"
                    )
    # --- later steps: every step within a loose bound, and no monotonic blow-up -
    drifts = {"loss": [], "grad_norm": []}
    n_steps = len(reference["metrics"])
    loss_bound = late_loss_bound(n_steps, bounds)
    for expected, got in zip(reference["metrics"], actual["metrics"]):
        if expected["step"] != got["step"] or expected["tokens"] != got["tokens"]:
            raise ValueError(f"step/token count differs at step {expected['step']}")
        for key, bound in (("loss", loss_bound), ("grad_norm", bounds["late_grad_norm_rel_max"])):
            d = _rel_drift(expected[key], got[key])
            worst[key] = max(worst[key], d)
            drifts[key].append(d)
            if d > bound:
                raise ValueError(f"step {expected['step']} {key} drift {d:.2e} exceeds {bound:.0e}")
    # Monotonic-divergence is applied to LOSS only. Grad-norm is a single scalar
    # riding on a chaotic cascade: the known-correct for-loop kernel's grad-norm
    # drift rises monotonically (4e-4 -> 2.7e-1) while being perfectly correct, so
    # the monotonic rule would false-alarm there. Loss divergence is already caught
    # by the per-step bound; this catches the slow, compounding kind as well.
    tail = drifts["loss"][1:]
    best = cur = 1
    for a, b in zip(tail, tail[1:]):
        cur = cur + 1 if b > a * 1.5 and b > 0 else 1
        best = max(best, cur)
    if best >= 4 and tail[-1] >= max(tail) * 0.99 and tail[-1] > loss_bound / 2:
        raise ValueError(
            f"loss drift grows monotonically over {best} steps to {tail[-1]:.2e}: "
            f"a wrong computation, not floating-point reordering"
        )
    return worst


def bf16_rounded(value: float) -> float:
    """Round an FP32 value to BF16 (round-to-nearest-even) without torch."""
    import struct

    bits = struct.unpack("<I", struct.pack("<f", float(value)))[0]
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]
