"""Independent, CPU-only checks for the fixed two-rank FP32 AdamW audit."""

import math
import re

# Prefetch changes scheduling only. Do not apply the GPU task's long-run drift bounds.
_RTOL = 1e-6
_ATOL = {"loss": 1e-7, "grad_norm": 1e-7, "before": 1e-9, "after": 1e-9,
         "grad": 1e-9, "m0": 1e-11, "m": 1e-11, "v0": 1e-15, "v": 1e-15}
_GLOBAL = ("loss", "grad_norm")
_COORDINATE = ("before", "grad", "after", "m0", "v0", "m", "v")
_UNIT = 2.0 ** -24  # FP32 unit roundoff


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _finite(record, fields, where):
    for key in fields:
        value = record.get(key)
        _require(type(value) in (int, float) and abs(value) <= 3.40282347e38, f"{where}: invalid {key}")


def _replay(s, step, norm, worst, where):
    """Recompute from pre-clip gradients and pre-update state in Python double precision."""
    _require(abs(s["grad"]) <= norm * (1 + _RTOL), f"{where}: gradient exceeds global norm")
    g = s["grad"] * min(1.0, 1.0 / (norm + 1e-6))
    m = 0.9 * s["m0"] + 0.1 * g
    v = 0.95 * s["v0"] + 0.05 * g * g
    delta = 3e-4 * (m / (1 - 0.9**step)) / (math.sqrt(v / (1 - 0.95**step)) + 1e-8)
    decayed = s["before"] * (1 - 3e-4 * 0.1)
    # Scale by the terms before cancellation. The small absolute floor on the
    # parameter allows FP32 bias-correction rounding even when m almost cancels.
    for key, expected, bound in (
        ("m", m, 16 * _UNIT * (abs(0.9 * s["m0"]) + abs(0.1 * g)) + 1e-30),
        ("v", v, 16 * _UNIT * v + 1e-30),
        ("after", decayed - delta, 8 * _UNIT * (abs(decayed) + abs(delta)) + 3e-9),
    ):
        error = abs(s[key] - expected)
        _require(error <= bound, f"{where}: AdamW {key} error {error:.5g} > {bound:.5g}")
        worst[key] = max(worst[key], error)


def _check(rows, steps, tokens):
    _require(type(steps) is int and steps > 0 and type(tokens) is int and tokens > 0,
             "expected positive steps and tokens")
    _require(isinstance(rows, (tuple, list)) and len(rows) == steps * 2, "wrong rank/step count")
    index = {}
    for row in rows:
        _require(isinstance(row, dict), "expected a row object")
        rank, step = row.get("rank"), row.get("step")
        where = f"rank={rank} step={step}"
        _require(type(rank) is int and rank in (0, 1) and type(step) is int and 1 <= step <= steps,
                 f"{where}: invalid rank or step")
        _require((rank, step) not in index, f"{where}: duplicate record")
        batch = row.get("batch_hash")
        _require(isinstance(batch, str) and re.fullmatch("[0-9a-f]{64}", batch), f"{where}: invalid batch_hash")
        _require(type(row.get("tokens")) is int and row["tokens"] == tokens, f"{where}: wrong token count")
        _finite(row, _GLOBAL, where)
        _require(row["grad_norm"] > 0, f"{where}: invalid gradient norm")
        _require(isinstance(row.get("samples"), list) and row["samples"], f"{where}: missing samples")
        samples = {}
        for sample in row["samples"]:
            _require(isinstance(sample, dict), f"{where}: expected a sample object")
            name = sample.get("name")
            _require(isinstance(name, str) and name and name not in samples, f"{where}: invalid sample name {name}")
            at = f"{where} {name}"
            _finite(sample, _COORDINATE, at)
            _require(type(sample.get("opt_step")) is int and sample["opt_step"] == step, f"{at}: wrong opt_step")
            _require(sample["v0"] >= 0 and sample["v"] >= 0, f"{at}: negative second moment")
            samples[name] = sample
        index[rank, step] = row, samples

    worst = dict.fromkeys(("after", "m", "v"), 0.0)
    count = 0
    for step in range(1, steps + 1):
        a, b = (index[r, step][0] for r in (0, 1))
        _require(a["batch_hash"] != b["batch_hash"], f"step={step}: ranks consumed identical batches")
        for key in _GLOBAL:
            _require(math.isclose(a[key], b[key], rel_tol=_RTOL, abs_tol=_ATOL[key]),
                     f"step={step}: ranks disagree on {key}")
        has_gradient = has_update = False
        for rank in (0, 1):
            row, samples = index[rank, step]
            previous = index[rank, step - 1][1] if step > 1 else None
            where = f"rank={rank} step={step}"
            if previous is not None:
                _require(previous.keys() == samples.keys(), f"{where}: sampled coordinates changed")
            for name, s in samples.items():
                at = f"{where} {name}"
                if previous is None:
                    _require(s["m0"] == s["v0"] == 0.0, f"{at}: nonzero initial moments")
                else:
                    old = previous[name]
                    _require((s["before"], s["m0"], s["v0"]) == (old["after"], old["m"], old["v"]),
                             f"{at}: broken state continuity")
                _replay(s, step, row["grad_norm"], worst, at)
                has_gradient |= s["grad"] != 0
                has_update |= s["before"] != s["after"]
                count += 1
        _require(has_gradient and has_update, f"step={step}: no sampled gradient or update")
    return index, {"steps": steps, "ranks": 2, "tokens_per_rank_step": tokens,
                   "transitions": count, "max_abs": worst}


def validate(rows, *, steps, tokens):
    """Check a full, possibly unordered audit against the expected per-rank workload."""
    return _check(rows, steps, tokens)[1]


def compare(reference, actual):
    """Compare full trajectories by rank, step and shard coordinate, independent of row order."""
    _require(isinstance(reference, (list, tuple)) and reference and isinstance(reference[0], dict),
             "missing reference")
    steps, tokens = len(reference) // 2, reference[0].get("tokens")
    lhs, _ = _check(reference, steps, tokens)
    rhs, _ = _check(actual, steps, tokens)
    worst = dict.fromkeys(_ATOL, 0.0)

    def match(a, b, fields, where):
        for key in fields:
            error = abs(a[key] - b[key])
            _require(math.isclose(a[key], b[key], rel_tol=_RTOL, abs_tol=_ATOL[key]),
                     f"{where}: {key} differs by {error:.5g}")
            worst[key] = max(worst[key], error)

    for (rank, step), (a, samples) in lhs.items():
        b, others = rhs[rank, step]
        where = f"rank={rank} step={step}"
        _require(a["batch_hash"] == b["batch_hash"], f"{where}: batch_hash differs")
        _require(samples.keys() == others.keys(), f"{where}: different sampled coordinates")
        match(a, b, _GLOBAL, where)
        for name, s in samples.items():
            match(s, others[name], _COORDINATE, f"{where} {name}")
    return {"steps": steps, "ranks": 2, "max_abs": worst}
