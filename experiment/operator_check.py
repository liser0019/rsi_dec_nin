"""Operator-level check of an optimizer hook, independent of any training run.

A training audit can only see a few sampled coordinates, and compares a GPU kernel
with a CPU scalar replay. Here the hook and torch's own fused AdamW get identical
inputs and are both compared with an exact float64 evaluation of the written formula:

  * first update from zero moments -- the one case the native path can share;
  * running state at later steps with a clipping coefficient below one.

Errors are in float32 ULPs of each tensor's largest value. The bounds were set from
the native fused kernel's own distance to the exact result (measured 0.7 ULP for the
parameters and 2.8 for the moments), with margin.

    python operator_check.py <plan.json> <hook>        # prints "RESULT {...}"
"""

import json
import sys

BOUNDS = {"parameter": 8.0, "first_moment": 16.0, "second_moment": 16.0}
SHAPES = [
    (2048, 2048),
    (2048, 6144),
    (151936, 2048),
    (2048, 6144),
    (37,),
    (1,),
    (2048,),
    (1024, 2048),
    (3, 5, 7),
    (2048, 2048),
]
SCALES = [0.01, 0.02, 0.005, 0.02, 1.0, 1.0, 0.1, 0.02, 0.3, 0.01]
LR, B1, B2, EPS, WD = 3e-4, 0.9, 0.95, 1e-8, 0.1


def main(plan_path, hook_name):
    import torch

    from hooks_contract import code_identity, compile_hooks

    plan = json.loads(open(plan_path).read())
    hook = compile_hooks(plan)[hook_name]
    gen = torch.Generator(device="cuda").manual_seed(0)

    def tensors(factor=1.0):
        return [
            torch.randn(shape, device="cuda", dtype=torch.float32, generator=gen) * scale * factor
            for shape, scale in zip(SHAPES, SCALES)
        ]

    def exact(p, g, m, v, step, coef):
        out = []
        for a, b, c, d in zip(p, g, m, v):
            a, b, c, d = (t.double() for t in (a, b, c, d))
            b = b * coef
            c = B1 * c + (1 - B1) * b
            d = B2 * d + (1 - B2) * b * b
            a = a - LR * ((c / (1 - B1**step)) / ((d / (1 - B2**step)).sqrt() + EPS) + WD * a)
            out.append([t.float() for t in (a, c, d)])
        return out

    def distance(got, reference):
        """Max |got - reference| in float32 ULPs of the largest reference value."""
        worst = 0.0
        for g, r in zip(got, reference):
            scale = r.abs().max().double()
            worst = max(worst, ((g.double() - r.double()).abs().max() / (scale * 2**-23)).item())
        return round(worst, 2)

    def run_hook(p, g, m, v, step, coef):
        lists = [[t.clone() for t in group] for group in (p, g, m, v)]
        hook(*lists, step, LR, B1, B2, EPS, WD, coef)
        torch.cuda.synchronize()
        return lists[0], lists[2], lists[3]

    report = {"hook": hook_name, "code_sha256": code_identity(plan)}
    names = ("parameter", "first_moment", "second_moment")
    # First update from zero moments: hook and native share the inputs.
    params, grads = tensors(), tensors(0.7)
    zero = [torch.zeros_like(t) for t in params]
    reference = [[r[i] for r in exact(params, grads, zero, zero, 1, 1.0)] for i in range(3)]
    report["first_update"] = dict(
        zip(names, (distance(a, b) for a, b in zip(run_hook(params, grads, zero, zero, 1, 1.0), reference)))
    )
    optimizer = torch.optim.AdamW(
        [{"params": [t.clone() for t in params]}], lr=LR, betas=(B1, B2), eps=EPS, weight_decay=WD, fused=True
    )
    native = optimizer.param_groups[0]["params"]
    for tensor, grad in zip(native, grads):
        tensor.grad = grad.clone()
    optimizer.step()
    torch.cuda.synchronize()
    state = [optimizer.state[t] for t in native]
    report["native_fused_first_update"] = dict(
        zip(
            names,
            (
                distance(a, b)
                for a, b in zip(
                    (native, [s["exp_avg"] for s in state], [s["exp_avg_sq"] for s in state]), reference
                )
            ),
        )
    )
    # Running state: only the hook and the exact reference can share a starting point.
    for step, coef in ((7, 0.3123), (53, 0.05)):
        params, grads = tensors(), tensors(0.7)
        moments = [m * 1e-3 for m in tensors(0.3)]
        second = [v.abs() * 1e-5 + 1e-8 for v in tensors(0.2)]
        reference = [[r[i] for r in exact(params, grads, moments, second, step, coef)] for i in range(3)]
        got = run_hook(params, grads, moments, second, step, coef)
        report[f"running_state_step_{step}"] = dict(
            zip(names, (distance(a, b) for a, b in zip(got, reference)))
        )
    report["within_bounds"] = all(
        report[case][name] <= BOUNDS[name]
        for case in ("first_update", "running_state_step_7", "running_state_step_53")
        for name in names
    )
    print("RESULT " + json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
