"""Small CPU-only tests of candidate CE forward/backward, outside formal timing."""

import json
import sys

import torch
import torch.nn.functional as F

from contract import BASELINE
from stage_recipe import stage_validate


def check(recipe):
    if "hooks" in recipe:
        # T03: validate the hook sources statically; their numerics are checked on GPU.
        from hooks_contract import validate

        validate(recipe)
        return
    expr = compile(stage_validate(recipe)["ce"], "<candidate-ce>", "eval")
    reference = compile(BASELINE["ce"], "<reference-ce>", "eval")
    gen = torch.Generator().manual_seed(91)
    for dtype in (torch.float32, torch.bfloat16):
        for noncontiguous in (False, True):
            pred = torch.randn(3, 5, 17, generator=gen).to(dtype)
            if noncontiguous:
                # A strided vocabulary dimension; B/S can still be flattened.
                pred = pred.repeat_interleave(2, -1)[..., ::2]
            pred.requires_grad_()
            labels = torch.randint(0, 17, (3, 5), generator=gen)
            labels[1, 2] = -100
            env = {"F": F, "pred": pred, "labels": labels}
            loss = eval(expr, {"__builtins__": {}}, env)
            expected = eval(reference, {"__builtins__": {}}, env)
            torch.testing.assert_close(loss, expected)
            torch.testing.assert_close(
                torch.autograd.grad(loss, pred)[0], torch.autograd.grad(expected, pred)[0]
            )


if __name__ == "__main__":
    torch.set_num_threads(1)
    output = {}
    for key, recipe in json.load(sys.stdin).items():
        try:
            check(recipe)
            output[key] = {"ok": True}
        except (SyntaxError, ValueError, RuntimeError, AssertionError, TypeError, AttributeError) as exc:
            output[key] = {
                "ok": False,
                "error": f"{type(exc).__name__}: {str(exc)[:350]}",
                "input": "pred=[3,5,17], labels=[3,5], ignore_index=-100",
            }
    print(json.dumps(output, ensure_ascii=False))
