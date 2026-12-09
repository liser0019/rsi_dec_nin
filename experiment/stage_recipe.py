"""Recipe validation dispatch: the T01 three-switch recipe, or the T02 implementation plan.

Activated by the T01_IMPL environment variable so every caller (controller, proposer,
acceptance checker) validates against whichever contract the stage runs under.
"""

import hashlib
import json
import os

if __package__:
    from .contract import validate
else:
    from contract import validate


def _t01_validate(recipe):
    if not isinstance(recipe, dict):
        raise ValueError("Expected a recipe object")
    core = dict(recipe)
    blas = core.pop("blas_backend", "default")
    if blas not in ("default", "cublaslt"):
        raise ValueError("Invalid BLAS backend")
    core = validate(core)
    if blas != "default":
        core["blas_backend"] = blas
    return core


def stage_validate(recipe):
    mode = os.environ.get("T01_IMPL")
    if mode == "3":
        if __package__:
            from .hooks_contract import validate
        else:
            from hooks_contract import validate
        return validate(recipe)
    if mode == "2":
        if __package__:
            from .impl_contract import validate
        else:
            from impl_contract import validate
        return validate(recipe)
    return _t01_validate(recipe)


def stage_identity(recipe):
    return hashlib.sha256(json.dumps(stage_validate(recipe), sort_keys=True).encode()).hexdigest()


def proposal_recipe(proposal, operation, parent):
    if operation != "Debug":
        return stage_validate(proposal["recipe"])
    if set(proposal) != {"hypothesis", "ce"}:
        raise ValueError("Debug 只接受 hypothesis 和 ce；其他配置由系统从父代继承")
    return stage_validate({**parent, "ce": proposal["ce"]})
