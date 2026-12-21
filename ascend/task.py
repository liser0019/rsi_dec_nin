"""Frozen workload shared by the trusted controller and the two rank workers."""

from experiment.contract import BATCH, SEQ, STEPS, WARMUP

BASE = {"forward": 0, "backward": 0}
AUDIT, SPLIT = 6, 3
STAGES = ('forward_ms', 'backward_ms', 'clip_ms', 'optimizer_ms')
WORK = dict(model="Qwen3", layers=8, hidden_size=512, intermediate_size=1536,
            vocab_size=8192, heads=8, kv_heads=4, seq=SEQ, batch=BATCH,
            world_size=2, steps=STEPS, warmup=WARMUP, seed=7123, dtype="bf16")


def validate_recipe(recipe):
    if (type(recipe) is not dict or recipe.keys() != BASE.keys()
            or any(type(x) is not int or x not in range(3) for x in recipe.values())):
        raise ValueError("Expected two integer prefetch depths in [0, 2]")
    return recipe


# Qwen/Qwen3-1.7B shape, random initialization. Fixed for all candidates.
LARGE = dict(WORK, layers=28, hidden_size=2048, intermediate_size=6144, heads=16,
             kv_heads=8, head_dim=128, vocab_size=151936, tied=True,
             batch=2, seq=2048, steps=10, warmup=2, attention='sdpa')
FOUR = dict(LARGE, layers=36, hidden_size=2560, intermediate_size=9728, heads=32)
EIGHT = dict(FOUR, hidden_size=4096, intermediate_size=12288, tied=False, batch=1)
EIGHT_PARAMS = 8_190_735_360
INCUMBENT = dict(forward=2, backward=0, keep=True, optimizer='local')
LARGE_BASE = dict(BASE, keep=False, optimizer='dtensor')
EIGHT_BASE = dict(LARGE_BASE, split_head=False, partial=False)
FOUR_WINNER = dict(EIGHT_BASE, optimizer='packed', keep=True, forward=1)


def validate_large(recipe):
    if (type(recipe) is not dict or recipe.keys() != LARGE_BASE.keys()
            or type(recipe['keep']) is not bool
            or recipe['optimizer'] not in ('dtensor', 'local', 'foreach', 'packed')
            or (recipe['keep'] and recipe['backward'] != 0)):
        raise ValueError("Invalid Qwen3 implementation")
    validate_recipe({k: recipe[k] for k in BASE})
    return recipe


def validate_eight(recipe):
    if (type(recipe) is not dict or recipe.keys() != EIGHT_BASE.keys()
            or type(recipe['split_head']) is not bool or type(recipe['partial']) is not bool
            or recipe['optimizer'] == 'foreach' or (recipe['partial'] and not recipe['keep'])):
        raise ValueError('Invalid Qwen3-8B recipe')
    validate_large({k: recipe[k] for k in LARGE_BASE})
    return recipe


def fsdp_units(recipe, work):
    retain = {'reshard_after_forward': False}
    if (recipe.get('split_head') or recipe.get('partial')) and work != EIGHT:
        raise ValueError('Head separation and partial retention require the untied 8B model')
    if recipe.get('partial'):
        units = {'model.layers.{0-17}': {}, 'model.layers.{18-35}': retain}
    else:
        units = {'model.layers.{*}': retain if recipe.get('keep') else {}}
    if recipe.get('split_head'):
        units['lm_head'] = retain.copy()
    return units
