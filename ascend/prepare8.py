"""Build deterministic CPU-only Qwen3-8B starting weights before acquiring NPUs."""
import argparse
import os
from pathlib import Path

from ascend.campaign import SEED, HOLDOUT
from ascend.task import EIGHT, EIGHT_PARAMS
from ascend.worker import model_config


def prepare(dest, seed):
    import torch
    from transformers import Qwen3ForCausalLM
    out = dest / f'{seed}.pt'
    if out.exists():
        raise FileExistsError(out)
    torch.default_generator.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    w = dict(EIGHT, seed=seed)
    print(f'CPU initialization {seed} started', flush=True)
    with torch.device('cpu'):
        network = Qwen3ForCausalLM(model_config(w, True))
    if sum(p.numel() for p in network.parameters()) != EIGHT_PARAMS:
        raise RuntimeError('Unexpected Qwen3-8B shape')
    tmp = out.with_suffix(f'.{os.getpid()}.tmp')
    try:
        torch.save(dict(work=w, weights=network.state_dict()), tmp)
        os.link(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    print(f'{out} ready ({out.stat().st_size:,} bytes)', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--seed', type=int, choices=[SEED, HOLDOUT])
    args = parser.parse_args()
    os.umask(0o077)
    args.dest.mkdir(parents=True, exist_ok=True)
    os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD'] = '0'
    for seed in [args.seed] if args.seed else [SEED, HOLDOUT]:
        prepare(args.dest, seed)
