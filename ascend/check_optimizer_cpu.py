"""Optional CPU cross-check with real two-rank DTensors. Requires PyTorch."""
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.tensor import DeviceMesh, DTensor, Shard

from ascend.optim import step


def check(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=path, rank=rank, world_size=2)
    try:
        mesh = DeviceMesh('cpu', [0, 1])
        def shard(x):
            return DTensor.from_local(x.clone(), mesh, [Shard(0)])
        gen = torch.Generator().manual_seed(19 + rank)
        shapes = [(72, 32), (1280,), (64,), (8, 16), (64,), (1280,)]
        weights = [torch.randn(shape, generator=gen) for shape in shapes]
        opts = {}
        for name in ('dtensor', 'local', 'foreach', 'packed'):
            params = [torch.nn.Parameter(shard(x)) for x in weights]
            opts[name] = torch.optim.AdamW(params, lr=3e-4, betas=(.9, .95), eps=1e-8,
                                           weight_decay=.1, foreach=False, fused=False)
        for i in range(1, 37):
            grads = [torch.randn(x.shape, generator=gen) for x in weights]
            for name, opt in opts.items():
                for p, g in zip(opt.param_groups[0]['params'], grads):
                    p.grad = shard(g)
                step(opt, name)
                opt.zero_grad(set_to_none=True)
            baseline = opts['dtensor']
            for name in ('local', 'foreach', 'packed'):
                opt = opts[name]
                for ref, p in zip(baseline.param_groups[0]['params'], opt.param_groups[0]['params']):
                    torch.testing.assert_close(ref.to_local(), p.to_local(), rtol=0, atol=0)
                    for key in ('exp_avg', 'exp_avg_sq'):
                        torch.testing.assert_close(baseline.state[ref][key].to_local(),
                                                   opt.state[p][key].to_local(), rtol=0, atol=0)
                    assert opt.state[p]['step'].item() == i
        packed = opts['packed']
        for p, g in zip(packed.param_groups[0]['params'], grads):
            p.grad = shard(g)
        state = packed.state[p]
        original = state.pop('step')
        for bad in (None, original - 1):
            if bad is not None:
                state['step'] = bad
            try:
                step(packed, 'packed')
            except RuntimeError as exc:
                assert 'Packed AdamW' in str(exc)
            else:
                raise AssertionError('Missing or divergent step was accepted')
        state['step'] = original
        assert all(s['step'].item() == 36 for s in packed.state.values())
        print(f'rank {rank} PASS 36 steps, local/foreach/packed match exactly, bad steps rejected')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(check, args=((Path(folder)/'store').as_uri(),), nprocs=2, join=True)
