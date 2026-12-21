"""Optional CPU integration check with a tiny 36-block two-rank FSDP model."""
import argparse
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.distributed.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from evo8_plan import ANCHOR, NATIVE, install, update, tree_hash


class Block(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.input_layernorm=nn.LayerNorm(width)
        self.linear=nn.Linear(width,width)
        self.post_attention_layernorm=nn.LayerNorm(width)

    def forward(self,x):
        return x+.01*self.post_attention_layernorm(self.linear(self.input_layernorm(x)))


class Net(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.model=nn.Module()
        self.model.layers=nn.ModuleList(Block(width) for _ in range(36))
        self.output=nn.Linear(width,width)

    def forward(self,x):
        for m in self.model.layers:
            x=m(x)
        return self.output(x)


def test(rank,init,width):
    torch.set_num_threads(1)
    torch.manual_seed(126)
    dist.init_process_group('gloo',init_method=init,rank=rank,world_size=2)
    try:
        mesh=init_device_mesh('cpu',(2,))
        net=Net(width).train()
        for m in net.model.layers:
            fully_shard(m,mesh=mesh)
        fully_shard(net,mesh=mesh)
        saved=[p.detach().to_local().clone() for p in net.parameters()]
        inputs=torch.randn(3,4,width)+rank
        for i,p in enumerate([NATIVE,NATIVE,dict(ANCHOR,opt="dtensor"),dict(ANCHOR,opt="local"),ANCHOR, dict(ANCHOR,opt='bulk',sum=True,retain=2),
                              dict(ANCHOR,f=[1]*3,b=[1]*3,code='(1 if i%2==0 else 2,1)',chunks=4),ANCHOR]):
            with torch.no_grad():
                for t,old in zip(net.parameters(),saved,strict=True):
                    t.to_local().copy_(old)
            # No NPU op is run during this check. Fused RMSNorm needs device testing.
            with patch.dict(sys.modules,torch_npu=object()):
                install(net,p)
            opt=torch.optim.AdamW(net.parameters(),lr=3e-4,betas=(.9,.95),eps=1e-8,
                                  weight_decay=.1,foreach=False,fused=False)
            for x in inputs:
                loss=net(x).square().mean()
                loss.backward()
                update(opt,p)
                opt.zero_grad(set_to_none=True)
            digest=tree_hash(net,opt)
            if i==0:
                reference=digest
            if digest!=reference:
                raise ValueError(f'CPU state mismatch in {p}')
            print('rank',rank,'variant',i,'PASS',flush=True)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--width',type=int,choices=(16,128),default=128)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        mp.spawn(test,args=((Path(tmp)/'store').as_uri(),args.width),nprocs=2,join=True)
