"""CPU integration check using actual API programs, FSDP2 and a tiny Qwen3. No NPU."""
import os
os.environ['TORCH_DEVICE_BACKEND_AUTOLOAD']='0'
import json
from pathlib import Path
import tempfile
import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from torch.distributed import init_process_group,destroy_process_group
from torch.distributed.fsdp import fully_shard
from torch.distributed.device_mesh import init_device_mesh
from torch.multiprocessing import spawn

from evo8_plan import ANCHOR, install, update
from infra8.policy import parse


def cpu_swiglu(t,dim):
    gate,up=t.chunk(2,dim=dim)
    return nn.functional.silu(gate)*up


def test(rank,store):
    torch.set_num_threads(1)
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM
    torch.manual_seed(128)
    init_process_group('gloo',init_method=store,world_size=2,rank=rank)
    try:
        mesh=init_device_mesh('cpu',(2,))
        cfg=Qwen3Config(hidden_size=128,intermediate_size=256,num_hidden_layers=36,
                        num_attention_heads=4,num_key_value_heads=2,head_dim=32,
                        vocab_size=256,use_cache=False,attn_implementation='eager')
        net=Qwen3ForCausalLM(cfg).train()
        for layer in net.model.layers:
            fully_shard(layer,mesh=mesh)
        fully_shard(net,mesh=mesh)
        saved=[v.detach().to_local().clone() for v in net.parameters()]
        ids=torch.randint(0,256,(2,1,12))
        probe=json.loads(Path('evidence/ascend/infra8/probe.json').read_text())
        plans=parse(probe['attempts'][-1]['reply'],[])
        for index,p in enumerate([ANCHOR,*[r['program'] for r in plans],ANCHOR]):
            with torch.no_grad():
                for v,old in zip(net.parameters(),saved,strict=True):
                    v.to_local().copy_(old)
            with patch.dict(sys.modules,torch_npu=SimpleNamespace(npu_swiglu=cpu_swiglu)):
                install(net,p)
            opt=torch.optim.AdamW(net.parameters(),lr=3e-4,betas=(.9,.95),eps=1e-8,weight_decay=.1,
                                  fused=False,foreach=False)
            losses=[]
            for x in ids:
                logits=net(input_ids=(x+rank)%256).logits
                loss=logits.square().mean()
                losses.append(loss.item())
                loss.backward()
                update(opt,p)
                opt.zero_grad(set_to_none=True)
            state=[t.detach().to_local().clone() for v in net.parameters()
                   for t in (v,opt.state[v]['exp_avg'],opt.state[v]['exp_avg_sq'])]
            if index==0:
                ref,ref_loss=state,losses
            diff=max((x-y).abs().max().item() for x,y in zip(state,ref,strict=True))
            print('rank',rank,'plan',index,'loss_abs',max(abs(x-y) for x,y in zip(losses,ref_loss)),
                  'state_max_abs',diff,flush=True)
            for x,y in zip(state,ref,strict=True):
                torch.testing.assert_close(x,y,atol=2e-6,rtol=1e-4)
            if index==len(plans)+1:
                assert diff==0 and losses==ref_loss and not any('forward' in vars(l.mlp) for l in net.model.layers)
    finally:
        destroy_process_group()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        spawn(test,args=((Path(tmp)/'coord').as_uri(),),nprocs=2,join=True)
