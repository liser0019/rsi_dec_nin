"""Bounded scheduling and optimizer program. No generated text is evaluated as Python."""
import ast
import copy
import gc
import hashlib
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import operator
from functools import lru_cache

from ascend.optim import step as original_step
from evolve import read, write

NATIVE = dict(f=[0]*3, b=[0]*3, retain=0, opt='dtensor', chunks=1, sum=False, rms=False)
ANCHOR = dict(NATIVE, f=[2]*3, b=[2]*3, opt='packed')

OPS = {ast.Add:operator.add, ast.Sub:operator.sub, ast.Mod:operator.mod,
       ast.FloorDiv:operator.floordiv, ast.Lt:operator.lt, ast.LtE:operator.le,
       ast.Gt:operator.gt, ast.GtE:operator.ge, ast.Eq:operator.eq, ast.NotEq:operator.ne}


@lru_cache(maxsize=128)
def schedule(code):
    """Translate two integer expressions into a finite table. No eval or exec."""
    if type(code) is not str or not 1<=len(code)<=320:
        raise ValueError('invalid schedule length')
    try:
        tree=ast.parse(code.strip(),mode='eval').body
    except (SyntaxError,RecursionError):
        raise ValueError('invalid schedule syntax') from None
    if type(tree) is not ast.Tuple or len(tree.elts)!=2 or len(list(ast.walk(tree)))>100:
        raise ValueError('expected two schedule expressions')
    def calc(x,i):
        if type(x) is ast.Constant and type(x.value) is int and 0<=x.value<=36:
            return x.value
        if type(x) is ast.Name and x.id=='i':
            return i
        if type(x) is ast.IfExp:
            c,a,b=calc(x.test,i),calc(x.body,i),calc(x.orelse,i)
            return a if c else b
        if type(x) is ast.BinOp and type(x.op) in OPS:
            return OPS[type(x.op)](calc(x.left,i),calc(x.right,i))
        if type(x) is ast.Compare and len(x.ops)==1 and type(x.ops[0]) in OPS:
            return OPS[type(x.ops[0])](calc(x.left,i),calc(x.comparators[0],i))
        raise ValueError('unsupported schedule syntax')
    try:
        table=tuple(tuple(calc(x,i) for x in tree.elts) for i in range(36))
    except ArithmeticError:
        raise ValueError('invalid schedule math') from None
    if any(type(d) is not int or d not in range(4) for row in table for d in row):
        raise ValueError('computed prefetch outside 0..3')
    return table


def validate(p):
    if type(p) is not dict or p.keys()-{'code','mlp'} != NATIVE.keys():
        raise ValueError('wrong program fields')
    if 'mlp' in p:
        from infra8.patch import compile_body
        if type(p['mlp']) is not str:
            raise ValueError('mlp must be a string')
        compile_body(p['mlp'])
    if 'code' in p:
        if type(p['code']) is not str:
            raise ValueError('code must be a string')
        table=schedule(p['code'])
    for band in (p['f'],p['b']):
        if type(band) is not list or len(band)!=3 or any(type(i) is not int or not 0<=i<=3 for i in band):
            raise ValueError('need 3 integer depths [0,3]')
    if 'code' in p and any(table[i]!=(p['f'][j],p['b'][j]) for j,i in enumerate((0,12,24))):
        raise ValueError('f,b must equal computed depths at layers 0,12,24')
    if (type(p['retain']) is not int or p['retain'] not in (0,1,2,4)
            or type(p['chunks']) is not int or p['chunks'] not in (1,2,4,8)
            or p['opt'] not in ('dtensor','local','packed','bulk','foreach')
            or (p['chunks']!=1 and p['opt'] not in ('packed','bulk'))
            or any(type(p[k]) is not bool for k in ('sum','rms'))):
        raise ValueError('unknown implementation or incompatible options')
    return p


def targets(p, i):
    """Layer numbers are in forward order, also for the backward schedule."""
    n=36-p['retain']
    f,b=schedule(p['code'])[i] if 'code' in p else (p['f'][i//12],p['b'][i//12])
    return (list(range(i+1,min(36,i+1+f))),
            [j for j in range(i-1,max(-1,i-1-b),-1) if j<n],i<n)


def install(net,p):
    import torch_npu
    validate(p)
    layers=net.model.layers
    if len(layers)!=36:
        raise ValueError('wrong decoder shape')
    net.set_force_sum_reduction_for_comms(p['sum'])
    from infra8.patch import install_mlp
    for i,m in enumerate(layers):
        install_mlp(m,p.get('mlp'))
        f,b,shard=targets(p,i)
        m.set_modules_to_forward_prefetch([layers[j] for j in f])
        m.set_modules_to_backward_prefetch([layers[j] for j in b])
        m.set_reshard_after_forward(shard,recurse=False)
        m.set_force_sum_reduction_for_comms(p['sum'])
        for norm in (m.input_layernorm, m.post_attention_layernorm):
            if p['rms']:
                def fused(x, layer=norm):
                    return torch_npu.npu_rms_norm(x,layer.weight,epsilon=layer.variance_epsilon)[0]
                norm.forward=fused
            elif 'forward' in vars(norm):
                del norm.forward


def update(opt,p):
    """Split large vocabulary matrices into independent views with one step per original tensor."""
    import torch
    from torch.optim.adamw import adamw
    if not opt.state or (p['opt']!='bulk' and p['chunks']==1):
        return original_step(opt,p['opt'])
    with torch.no_grad():
        for group in opt.param_groups:
            mats,vecs=[],[]
            for param in group['params']:
                s=opt.state[param]
                fields=[v.to_local() for v in (param,param.grad,s['exp_avg'],s['exp_avg_sq'])]
                t=s['step']
                if t.device.type!='cpu' or t.ndim:
                    raise ValueError('expected CPU counter')
                if param.ndim==1:
                    vecs.append((*fields,t))
                elif p['chunks']>1 and fields[0].numel()>=100_000_000:
                    for j,parts in enumerate(zip(*(x.chunk(p['chunks']) for x in fields),strict=True)):
                        mats.append((*parts,t.clone() if j else t))
                else:
                    mats.append((*fields,t))
            ws,gs,ms,vs,ts=zip(*vecs)
            if any(t.item()!=ts[0].item() for t in ts):
                raise ValueError('vector step mismatch')
            flats=[torch.cat(xs) for xs in (ws,gs,ms,vs)]
            mats.append((*flats,ts[0]))
            w,g,m,v,t=map(list,zip(*mats))
            adamw(w,g,m,v,[],t,foreach=False,capturable=False,differentiable=False,fused=False,
                  amsgrad=False,beta1=group['betas'][0],beta2=group['betas'][1],lr=group['lr'],
                  weight_decay=group['weight_decay'],eps=group['eps'],maximize=False)
            sizes=[x.numel() for x in ws]
            for dest,buf in ((ws,flats[0]),(ms,flats[2]),(vs,flats[3])):
                parts=buf.split(sizes)
                if p['opt']=='bulk':
                    torch._foreach_copy_(list(dest),list(parts))
                else:
                    for x,y in zip(dest,parts,strict=True):
                        x.copy_(y,non_blocking=True)
            for t in ts[1:]:
                t.copy_(ts[0])


def tree_hash(model,opt):
    # Parallel SHA-256 over every byte of all FP32 shards. Limit live D2H buffers.
    def digest(tensor):
        return hashlib.sha256(memoryview(tensor.numpy())).digest()
    root=hashlib.sha256()
    pending=deque()
    with ThreadPoolExecutor(8) as pool:
        for name,p in model.named_parameters():
            s=opt.state[p]
            root.update(name.encode()+b'\0'+str(int(s['step'].item())).encode()+b'\0')
            for x in (p,s['exp_avg'],s['exp_avg_sq']):
                for tile in x.detach().to_local().flatten().split(2**24):
                    pending.append(pool.submit(digest,tile.cpu()))
                    if len(pending)>=16:
                        root.update(pending.popleft().result())
        for f in pending:
            root.update(f.result())
    return root.hexdigest()


def series(args, model, rank, run):
    import torch
    import torch.distributed as dist
    from fsdp_turbo.utils.random import set_seed
    folder=args.program_queue
    # One worker process per rank, separate from the controller and its API key.
    paired_holdout = args.seed == 8123 and (args.out/'cold-ab.json').is_file()
    resident=args.windows==3 and not (args.save or args.resume) and (args.seed==7123 or paired_holdout)
    saved=[x.detach().to_local().cpu() for x in model.parameters()] if resident else []
    for idx in range(64):
        path=folder/f'job{idx}.json'
        deadline=time.monotonic()+(480 if (args.out/'infra.json').exists() else 180)
        while not path.is_file():
            if time.monotonic()>deadline:
                raise TimeoutError('controller stopped responding')
            time.sleep(.2)
        job=read(path)
        if job is None:
            break
        plan=validate(job['program'])
        one=copy.copy(args)
        if not job['name'].isalnum():
            raise ValueError('unexpected run name')
        one.out=args.out/job['name']
        one.prefix=job.get('prefix')
        if one.prefix is not None and (not resident or args.seed!=7123 or args.oracle):
            raise ValueError('prefix test restricted to resident screening')
        if idx:
            gc.collect()
            with torch.no_grad():
                for param,original in zip(model.parameters(),saved,strict=True):
                    param.to_local().copy_(original,non_blocking=True)
        set_seed(args.seed,set_deterministic=True)
        install(model.model,plan)
        dist.barrier()
        print('start',job['name'],plan,flush=True)
        kw={'state_hash':tree_hash} if resident else {}
        run(one,program=plan,optimizer_step=lambda opt,_: update(opt,plan),**kw)
        dist.barrier()
        if rank==0:
            write(folder/f'done{idx}.json',job['name'])
        if not resident:
            break
