"""Separate diagnostic process for native vs an archived API proposal. Never scores a trial."""
import argparse
from contextlib import ExitStack, contextmanager
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from statistics import mean

import evo8
from evo8_plan import NATIVE, validate
from ascend.task import AUDIT, EIGHT
from evolve import read, write, sha

WARMUP, ACTIVE = 5, 5
ARMS = ('native', 'candidate')
COLUMNS = ('Computing', 'Communication', 'Communication(Not Overlapped)', 'Free')


def require(condition,reason):
    if not condition:
        raise ValueError(reason)


def proposal(receipt):
    log=read(receipt)
    items=json.loads(log['attempts'][-1]['reply'],object_pairs_hook=evo8.strict_pairs)
    idx=log['choice']
    require(type(idx) is int and 0<=idx<len(items),'invalid API position')
    program=items[idx]['program']
    require(set(program)==set(NATIVE) and validate(program)==log['program'] and program!=NATIVE,
            'unmatched API proposal')
    return program


def profiler(folder):
    import torch_npu.profiler as prof
    folder.mkdir(mode=0o700,parents=True,exist_ok=False)
    return prof.profile(
        activities=[prof.ProfilerActivity.CPU,prof.ProfilerActivity.NPU],
        schedule=prof.schedule(wait=0,warmup=WARMUP,active=ACTIVE,repeat=1),
        on_trace_ready=prof.tensorboard_trace_handler(str(folder),analyse_flag=False),
        experimental_config=prof._ExperimentalConfig(profiler_level=prof.ProfilerLevel.Level1,
            aic_metrics=prof.AiCMetrics.AiCoreNone,export_type=prof.ExportType.Text),
        record_shapes=False,profile_memory=False,with_stack=False,with_modules=False)


@contextmanager
def training_trace(model,folder,make=profiler):
    """Trace complete model updates 7..16. Restore all hooks even on a training error."""
    trace=ExitStack()
    step=0
    instance=None
    end=model.on_step_end
    original=vars(model).get('on_step_end')
    def begin(module,inputs):
        nonlocal instance
        if step==AUDIT and instance is None:
            instance=trace.enter_context(make(folder))

    def finish():
        nonlocal step
        result=end()
        step+=1
        if AUDIT<step<=AUDIT+WARMUP+ACTIVE:
            require(instance is not None,'forward hook was not invoked')
            instance.step()
            if step==AUDIT+WARMUP+ACTIVE:
                trace.close()
        return result

    handle=model.register_forward_pre_hook(begin)
    try:
        model.on_step_end=finish
        with trace:
            yield
            require(step==AUDIT+3*EIGHT['steps'],'incomplete profile trajectory')
    finally:
        handle.remove()
        if original is None:
            del model.on_step_end
        else:
            model.on_step_end=original


def worker_main():
    from ascend import worker
    run=worker.trajectory
    def traced(args,device,rank,w,model,*rest,**kw):
        require(args.out.name in ARMS and args.eight and args.seed==evo8.SEED and
                not (args.resume or args.save) and args.windows==3,'profile scope mismatch')
        with training_trace(model,args.out/'trace'/f'rank{rank}'):
            return run(args,device,rank,w,model,*rest,**kw)
    # Process-local adapter. The production worker and its pinned source stay unchanged.
    worker.trajectory=traced
    try:
        worker.main()
    finally:
        worker.trajectory=run


def collect(folder,receipt):
    require(os.getenv('NPU_POOL_LEASE'),'missing two-card lease')
    require(folder.is_absolute() and not folder.exists(),'use a new absolute trace directory')
    require(shutil.disk_usage(folder.parent).free>=12*2**30,'insufficient trace space')
    path=Path('runs/evo-init')/f'{evo8.SEED}.pt'
    require(path.is_file(),'missing initialization')
    programs=[NATIVE,proposal(receipt)]
    queue=folder/'queue'
    queue.mkdir(mode=0o700,parents=True)
    write(folder/'plan.json',dict(programs=programs,receipt=sha(receipt),seed=evo8.SEED,
          warmup=WARMUP,active=ACTIVE,scored=False))
    for i,name in enumerate(ARMS):
        (folder/name).mkdir()
        write(queue/f'job{i}.json',dict(name=name,program=programs[i]))
    write(queue/'job2.json',None)
    cmd=['torchrun','--standalone','--nproc-per-node=2',str(Path(__file__).resolve()),
         '--trace-worker','--out',str(folder),'--initial',str(path),'--seed',str(evo8.SEED),
         '--program-queue',str(queue),'--large','--eight']
    env=dict(os.environ,OMP_NUM_THREADS='6',PYTORCH_NPU_ALLOC_CONF='expandable_segments:True')
    env.pop('OPENMLE_LLM_API_KEY',None)
    subprocess.run(cmd,env=env,check=True,stdin=subprocess.DEVNULL,timeout=1100)
    verify(folder)
    for name in ARMS:
        for rank in (0,1):
            raw=folder/name/'trace'/f'rank{rank}'
            require(len(list(raw.glob('*_ascend_pt')))==1,'missing raw profile')
    print('TRACE_COLLECTED',folder,flush=True)


def verify(folder):
    plan=read(folder/'plan.json')
    require(plan['programs'][0]==NATIVE and plan['seed']==evo8.SEED and plan['scored'] is False
            and plan['active']==ACTIVE and plan['warmup']==WARMUP,'profile plan mismatch')
    native=evo8.validate_result(folder,ARMS[0],NATIVE,evo8.SEED)
    evo8.validate_result(folder,ARMS[1],plan['programs'][1],evo8.SEED,native)


def tables(folder):
    for name in ARMS:
        for rank in (0,1):
            yield name,rank,folder/name/'trace'/f'rank{rank}'


def export(folder,out):
    """Export after the lease ends. Keep only compact tables in the result directory."""
    verify(folder)
    from torch_npu.profiler.profiler import analyse
    for name,rank,raw in tables(folder):
        trace,=raw.glob('*_ascend_pt')
        outputs=trace/'ASCEND_PROFILER_OUTPUT'
        if not all((outputs/f).is_file() for f in ('op_statistic.csv','step_trace_time.csv')):
            print('EXPORT',name,rank,flush=True)
            analyse(str(raw),max_process_number=1)
        dst=out/name/f'rank{rank}'
        dst.mkdir(mode=0o700,parents=True,exist_ok=True)
        for file in ('op_statistic.csv','step_trace_time.csv','communication.json'):
            src=outputs/file
            if file=='communication.json' and not src.exists():
                continue
            shutil.copyfile(src,dst/file)
        shutil.copyfile(folder/name/f'rank{rank}.json',dst.parent/f'rank{rank}.json')
    shutil.copyfile(folder/'plan.json',out/'plan.json')
    report(out)


def records(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return [{k.strip():v.strip() for k,v in r.items()} for r in csv.DictReader(f)]


def summary(folder):
    ops=records(folder/'op_statistic.csv')
    steps=records(folder/'step_trace_time.csv')
    require(len(steps)==ACTIVE and len({s['Step'] for s in steps})==ACTIVE,
            'expected five distinct profiled steps')
    require(len(ops)>0,'missing operator timings')
    times={}
    for op in ops:
        total=float(op['Total Time(us)'])
        require(math.isfinite(total) and total>=0,'invalid operator timing')
        key=op['OP Type']
        times[key]=times.get(key,0.)+total/ACTIVE
    values={}
    for col in COLUMNS:
        vals=[float(r[col]) for r in steps]
        require(all(v>=0 and math.isfinite(v) for v in vals),'invalid profiler time')
        values[col]=mean(vals)/1000
    require(0<sum(times.values()) and 0<values['Computing'],'empty capture')
    return times,values


def report(out):
    verify(out)
    results={(name,r):summary(out/name/f'rank{r}') for name in ARMS for r in (0,1)}
    lines=['# 双卡训练性能采集','',
           '同一份双卡 Qwen3-8B 形状和初始化。每个配置独立采集 5 步预热、5 步活动期。'
           '本次使用完整训练路径，原生与候选均在双卡上执行。第 6、36 步全状态检查通过。'
           '下表为各 rank 的算子累计时长除以 5，算子可能并行，不能当作训练步时或 MFU。','',
           '| Rank | 形状 | 精度 | 候选 μs | 原生 μs | 原生 / 候选 |',
           '|---|---|---|---:|---:|---:|']
    ratios=[]
    for r in (0,1):
        a,b=[sum(results[n,r][0].values()) for n in ARMS]
        ratios.append(a/b)
        lines.append(f'| {r} | 1 × 2,048 | BF16 | {b:.2f} | {a:.2f} | {a/b:.3f} |')
    lines+=['','## 时间线','',
            '| 配置 | Rank | 计算 ms | 通信 ms | 未与计算重叠的通信 ms | 空闲 ms |',
            '|---|---:|---:|---:|---:|---:|']
    for (name,r),(times,steps) in results.items():
        lines.append(f'| {name} | {r} | '+' | '.join(f'{steps[c]:.2f}' for c in COLUMNS)+' |')
    lines+=['','## 算子明细','',
            '按两条路径中较长的每步累计时间排序，各 rank 先独立汇总，再取均值。','',
            '| 算子 | 原生 ms | 候选 ms |','|---|---:|---:|']
    allops=set().union(*(set(t) for t,_ in results.values()))
    by_op={op:[mean(results[n,r][0].get(op,0) for r in (0,1))/1000 for n in ARMS] for op in allops}
    for op,(a,b) in sorted(by_op.items(),key=lambda v:(-max(v[1]),v[0]))[:16]:
        lines.append(f'| {op} | {a:.2f} | {b:.2f} |')
    lines+=['','## 解读','',
            f'- BF16 单一形状下，两卡算子累计时间比的均值为 {mean(ratios):.3f}。没有跨精度比较。',
            '- 通信列包含已重叠部分，不能与计算列相加。未重叠通信是诊断线索，无法单凭该列推断可消除的等待。',
            '- 未采集显存带宽计数器，算子累计时间无法判定带宽是否饱和。训练收益以关闭采集后的独立复测为准。']
    (out/'profile.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('TRACE_VERIFIED',out,flush=True)


def main():
    os.umask(0o077)
    if sys.argv[1:2]==['--trace-worker']:
        sys.argv.pop(1)
        return worker_main()
    cli=argparse.ArgumentParser(description=__doc__)
    commands=cli.add_subparsers(dest='action',required=True)
    for mode in ('collect','export','report'):
        cmd=commands.add_parser(mode)
        cmd.add_argument('folder',type=Path)
        if mode!='report':
            cmd.add_argument('receipt' if mode=='collect' else 'out',type=Path)
    args=cli.parse_args()
    if args.action=='collect':
        collect(args.folder,args.receipt)
    elif args.action=='export':
        export(args.folder,args.out)
    else:
        report(args.folder)


if __name__=='__main__':
    main()
