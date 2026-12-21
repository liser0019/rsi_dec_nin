"""Feedback-driven, restartable two-NPU FSDPTurbo search. Run from the project root."""
import argparse
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from ascend import propose as evo
from ascend.campaign import SEED,HOLDOUT,compact,fingerprints
from ascend.evaluate import evaluate
from ascend.perf import delta,pooled,noise_threshold,confirm
from ascend.task import EIGHT,EIGHT_BASE
from evo8_plan import NATIVE,ANCHOR,validate,schedule,targets
from evolve import read,write,sha

REF=Path('evidence/ascend/perf-8b')
PHASES=['通信调度','更新与算子','跨代组合','局部改进']
PROMPT="""你是 OpenRSI 的昇腾双卡训练优化提案者。基于实测历史和父代，自主编写一个尚未测试的分片调度与优化器程序。目标固定每步4096 token，提高MFU、吞吐并降低稳态步时及P95；分数为相对anchor的吞吐比。不得修改数学定义，完整参数和AdamW两个矩必须逐位一致。失败和测量波动不能当作收益。各阶段耗时为单独审计同步值。
只输出 JSON 对象，含 program 和 hypothesis（简短中文可验证假设）。program 仅有以下7个字段：
f 和 b 各为三个0..3整数的数组，按前向层号0-11、12-23、24-35给每段指定前向和反向预取深度，0关闭。
retain 整数0/1/2/4，指定最后几层在前向后保留已聚合权重。sum 布尔，指定以SUM与独立缩放完成FP32规约。
opt 为dtensor原生、local本地分片、packed一维向量打包、bulk打包并批量回写、foreach批量算术之一。chunks 为1/2/4/8，仅packed或bulk可将大词表矩阵按首维分块，其他必须1。rms 布尔，控制残差路径的昇腾融合归一化。
遵守本轮阶段约束，字段完整，不可复用已有完整程序。不返回代码围栏。"""
CODE_RULE="""本阶段覆盖基础字段要求。program 只交 code、retain、opt、chunks、sum、rms 六项，以 code 替代 f 和 b。
请自行编写逐层预取代码。code 是字符串，为一个 Python 二元组表达式，依次返回前向深度和反向深度。
唯一变量 i 为从0到35的当前层号。可用0到36的整数，+ - % // 比较和条件表达式 x if 条件 else y。
禁止函数调用、属性、and、or、导入、长代码。每个输出深度必须为0到3的整数，code 限320字符。
控制器逐层解析，不执行任意代码，并将0/12/24层的值记作 f、b。"""
RULES=['只变更 f、b、retain、sum 中的一个或多个。其他与 anchor 相同。',
       'f、b、retain、sum 与 anchor 相同，探索不同 opt、chunks 或 rms。',
       '结合前两阶段的结果，自主组合不同通信和计算实现。'+CODE_RULE,
       '从目前表现好的配置出发，自主微调或验证新方向。']


def check(cond,msg):
    if not cond:
        raise ValueError(msg)


def files(root=None):
    paths = [Path('evo8.py'), Path('evo8_plan.py'), *sorted(Path('infra8').glob('*.py'))]
    pins = dict(fingerprints(), **{str(p):sha(p) for p in paths})
    if root is not None and (root/'infra.json').exists():
        pins.update({name:sha(root/name) for name in ('infra.json','prior.json')})
        pins.update({name:sha(Path(name)) for name in ('retry_evo8.py','evo8_confirm.py')})
    return pins


def strict_pairs(pairs):
    obj=dict(pairs)
    check(len(obj)==len(pairs),'duplicate fields')
    return obj


def parse(text,history,phase):
    answer=json.loads(text,object_pairs_hook=strict_pairs)
    check(type(answer) is dict and set(answer)=={'program','hypothesis'},'invalid answer')
    check(type(answer['hypothesis']) is str and 0<len(answer['hypothesis'])<=480,'invalid hypothesis')
    p=answer['program']
    check(type(p) is dict,'program not an object')
    check('mlp' not in p,'MLP patches require Infra8')
    if phase==2:
        check(set(p)=={'code','retain','opt','chunks','sum','rms'} and type(p['code']) is str,'expected code program')
        table=schedule(p['code'])
        p.update(f=[table[i][0] for i in (0,12,24)],b=[table[i][1] for i in (0,12,24)])
    else:
        check('code' not in p,'code only in stage 3')
    validate(p)
    def behavior(plan):
        return ([targets(plan,i) for i in range(36)],plan['opt'],plan['chunks'],plan['sum'],plan['rms'])
    check(behavior(p) not in [behavior(r['program']) for r in history],'duplicate program')
    fixed=('opt','chunks','rms') if phase==0 else ('f','b','retain','sum') if phase==1 else ()
    check(all(p[k]==ANCHOR[k] for k in fixed),'stage restriction')
    return answer


def messages(history,phase,parent,err=None):
    cards=[]
    for h in history:
        m=h.get('metrics') or {}
        metrics={k:round(m[k],3) for k in ('step_ms','p95_ms','tokens_s','mfu_pct','peak_gib') if k in m}
        metrics['stage_ms']={k:round(v,2) for k,v in m.get('stage_ms',{}).items()}
        cards.append(dict(id=h['id'],program=h['program'],score=h['score'],status=h['feedback'],metrics=metrics))
    payload=dict(work=EIGHT,device='2x Ascend950DT_9582',history=cards,parent=parent,stage=PHASES[phase],
                 rule=RULES[phase],previous_error=err)
    previous=read(REF/'campaign.json')
    payload['earlier_screen']=[dict(recipe=h['recipe'],mfu=round(h['metrics']['mfu_pct'],2),
        ms=round(h['metrics']['step_ms'],2),peak_gib=round(h['metrics']['peak_gib'],2))
        for h in previous['history'] if h['metrics']]
    if phase==2:
        payload['schedule_consumer']=inspect.getsource(targets)
    return [dict(role='system',content=PROMPT),dict(role='user',content=json.dumps(payload,ensure_ascii=False,allow_nan=False))]


def generate(history,idx,key,path):
    phase=(idx-1)//5
    nodes=[dict(row,recipe={'forward':max(row['program']['f']),'backward':max(row['program']['b'])}) for row in history]
    parent,selection=evo._select(nodes)
    log=dict(model=evo.MODEL,stage=PHASES[phase],parent=parent,selection=selection,attempts=[])
    err=None
    for _ in range(4):
        request=messages(history,phase,parent,err)
        os.environ['OPENMLE_LLM_API_KEY']=key
        try:
            content,usage=evo._chat(request)
        finally:
            os.environ.pop('OPENMLE_LLM_API_KEY',None)
        record=dict(messages=request,reply=content,usage=usage)
        log['attempts'].append(record)
        try:
            log.update(parse(content,history,phase))
        except (KeyError,ValueError,TypeError) as e:
            err=str(e)[:120]
            record['rejected']=err
            write(path,log)
            continue
        write(path,log)
        return log
    path.rename(path.with_suffix('.rejected.'+str(time.time_ns())+'.json'))
    raise RuntimeError('gateway supplied no valid novel program')


def verify_proposal(log,history,idx):
    phase=(idx-1)//5
    check(log['model']==evo.MODEL and log['stage']==PHASES[phase],'proposal source')
    check(log['parent'] in [r['id'] for r in history if r['score'] is not None],'invalid parent')
    err=None
    check(1<=len(log['attempts'])<=4,'attempt count')
    for j,a in enumerate(log['attempts']):
        check(messages(history,phase,log['parent'],err)==a['messages'],'model input changed')
        try:
            answer=parse(a['reply'],history,phase)
        except (KeyError,ValueError,TypeError):
            err=a['rejected']
            continue
        check(j==len(log['attempts'])-1 and all(log[k]==v for k,v in answer.items()),'model answer changed')
        return answer['program']
    raise ValueError('missing accepted proposal')


def validate_result(folder,name,p,seed,ref=None,save=False,restart=False):
    sub=folder/name
    for rank in range(2):
        raw=read(sub/f'rank{rank}.json')
        check(validate(raw['program'])==p,'unmatched training program')
    result=evaluate(sub,EIGHT_BASE,seed,0 if restart else 3,ref,restart,save,large=True,eight=True)
    result['recipe']=p
    return result


def summarize(name,r):
    m=pooled(r)
    print(f"{name} {m['step_ms']:.2f} ms {m['tokens_s']:.1f} tok/s MFU={m['mfu_pct']:.2f}% P95={m['p95_ms']:.2f} ms",flush=True)
    return m


def run_screen(root,key=None,offline=False):
    enhanced = (root/'infra.json').exists()
    if enhanced:
        from infra8 import policy
        from infra8.model import calibration, failure, oom_from_log
        config, prior = policy.load(root)
    pins=read(root/'sources.json') if offline or (root/'sources.json').exists() else files(root)
    if enhanced:
        check(all(pins.get(n)==sha(root/n) for n in ('infra.json','prior.json')), 'contract drift')
    if not offline:
        check(pins==files(root),'code change since previous lease')
        write(root/'sources.json',pins)
    state=dict(rounds=config["rounds"] if enhanced else 20,files=pins,work=EIGHT,history=[],complete=False)
    proc=None
    idx=0
    start=time.monotonic()
    def save():
        if not offline:
            write(root/'search.json',state)
    def measure(name,p,ref):
        nonlocal proc,idx,queue
        sub=root/name
        if not offline:
            check(pins==files(root),'source drift')
        if not all((sub/f'rank{i}.json').exists() for i in range(2)):
            check(not offline,'missing rank records')
            if time.monotonic()-start>60*(int(os.environ['EVO_MINUTES'])-5):
                raise TimeoutError('stopped before lease deadline, resume using same run')
            if sub.exists():
                sub.rename(root/(name+'.interrupted-'+str(time.time_ns())))
            sub.mkdir()
            if proc is None:
                queue=root/('queue'+str(time.time_ns()))
                queue.mkdir()
                proc=worker(root,queue,SEED)
            offset=(queue/'worker.log').stat().st_size if enhanced else 0
            print('dispatch',name,p,flush=True)
            write(queue/f'job{idx}.json',dict(name=name,program=p))
            while not (queue/f'done{idx}.json').exists():
                if proc.poll() is not None:
                    if enhanced and name.startswith('r') and name[1:].isdigit():
                        with (queue/'worker.log').open('rb') as errlog:
                            errlog.seek(offset)
                            diagnostic=oom_from_log(errlog.read().decode(errors='replace'))
                        if diagnostic:
                            write(sub/'oom.json',dict(program=p,exit_code=proc.returncode,diagnostic=diagnostic))
                            proc,idx=None,0
                            return None
                    raise RuntimeError(f'worker exited {proc.returncode}, see {queue}/worker.log')
                time.sleep(.5)
            idx+=1
            check(files(root)==pins,'source drift')
        return validate_result(root,name,p,SEED,ref)

    queue=None
    def verified(name,p,ref):
        if enhanced and name.startswith('r') and name[1:].isdigit() and (root/name/'oom.json').exists():
            incident=read(root/name/'oom.json')
            check(incident['program']==p and incident['exit_code']!=0
                  and incident['diagnostic']['kind']=='npu_oom'
                  and not (root/name/'verified.json').exists(), 'invalid OOM record')
            return None
        r=measure(name,p,ref)
        if r is None:
            return None
        if not offline:
            write(root/name/'verified.json',compact(r))
        check(read(root/name/'verified.json')==compact(r),'measurement drift')
        return r
    def row(name,p,r,parent=None):
        m=summarize(name,r) if r else None
        score=m['tokens_s']/state['anchor']['tokens_s'] if m else None
        status='numeric_failure' if not m else 'passed' if score>state['threshold'] else 'below_noise'
        state['history'].append(dict(id=name,parent=parent,program=p,score=score,feedback=status,metrics=m))
        save()
    try:
        base=verified('native',NATIVE,None)
        original=evaluate(REF/'base',EIGHT_BASE,SEED,3,oracle=True,large=True,eight=True)
        check(base['rows']==original['rows'] and all((u['loss'],u['norm'])==(v['loss'],v['norm'])
              for u,v in zip(base['times'],original['times'],strict=True)),'prior native reference drift')
        a=verified('anchor',ANCHOR,base)
        b=verified('repeat',ANCHOR,base)
        state.update(native=pooled(base),anchor=pooled(a,b),threshold=noise_threshold(a,b))
        if enhanced:
            check(prior['environment']==base['info'],'experience hardware/software mismatch')
            state['policy']=config
            state['calibration']=calibration(a,b)
            if config['adaptive']:
                state['threshold']=state['calibration']['promotion_ratio']
        row('native',NATIVE,base)
        row('anchor',ANCHOR,a,'native')
        state['history'][-1].update(metrics=state['anchor'],score=1.)
        summarize('repeat',b)
        save()
        for n in range(1,state['rounds']+1):
            name=f'r{n:02d}'
            path=root/(name+'.json')
            if enhanced:
                imported = n==1 and 'first_probe_sha256' in config
                controller = (policy.continuation(prior) if imported else
                              policy.Controller(prior,state['history'],state['calibration']))
                log = controller.run(path,key,offline or imported)
                p = log['program']
            else:
                if not offline and not path.exists():
                    generate(state['history'],n,key,path)
                log=read(path)
                p=verify_proposal(log,state['history'],n)
            try:
                result=verified(name,p,base)
            except ValueError as exc:
                if not any(word in str(exc) for word in ('differs by','state digest or hardware mismatch','training diverged','end-of-run state','AdamW ')):
                    raise
                result=None
                print(name,'numeric_failure',str(exc)[:100],flush=True)
                if not offline:
                    write(root/name/'failure.json',dict(reason=str(exc)))
                check(read(root/name/'failure.json')==dict(reason=str(exc)),'failure drift')
            parent = 'prior/'+log['parent'] if enhanced and imported else log['parent']
            row(name,p,result,parent)
            if enhanced:
                entry=state['history'][-1]
                entry['mode']='imported' if imported else log['stage']
                if result is None:
                    if (root/name/'oom.json').exists():
                        entry['failure']=read(root/name/'oom.json')['diagnostic']
                        entry['feedback']='npu_oom'
                    else:
                        entry['failure']=failure(read(root/name/'failure.json')['reason'],p,state['history'][:-1])
                save()
        tail=verified('closing',ANCHOR,base)
        state['closing']=summarize('closing',tail)
        if enhanced:
            state['closing_noise']=calibration(a,b,tail)
            state['analysis']=policy.summary(root,state)
        if enhanced and config['adaptive']:
            state['threshold']=max(state['threshold'],state['closing_noise']['promotion_ratio'])
        else:
            state['threshold']=max(state['threshold'],noise_threshold(b,tail))
        best=max((h for h in state['history'][2:] if h['score'] is not None),key=lambda x:x['score'],default=None)
        state.update(finalist=best['id'] if best else None,complete=True)
        save()
        if offline:
            check(read(root/'search.json')==state,'screen replay mismatch')
        return state
    finally:
        if enhanced and not offline:
            policy.launch_record(root,start,state['complete'])
        if proc is not None and proc.poll() is None:
            write(queue/f'job{idx}.json',None)
            proc.wait(timeout=120)


def worker(root,queue,seed,*,save=False,resume=None):
    initial=Path('runs/evo-init')/f'{seed}.pt'
    check(initial.is_file(),'missing initial weights')
    cmd=['torchrun','--standalone','--nproc-per-node=2','-m','ascend.worker','--out',str(root),
         '--program-queue',str(queue),'--large','--eight','--seed',str(seed),'--initial',str(initial)]
    if save:
        cmd+=['--oracle','--save']
    if resume:
        cmd+=['--resume',str(resume),'--windows','0']
    with (queue/'worker.log').open('w') as log:
        return subprocess.Popen(cmd,env=dict(os.environ,OMP_NUM_THREADS='6',PYTORCH_NPU_ALLOC_CONF='expandable_segments:True'),
                                stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--replay',action='store_true')
    parser.add_argument('--submit',action='store_true')
    parser.add_argument('--minutes',type=int,default=30)
    args=parser.parse_args()
    os.umask(0o077)
    root=args.folder
    if args.replay:
        result=run_screen(root,offline=True)
        print('PASS',result['finalist'])
        return
    if args.submit:
        if (root/'infra.json').exists():
            check(read(root/'sources.json')==files(root),'contract or source changed')
        check(6<=args.minutes<=30,'invalid duration')
        secret=sys.stdin.buffer.readline(1024).strip()
        check(secret,'gateway key required')
        root.mkdir(parents=True,exist_ok=True)
        log=root/f'lease{time.time_ns()}.log'
        command=['npu-run','submit','2','--minutes',str(args.minutes),'--','bash','-c',
                 'source ascend/a5411.sh && exec python3 -u -B evo8.py "$1" <&3 3<&-','runner',str(root)]
        with log.open('xb') as out:
            child=subprocess.Popen(['bash','-c','exec "$@" 3<&0','pool',*command],start_new_session=True,
                stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,EVO_MINUTES=str(args.minutes)))
            with child.stdin:
                child.stdin.write(secret+b'\n')
        print(log,child.pid)
        return
    check(os.getenv('NPU_POOL_LEASE'),'lease required')
    key=sys.stdin.readline().strip()
    check(key,'missing key')
    run_screen(root,key)


if __name__=='__main__':
    main()
