"""Paired cold-start selection ablation on two leased NPUs. Offline replay by default."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import evo8
from ascend.perf import pooled, confirm
from evo8_plan import NATIVE
from evolve import read, write, sha
from infra8.model import calibration, failure, mode, signature
from infra8.policy import Controller, cards, parent, parse, HARD
from retry_evo8 import longer_reply, LIMIT

SYSTEM = """你在双卡昇腾上优化 FSDPTurbo 的 Qwen3-8B 训练实现。每步固定4096 token。
在参数和 AdamW 两个矩与原生逐位一致的前提下，最大化吞吐、MFU，降低稳态步时。P95 不可比原生高超过5%。分阶段时延为单独同步审计值。
只输出 JSON 数组，恰好两个不同且本次未实测过的候选，按你的推荐程度从高到低排列。每项仅含 program 和 hypothesis（简短中文可验证假设）。
program 仅有以下7个字段。
""" + 'f 和 b 各' + evo8.PROMPT.split('f 和 b 各')[1].split('遵守本轮')[0]
GUIDANCE = """以指定 parent 为起点。diversify 和 explore 尝试不同机制，escape 尝试未测过的机制族，refine 可微调。仅换预取深度不算换机制族。"""
FIELDS = ('prompt_tokens','completion_tokens','total_tokens')
PILOT = dict(version=1, model=evo8.evo.MODEL, limit=LIMIT, temperature=.3,
                pairs=3, rounds=4, attempts=4, arms=['A','B'], portfolio=2,
                primary=1.20, secondary=[1.10,1.15], p95_limit=1.05,
                start=NATIVE, shared_first=True, stop='first primary screen hit or cap',
                screen=evo8.SEED, holdout=evo8.HOLDOUT, task=evo8.EIGHT,
                confirmation='native, unique primary hits, reverse hits, native')
STRESS = dict(PILOT, version=2, primary=1.25, secondary=[1.10,1.15,1.20],
              rounds=3, thinking='disabled')
CONTRACT = PILOT
ARCHIVED_V1 = '8bc47d2bf5ad025f6e0af85a82fb0ce155f5f4560dbdc2a44385f8673dc1212f'
ARCHIVED_FILES = {
    'cold_ab.py':'1780313d496f1fb66093e1d5d182544a916f432b3cf10e08afa03a85d07fe233',
    'infra8/policy.py':'840472a37bbc9d51f28ce1e8d659936bea83d6029bc4ee73ce499148f0078aee',
    'infra8/__main__.py':'1640964d71187e25646138df22de207816c70296be426cfac214be2bbf7e4fc4',
}
FILES = ['cold_ab.py','evo8.py','evo8_plan.py','evolve.py','retry_evo8.py','experiment/contract.py',
         *sorted(str(p) for pattern in ('ascend/*.py','infra8/*.py') for p in Path().glob(pattern))]


def contract():
    return dict(CONTRACT, sources={p:sha(Path(p)) for p in FILES})


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_manifest(root,live):
    actual = read(root/'cold-ab.json')
    expected = contract()
    if (not live and CONTRACT==PILOT
            and actual['sources']['cold_ab.py']==ARCHIVED_V1):
        check(sha(root/'cold_ab_v1.py')==ARCHIVED_V1,'missing original pilot controller')
        expected['sources']['cold_ab.py'] = ARCHIVED_V1
    if not live:
        for name,digest in ARCHIVED_FILES.items():
            if actual['sources'].get(name)==digest:
                check(sha(root/'legacy'/name)==digest,'archived source drift')
                expected['sources'][name]=digest
    check(actual==expected,'changed contract or source')


def short_reply(messages,key,*,config=None):
    """Apply the same provider setting to both arms in the separate, harder experiment."""
    cfg = CONTRACT if config is None else config
    payload = dict(model=cfg['model'],messages=messages,max_tokens=cfg['limit'],
                   temperature=cfg['temperature'],thinking=dict(type=cfg['thinking']))
    req = urllib.request.Request(evo8.evo.BASE_URL+'/chat/completions',json.dumps(payload).encode(),
                                 {'Content-Type':'application/json'})
    req.add_unredirected_header('Authorization','Bearer '+key)
    try:
        with urllib.request.urlopen(req,timeout=90) as response:
            data = json.load(response)
        content = data['choices'][0]['message']['content']
        check(isinstance(content,str) and key not in content,'invalid content')
        return content.strip(), {k:data['usage'][k] for k in FIELDS}
    except Exception:
        raise RuntimeError('gateway transport or response error') from None


def hit(row, target, base):
    return (row['score'] is not None and row['score'] > target and
            row['metrics']['p95_ms'] <= base['p95_ms'] * CONTRACT['p95_limit'])


def cost(logs):
    attempts = [a for log in logs for a in log['attempts']]
    totals = {k:sum(a['usage'][k] for a in attempts) for k in FIELDS}
    return dict(rounds=len(logs), calls=len(attempts), **totals)


class ColdChoice(Controller):
    """Use the production chooser without its warm-start bank or optimized reference."""
    anchor = NATIVE
    selector = HARD  # v1/v2 benchmark control, irrespective of the production default

    def __init__(self, rows, noise, guided):
        self.rows = self.seen = rows
        self.noise = noise
        self.guided = guided
        # mode() counts two references in a legacy run. Here native A/A is one pooled row.
        self.mode = mode([rows[0], *rows], noise) if guided else 'direct'
        self.parent, self.selection = parent(rows) if guided else (None,None)

    def request(self, error):
        ctx = dict(workload=evo8.EIGHT, history=cards(self.rows), previous_error=error)
        system = SYSTEM
        if self.guided and len(self.rows)>1:
            ctx.update(mode=self.mode,parent=self.parent)
            system += GUIDANCE
        return [dict(role='system',content=system),
                dict(role='user',content=json.dumps(ctx,ensure_ascii=False,sort_keys=True,allow_nan=False))]

    def choose(self, reply):
        answers = parse(reply,self.rows)
        if len(answers)!=2 or any(set(a['program'])!=set(NATIVE) for a in answers):
            raise ValueError('expect exactly two seven-field programs')
        if self.guided:
            return super().choose(reply)
        return dict(**answers[0],choice=0)


def propose(path, ctrl, key):
    old = read(path) if path.is_file() else None
    log = dict(mode=ctrl.mode, parent=ctrl.parent, selection=ctrl.selection, attempts=[])
    error = None
    for i in range(CONTRACT['attempts']):
        messages = ctrl.request(error)
        if old and i<len(old['attempts']):
            item = old['attempts'][i]
            reply,usage = item['reply'],item['usage']
        else:
            check(key and not (old and 'program' in old),'missing API receipt')
            if 'thinking' in CONTRACT:
                reply,usage = short_reply(messages,key)
            else:
                os.environ['OPENMLE_LLM_API_KEY'] = key
                try:
                    reply,usage = longer_reply(messages)
                finally:
                    os.environ.pop('OPENMLE_LLM_API_KEY',None)
        a = dict(messages=messages,reply=reply,usage=usage)
        log['attempts'].append(a)
        check(all(type(usage.get(k)) is int and usage[k]>=0 for k in FIELDS)
              and usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens'],
              'incomplete gateway usage')
        try:
            choice = ctrl.choose(reply)
        except (ValueError,TypeError,KeyError,RecursionError) as exc:
            error = str(exc)[:150] if isinstance(exc,ValueError) else 'invalid JSON portfolio'
            a['reject'] = error
        else:
            log.update(choice)
        if old and i<len(old['attempts']):
            check(old['attempts'][i]==a,'changed prompt, usage or reply')
        elif key:
            write(path,log)
        if 'program' in log:
            if old and 'program' in old:
                check(old==log,'selection replay mismatch')
            return log
    raise RuntimeError('API proposal retry limit reached')


class Bench:
    def __init__(self,root,live):
        self.root,self.live = root,live
        self.proc = None
        self.deadline = time.monotonic()+1680

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                write(self.queue/f'job{self.idx}.json',None)
                self.proc.wait(timeout=70)
            self.proc = None

    def remaining(self, seconds):
        if self.live and self.deadline-time.monotonic()<seconds:
            raise SystemExit('stopped before lease expiry, resume with the same folder')

    def job(self,name,program,seed,ref):
        return dict(name=name,program=program)

    def validate(self,name,program,seed,ref):
        return evo8.validate_result(self.root,name,program,seed,ref)

    def measure(self,name,program,seed,ref=None):
        sub = self.root/name
        if not all((sub/f'rank{i}.json').exists() for i in range(2)):
            check(self.live, 'missing run '+name)
            if self.proc is None:
                self.remaining(165)
                self.queue = self.root/f'q{seed}x{time.time_ns()}'
                self.queue.mkdir()
                self.proc = evo8.worker(self.root,self.queue,seed)
                self.seed,self.idx = seed,0
            self.remaining(95)
            check(self.seed==seed and self.idx<63,'invalid worker lifecycle')
            sub.mkdir(exist_ok=True)
            print('start',time.strftime('%H:%M:%S'),name,flush=True)
            job = self.job(name,program,seed,ref)
            started = time.monotonic()
            write(self.queue/f'job{self.idx}.json',job)
            done = self.queue/f'done{self.idx}.json'
            self.idx += 1
            while not done.exists():
                check(self.proc.poll() is None,'worker failed '+name)
                time.sleep(.3)
            check(read(done)==name,'unexpected job')
            if job.get('clock'):
                write(sub/'clock.json',dict(name=name,seed=seed,program=program,
                      seconds=round(time.monotonic()-started,4)))
        return self.validate(name,program,seed,ref)


def numeric_error(exc):
    return any(k in str(exc) for k in ('differs by','state digest or hardware mismatch',
                                      'training diverged','end-of-run state','AdamW '))


def screen(bench,key):
    root = bench.root
    ref = bench.measure('native1',NATIVE,evo8.SEED)
    repeat = bench.measure('native2',NATIVE,evo8.SEED,ref)
    base,noise = pooled(ref,repeat),calibration(ref,repeat)
    print('base',base['tokens_s'],base['mfu_pct'],'sigma',noise['sigma_pair'],flush=True)
    initial = dict(id='native',program=NATIVE,score=1.,metrics=base,feedback='passed')
    study = dict(base=base,noise=noise,pairs=[],complete=False)
    physical = []
    for pair in range(1,CONTRACT['pairs']+1):
        rows = {arm:[initial] for arm in 'AB'}
        logs = {arm:[] for arm in 'AB'}
        result = dict(A=[],B=[])
        study['pairs'].append(result)
        for r in range(1,CONTRACT['rounds']+1):
            order = 'X' if r==1 else ('AB' if (r+pair)%2 else 'BA')
            for arm in order:
                history = rows['B' if arm=='X' else arm]
                if hit(history[-1],CONTRACT['primary'],base):
                    continue
                name = f'p{pair}{arm}{r}'
                path = root/(name+'.json')
                if not path.exists():
                    bench.remaining(210)
                ctrl = ColdChoice(history,noise,arm!='A')
                log = propose(path,ctrl,key)
                physical.append(log)
                p = log['program']
                if arm=='X':
                    # Both policies return the same first choice at warm beta=0.
                    direct = ColdChoice(history,noise,False)
                    check(ctrl.request(None)==direct.request(None) and log['choice']==0,
                          'first trial cannot be shared')
                row = dict(id=f'r{r}',program=p,parent=log['parent'],run=name,choice=log['choice'])
                try:
                    obs = bench.measure(name,p,evo8.SEED,ref)
                except ValueError as e:
                    if not numeric_error(e):
                        raise
                    row.update(feedback='numeric_failure',failure=failure(str(e),p,history),score=None,metrics=None)
                else:
                    metrics = pooled(obs)
                    row.update(metrics=metrics,score=metrics['tokens_s']/base['tokens_s'],feedback='passed')
                for a in ('AB' if arm=='X' else arm):
                    logs[a].append(log)
                    own = dict(row,cost=cost(logs[a]))
                    if a=='A':
                        own['parent'] = None
                    rows[a].append(own)
                    result[a].append(own)
                print(name,row['score'],row['feedback'],cost([log]),flush=True)
                study.update(actual=cost(physical))
                if bench.live:
                    write(root/'progress.json',study)
    study['complete'] = True
    return study


def holdout(bench,study):
    unique = {}
    for pair in study['pairs']:
        for trials in pair.values():
            row = trials[-1]
            if hit(row,CONTRACT['primary'],study['base']):
                unique.setdefault(signature(row['program']),[]).append(row)
    if not unique:
        return {}
    groups = list(unique.values())
    a1 = bench.measure('holdnative1',NATIVE,evo8.HOLDOUT)
    measurements = {}
    for order,indices in enumerate((range(len(groups)),reversed(range(len(groups))))):
        for i in indices:
            name = f'hold{i}r{order}'
            try:
                measurements[i,order] = bench.measure(name,groups[i][0]['program'],evo8.HOLDOUT,a1)
            except ValueError as e:
                if not numeric_error(e):
                    raise
                measurements[i,order] = None
    a2 = bench.measure('holdnative2',NATIVE,evo8.HOLDOUT,a1)
    output = {}
    for i,group in enumerate(groups):
        for row in group:
            b1,b2 = measurements[i,0],measurements[i,1]
            test = (confirm(a1,b1,b2,a2,row['score'],CONTRACT['primary']) if b1 and b2
                    else dict(passed=False,reason='numeric_failure'))
            output[row['run']] = dict(group=i,**test)
    return output


def submit(root):
    key = sys.stdin.buffer.readline(1024).strip()
    check(key,'gateway key required on stdin')
    if not root.exists():
        root.mkdir(parents=True)
        write(root/'cold-ab.json',contract())
    check(read(root/'cold-ab.json')==contract(),'changed contract or source')
    check(not (root/'result.json').exists(),'already finished')
    log = root/f'lease{time.time_ns()}.log'
    cmd = ['npu-run','submit','2','--minutes','30','--','bash','-c',
           'source ascend/a5411.sh && exec python3 -u -B cold_ab.py "$1" --live <&3 3<&-',
           'runner',str(root)]
    with log.open('xb') as out:
        proc = subprocess.Popen(['bash','-c','exec "$@" 3<&0','pool',*cmd],start_new_session=True,
                                stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT)
        with proc.stdin:
            proc.stdin.write(key+b'\n')
    print(log,proc.pid)


def main():
    global CONTRACT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--stress',action='store_true',help='new 25%% exploratory cohort with thinking disabled')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--submit',action='store_true')
    group.add_argument('--live',action='store_true')
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root
    if args.stress or (root.is_dir() and read(root/'cold-ab.json')['version']==2):
        CONTRACT = STRESS
    if args.submit:
        return submit(root)
    verify_manifest(root,args.live)
    key = None
    if args.live:
        check(os.getenv('NPU_POOL_LEASE'),'lease required')
        key = sys.stdin.readline().strip()
        check(key,'missing key')
    with contextlib.closing(Bench(root,args.live)) as bench:
        study = screen(bench,key)
        bench.close()
        if args.live:
            write(root/'progress.json',study)
        study['holdout'] = holdout(bench,study)
    if args.live:
        write(root/'result.json',study)
    else:
        check(study==read(root/'result.json'),'offline result mismatch')
    print('PASS',study['actual'],flush=True)


if __name__=='__main__':
    main()
