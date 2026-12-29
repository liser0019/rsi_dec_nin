"""20 interleaved rounds per arm. Offline replay is the default. No cross-task bank."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import cold_ab as ab
import evo8
from ascend.perf import confirm, pooled
from evo8_plan import NATIVE
from evolve import read, write, sha
from infra8.model import calibration, failure, signature, oom_from_log
from infra8.policy import HARD, SOFT, NOVELTY_CAP

ARMS = 'ABC'
ORDER = ('ABC','BCA','CAB','CBA','BAC','ACB')
ROUNDS, BLOCK = 20, 5
HOLD = ROUNDS//BLOCK
TARGETS = [1.10,1.15,1.20,1.23,1.25,1.26]
CONTRACT = dict(version='cold-long-1', arms=dict(A='direct',B=HARD,C=SOFT),
                rounds=ROUNDS,block=BLOCK,order=list(ORDER),targets=TARGETS,
                repetition=1,seed=7123,holdout=8123,work=evo8.EIGHT,initial=NATIVE,
                model=evo8.evo.MODEL,temperature=.3,thinking='disabled',limit=ab.LIMIT,
                max_requests=8,options=2,novelty_cap=NOVELTY_CAP,p95_limit=1.05,
                sharing='identical messages within round, identical plans within round',
                confirmation='first >20% and best per arm, unique, native/forward/reverse/native')
EXTRA = '只提未实测过的完整组合，两个候选须有不同执行行为。若收到退回原因，请纠正并避免重复提交。'
GUIDE = '以指定 parent 为起点。diversify、explore、escape 鼓励探索不同机制，refine 可微调。'
check = ab.check


def manifest():
    paths = [*ab.FILES,'long_ab.py','ascend/env.sh','ascend/a5411.sh']
    return dict(CONTRACT,sources={p:sha(Path(p)) for p in paths})


class Choice(ab.ColdChoice):
    def __init__(self,rows,noise,arm):
        super().__init__(rows,noise,arm!='A')
        self.selector = CONTRACT['arms'][arm]

    def request(self,error):
        # Same prompt for B and C. Only the ranking rule differs.
        msgs = super().request(error)
        msgs[0]['content'] = ab.SYSTEM+EXTRA
        if self.guided and len(self.rows)>1:
            msgs[0]['content'] += GUIDE
        return msgs


def portfolio(path,ctrl,key,cache):
    old = read(path) if path.exists() else None
    log = dict(parent=ctrl.parent,mode=ctrl.mode,selector=ctrl.selector,
               selection=ctrl.selection,attempts=[])
    error = None
    for i in range(CONTRACT['max_requests']):
        msgs = ctrl.request(error)
        ident = (json.dumps(msgs,sort_keys=True),i)
        tag = f'{path.stem}.{i}'
        replay = old and i<len(old['attempts'])
        if ident in cache:
            reply,usage,origin = cache[ident]
        else:
            origin = tag
            if replay:
                item = old['attempts'][i]
                reply,usage = item['reply'],item['usage']
            else:
                check(key and not (old and 'choice' in old),'missing gateway receipt')
                reply,usage = ab.short_reply(msgs,key,config=CONTRACT)
            cache[ident] = reply,usage,origin
        check(all(type(usage[k]) is int and usage[k]>=0 for k in ab.FIELDS)
              and usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens'],
              'gateway accounting mismatch')
        entry = dict(messages=msgs,reply=reply,usage=usage,origin=origin)
        log['attempts'].append(entry)
        try:
            choice = ctrl.choose(reply)
        except (ValueError,TypeError,KeyError,RecursionError) as exc:
            cause = str(exc)[:140] if isinstance(exc,ValueError) else 'invalid portfolio'
            entry['reject'] = cause
            error = dict(cause=cause,attempt=i+1)
            if i+1==CONTRACT['max_requests']:
                log.update(choice=None,program=None)
        else:
            log.update(choice)
        if replay:
            check(old['attempts'][i]==entry,'different input or changed response')
        elif key:
            write(path,log)
        if 'choice' in log:
            if old and 'choice' in old:
                check(log==old,'cannot reproduce recorded selection')
            check(key or replay,'unlogged replay')
            return log


class Bench(ab.Bench):
    def measure(self,name,program,seed,ref=None):
        sub = self.root/name
        marker = sub/'oom.json'
        if marker.exists():
            item = read(marker)
            check(item['program']==program and item['problem']['kind']=='npu_oom','OOM mismatch')
            raise OutOfMemory(item['problem'])
        if (self.live and sub.exists() and
                not all((sub/f'rank{rank}.json').is_file() for rank in (0,1))):
            sub.rename(self.root/(name+'-partial-'+str(time.time_ns())))
        if self.proc and self.proc.poll() is not None:
            self.proc = None
        offset = (self.queue/'worker.log').stat().st_size if self.proc else 0
        try:
            return super().measure(name,program,seed,ref)
        except ValueError as e:
            if str(e).startswith('worker failed ') and ref and program!=NATIVE:
                problem = oom_from_log((self.queue/'worker.log').read_bytes()[offset:].decode(errors='replace'))
                if problem:
                    write(marker,dict(program=program,problem=problem))
                    self.proc = None
                    raise OutOfMemory(problem) from None
            raise


class OutOfMemory(Exception):
    pass


def evaluate(bench,ref,program,name,history,base):
    try:
        obs = bench.measure(name,program,evo8.SEED,ref)
    except OutOfMemory as err:
        return dict(feedback='npu_oom',score=None,metrics=None,failure=err.args[0])
    except ValueError as err:
        if not ab.numeric_error(err):
            raise
        return dict(feedback='numeric_failure',score=None,metrics=None,
                    failure=failure(str(err),program,history))
    metrics = pooled(obs)
    return dict(feedback='passed',score=metrics['tokens_s']/base['tokens_s'],metrics=metrics)


def advance(bench,study,block,key):
    root = bench.root
    prefix = 's'+str(block)
    ref = bench.measure(prefix+'n1',NATIVE,evo8.SEED)
    again = bench.measure(prefix+'n2',NATIVE,evo8.SEED,ref)
    base,noise = pooled(ref,again),calibration(ref,again)
    if block:
        check(study['reference']==[ref['info'],ref['hashes'],ref['final_hashes']],'reference drift')
    else:
        study['reference'] = [ref['info'],ref['hashes'],ref['final_hashes']]
    study['bases'].append(dict(metrics=base,noise=noise))
    print('BASE',block,round(base['tokens_s'],2),round(base['mfu_pct'],3),noise['sigma_pair'],flush=True)
    for n in range(1+block*BLOCK,1+(block+1)*BLOCK):
        physical,api = {},{}
        for arm in ORDER[(n-1)%len(ORDER)]:
            name = f'{arm}{n:02d}'
            path = root/(name+'.json')
            if not path.exists():
                bench.remaining(190)
            rows = study['arms'][arm]
            history = [dict(id='native',score=1.,program=NATIVE,metrics=base,feedback='passed')]
            history.extend(r for r in rows if r['program'] is not None)
            ctrl = Choice(history,noise,arm)
            log = portfolio(path,ctrl,key,api)
            p = log['program']
            cost = ab.cost([log])
            row = dict(id=f'r{n:02d}',block=block,receipt=name,program=p,parent=log['parent'],
                       mode=log['mode'],choice=log['choice'],cost=cost,
                       tokens=cost['total_tokens']+(rows[-1]['tokens'] if rows else 0))
            if p is None:
                row.update(run=None,feedback='no_legal_portfolio',score=None,metrics=None)
            else:
                run = physical.setdefault(signature(p),name)
                row['run'] = run
                row.update(evaluate(bench,ref,p,run,history,base))
            row['ok'] = bool(row['score'] is not None and row['metrics']['p95_ms']<=base['p95_ms']*1.05)
            rows.append(row)
            for entry in log['attempts']:
                if entry['origin'].startswith(name+'.'):
                    study['api']['calls']+=1
                    for k in ab.FIELDS:
                        study['api'][k]+=entry['usage'][k]
            print('DONE',name,row['feedback'],round(row['score'] or 0,5),row['tokens'],
                  'choice',row['choice'],'calls',cost['calls'],flush=True)
            if bench.live:
                write(root/'progress.json',study)
        study['physical']+=len(physical)


def finalists(study, include25=False):
    groups = {}
    selected = {}
    for arm,rows in study['arms'].items():
        good = [r for r in rows if r['ok']]
        best = max(good,key=lambda r:r['score'],default=None)
        first = next((r for r in good if r['score']>1.20),None)
        selected[arm] = dict(best=best and best['receipt'],first20=first and first['receipt'])
        first25 = None
        if include25:
            first25 = next((r for r in good if r['score']>1.25),None)
            selected[arm]['first25'] = first25 and first25['receipt']
        for r in (best,first,first25):
            if r:
                groups.setdefault(signature(r['program']),{})[r['receipt']]=r
    return selected,[list(g.values()) for g in groups.values()]


def holdout(bench,study,include25=False):
    selected,groups = finalists(study,include25)
    study.update(selected=selected,validation={})
    if not groups:
        return
    a1 = bench.measure('hn1',NATIVE,evo8.HOLDOUT)
    runs = {}
    for j,indices in enumerate((range(len(groups)),reversed(range(len(groups))))):
        for i in indices:
            name = f'h{i}r{j}'
            try:
                runs[i,j] = bench.measure(name,groups[i][0]['program'],evo8.HOLDOUT,a1)
            except (ValueError,OutOfMemory) as exc:
                if not isinstance(exc,OutOfMemory) and not ab.numeric_error(exc):
                    raise
                runs[i,j] = None
    a2 = bench.measure('hn2',NATIVE,evo8.HOLDOUT,a1)
    study['holdout_base'] = pooled(a1,a2)
    for i,group in enumerate(groups):
        for r in group:
            b1,b2 = runs[i,0],runs[i,1]
            if b1 and b2:
                test = confirm(a1,b1,b2,a2,r['score'],1.20)
                test['passed25'] = test['passed'] and min(r['score'],test['combined']['score'])>1.25
            else:
                test = dict(passed=False,passed25=False,error='numeric failure or OOM')
            study['validation'][r['receipt']] = dict(group=i,**test)


def run(root,stage,key):
    live = key is not None
    check(read(root/'cold-ab.json')==manifest(),'manifest/source drift')
    study = dict(bases=[],arms={a:[] for a in ARMS},physical=0,
                 api=dict(calls=0,**dict.fromkeys(ab.FIELDS,0)))
    for k in range(stage+1):
        path = root/f'stage{k}.json'
        active = live and k==stage and not path.exists()
        with contextlib.closing(Bench(root,active)) as bench:
            if k==HOLD:
                holdout(bench,study)
            else:
                advance(bench,study,k,key if active else None)
        if active:
            write(path,study)
        check(read(path)==study,'stage result mismatch')
    print('PASS',stage,study['physical'],study['api'],flush=True)


def supervise(root,key,driver):
    for stage in range(driver.HOLD+1):
        if (root/f'stage{stage}.json').exists():
            continue
        check(read(root/'cold-ab.json')==driver.manifest(),'changed sources')
        cmd = ['npu-run','submit','2','--minutes','30','--','bash','-c',
               'source ascend/a5411.sh && exec python3 -B -u "$3" "$1" --live "$2" <&3 3<&-',
               'runner',str(root),str(stage),Path(driver.__file__).name]
        print(time.strftime('%H:%M:%S'),'SUBMIT',stage,flush=True)
        with (root/f'lease{stage}-{time.time_ns()}.log').open('xb') as f:
            proc = subprocess.run(['bash','-c','exec "$@" 3<&0','pool',*cmd],input=key+b'\n',
                                  stdout=f,stderr=subprocess.STDOUT)
        check((root/f'stage{stage}.json').is_file(),'stage incomplete, inspect lease log')
        print(time.strftime('%H:%M:%S'),'END',stage,proc.returncode,flush=True)


def main(driver=None):
    driver = driver or sys.modules[__name__]
    cli = argparse.ArgumentParser(description=driver.__doc__)
    cli.add_argument('root',type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--submit',action='store_true')
    group.add_argument('--supervise',action='store_true')
    group.add_argument('--live',type=int,choices=range(driver.HOLD+1))
    group.add_argument('--replay',type=int,choices=range(driver.HOLD+1),default=driver.HOLD)
    args = cli.parse_args()
    os.umask(0o077)
    root = args.root
    if args.submit or args.supervise or args.live is not None:
        key=sys.stdin.buffer.readline(1024).strip()
        check(key,'key required on stdin')
    if args.submit:
        if not root.exists():
            root.mkdir(parents=True)
            write(root/'cold-ab.json',driver.manifest())
        check(read(root/'cold-ab.json')==driver.manifest(),'contract drift')
        with (root/f'controller{time.time_ns()}.log').open('xb') as out:
            proc=subprocess.Popen([sys.executable,'-B','-u',Path(driver.__file__).name,str(root),'--supervise'],
                start_new_session=True,stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT)
            with proc.stdin:
                proc.stdin.write(key+b'\n')
        print('supervisor',proc.pid)
    elif args.supervise:
        import fcntl
        with (root/'controller.lock').open('a') as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            supervise(root,key,driver)
    elif args.live is not None:
        check(os.getenv('NPU_POOL_LEASE'),'lease required')
        driver.run(root,args.live,key.decode())
    else:
        driver.run(root,args.replay,None)


if __name__=='__main__':
    main()
