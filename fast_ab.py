"""Paired cold start C vs D, 20 rounds each. Default action is offline replay."""
import contextlib
import sys
from pathlib import Path

import cold_ab as ab
import evo8
import fast_gate
import long_ab as exp
from ascend.perf import pooled
from cold_ab import check
from evo8_plan import NATIVE
from evolve import read, write, sha
from infra8.model import calibration
from infra8.policy import SOFT, PARTIAL, Controller

ARMS = 'CD'
BLOCK = 10
HOLD = exp.ROUNDS//BLOCK
CONTRACT = dict(exp.CONTRACT,version='cold-fast-1',arms=dict(C=SOFT,D=PARTIAL),
                block=BLOCK,order=['CD','DC'],early_step=3,
                sharing='same round + message + attempt, same full measurement when programs match; '
                        'run D first on ties, independent full C on D early stop',
                confirmation='first >20%, first >25%, best per arm, unique, native/forward/reverse/native')


def manifest():
    sources = exp.manifest()['sources']
    for name in ('fast_ab.py','fast_gate.py'):
        sources[name] = sha(Path(name))
    return dict(CONTRACT,sources=sources)


class Choice(exp.Choice):
    """The same parent, posterior, prompt, bonus and two-program contract as C."""
    basic_pair = True

    def __init__(self,rows,noise,arm):
        super().__init__(rows,noise,'C')
        self.selector = CONTRACT['arms'][arm]

    def choose(self,reply):
        if self.selector==PARTIAL:
            return Controller.choose(self,reply)
        return super().choose(reply)


class Bench(exp.Bench):
    def job(self,name,program,seed,ref):
        job = dict(super().job(name,program,seed,ref),clock=True)
        if name.startswith('D'):
            check(seed==evo8.SEED and ref and program!=NATIVE,'unscoped early check')
            job['prefix'] = fast_gate.prefix(ref)
        return job

    def measure(self,name,program,seed,ref=None):
        folder = self.root/name
        if (folder/'clock.json').exists():
            return self.validate(name,program,seed,ref)
        if self.live and (folder/'rank0.json').exists() and (folder/'rank1.json').exists():
            # Interrupted after the worker finished but before the controller recorded the clock.
            import time
            folder.rename(self.root/(name+'-partial-'+str(time.time_ns())))
        return super().measure(name,program,seed,ref)

    def validate(self,name,program,seed,ref):
        folder = self.root/name
        timing = read(folder/'clock.json')
        check(timing['name']==name and timing['program']==program and timing['seed']==seed
              and 0<timing['seconds']<1800,'job clock mismatch')
        if name.startswith('D'):
            actual = fast_gate.decision(folder,program,seed,fast_gate.prefix(ref))
            check(actual==read(folder/'verdict.json'),'changed prefix decision')
            if actual['stop']:
                check(not any(folder.glob('rank*.json')),'timing after early stop')
                raise ValueError(actual['reason'])
            for rank in (0,1):
                check(read(folder/f'prefix{rank}.json')['audit']==read(folder/f'rank{rank}.json')['audit'][:3],
                      'prefix not from completed trial')
        return super().validate(name,program,seed,ref)


def advance(bench,study,block,key):
    root = bench.root
    ref = bench.measure(f's{block}n1',NATIVE,evo8.SEED)
    again = bench.measure(f's{block}n2',NATIVE,evo8.SEED,ref)
    base,noise = pooled(ref,again),calibration(ref,again)
    identity = [ref['info'],ref['hashes'],ref['final_hashes']]
    check(study.setdefault('reference',identity)==identity,'reference drift')
    study['bases'].append(dict(metrics=base,noise=noise))
    print('BASE',block,round(base['tokens_s'],2),round(base['mfu_pct'],3),noise['sigma_pair'],flush=True)
    for n in range(1+block*BLOCK,1+(block+1)*BLOCK):
        api,logs,histories = {},{},{}
        order = CONTRACT['order'][(n-1)%2]
        for arm in order:
            name = f'{arm}{n:02d}'
            path = root/(name+'.json')
            if not path.exists():
                bench.remaining(190)
            history = [dict(id='native',score=1.,program=NATIVE,metrics=base,feedback='passed')]
            history.extend(r for r in study['arms'][arm] if r['program'] is not None)
            histories[arm] = history
            logs[arm] = exp.portfolio(path,Choice(history,noise,arm),key,api)
            for entry in logs[arm]['attempts']:
                if entry['origin'].startswith(name+'.'):
                    study['api']['calls']+=1
                    for k in ab.FIELDS:
                        study['api'][k]+=entry['usage'][k]
        same = logs['C']['program']==logs['D']['program']
        shared = None
        for arm in ('DC' if same else order):
            name = f'{arm}{n:02d}'
            rows,log = study['arms'][arm],logs[arm]
            p,cost = log['program'],ab.cost([log])
            row = dict(id=f'r{n:02d}',block=block,receipt=name,program=p,parent=log['parent'],
                       mode=log['mode'],choice=log['choice'],cost=cost,early=False,seconds=None,
                       discarded=log.get('discarded',[]),
                       tokens=cost['total_tokens']+(rows[-1]['tokens'] if rows else 0))
            if p is None:
                row.update(run=None,feedback='no_legal_portfolio',score=None,metrics=None)
            else:
                run = shared or name
                row['run'] = run
                row.update(exp.evaluate(bench,ref,p,run,histories[arm],base))
                if not shared:
                    study['physical']+=1
                if row['feedback']!='npu_oom':
                    row['seconds'] = read(root/run/'clock.json')['seconds']
                    if run.startswith('D'):
                        row['early'] = read(root/run/'verdict.json')['stop']
                    if same and not row['early']:
                        shared = run
            row['ok'] = bool(row['score'] is not None and row['metrics']['p95_ms']<=base['p95_ms']*1.05)
            rows.append(row)
            print('DONE',name,row['feedback'],round(row['score'] or 0,5),row['tokens'],
                  'calls',cost['calls'],'saved_items',len(row['discarded']),
                  'early',row['early'],'seconds',row['seconds'],'run',row['run'],flush=True)
        if bench.live:
            write(root/'progress.json',study)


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
                exp.holdout(bench,study,include25=True)
            else:
                advance(bench,study,k,key if active else None)
        if active:
            write(path,study)
        check(read(path)==study,'stage result mismatch')
    print('PASS',stage,study['physical'],study['api'],flush=True)
    return study


if __name__=='__main__':
    exp.main(sys.modules[__name__])
