"""Five paired cold starts. Compare D vs E (phase scheduling only). Offline by default."""
import contextlib
import json
import sys
from pathlib import Path

import adaptive_schedule as phases
import cold_ab as ab
import evo8
import fast_ab as fast
import long_ab as exp
from ascend.perf import pooled
from cold_ab import check
from evo8_plan import NATIVE
from evolve import read, write, sha
from infra8.model import calibration

PAIRS = 5
BLOCK = 10
PER_PAIR = exp.ROUNDS//BLOCK + 1
HOLD = PAIRS*PER_PAIR - 1
CONTRACT = dict(fast.CONTRACT,version='cold-phase-1',repetition=PAIRS,block=BLOCK,
                arms=dict(D='original',E='bounded'),order=['DE','ED'],
                selector=fast.PARTIAL,phase_settings=phases.SETTINGS,
                sharing='within a pair and round only, same messages + attempt or same program, including failures',
                confirmation='first >20%, first >25%, best per arm, unique, native/forward/reverse/native')


def manifest():
    sources=fast.manifest()['sources']
    for name in ('adaptive_ab.py','adaptive_schedule.py'):
        sources[name]=sha(Path(name))
    return dict(CONTRACT,sources=sources)


def propose(root,rows,base,noise,block,n,arm,key,cache):
    history=[dict(id='native',score=1.,program=NATIVE,metrics=base,feedback='passed')]
    history.extend(r for r in rows if r['program'] is not None)
    ctrl=fast.Choice(history,noise,'D')
    decision=dict(mode=ctrl.mode)
    if arm=='E':
        decision=phases.decide(rows,block,noise)
        ctrl.mode=decision['mode']
    path=root/f'{arm}{n:02d}.json'
    return history,decision,exp.portfolio(path,ctrl,key,cache)


def advance(bench,study,block,key):
    root=bench.root
    ref=bench.measure(f's{block}n1',NATIVE,evo8.SEED)
    again=bench.measure(f's{block}n2',NATIVE,evo8.SEED,ref)
    base,noise=pooled(ref,again),calibration(ref,again)
    identity=[ref['info'],ref['hashes'],ref['final_hashes']]
    check(study.setdefault('reference',identity)==identity,'reference drift')
    study['bases'].append(dict(metrics=base,noise=noise))
    print('BASE',block,round(base['tokens_s'],2),round(base['mfu_pct'],3),noise['sigma_pair'],flush=True)
    for n in range(1+block*BLOCK,1+(block+1)*BLOCK):
        cache,plans,measured={},{},{}
        order=CONTRACT['order'][(n+study['pair'])%2]
        for arm in order:
            if not (root/f'{arm}{n:02d}.json').exists():
                bench.remaining(205)
            plans[arm]=propose(root,study['arms'][arm],base,noise,block,n,arm,key,cache)
        for _,usage,_ in cache.values():
            study['api']['calls']+=1
            for field in ab.FIELDS:
                study['api'][field]+=usage[field]
        for arm in order:
            name=f'{arm}{n:02d}'
            rows=study['arms'][arm]
            history,decision,log=plans[arm]
            p,cost=log['program'],ab.cost([log])
            row=dict(id=f'r{n:02d}',block=block,receipt=name,program=p,parent=log['parent'],
                     mode=log['mode'],phase=decision,choice=log['choice'],cost=cost,
                     early=False,seconds=None,discarded=log.get('discarded',[]),
                     tokens=cost['total_tokens']+(rows[-1]['tokens'] if rows else 0))
            if p is None:
                row.update(run=None,feedback='no_legal_portfolio',score=None,metrics=None)
            else:
                # D prefix activates the same reject-only gate for BOTH arms.
                run=measured.setdefault(json.dumps(p,sort_keys=True),'D'+name)
                row.update(run=run,**exp.evaluate(bench,ref,p,run,history,base))
                if row['feedback']!='npu_oom':
                    row['seconds']=read(root/run/'clock.json')['seconds']
                    row['early']=read(root/run/'verdict.json')['stop']
            row['ok']=bool(row['score'] is not None and row['metrics']['p95_ms']<=base['p95_ms']*1.05)
            rows.append(row)
            print('DONE',name,row['mode'],row['feedback'],round(row['score'] or 0,6),
                  row['tokens'],'calls',cost['calls'],'early',row['early'],'run',row['run'],flush=True)
        study['physical']+=len(measured)
        if bench.live:
            write(root/'progress.json',study)


def pair(root,number,last,key=None):
    folder=root/f'p{number}'
    active=key is not None
    if active and not folder.exists():
        folder.mkdir()
        write(folder/'cold-ab.json',manifest())
    check(read(folder/'cold-ab.json')==manifest(),'pair source drift')
    study=dict(pair=number,bases=[],arms={a:[] for a in 'DE'},physical=0,
               api=dict(calls=0,**dict.fromkeys(ab.FIELDS,0)))
    for k in range(last+1):
        stage=(number-1)*PER_PAIR+k
        path=root/f'stage{stage}.json'
        live=active and k==last and not path.exists()
        with contextlib.closing(fast.Bench(folder,live)) as bench:
            if k==PER_PAIR-1:
                exp.holdout(bench,study,include25=True)
            else:
                advance(bench,study,k,key if live else None)
        if live:
            write(path,study)
        check(read(path)==study,'stage result mismatch')
    print('PASS',number,last,study['physical'],study['api'],flush=True)
    return study


def run(root,stage,key):
    check(read(root/'cold-ab.json')==manifest(),'manifest/source drift')
    i,k=divmod(stage,PER_PAIR)
    # On a live lease, earlier pairs are independent and must not enter the prompt.
    if key is None:
        for j in range(1,i+1):
            pair(root,j,PER_PAIR-1)
    return pair(root,i+1,k,key)


if __name__=='__main__':
    exp.main(sys.modules[__name__])
