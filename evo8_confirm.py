"""Paired confirmation for the 20-round search, independent torchrun processes."""
import argparse
import os
from pathlib import Path
import subprocess
import time

from ascend.campaign import HOLDOUT, compact
from ascend.evaluate import evaluate
from ascend.perf import confirm, delta, pooled
from ascend.task import EIGHT_BASE
from evo8 import REF, check, files, run_screen, summarize, validate_result, worker
from evo8_plan import ANCHOR, NATIVE
from evolve import read,sha,write


def run(root,offline=False,recover=False):
    screen=run_screen(root,offline=True)
    check(screen['finalist'] is not None, 'all candidates invalid, retain anchor')
    best=next(h for h in screen['history'] if h['id']==screen['finalist'])
    candidate=best['program']
    dest=root/'holdout'
    archive=dest/'confirmation.json'
    version=dict(screen['files'],**{'evo8_confirm.py':sha(Path('evo8_confirm.py'))})
    started=time.monotonic()
    if not offline:
        check(files(root)==screen['files'],'screen and confirmation implementations differ')
        dest.mkdir(exist_ok=True)
        if recover:
            check(read(dest/'sources.json')==version,'changed sources')
        else:
            check(not (dest/'sources.json').exists(),'confirmation already started')
            write(dest/'sources.json',version)
    else:
        version=read(dest/'sources.json')
    state=dict(files=version,seed=HOLDOUT,finalist=best['id'],program=candidate,
               threshold=screen['threshold'],complete=False)
    def check_source():
        check(files(root)==screen['files'] and sha(Path('evo8_confirm.py'))==version['evo8_confirm.py'],
              'source drift')
    def trajectory(name,p,ref=None,save=False,resume=False):
        sub=dest/name
        reused=offline or (recover and (sub/'verified.json').is_file())
        if not reused:
            check_source()
            if recover:
                check(name in ('restore','native'),'incomplete ABBA requires a new confirmation')
                if sub.exists():
                    sub.rename(dest/(name+'.partial'+str(time.time_ns())))
            if time.monotonic()-started>25*60:
                raise TimeoutError('finish checkpoint/extra baseline in another lease')
            sub.mkdir()
            queue=sub/'queue'
            queue.mkdir()
            weight=None
            if resume:
                (weight,)=(dest/'b1'/'dcp').glob('*-checkpoint-*')
                check((weight/'.metadata').is_file(),'missing checkpoint')
            print('starting',name,p,flush=True)
            write(queue/'job0.json',dict(name=name,program=p))
            proc=worker(dest,queue,HOLDOUT,save=save,resume=weight)
            check(proc.wait()==0,'worker failure '+name)
            check_source()
        result=validate_result(dest,name,p,HOLDOUT,ref,save=save,restart=resume)
        if not reused:
            write(sub/'verified.json',compact(result))
        check(compact(result)==read(sub/'verified.json'),'holdout summary drift')
        if not resume:
            summarize(name,result)
        else:
            print('checkpoint replay passed',flush=True)
        return result

    golden=evaluate(REF/'confirm_a1',EIGHT_BASE,HOLDOUT,3,large=True,eight=True)
    a1=trajectory('a1',ANCHOR,golden)
    b1=trajectory('b1',candidate,a1,save=True)
    b2=trajectory('b2',candidate,a1)
    a2=trajectory('a2',ANCHOR,a1)
    if 'policy' in screen:
        from infra8.model import calibration
        state['noise']=calibration(a1,a2)
        if screen['policy']['adaptive']:
            state['threshold']=max(state['threshold'],state['noise']['promotion_ratio'])
    decision=confirm(a1,b1,b2,a2,best['score'],state['threshold'])
    state.update(abba=decision)
    if not offline:
        write(archive,state)
    trajectory('restore',candidate,b1,resume=True)
    native=trajectory('native',NATIVE,a1)
    state.update(complete=True,native=pooled(native),vs_native=delta(pooled(native),decision['candidate']),
                 accepted=best['id'] if decision['passed'] else 'anchor')
    if not offline:
        write(archive,state)
    check(state==read(archive),'holdout decision mismatch')
    print('PASS',state['accepted'],decision['combined']['score'])
    return state


def submit(root,recover):
    log=root/f'confirm{time.time_ns()}.log'
    with log.open('xb') as out:
        cmd=['npu-run','submit','2','--minutes','30','--','bash','-c',
             'source ascend/a5411.sh && exec python3 -u -B evo8_confirm.py "$@"','runner',str(root)]
        if recover:
            cmd.append('--recover')
        proc=subprocess.Popen(cmd,start_new_session=True,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT)
        print(log,proc.pid)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--recover',action='store_true')
    parser.add_argument('--submit',action='store_true')
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    if args.replay:
        run(args.folder,True)
    elif args.submit:
        submit(args.folder,args.recover)
    else:
        check(os.environ.get('NPU_POOL_LEASE'),'lease required')
        run(args.folder,recover=args.recover)
