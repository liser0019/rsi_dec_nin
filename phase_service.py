"""Remote stage reports and limited recovery for an already running adaptive study."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from evolve import read,write


def completed(root):
    from adaptive_ab import HOLD
    for i in range(HOLD+1):
        if not (root/f'stage{i}.json').is_file():
            return i
    return HOLD+1


def status(root):
    from adaptive_ab import HOLD,PER_PAIR
    n=completed(root)
    print(f'已完成 {n}/{HOLD+1} 个阶段，{n//PER_PAIR} 对已完成复测')
    if n<=HOLD:
        pair,stage=divmod(n,PER_PAIR)
        folder=root/f'p{pair+1}'
        print(f'当前第 {pair+1} 对，'+('初筛 1–10','初筛 11–20','独立复测')[stage])
        if (folder/'progress.json').exists():
            d=read(folder/'progress.json')
            for arm,rows in d['arms'].items():
                best=max((r['score'] for r in rows if r['ok']),default=None)
                score=f'{best-1:+.3%}' if best else '暂无合格成绩'
                if rows:
                    print(arm,len(rows),'轮，累计',rows[-1]['tokens'],'token，最佳初筛',score)
        logs=sorted(root.glob(f'lease{n}-*.log'))
        if logs:
            print(logs[-1].name)
            print('\n'.join(logs[-1].read_text(errors='replace').splitlines()[-3:]))
    if (root/'watch.json').exists():
        print('后台记录',read(root/'watch.json'))
    if (root/'report.md').exists():
        print('最近完整阶段报告',root/'report.md')


def retry_reason(log,worker=''):
    """Do not resubmit cancellations, numerical failures, permission or integrity errors."""
    if any(s in log for s in ('已取消','手动取消','KeyboardInterrupt','manifest/source drift',
                              'stage result mismatch','SIGKILL','permission denied')):
        return None
    if 'ValueError: worker failed ' in log and 'SIGSEGV' in worker and 'rc=1' in log:
        return 'worker SIGSEGV'
    if 'stopped before lease expiry, resume using' in log and 'rc=1' in log:
        return 'planned lease boundary'
    return None


def newest(root,pattern):
    return max(root.glob(pattern),key=lambda p:p.stat().st_mtime_ns,default=None)


def tail(path):
    if not path:
        return ''
    with path.open('rb') as f:
        f.seek(max(0,path.stat().st_size-16384))
        return f.read().decode(errors='replace')


def running(root):
    with (root/'controller.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def follow(root,key):
    from adaptive_ab import HOLD,PER_PAIR,manifest
    import adaptive_report
    last=0
    tries=0
    handled=set()
    def mark(state):
        write(root/'watch.json',dict(pid=os.getpid(),time=time.strftime('%Y-%m-%d %H:%M:%S %Z'),
                                     stages=completed(root),reports=last,recoveries=tries,state=state))
    if not running(root) or read(root/'cold-ab.json')!=manifest():
        raise RuntimeError('attach only to a running verified study')
    while True:
        n=completed(root)
        if n>last:
            mark('离线复核中')
            adaptive_report.run(root,n-1)
            last=n
        if n>HOLD:
            mark('实验及离线复核已完成')
            return
        if running(root):
            mark('控制器运行中')
        else:
            # Allow the controller log to flush after it released its lock.
            time.sleep(3)
            if n!=completed(root) or running(root):
                continue
            ctl=newest(root,'controller*.log')
            lease=newest(root,f'lease{n}-*.log')
            worker=newest(root/f'p{n//PER_PAIR+1}','q*/worker.log')
            reason=retry_reason(tail(lease),tail(worker))
            if (not key or not reason or tries>=2 or n in handled or not lease or not ctl
                    or 'stage incomplete, inspect lease log' not in tail(ctl)
                    or (root/'no-retry').exists() or read(root/'cold-ab.json')!=manifest()):
                mark('控制器已退出，保留已完成结果，需检查日志')
                return
            handled.add(n)
            tries+=1
            mark('准备恢复 '+reason)
            time.sleep(15)
            if n!=completed(root) or running(root) or (root/'no-retry').exists():
                continue
            with (root/f'controller{time.time_ns()}.log').open('xb') as out:
                child=subprocess.Popen([sys.executable,'-B','-u','adaptive_ab.py',str(root),'--supervise'],
                     stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                with child.stdin:
                    child.stdin.write(key+b'\n')
            print('RECOVERY',n,reason,child.pid,flush=True)
        time.sleep(22)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['status','attach','follow'])
    cli.add_argument('root',type=Path)
    args=cli.parse_args()
    os.umask(0o077)
    root=args.root
    if args.action=='status':
        return status(root)
    key=sys.stdin.buffer.readline(1024).strip()
    if args.action=='attach':
        if not key or not running(root):
            raise RuntimeError('running controller and key required')
        with (root/'watch.log').open('ab') as out:
            child=subprocess.Popen([sys.executable,'-B','-u','phase_service.py','follow',str(root)],
                  stdin=subprocess.PIPE,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
            with child.stdin:
                child.stdin.write(key+b'\n')
        print('observer',child.pid)
    else:
        with (root/'watch.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            follow(root,key)


if __name__=='__main__':
    main()
