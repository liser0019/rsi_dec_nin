"""Preflight the next Infra8 portfolio before requesting a new two-device lease."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import evo8
from evolve import read,sha,write
from infra8 import policy


def low_effort(messages):
    """Same model, messages, generation limit and temperature. Request shorter reasoning."""
    key=os.environ['OPENMLE_LLM_API_KEY']
    body=dict(model=evo8.evo.MODEL,messages=messages,max_tokens=policy.LIMIT,temperature=.3,
              reasoning_effort='low')
    req=urllib.request.Request(evo8.evo.BASE_URL+'/chat/completions',json.dumps(body).encode(),
                               {'Content-Type':'application/json'})
    req.add_unredirected_header('Authorization','Bearer '+key)
    try:
        with urllib.request.urlopen(req,timeout=100) as response:
            data=json.load(response)
        content=data['choices'][0]['message']['content']
        if not isinstance(content,str) or key in content:
            raise ValueError
        usage=data.get('usage') or {}
        return content.strip(),{k:usage[k] for k in ('prompt_tokens','completion_tokens','total_tokens')
                                if type(usage.get(k)) is int and usage[k]>=0}
    except Exception:
        raise RuntimeError('proposal transport or response error') from None


def resume(root,key,low):
    evo8.check(read(root/'sources.json')==evo8.files(root),'pinned source changed')
    cfg,bank=policy.load(root)
    s=read(root/'search.json')
    n=len(s['history'])-1
    evo8.check(not s['complete'] and 2<=n<=cfg['rounds'] and s['policy']==cfg,'not a paused round')
    for i,h in enumerate(s['history'][2:],1):
        record=read(root/f'r{i:02d}.json')
        evo8.check(h['program']==record['program'] and h['id']==f'r{i:02d}','unexpected earlier trial')
    manifest=root/f'retry{time.time_ns()}.json'
    write(manifest,dict(first_round=n,launcher=sha(Path(__file__)),max_tokens=policy.LIMIT,
                        model=evo8.evo.MODEL,reasoning_effort='low' if low else 'default'))
    path=root/f'r{n:02d}.json'
    print('CPU preflight',n,flush=True)
    controller=policy.Controller(bank,s['history'],s['calibration'])
    controller.run(path,key)
    controller.run(path,offline=True)
    cmd=['npu-run','submit','2','--minutes','30','--','bash','-c',
         'source ascend/a5411.sh && exec python3 -B -u infra8_resume.py "$1" --run "$2" <&3 3<&-',
         'runner',str(root),str(manifest)]
    name=root/f'lease{time.time_ns()}.log'
    with name.open('xb') as out:
        child=subprocess.Popen(['bash','-c','exec "$@" 3<&0','pool',*cmd],stdin=subprocess.PIPE,
             stdout=out,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,EVO_MINUTES='30'))
        with child.stdin:
            child.stdin.write(key.encode()+b'\n')
    print(name,child.pid,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--low',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    secret=sys.stdin.readline().strip()
    evo8.check(secret,'missing key')
    if args.run:
        evo8.check(os.environ.get('NPU_POOL_LEASE'),'missing lease')
        manifest=read(args.run)
        evo8.check(manifest['launcher']==sha(Path(__file__)),'launcher changed')
        args.low=manifest['reasoning_effort']=='low'
    if args.low:
        policy.longer_reply=low_effort
    if args.run:
        evo8.run_screen(args.folder,secret)
    else:
        resume(args.folder,secret,args.low)
