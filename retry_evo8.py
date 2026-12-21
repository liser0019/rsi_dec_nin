"""Resume an interrupted search with a larger gateway output budget. No worker changes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

import evo8
from evolve import read,write,sha

LIMIT=6144


def longer_reply(messages):
    key=os.environ['OPENMLE_LLM_API_KEY']
    body=dict(model=evo8.evo.MODEL,messages=messages,max_tokens=LIMIT,temperature=.3)
    request=urllib.request.Request(evo8.evo.BASE_URL+'/chat/completions',json.dumps(body).encode(),
                                   {'Content-Type':'application/json'})
    request.add_unredirected_header('Authorization','Bearer '+key)
    try:
        with urllib.request.urlopen(request,timeout=100) as response:
            data=json.load(response)
        content=data['choices'][0]['message']['content']
        if not isinstance(content,str) or key in content:
            raise ValueError
        usage=data.get('usage') or {}
        return content.strip(),{k:usage[k] for k in ('prompt_tokens','completion_tokens','total_tokens')
                                if type(usage.get(k)) is int and usage[k]>=0}
    except Exception:
        raise RuntimeError('proposal transport or response error') from None


def resume(root,key):
    evo8.check(read(root/'sources.json')==evo8.files(),'pinned source changed')
    s=read(root/'search.json')
    evo8.check(not s['complete'],'already complete')
    n=len(s['history'])-1
    path=root/f'r{n:02d}.json'
    log=root/f'retry{time.time_ns()}.json'
    write(log,dict(first_round=n,launcher=sha(Path(__file__)),max_tokens=LIMIT,model=evo8.evo.MODEL))
    if not path.exists():
        print('Request before allocating cards',n,flush=True)
        evo8.generate(s['history'],n,key,path)
    evo8.verify_proposal(read(path),s['history'],n)
    cmd=['npu-run','submit','2','--minutes','30','--','bash','-c',
         'source ascend/a5411.sh && exec python3 -B -u retry_evo8.py "$1" --run <&3 3<&-','runner',str(root)]
    with (root/f'lease{time.time_ns()}.log').open('xb') as out:
        child=subprocess.Popen(['bash','-c','exec "$@" 3<&0','pool',*cmd],stdin=subprocess.PIPE,
             stdout=out,stderr=subprocess.STDOUT,start_new_session=True,env=dict(os.environ,EVO_MINUTES='30'))
        with child.stdin:
            child.stdin.write(key.encode()+b'\n')
    print('Submitted',child.pid,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--run',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    secret=sys.stdin.readline().strip()
    evo8.check(secret,'missing key')
    evo8.evo._chat=longer_reply
    if args.run:
        evo8.check(os.environ.get('NPU_POOL_LEASE'),'missing lease')
        evo8.run_screen(args.folder,secret)
    else:
        resume(args.folder,secret)
