"""Supplementary, unblinded check of the first above-25% screen hit for each arm."""
import argparse
import contextlib
import os
from pathlib import Path
from evolve import read,write,sha
from long_ab import ARMS, Bench, check, holdout, manifest, run


def select(s):
    # Restrict the existing mirror-order evaluator to exactly the earliest >25% records.
    groups = {a:[] for a in ARMS}
    for a in ARMS:
        row = next((r for r in s['arms'][a] if r['ok'] and r['score']>1.25),None)
        if row:
            groups[a]=[row]
    return dict(arms=groups)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    os.umask(0o077)
    root=args.root
    if args.live:
        check(os.getenv('NPU_POOL_LEASE'),'lease required')
    check(read(root/'cold-ab.json')==manifest(),'changed main study')
    run(root,3,None)
    target=root/'first25'
    study=select(read(root/'stage3.json'))
    protocol=dict(source=sha(root/'stage3.json'),script=sha(Path(__file__)),target=1.25,
                  supplementary=True,selection={a:[r['receipt'] for r in rows] for a,rows in study['arms'].items()})
    if args.live and not target.exists():
        target.mkdir()
        write(target/'cold-ab.json',protocol)
    check(protocol==read(target/'cold-ab.json'),'extra confirmation drift')
    with contextlib.closing(Bench(target,args.live)) as bench:
        holdout(bench,study)
    path=target/'result.json'
    if args.live and not path.exists():
        write(path,study)
    check(read(path)==study,'supplementary replay mismatch')
    for name,v in study['validation'].items():
        print(name,v.get('combined',{}).get('score'),v['passed25'])
    print('PASS first25')


if __name__=='__main__':
    main()
