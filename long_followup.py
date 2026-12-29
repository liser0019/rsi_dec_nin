"""Post hoc 25% follow-up. Test two new C hits once each, never retry an existing miss."""
import argparse
import contextlib
import os
from pathlib import Path

from evolve import read,write,sha
from long_ab import Bench, check, holdout, manifest


def select_more(root):
    initial=read(root/'first25'/'result.json')
    check(not initial['validation']['C10']['passed25'],'initial hit must have failed')
    rows=read(root/'stage3.json')['arms']['C']
    eligible=[r for r in rows if r['ok'] and r['score']>1.25]
    check([r['receipt'] for r in eligible[:3]]==['C10','C11','C14'],'different experiment')
    return dict(arms={r['receipt']:[r] for r in eligible[1:3]})


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('--live',action='store_true')
    args=cli.parse_args()
    os.umask(0o077)
    if args.live:
        check(os.getenv('NPU_POOL_LEASE'),'lease required')
    root=args.root
    check(read(root/'cold-ab.json')==manifest(),'source drift')
    study=select_more(root)
    target=root/'next25'
    protocol=dict(selection=list(study['arms']),script=sha(Path(__file__)),target=1.25,
                  reason='next two previously untested C hits following an unconfirmed C10',
                  earlier=sha(root/'first25'/'result.json'),source=sha(root/'stage3.json'))
    if args.live and not target.exists():
        target.mkdir()
        write(target/'cold-ab.json',protocol)
    check(protocol==read(target/'cold-ab.json'),'follow-up drift')
    with contextlib.closing(Bench(target,args.live)) as bench:
        holdout(bench,study)
    path=target/'result.json'
    if args.live and not path.exists():
        write(path,study)
    check(read(path)==study,'follow-up replay mismatch')
    for name,v in study['validation'].items():
        print(name,v.get('combined',{}).get('score'),v['passed25'])
    print('PASS next25')


if __name__=='__main__':
    main()
