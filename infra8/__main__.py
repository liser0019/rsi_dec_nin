"""Offline diagnosis, model-only probe and initialization. This CLI never allocates a card."""
import argparse
import json
import os
from pathlib import Path
import sys

from evolve import read, write
from infra8.policy import continuation, DEFAULT, init, package


def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('doctor','init','probe','verify-probe'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--source',type=Path,default=DEFAULT)
    parser.add_argument('--rounds',type=int,default=6)
    parser.add_argument('--adaptive',action='store_true')
    parser.add_argument('--first-probe',type=Path)
    args=parser.parse_args()
    if args.action!='init' and (args.first_probe or args.adaptive or args.rounds!=6):
        parser.error('search settings are only valid for init')
    if args.action=='init':
        print(init(args.output,args.source,args.rounds,args.adaptive,args.first_probe))
        return
    bank=package(args.source)
    if args.action=='doctor':
        if args.output.exists():
            raise FileExistsError(args.output)
        write(args.output,bank)
        print(json.dumps({k:bank[k] for k in ('diagnosis','calibration','usage')},indent=2))
        return
    # Diagnostic continuation of a completed screen; never enters a scored history.
    offline=args.action=='verify-probe'
    ctrl=continuation(bank,args.output if offline else None)
    if not offline and args.output.exists():
        raise FileExistsError(args.output)
    key=None if offline else sys.stdin.readline().strip()
    record=ctrl.run(args.output,key,offline)
    print('Proposal only, no training:',record['stage'],record['choice'],record['program'])


if __name__=='__main__':
    main()
