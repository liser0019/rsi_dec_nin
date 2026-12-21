"""Start one 4B or 8B search in the existing a5411 container, independent of SSH lifetime."""
import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


def start(name, rounds, key, *, screen_only=False, confirm_from=None, model='4b', initial_dir=None,
          extend_from=None, minutes=30):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,80}', name):
        raise ValueError('use a fresh experiment name, without a path')
    if rounds not in range(4) or (rounds and not key.strip()):
        raise ValueError('invalid round count or missing gateway key')
    if type(minutes) is not int or not 1 <= minutes <= 30:
        raise ValueError('a5411 lease duration must be between 1 and 30 minutes')
    if screen_only and (not rounds or confirm_from or extend_from):
        raise ValueError('screening requires 1 to 3 rounds')
    if extend_from is not None and (model != '8b' or confirm_from is not None):
        raise ValueError('only an 8B screening can be extended')
    for source in (confirm_from, extend_from):
        if source is not None and (rounds or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,80}', source)):
            raise ValueError('pass only the existing screening name, without a path')
    root = Path(__file__).resolve().parent
    folder = root / 'runs' / name
    folder.parent.mkdir(mode=0o700, exist_ok=True)
    if folder.exists():
        raise FileExistsError(folder)
    log = folder.with_name(name + '.submit.log')
    cmd = ['bash', 'ascend/scale.sh', 'runs/' + name, '--rounds', str(rounds)]
    if model not in ('4b', '8b'):
        raise ValueError('invalid model')
    if initial_dir:
        if model != '8b':
            raise ValueError('initial cache requires 8b')
        cmd += ['--initial-dir', initial_dir]
    if screen_only:
        cmd.append('--screen-only')
    elif confirm_from:
        cmd += ['--confirm-from', 'runs/' + confirm_from]
    elif extend_from:
        cmd += ['--extend-from', 'runs/' + extend_from]
    # Keep both the pool wrapper and the job alive if the SSH connection drops.
    # Preserve normal queueing, expiry and automatic release in npu-run submit.
    with log.open('xb') as output:
        child = subprocess.Popen(cmd, cwd=root, start_new_session=True,
                                 stdin=subprocess.PIPE, stdout=output, stderr=subprocess.STDOUT,
                                 env=dict({k: v for k, v in os.environ.items() if k != 'OPENMLE_LLM_API_KEY'},
                                          RSI_MODEL=model, RSI_LEASE_MINUTES=str(minutes)))
        with child.stdin:
            if rounds:
                child.stdin.write(key.strip() + b'\n')
        print(f'Submission process {child.pid}, log {log}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('name')
    parser.add_argument('--model', choices=['4b','8b'], default='4b')
    parser.add_argument('--initial-dir')
    parser.add_argument('--minutes', type=int, default=30, help='a5411 lease, 1 to 30 minutes (default 30)')
    parser.add_argument('--rounds', type=int, choices=range(4), default=0)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--screen-only', action='store_true')
    stages.add_argument('--confirm-from')
    stages.add_argument('--extend-from')
    args = parser.parse_args()
    if not 1 <= args.minutes <= 30:
        parser.error('use --minutes 1 to 30')
    if (args.confirm_from or args.extend_from) and args.rounds:
        parser.error('reusing the existing proposals, omit --rounds')
    os.umask(0o077)
    start(args.name, args.rounds, sys.stdin.buffer.readline(1024) if args.rounds else b'',
          screen_only=args.screen_only, confirm_from=args.confirm_from,
          model=args.model, initial_dir=args.initial_dir, extend_from=args.extend_from, minutes=args.minutes)
