"""Separate the optimizer and communication changes on a third seed."""
import argparse
import os
import subprocess
import tempfile
from pathlib import Path

from ascend.campaign import SEED, WINDOWS, compact, fingerprints, launch
from ascend.evaluate import evaluate
from ascend.perf import pooled, delta
from ascend.task import LARGE_BASE, validate_large
from evolve import read, write


def cases(depth):
    retained = dict(LARGE_BASE, forward=depth, keep=True)
    return {
        'a1': LARGE_BASE,
        'local': dict(LARGE_BASE, optimizer='local'),
        'both': dict(retained, optimizer='local'),
        'communication': retained,
        'a2': LARGE_BASE,
        'foreach': dict(retained, optimizer='foreach'),
    }


def study(folder, depth, *, archive=None, cache=None):
    offline = archive is not None
    seed = SEED + 2000
    results = {}
    state = dict(seed=seed, depth=depth, complete=False, rows={},
                 files=archive['files'] if offline else fingerprints())
    for name, recipe in cases(depth).items():
        validate_large(recipe)
        ref = results.get('a1')
        row = dict(recipe=recipe)
        try:
            if offline:
                if archive['rows'][name].get('failure') == 'runtime_error':
                    raise subprocess.CalledProcessError(1, name)
                result = evaluate(folder/name, recipe, seed, WINDOWS, ref, large=True)
                if compact(result) != read(folder/name/'verified.json'):
                    raise AssertionError(f'{name}: archived summary differs')
            else:
                if fingerprints() != state['files']:
                    raise RuntimeError('source changed during ablation')
                result = launch(folder, name, recipe, seed, ref, cache=cache)
            results[name] = result
            row['metrics'] = pooled(result)
        except (ValueError, subprocess.CalledProcessError) as exc:
            if name in ('a1', 'a2', 'both'):
                raise
            if isinstance(exc, ValueError):
                row.update(failure='numeric_failure', error=str(exc))
            else:
                row.update(failure='runtime_error')
            print(f"{name}: excluded ({row['failure']})", flush=True)
        state['rows'][name] = row
        if not offline:
            write(folder/'ablation.json', state)

    a = pooled(results['a1'], results['a2'])
    state['baseline'] = a
    for name, result in results.items():
        state['rows'][name]['change'] = delta(a, pooled(result))
    state['complete'] = True
    if offline:
        if state != archive:
            raise ValueError('ablation results differ')
    else:
        if fingerprints() != state['files']:
            raise RuntimeError('source changed during ablation')
        write(folder/'ablation.json', state)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--depth', type=int, choices=(1, 2), default=2)
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if args.replay:
        archive = read(args.folder/'ablation.json')
        study(args.folder, archive['depth'], archive=archive)
        print('PASS')
        return
    if not os.environ.get('NPU_POOL_LEASE'):
        parser.error('use npu-run submit 2')
    os.environ['OMP_NUM_THREADS'] = '6'
    args.folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.folder) as temp:
        study(args.folder, args.depth, cache=Path(temp))


if __name__ == '__main__':
    main()
