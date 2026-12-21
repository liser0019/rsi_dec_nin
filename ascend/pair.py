"""Rerun a fixed recipe against the baseline on a third seed, without using the gateway."""
import argparse
import os
import tempfile
from pathlib import Path

from ascend.campaign import SEED, WINDOWS, fingerprints, launch, compact
from ascend.evaluate import evaluate, paired
from ascend.perf import delta
from ascend.task import BASE, LARGE_BASE, validate_recipe, validate_large
from evolve import read, write


def compare(a, b, large):
    return delta(a['metrics'], b['metrics']) if large else paired(a, b)


def verify(folder):
    pair = read(folder / 'pair.json')
    seed = pair['seed']
    large = pair.get('large', False)
    base = evaluate(folder / 'a', LARGE_BASE if large else BASE, seed, WINDOWS, large=large)
    b = evaluate(folder / 'b', pair['recipe'], seed, WINDOWS, base, large=large)
    if (compact(base) != read(folder / 'a/verified.json') or compact(b) != read(folder / 'b/verified.json')
            or compare(base, b, large) != pair['result']):
        raise ValueError('inconsistent paired results')
    print(f"PASS seed={seed} final hashes agree, score={pair['result']['score']:.5f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--recipe', type=int, nargs=2, metavar=('FORWARD', 'BACKWARD'))
    parser.add_argument('--seed', type=int, default=SEED + 2000)
    parser.add_argument('--large', action='store_true')
    parser.add_argument('--optimizer', choices=['dtensor', 'local', 'foreach'], default='dtensor')
    parser.add_argument('--keep', action='store_true')
    args = parser.parse_args()
    if args.recipe is not None:
        if not os.getenv('NPU_POOL_LEASE'):
            parser.error('use npu-run submit 2 for a new measurement')
        recipe = validate_recipe(dict(zip(('forward', 'backward'), args.recipe)))
        if args.large:
            recipe = validate_large(dict(recipe, keep=args.keep, optimizer=args.optimizer))
            os.environ['OMP_NUM_THREADS'] = '6'
        elif args.keep or args.optimizer != 'dtensor':
            parser.error('--keep and alternate optimizers require --large')
        args.folder.mkdir(parents=True, exist_ok=False)
        files = fingerprints()
        with tempfile.TemporaryDirectory(dir=args.folder) as temp:
            cache = Path(temp) if args.large else None
            a = launch(args.folder, 'a', LARGE_BASE if args.large else BASE, args.seed, cache=cache)
            b = launch(args.folder, 'b', recipe, args.seed, a, cache=cache)
        if fingerprints() != files:
            raise ValueError('source changed during pair')
        write(args.folder / 'pair.json', dict(recipe=recipe, seed=args.seed, files=files,
                                               large=args.large, result=compare(a, b, args.large)))
    verify(args.folder)


if __name__ == '__main__':
    main()
