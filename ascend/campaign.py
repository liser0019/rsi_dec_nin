"""Single-container T01 port for two leased Ascend devices."""
import argparse
import os
import statistics
import subprocess
import sys
from pathlib import Path

from ascend.evaluate import evaluate, paired
from ascend.propose import propose
from ascend.task import BASE, WORK, validate_recipe, validate_large, validate_eight
from evolve import scores, sha, write

WINDOWS = 3
SEED = WORK['seed']
HOLDOUT = SEED + 1000


def compact(result):
    return {k: v for k, v in result.items() if k != 'rows'}


def fingerprints():
    return {str(p): sha(p) for p in [*sorted(Path('ascend').glob('*.py')),
                                      Path('ascend/env.sh'), Path('ascend/run.sh'), Path('ascend/a5411.sh'), Path('ascend/scale.sh'),
                                      Path('experiment/contract.py'), Path('evolve.py')]}


def launch(folder, name, recipe, seed, reference=None, save=False, resume=None, *, cache=None, four=False, eight=False):
    large = cache is not None
    if ((four or eight) and not large) or (four and eight):
        raise ValueError('invalid model or missing cache')
    (validate_eight if eight else validate_large if large else validate_recipe)(recipe)
    out = folder / name
    out.mkdir()
    windows = 0 if resume else WINDOWS
    cmd = ['torchrun', '--standalone', '--nproc-per-node=2', '-m', 'ascend.worker', '--out', str(out),
           '--seed', str(seed), '--windows', str(windows), '--forward', str(recipe['forward']),
           '--backward', str(recipe['backward'])]
    if large:
        cmd += ['--large', '--initial', str(cache / f'{seed}.pt'), '--optimizer', recipe['optimizer']]
        if eight:
            cmd.append('--eight')
            if recipe['split_head']:
                cmd.append('--split-head')
            if recipe['partial']:
                cmd.append('--partial')
        if four:
            cmd.append('--four')
        if recipe['keep']:
            cmd.append('--keep')
    if save:
        cmd += ['--save', '--oracle']
    if resume:
        (dcp,) = (folder / resume / 'dcp').glob('*-checkpoint-*')
        if not (dcp / '.metadata').is_file():
            raise ValueError('missing DCP metadata')
        cmd += ['--resume', str(dcp)]
    print(f'{name}: {recipe} seed={seed}', flush=True)
    env = os.environ.copy()
    env.pop("OPENMLE_LLM_API_KEY", None)
    if eight:
        env['PYTORCH_NPU_ALLOC_CONF'] = 'expandable_segments:True'
    with (out / 'worker.log').open('w') as log:
        with subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT) as p:
            try:
                code = p.wait(timeout=1100 if eight else 780 if four else 400 if large else 180)
            except subprocess.TimeoutExpired:
                p.terminate()
                # torchrun forwards TERM and reaps ranks. Stop the campaign on
                # timeout so the pool wrapper can clean up any lingering children.
                try:
                    p.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    p.kill()
                raise
    if code:
        raise subprocess.CalledProcessError(code, cmd)
    summary = evaluate(out, recipe, seed, windows, reference, bool(resume), save, large=large, four=four, eight=eight)
    write(out / 'verified.json', compact(summary))
    if 'metrics' in summary:
        m = summary['metrics']
        print(f"{name}: MFU={m['mfu_pct']:.2f}% step={m['step_ms']:.2f}ms "
              f"P95={m['p95_ms']:.2f}ms throughput={m['tokens_s']:.0f} token/s", flush=True)
        return summary
    print(f"{name}: passed {summary.get('tokens_s', 0):.0f} token/s" if windows
          else f'{name}: DCP replay passed', flush=True)
    return summary


def threshold(aa):
    # A/A is a screening heuristic, not a confidence interval.
    noise = statistics.median(abs(p['steady'] - 1) for p in aa['pairs'])
    return 1 + max(.02, 2 * noise, 2 * abs(aa['score'] - 1))


def ask(history, workload, secret, proposer=propose):
    os.environ["OPENMLE_LLM_API_KEY"] = secret
    try:
        return proposer(history, workload)
    finally:
        os.environ.pop("OPENMLE_LLM_API_KEY", None)


def campaign(folder, rounds, secret):
    folder.mkdir(parents=True, exist_ok=False)
    state = dict(version=2, work=WORK, rounds=rounds, accepted='base', complete=False,
                 files=fingerprints(), history=[], trials=[])

    def measure(*args, **kwargs):
        if fingerprints() != state['files']:
            raise RuntimeError('Source changed during campaign')
        result = launch(folder, *args, **kwargs)
        if fingerprints() != state['files']:
            raise RuntimeError('Source changed during measurement')
        return result

    def persist():
        write(folder / 'campaign.json', state)

    persist()
    base = measure('base', BASE, SEED, save=True)
    measure('restart', BASE, SEED, base, resume='base')
    repeat = measure('repeat', BASE, SEED, base)
    aa = paired(base, repeat)
    gate = threshold(aa)
    state.update(aa=aa, threshold=gate)
    history = state['history']
    history.append(dict(id='base', recipe=BASE, parent=None, score=1., feedback='passed'))
    workload = dict(WORK, baseline_ms=repeat['steady_ms'], peak_gib=repeat['peak_gib'])
    print(f'A/A={aa["score"]:.5f}, promotion threshold={gate:.5f}', flush=True)
    persist()
    for i in range(1, rounds+1):
        name = f'trial{i}'
        proposal = ask(history, workload, secret)
        recipe = validate_recipe(proposal['recipe'])
        trial = dict(id=name, proposal=proposal)
        state['trials'].append(trial)
        persist()
        score = None
        try:
            observed = measure(name, recipe, SEED, base)
            trial['result'] = paired(repeat, observed)
            score = trial['result']['score']
            feedback = 'passed' if score > gate else 'below_noise'
        except ValueError as exc:
            feedback = 'numeric_failure'
            trial['error'] = str(exc)
        except subprocess.CalledProcessError:
            feedback = 'runtime_error'
        history.append(dict(id=name, recipe=recipe, parent=proposal['parent'], score=score, feedback=feedback))
        print(f'{name}: {feedback}, score={score}', flush=True)
        persist()

    # Protect against a lucky search result. Repeat in A-B-B-A order on new data/weights.
    eligible = [h for h in history[1:] if h['score'] is not None]
    if eligible:
        best = max(eligible, key=lambda row: row['score'])
        recipe = best['recipe']
        state['finalist'] = best['id']
        persist()
        a = measure('confirm_a1', BASE, HOLDOUT)
        b = measure('confirm_b1', recipe, HOLDOUT, a, save=True)
        b2 = measure('confirm_b2', recipe, HOLDOUT, a)
        a2 = measure('confirm_a2', BASE, HOLDOUT, a)
        measure('confirm_restart', recipe, HOLDOUT, b, resume='confirm_b1')
        ab, ba = paired(a, b), paired(a2, b2)
        result = scores(ab['pairs'] + ba['pairs'])
        state['confirmation'] = dict(ab=ab, ba=ba, **result)
        if min(best['score'], result['score'], result['steady']) > gate and min(ab['score'], ba['score']) > 1:
            state['accepted'] = best['id']
        print(f"confirmation={result['score']:.5f}, accepted={state['accepted']}", flush=True)
    elif rounds:
        raise RuntimeError('No valid trial, inspect worker.log')
    state['complete'] = True
    persist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder', type=Path)
    parser.add_argument('--rounds', type=int, choices=range(0, 9), default=0)
    args = parser.parse_args()
    if not os.getenv('NPU_POOL_LEASE'):
        parser.error('use npu-run submit 2')
    secret = os.environ.pop('OPENMLE_LLM_API_KEY', '')
    if args.rounds and not secret:
        secret = sys.stdin.readline().strip()
        if not secret:
            parser.error('missing gateway key on stdin')
    campaign(args.folder, args.rounds, secret)


if __name__ == '__main__':
    main()
