"""Metric-driven two-card Qwen3 training search and offline replay."""
import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

from ascend.campaign import SEED, HOLDOUT, WINDOWS, ask, compact, fingerprints, launch
from ascend.evaluate import evaluate
from ascend.large_propose import EIGHT_GRID, FOUR_GRID, GRID, propose
from ascend.metrics import summarize
from ascend.task import EIGHT, EIGHT_BASE, EIGHT_PARAMS, FOUR_WINNER, STAGES, FOUR, INCUMBENT, LARGE, LARGE_BASE
from evolve import read, write


def pooled(*runs):
    info = runs[0]['info']
    if any(run['info'] != info or run['recipe'] != runs[0]['recipe'] or
           run['seed'] != runs[0]['seed'] for run in runs):
        raise ValueError('Cannot pool different workloads or configurations')
    # Each run was validated against its exact, fixed shape by evaluate.
    work = {EIGHT_PARAMS: EIGHT, 4_022_468_096: FOUR}.get(info['nparams'], LARGE)
    metrics = summarize(work, [t for run in runs for t in run['times']], info['nparams'],
                     info['device'], info['cube_cores'])
    if work == EIGHT:
        metrics['stage_ms'] = {k: statistics.median(r['stage_ms'][k] for r in runs) for k in STAGES}
    return metrics


def delta(a, b):
    # At fixed batch and shape, MFU, throughput and inverse step time have
    # the same ratio. Score it once. Latency deltas are signed, lower is better.
    return dict(score=b['tokens_s']/a['tokens_s'], mfu_points=b['mfu_pct']-a['mfu_pct'],
                step_ms=b['step_ms']-a['step_ms'], p95_ms=b['p95_ms']-a['p95_ms'],
                tokens_s=b['tokens_s']-a['tokens_s'])


def noise_threshold(a, repeat):
    ratios = [x['steady_ms']/y['steady_ms'] for x, y in zip(a['times'], repeat['times'], strict=True)]
    noise = statistics.median(abs(x-1) for x in ratios)
    return 1 + max(.02, 2*noise, 2*abs(delta(pooled(a), pooled(repeat))['score']-1))


def confirm(a1, b1, b2, a2, screening_score, threshold):
    base = pooled(a1, a2)
    candidate = pooled(b1, b2)
    ab = delta(pooled(a1), pooled(b1))
    ba = delta(pooled(a2), pooled(b2))
    combined = delta(base, candidate)
    passed = (min(screening_score, combined['score']) > threshold
              and min(ab['score'], ba['score']) > 1
              and candidate['p95_ms'] <= base['p95_ms'] * 1.05)
    return dict(baseline=base, candidate=candidate, ab=ab, ba=ba,
                combined=combined, passed=passed)


def extension_trials(screen):
    """Retry unfinished 8B trials and isolate retention and prefetch effects."""
    if screen['work'] != EIGHT or not screen.get('screen_only') or not screen.get('trials'):
        raise ValueError('expected an 8B screening archive')
    trials = [dict(id=t['id'], proposal=t['proposal']) if t.get('failure') == 'runtime_error'
              else t for t in screen['trials']]
    for recipe, hypothesis in (
        (dict(FOUR_WINNER, partial=True), '仅保留后 18 层，检查能否缓解全保留的时延退化。'),
        (dict(EIGHT_BASE, optimizer='packed', forward=1, backward=1),
         '全量重新分片，前后向各预取一层，检查能否减少反向等待。'),
        (dict(EIGHT_BASE, optimizer='packed', forward=2, backward=2),
         '将前后向预取深度同时提高到两层，检查通信重叠和显存的权衡。'),
    ):
        if all(t['proposal']['recipe'] != recipe for t in trials):
            trials.append(dict(id=f'trial{len(trials)+1}', proposal=dict(recipe=recipe, parent='base',
                                operation='Ablation', hypothesis=hypothesis)))
    return trials


def run(folder, rounds, *, secret=None, archive=None, cache=None, four=False,
        screen_only=False, screening=None, eight=False, extend=False):
    """Use identical decision logic on live measurements and archived rank files."""
    offline = archive is not None
    if four and eight:
        raise ValueError('ambiguous model')
    staged = four or eight
    if extend and (offline or not eight or not screen_only or screening is None):
        raise ValueError('extension requires a previous 8B screening')
    if screen_only and (not staged or not rounds or (screening is not None and not extend)):
        raise ValueError('screen-only requires a new 4B or 8B search')
    if screening is not None and (offline or not staged or not rounds):
        raise ValueError('invalid screening input')
    source = read(screening/'campaign.json') if screening is not None else None
    work = EIGHT if eight else FOUR if four else LARGE
    grid = EIGHT_GRID if eight else FOUR_GRID if four else GRID
    native = EIGHT_BASE if eight else LARGE_BASE
    size = {'eight': True} if eight else {'four': True} if four else {}
    state = dict(version=5 if eight else 4 if four else 3, work=work, files=archive['files'] if offline else fingerprints(),
                 rounds=rounds, history=[], trials=[], accepted='base', complete=False)

    reused = set()
    prior = archive if offline else source
    proposals = prior['trials'] if prior is not None else []
    if source is not None:
        count = source['rounds']
        if (source['work'] != work or not source.get('finalist')
                or len(source['trials']) != count + 1 or len(source['history']) != count + 2):
            raise ValueError('screening incomplete or from another model')
        if extend:
            replay(screening)
            proposals = extension_trials(source)
        if len(proposals) != rounds + 1:
            raise ValueError('incorrect screening length')
        # Re-evaluate both ranks before allocating any worker. A controller update
        # can add this feature without changing training or metric definitions.
        for path in ('ascend/worker.py', 'ascend/task.py', 'ascend/optim.py', 'ascend/metrics.py',
                     'ascend/large_propose.py', 'ascend/evaluate.py', 'ascend/oracle.py',
                     'ascend/checks.py', 'ascend/env.sh', 'ascend/a5411.sh', 'experiment/contract.py'):
            if state['files'][path] != source['files'].get(path):
                raise ValueError('incompatible screening source: ' + path)
        state['screening_files'] = source['files']
        names = ['base', 'restart', 'repeat']
        if not extend and 'bridge' in source:
            names.append('bridge')
        for i, trial in enumerate(source['trials']):
            if not extend or trial.get('failure') != 'runtime_error':
                names.append(f'trial{i+1}')
        for name in names:
            reused.add(name)
            (folder/name).mkdir()
            for key in ['rank0.json', 'rank1.json', 'verified.json']:
                src = screening/name/key
                if src.is_file():
                    shutil.copyfile(src, folder/name/key)
    elif offline and 'screening_files' in archive:
        state['screening_files'] = archive['screening_files']

    def persist():
        if not offline:
            write(folder / 'campaign.json', state)

    def measure(name, recipe, seed, ref=None, save=False, resume=None):
        if offline or name in reused:
            result = evaluate(folder / name, recipe, seed, 0 if resume else WINDOWS, ref,
                              bool(resume), save, large=True, **size)
            if compact(result) != read(folder/name/'verified.json'):
                raise AssertionError(f'{name}: archived summary differs')
        else:
            if fingerprints() != state['files']:
                raise RuntimeError('source changed before measurement')
            result = launch(folder, name, recipe, seed, ref, save, resume, cache=cache, **size)
            if fingerprints() != state['files']:
                raise RuntimeError('source changed during measurement')
        return result

    persist()
    base = measure('base', native, SEED, save=True)
    measure('restart', native, SEED, base, resume='base')
    repeat = measure('repeat', native, SEED, base)
    gate = noise_threshold(base, repeat)
    state.update(threshold=gate, aa=delta(pooled(base), pooled(repeat)))
    print(f"A/A={state['aa']['score']:.5f} threshold={gate:.5f}", flush=True)
    if extend or (prior is not None and 'bridge' in prior):
        bridge = measure('bridge', native, SEED, base)
        state['bridge'] = delta(pooled(repeat), pooled(bridge))
        if abs(state['bridge']['score'] - 1) > gate - 1:
            raise ValueError('baseline drift between leases exceeds the screening threshold')
        if not extend and prior['bridge'] != state['bridge']:
            raise ValueError('inter-lease baseline differs on replay')
    history = state['history']
    history.append(dict(id='base', recipe=native, parent=None, score=1.,
                        feedback='passed', metrics=pooled(repeat)))
    persist()
    # For the staged models, first transfer the previous winner, then ask for new candidates.
    transfer = int(staged and rounds > 0)
    for i in range(rounds + transfer):
        name = f'trial{i+1}'
        logged = proposals[i] if prior is not None else None
        if i < transfer:
            p = dict(recipe=FOUR_WINNER if eight else INCUMBENT, parent='base', operation='Transfer',
                     source='perf-4b/trial3' if eight else 'perf-1p7b/trial2')
        else:
            p = logged['proposal'] if logged is not None else ask(history, work, secret, propose)
        recipe = p['recipe']
        if (recipe not in grid or recipe in [h['recipe'] for h in history]
                or p['parent'] not in [h['id'] for h in history if h['score'] is not None]):
            raise ValueError('invalid candidate or parent')
        trial = dict(id=name, proposal=p)
        state['trials'].append(trial)
        persist()
        metrics = score = None
        try:
            if logged is not None and logged.get('failure') == 'runtime_error':
                raise subprocess.CalledProcessError(1, name)
            obs = measure(name, recipe, SEED, base)
            metrics = pooled(obs)
            trial['result'] = delta(pooled(repeat), metrics)
            score = trial['result']['score']
            feedback = 'passed' if score > gate else 'below_noise'
        except ValueError as error:
            feedback = trial['failure'] = 'numeric_failure'
            trial['error'] = str(error)
        except subprocess.CalledProcessError:
            feedback = trial['failure'] = 'runtime_error'
        history.append(dict(id=name, recipe=recipe, parent=p['parent'], score=score,
                            feedback=feedback, metrics=metrics))
        print(f"{name}: {feedback} throughput ratio={score}", flush=True)
        persist()
    if rounds:
        eligible = [h for h in history[1:] if h['score'] is not None]
        if not eligible:
            raise RuntimeError('no valid candidate')
        best = max(eligible, key=lambda h: h['score'])
        state['finalist'] = best['id']
        if source is not None and not extend and any(source[k] != state[k] for k in
                                      ('history', 'trials', 'aa', 'threshold', 'finalist')):
            raise ValueError('screening decision differs on replay')
        if screen_only:
            state['screen_only'] = True
            if offline and state != archive:
                raise ValueError('archived screening differs')
            persist()
            return state
        persist()
        recipe = best['recipe']
        a1 = measure('confirm_a1', native, HOLDOUT)
        b1 = measure('confirm_b1', recipe, HOLDOUT, a1, save=True)
        b2 = measure('confirm_b2', recipe, HOLDOUT, a1)
        a2 = measure('confirm_a2', native, HOLDOUT, a1)
        measure('confirm_restart', recipe, HOLDOUT, b1, resume='confirm_b1')
        result = confirm(a1, b1, b2, a2, best['score'], gate)
        state['confirmation'] = result
        if result['passed']:
            state['accepted'] = best['id']
        print(f"ABBA={result['combined']['score']:.5f} accepted={state['accepted']}", flush=True)
    state['complete'] = True
    persist()
    if offline and archive != state:
        raise ValueError('archived performance decision or measurements do not match')
    return state


def replay(folder):
    archive = read(folder / 'campaign.json')
    return run(folder, archive['rounds'], archive=archive, four=archive['work'] == FOUR, eight=archive['work'] == EIGHT,
               screen_only=archive.get('screen_only', False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--model', choices=('1.7b', '4b', '8b'), default='1.7b')
    parser.add_argument('--initial-dir', type=Path)
    parser.add_argument('--rounds', type=int, choices=range(4), default=0)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument('--replay', action='store_true')
    stage.add_argument('--screen-only', action='store_true')
    stage.add_argument('--confirm-from', type=Path)
    stage.add_argument('--extend-from', type=Path)
    args = parser.parse_args()
    if args.replay:
        replay(args.folder)
        print('PASS')
        return
    if not os.environ.get('NPU_POOL_LEASE'):
        parser.error('start via bash ascend/run.sh perf')
    if args.confirm_from is not None:
        args.rounds = read(args.confirm_from/'campaign.json')['rounds']
        if args.rounds not in range(1, 7 if args.model == '8b' else 4) or args.model not in ('4b', '8b'):
            parser.error('a complete 4B or 8B screening is required')
    if args.extend_from is not None:
        if args.model != '8b' or args.rounds:
            parser.error('use --model 8b and omit --rounds when extending')
        args.rounds = len(extension_trials(read(args.extend_from/'campaign.json'))) - 1
        args.screen_only = True
    if args.screen_only and (args.model not in ('4b', '8b') or not args.rounds):
        parser.error('--screen-only requires --model 4b or 8b and --rounds 1..3')
    key = os.environ.pop('OPENMLE_LLM_API_KEY', '')
    if args.rounds and args.confirm_from is None and args.extend_from is None and not key:
        key = sys.stdin.readline().strip()
        if not key:
            parser.error('missing gateway key on stdin')
    os.environ['OMP_NUM_THREADS'] = '6'
    args.folder.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=args.folder) as temp:
        if args.initial_dir is not None:
            if args.model != '8b':
                parser.error('--initial-dir requires --model 8b')
            seeds = ([HOLDOUT] if args.confirm_from else [SEED] if args.screen_only or not args.rounds
                     else [SEED, HOLDOUT])
            for seed in seeds:
                initial = args.initial_dir / f'{seed}.pt'
                if not initial.is_file():
                    parser.error(f'missing CPU initialization {initial}')
                (Path(temp)/initial.name).symlink_to(initial.resolve())
        run(args.folder, args.rounds, secret=key, cache=Path(temp), four=args.model == '4b', eight=args.model == '8b',
            screen_only=args.screen_only, screening=args.confirm_from or args.extend_from,
            extend=args.extend_from is not None)


if __name__ == '__main__':
    main()
