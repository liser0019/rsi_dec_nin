"""Recompute the campaign decision from both ranks' JSON files, with no accelerators or API calls."""

import argparse
from pathlib import Path

from ascend.campaign import HOLDOUT, SEED, WINDOWS, compact, threshold
from ascend.evaluate import evaluate, paired
from ascend.task import BASE, WORK
from evolve import read, scores


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay(folder):
    state = read(folder / "campaign.json")
    require(state["complete"] and state["work"] == WORK, 'incomplete campaign or workload mismatch')
    require(len(state["trials"]) == state["rounds"] == len(state["history"]) - 1, 'round count mismatch')

    legacy = state.get('version', 1) == 1

    def run(name, recipe, seed=SEED, ref=None, restart=False, oracle=False):
        path = folder / name
        s = evaluate(path, recipe, seed, 0 if restart else WINDOWS, ref, restart, oracle, legacy=legacy)
        require(compact(s) == read(path / "verified.json"), f'{name}: result differs')
        return s

    base = run('base', BASE, oracle=True)
    run('restart', BASE, ref=base, restart=True)
    repeat = run('repeat', BASE, ref=base)
    aa = paired(base, repeat)
    gate = threshold(aa)
    require(state["aa"] == aa and state["threshold"] == gate, 'A/A differs')
    require(state['history'][0] == dict(id='base', recipe=BASE, parent=None, score=1.,
                                        feedback='passed'), 'wrong baseline')
    seen, parents, passing = [BASE], {'base'}, []
    for index, trial in enumerate(state['trials'], 1):
        entry, p = state["history"][index], trial["proposal"]
        require(entry["id"] == trial["id"] == f'trial{index}' and entry['parent'] == p['parent']
                and p['parent'] in parents and p['recipe'] == entry['recipe']
                and entry['recipe'] not in seen, 'invalid search tree')
        seen.append(entry['recipe'])
        if entry['score'] is None:
            require(entry['feedback'] in ('runtime_error', 'numeric_failure'), 'invalid rejected trial')
            continue
        observed = run(entry['id'], entry['recipe'], ref=base)
        result = paired(repeat, observed)
        require(result == trial['result'] and entry['score'] == result['score'], 'score differs')
        require(entry['feedback'] == ('passed' if entry['score'] > gate else 'below_noise'),
                'incorrect search feedback')
        parents.add(entry['id'])
        passing.append(entry)
    accepted = 'base'
    if state['rounds']:
        require(passing, 'no candidate completed')
        winner = max(passing, key=lambda row: row['score'])
        require(winner['id'] == state['finalist'], 'unexpected finalist')
        recipe = winner['recipe']
        a = run('confirm_a1', BASE, HOLDOUT)
        b = run('confirm_b1', recipe, HOLDOUT, a, oracle=True)
        b2 = run('confirm_b2', recipe, HOLDOUT, a)
        a2 = run('confirm_a2', BASE, HOLDOUT, a)
        run('confirm_restart', recipe, HOLDOUT, b, restart=True)
        ab, ba = paired(a, b), paired(a2, b2)
        result = scores(ab['pairs'] + ba['pairs'])
        require(state['confirmation'] == dict(ab=ab, ba=ba, **result), 'confirmation differs')
        if min(winner['score'], result['score'], float('inf') if legacy else result['steady']) > gate and min(ab['score'], ba['score']) > 1:
            accepted = winner['id']
    require(accepted == state['accepted'], 'promotion differs')
    return dict(accepted=accepted, tokens_s=base['tokens_s'], threshold=gate,
                scored_candidates=len(passing), dense_parameters=base['info']['nparams'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    print('PASS', replay(args.folder))
