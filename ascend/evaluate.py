"""Replay two rank files offline, including the full-state digests and timing boundaries."""
import math
import statistics
import re

from ascend import checks
from ascend.task import AUDIT, SPLIT, WORK, LARGE, FOUR, EIGHT, STAGES, validate_eight, validate_recipe, validate_large
from ascend.metrics import summarize
from evolve import read, scores


def evaluate(path, recipe, seed, windows, reference=None, restart=False, oracle=False, *, legacy=False,
             large=False, four=False, eight=False):
    if (four or eight) and not large or (four and eight):
        raise ValueError('invalid large model size')
    work = EIGHT if eight else FOUR if four else LARGE if large else WORK
    validate = validate_eight if eight else validate_large if large else validate_recipe
    ranks = [read(path / f'rank{i}.json') for i in (0, 1)]
    for i, rank in enumerate(ranks):
        if (rank["rank"] != i or rank["recipe"] != validate(recipe)
                or rank['work'] != dict(work, seed=seed) or rank['shard_size'] * 2 != rank['nparams']
                or rank['resume_step'] != (SPLIT if restart else 0)
                or len(rank['times']) != windows or len(rank['audit']) != AUDIT-rank['resume_step']
                or any(r['rank'] != i for r in rank['audit'])):
            raise ValueError(f'invalid rank {i} or workload')
    info = {k: ranks[0][k] for k in ('nparams', 'shard_size', 'device', 'torch')}
    measured = large or 'cube_cores' in ranks[0]
    if measured:
        info.update({k: ranks[0][k] for k in ('cube_cores', 'memory_bytes')})
    if any(ranks[1][k] != v for k, v in info.items()) or ranks[0]['times'] != ranks[1]['times']:
        raise ValueError('ranks disagree on hardware, sharding, or reduced measurements')
    actual = [r for rank in ranks for r in rank['audit']]
    if restart:
        actual += [r for r in reference['rows'] if r['step'] <= SPLIT]
    tokens = work['batch'] * work['seq']
    audit = checks.validate(actual, steps=AUDIT, tokens=tokens)
    hashes = [r['audit_state_sha256'] for r in ranks]
    if any(not re.fullmatch('[a-f0-9]{64}', h) for h in hashes):
        raise ValueError('invalid state digest')
    if oracle:
        results = [r['oracle'] for r in ranks]
        for i, item in enumerate(results):
            if not (item and item['rank'] == i and item['shard_size'] == info['shard_size']
                    and item['nparams'] == info['nparams'] and item['tensors'] > 0
                    and 0 <= item['loss_abs'] <= 1e-6 and 0 <= item['max_abs'] <= 1e-6
                    and 0 <= item['relative_l2'] <= 1e-5):
                raise ValueError('missing or failed dense reference')
        norm = math.hypot(*(item['reference_l2'] for item in results))
        observed = next(row['grad_norm'] for row in actual if row['step'] == 1)
        if not math.isclose(norm, observed, rel_tol=1e-5):
            raise ValueError(f'dense norm {norm} != FSDP norm {observed}')
        audit['dense'] = results
        audit['dense_global_norm'] = norm
    if reference:
        audit['comparison'] = checks.compare(reference['rows'], actual)
        if hashes != reference['hashes'] or info != reference['info']:
            raise ValueError('state digest or hardware mismatch')
    times = ranks[0]['times']
    for i, record in enumerate(times):
        if any(not math.isfinite(record[k]) or record[k] <= 0
               for k in ('loss', 'norm', 'peak_gib', 'steady_ms', 'e2e_ms')):
            raise ValueError('nonfinite or invalid measurement')
        if reference and any(record[k] != reference['times'][i][k] for k in ('loss', 'norm')):
            raise ValueError(f'training diverged in window {i}')
    summary = dict(info=info, recipe=recipe, seed=seed, audit=audit, hashes=hashes, rows=actual, times=times)
    if eight:
        # Both ranks record the same three audit positions without sharing measurements.
        for rank in ranks:
            samples = rank.get('profile')
            if (not isinstance(samples, list) or len(samples) != AUDIT - SPLIT
                    or any(not isinstance(row, dict) or set(row) != set(STAGES)
                           or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0
                                  for v in row.values()) for row in samples)):
                raise ValueError('invalid 8B audit profile')
        summary['stage_ms'] = {k: statistics.median(
            max(r['profile'][i][k] for r in ranks) for i in range(AUDIT-SPLIT)) for k in STAGES}
    if not legacy:
        final = [r.get('final_state_sha256', '') for r in ranks]
        if (any(not re.fullmatch('[a-f0-9]{64}', h) for h in final)
                or (reference and not restart and final != reference['final_hashes'])
                or (restart and final != hashes)):
            raise ValueError('end-of-run state digest missing or different')
        summary['final_hashes'] = final
    if times:
        ms = statistics.median(r['steady_ms'] for r in times)
        summary.update(steady_ms=ms, tokens_s=tokens*2*1000/ms,
                       peak_gib=max(r['peak_gib'] for r in times))
        if measured:
            summary['metrics'] = summarize(work, times, info['nparams'], info['device'], info['cube_cores'])
            if not summary['metrics']['step_samples']:
                raise ValueError('missing steady-step latency samples')
    return summary


def paired(base, candidate):
    if len(base['times']) != len(candidate['times']) or not base['times']:
        raise ValueError('unequal or empty timing windows')
    pairs = [dict(steady=a['steady_ms']/b['steady_ms'], e2e=a['e2e_ms']/b['e2e_ms'])
             for a, b in zip(base['times'], candidate['times'])]
    return dict(pairs=pairs, **scores(pairs))
