"""Pure, deterministic modelling on screening evidence only (standard library)."""
import math
import re
from statistics import median, mean
from evo8_plan import ANCHOR, targets
from infra8.patch import compile_body


def family(p):
    """Same operator, optimizer and communication mechanism, ignoring prefetch variants."""
    return (p['sum'], p['retain'], p['opt'], p['chunks'], p['rms'],
            compile_body(p['mlp']) if 'mlp' in p else ())


def signature(p):
    return (family(p), tuple((tuple(f), tuple(b), shard)
                             for f,b,shard in (targets(p,i) for i in range(36))))


def failure(reason, program, rows):
    """Only feed structured facts to the model, never arbitrary stderr or server paths."""
    result = dict(kind='numeric_failure')
    m = re.search(r'rank=(\d+) step=(\d+): (loss|grad_norm) differs by ([0-9.+eE-]+)', reason)
    if m:
        rank, step, field, diff = m.groups()
        result.update(rank=int(rank), step=int(step), field=field, abs_error=float(diff),
                      before_first_update=(int(step)==1 and field=='loss'))
    else:
        result['field'] = next((k for k in ('AdamW','end-of-run state','training diverged','state digest')
                                if k in reason), 'other')
    keys = ['sum','retain','opt','chunks','rms','mlp']
    def changes(q):
        out = [k for k in keys if program.get(k)!=q.get(k)]
        if signature(q)[1] != signature(program)[1]:
            out.append('schedule')
        return out
    matches = [(changes(r['program']),r['id']) for r in rows if r['score'] is not None]
    if matches:
        diff, name = min(matches,key=lambda item:len(item[0]))
        result.update(nearest_passing=name, changed=diff)
    return result


def calibration(*runs):
    """Log ratios, repeated references plus within-window halves. Do not pool unrelated devices."""
    if len(runs)<2:
        raise ValueError('two or more reference runs required')
    paired, halves, floor = [], [], []
    for run in runs:
        for w in run['times']:
            x = w['step_ms']
            if len(x)!=8 or any(not math.isfinite(v) or v<=0 for v in x):
                raise ValueError('invalid reference samples')
            halves.append(.5*math.log(mean(x[:4])/mean(x[4:])))
            floor.append(math.sqrt(2/len(x))*1.4826*median(abs(v-median(x)) for v in x)/median(x))
    for before,after in zip(runs,runs[1:]):
        paired.extend(math.log(x['steady_ms']/y['steady_ms'])
                      for x,y in zip(before['times'],after['times'],strict=True))
    def rms(a):
        return math.sqrt(mean(x*x for x in a))
    sigma = max(rms(paired),rms(halves),median(floor))
    return dict(sigma_pair=round(sigma,9), paired_ms_log_rms=round(rms(paired),9),
                split_log_rms=round(rms(halves),9), white_floor=round(median(floor),9),
                promotion_ratio=round(math.exp(2*sigma),9),
                escape_ratio=round(math.exp(max(.02,2*sigma)),9))


def effects(rows):
    """Strict, single-mechanism contrasts only. Descriptive, never promoted from this table."""
    effects = []
    for i,left in enumerate(rows):
        if left['score'] is None:
            continue
        for right in rows[i+1:]:
            if right['score'] is None:
                continue
            a,b = (signature(r['program']) for r in (left,right))
            fields = [k for k,u,v in zip(('sum','retain','opt','chunks','rms','mlp'),
                                         a[0],b[0],strict=True) if u!=v]
            if a[1]!=b[1]:
                fields.append('schedule')
            if len(fields)==1:
                effects.append(dict(change=fields[0], before=left['id'],after=right['id'],
                                    gain_pct=round(100*(right['score']/left['score']-1),4)))
    return effects


def features(p, anchor=ANCHOR):
    # Distinguish actual target lists, including edge clipping and generated expressions.
    sched = signature(p)[1]
    keys = [f"{k}={p[k]}" for k in ('opt','chunks','retain','sum','rms') if p[k]!=anchor[k]]
    if 'mlp' in p:
        keys.extend('patch:'+k for k in compile_body(p['mlp']) if k in ('gate_up','swiglu'))
        keys.append('mlp:'+','.join(compile_body(p['mlp'])))
    for k in range(2):
        for start in (0,12,24):
            v = sum(len(t[k]) for t in sched[start:start+12])
            keys.append(f'{k}.{start}.{v}')
    if p['sum']:
        keys.append('sum:'+p['opt'])
    return set(keys)


class Posterior:
    """Bayesian linear model. Rank-one Gaussian updates on differences vs anchor."""
    def __init__(self, rows, candidates, sigma, *, anchor=ANCHOR):
        train = [r for r in rows if r['score'] is not None]
        ref = features(anchor, anchor)
        all_x = [features(r['program'], anchor) for r in train] + [features(p, anchor) for p in candidates]
        cols = sorted(set.union(ref,*all_x))
        def vector(x):
            return [int(c in x)-int(c in ref) for c in cols]
        # Conservative 1% prior s.d. per indicator; reserve residual for unmodelled interactions.
        n = len(cols)
        mu = [0.]*n
        cov = [[.01**2*int(i==j) for i in range(n)] for j in range(n)]
        def dot(a,b):
            return sum(x*y for x,y in zip(a,b,strict=True))
        def predict(x):
            v = vector(x)
            u = [dot(row,v) for row in cov]
            return dot(v,mu), max(0.,dot(v,u)), u
        for row,x in zip(train,all_x):
            y,var,u = predict(x)
            scale = 1/(var+max(.003,sigma)**2)
            residual = math.log(row['score'])-y
            for i in range(n):
                mu[i] += u[i]*residual*scale
                for j in range(n):
                    cov[i][j] -= scale*u[i]*u[j]
        self.predictions = []
        for x in all_x[len(train):]:
            y,var,_ = predict(x)
            self.predictions.append(dict(log_gain=round(y,8), uncertainty=round(math.sqrt(var),8)))


def mode(rows, calibration):
    """Three distinct mechanism starts. Escape after two consecutive insufficient improvements."""
    trials = rows[2:]
    if len(trials)<3:
        return ('warm','diversify','explore')[len(trials)]
    best, stalled = 1., 0
    for r in trials:
        score = r['score'] or 0.
        stalled = 0 if score>best*calibration['escape_ratio'] else stalled+1
        best = max(best,score)
    return 'escape' if stalled>=2 else 'refine'


def diagnose(rows, noise):
    valid = [r for r in rows if r['score'] is not None]
    best = max(valid,key=lambda r:r['score'])
    stage = best['metrics']['stage_ms']
    return dict(best=best['id'], valid_trials=len(valid)-2,
                next_mode=mode(rows,noise), phases_ms={k:round(v,2) for k,v in stage.items()},
                largest_phase=max(stage,key=stage.get),
                distinct_peak_gib=sorted({round(r['metrics']['peak_gib'],3) for r in valid}),
                independent_operator_families=len({family(r['program']) for r in valid[2:]}))


def oom_from_log(log):
    """Report the allocation request, not a guessed amount by which capacity was exceeded."""
    match = re.search(r'(?:NPU out of memory|OutOfMemoryError:[^\n]*NPU)[^\n]*',log,re.I)
    if not match:
        return None
    result = dict(kind='npu_oom')
    req = re.search(r'(?:tried to allocate|allocat(?:ing|ion of))\s+([0-9.]+)\s*(GiB|MiB|KiB)',match[0],re.I)
    if req:
        scale = {'gib':1, 'mib':1024, 'kib':1024**2}[req[2].lower()]
        result['requested_gib']=round(float(req[1])/scale,6)
    return result
