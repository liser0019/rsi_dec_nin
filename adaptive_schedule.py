"""Screen-only search phase scheduling for the cold-start trial (no model proposals here)."""
import math

SETTINGS = dict(warm=['warm','diversify','explore'],stall=2,escape=2,refine=2,
                log_floor=.003,noise_multiplier=2)


def decide(rows, block, noise):
    """Replay only this calibration block. Use a fixed reference until a material gain."""
    sigma = noise['sigma_pair']
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError('invalid calibration')
    cfg = SETTINGS
    threshold = math.exp(max(cfg['log_floor'], cfg['noise_multiplier']*sigma))
    current = [r for r in rows if r['block']==block]
    reference, stalled = 1., 0
    reference_id = 'native'
    # First three decisions use the original warmup, then at least one refine.
    # A new card allocation starts with a fresh reference and two local probes.
    warm = [] if block else cfg['warm']
    phase, left = 'refine', cfg['refine'] if block else 1
    for i,row in enumerate(current):
        value = row['score'] if row['ok'] else None
        if value is not None and (not math.isfinite(value) or value<=0):
            raise ValueError('invalid score')
        improved = value is not None and value > reference * threshold
        if improved:
            reference, reference_id, stalled = value, row['id'], 0
        else:
            stalled += 1
        if i < len(warm):
            continue
        left = max(0,left-1)
        if phase=='escape' and (left==0 or improved):
            phase,left = 'refine',cfg['refine']
        elif phase=='refine' and left==0 and stalled>=cfg['stall']:
            phase,left = 'escape',cfg['escape']
    n = len(current)
    return dict(mode=warm[n] if n<len(warm) else phase, block=block, stalled=stalled,
                reference=reference_id,reference_score=reference,threshold=round(threshold,9),
                remaining=left if n>=len(warm) else len(warm)-n)
