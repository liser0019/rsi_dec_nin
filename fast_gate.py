"""Reject-only prefix check. No score or timing windows for a stopped trajectory."""
from ascend import checks
from ascend.task import EIGHT, SPLIT
from evolve import read, write


def prefix(ref):
    return [r for r in ref['rows'] if r['step'] <= SPLIT]


def decision(folder, program, seed, reference):
    actual = []
    for rank in (0,1):
        item = read(folder/f'prefix{rank}.json')
        if (item['rank'] != rank or item['program'] != program or item['seed'] != seed
                or len(item['audit']) != SPLIT or any(r['rank'] != rank for r in item['audit'])):
            raise ValueError('incompatible audit prefix')
        actual.extend(item['audit'])
    checks.validate(reference,steps=SPLIT,tokens=EIGHT['batch']*EIGHT['seq'])
    def layout(rows):
        return sorted((r['rank'],r['step'],r['batch_hash'],sorted(s['name'] for s in r['samples']))
                      for r in rows)
    if layout(actual)!=layout(reference):
        raise ValueError('unexpected batches or sampled coordinates')
    try:
        diff = checks.compare(reference,actual)
    except ValueError as exc:
        if not any(k in str(exc) for k in ('differs by','AdamW ')):
            raise
        return dict(stop=True,steps=SPLIT,reason=str(exc))
    return dict(stop=False,steps=SPLIT,diff=diff)


def stop(args, rank, program, audit, dist):
    write(args.out/f'prefix{rank}.json',dict(rank=rank,program=program,seed=args.seed,audit=audit))
    dist.barrier()
    path = args.out/'verdict.json'
    if rank==0:
        write(path,decision(args.out,program,args.seed,args.prefix))
    dist.barrier()
    return read(path)['stop']
