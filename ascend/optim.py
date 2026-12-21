"""Keep DCP-compatible master states, bypass DTensor dispatch for local AdamW math."""


def _packed(group, optimizer_state, adamw, kwargs):
    """Batch the many RMSNorm vectors without changing AdamW's scalar arithmetic."""
    import torch
    params = group['params']
    states = [optimizer_state.get(p) for p in params]
    if not params or any(p.grad is None for p in params) or any(
            not s or not {'step', 'exp_avg', 'exp_avg_sq'} <= s.keys() for s in states):
        raise RuntimeError('Packed AdamW requires every gradient and initialized state')
    steps = [s['step'] for s in states]
    # Non-capturable, non-fused AdamW stores scalar steps on the CPU. Never
    # synchronize hundreds of device scalars or merge divergent bias corrections.
    if any(not isinstance(t, torch.Tensor) or t.device.type != 'cpu' or t.ndim != 0 for t in steps):
        raise RuntimeError('Packed AdamW requires CPU scalar steps')
    count = steps[0].item()
    if not 1 <= count < float('inf') or count != int(count) or any(t.item() != count for t in steps):
        raise RuntimeError('Packed AdamW requires identical positive steps')
    matrices, vectors = [], []
    for p, state in zip(params, states):
        row = (p.to_local(), p.grad.to_local(), state['exp_avg'].to_local(),
               state['exp_avg_sq'].to_local(), state['step'])
        (vectors if p.ndim == 1 else matrices).append(row)
    if vectors:
        weights, grads, first, second, counters = zip(*vectors)
        bucket = [torch.cat(xs) for xs in (weights, grads, first, second)]
        matrices.append((*bucket, counters[0]))
    ps, gs, ms, vs, ts = map(list, zip(*matrices))
    adamw(ps, gs, ms, vs, [], ts, **kwargs)
    if vectors:
        # Copy back into the original storage used by FSDP and DCP. Device-to-
        # device copies stay on the current stream without a foreach-copy kernel.
        sizes = [p.numel() for p in weights]
        for dest, flat in ((weights, bucket[0]), (first, bucket[2]), (second, bucket[3])):
            for tensor, part in zip(dest, flat.split(sizes)):
                tensor.copy_(part, non_blocking=True)
        for t in counters[1:]:
            t.copy_(counters[0])


def step(opt, implementation):
    if implementation == 'dtensor' or not opt.state:
        # The first step materializes standard DTensor states, even for the fast paths.
        opt.step()
        return

    import torch
    from torch.optim.adamw import adamw
    with torch.no_grad():
        for group in opt.param_groups:
            kwargs = dict(foreach=implementation == 'foreach', capturable=False, differentiable=False,
                          fused=False, amsgrad=False, beta1=group['betas'][0], beta2=group['betas'][1],
                          lr=group['lr'], weight_decay=group['weight_decay'], eps=group['eps'], maximize=False)
            if implementation == 'packed':
                _packed(group, opt.state, adamw, kwargs)
                continue
            ps = [p for p in group['params'] if p.grad is not None]
            states = [opt.state[p] for p in ps]
            if not ps or any(not s for s in states):
                raise RuntimeError('AdamW state absent')
            adamw([p.to_local() for p in ps], [p.grad.to_local() for p in ps],
                  [s['exp_avg'].to_local() for s in states],
                  [s['exp_avg_sq'].to_local() for s in states], [], [s['step'] for s in states], **kwargs)
