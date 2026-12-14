@triton.jit
def _mt_adamw_kernel(p_ptrs, g_ptrs, m_ptrs, v_ptrs, base, sizes, clip_coef, lr, beta1, beta2, eps, weight_decay, step, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    t = tl.load(sizes + pid)
    b = tl.load(base + pid)
    offs = b + tl.arange(0, BLOCK)
    mask = offs < t
    p = tl.load(p_ptrs + pid).to(tl.pointer_type(tl.float32))
    g = tl.load(g_ptrs + pid).to(tl.pointer_type(tl.float32))
    m = tl.load(m_ptrs + pid).to(tl.pointer_type(tl.float32))
    v = tl.load(v_ptrs + pid).to(tl.pointer_type(tl.float32))
    gv = tl.load(g + offs, mask=mask, other=0.0).to(tl.float32) * clip_coef
    mv = tl.load(m + offs, mask=mask, other=0.0)
    vv = tl.load(v + offs, mask=mask, other=0.0)
    mv = beta1 * mv + (1.0 - beta1) * gv
    vv = beta2 * vv + (1.0 - beta2) * gv * gv
    bc1 = 1.0 - tl.extra.libdevice.pow(beta1, step)
    bc2 = 1.0 - tl.extra.libdevice.pow(beta2, step)
    mhat = mv / bc1
    vhat = vv / bc2
    pv = tl.load(p + offs, mask=mask, other=0.0)
    update = mhat / (tl.sqrt(vhat) + eps) + weight_decay * pv
    pv = pv - lr * update
    tl.store(m + offs, mv, mask=mask)
    tl.store(v + offs, vv, mask=mask)
    tl.store(p + offs, pv, mask=mask)

def clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef):
    import torch
    import triton
    dev = params[0].device
    sizes = [p.numel() for p in params]
    BLOCK = 2048
    counts = [(n + BLOCK - 1) // BLOCK for n in sizes]
    total_blocks = sum(counts)
    owner = torch.repeat_interleave(torch.arange(len(sizes), device=dev, dtype=torch.int32), torch.tensor(counts, device=dev, dtype=torch.int32))
    local_off = torch.arange(total_blocks, device=dev, dtype=torch.int32) - torch.repeat_interleave(torch.cumsum(torch.tensor([0] + counts[:-1], device=dev, dtype=torch.int32), dim=0), torch.tensor(counts, device=dev, dtype=torch.int32))
    base = local_off.to(torch.int64) * BLOCK
    sizes_t = torch.tensor(sizes, device=dev, dtype=torch.int32)[owner]
    p_ptrs = torch.tensor([p.data_ptr() for p in params], device=dev, dtype=torch.int64)[owner]
    g_ptrs = torch.tensor([g.data_ptr() for g in grads], device=dev, dtype=torch.int64)[owner]
    m_ptrs = torch.tensor([m.data_ptr() for m in exp_avg], device=dev, dtype=torch.int64)[owner]
    v_ptrs = torch.tensor([v.data_ptr() for v in exp_avg_sq], device=dev, dtype=torch.int64)[owner]
    _mt_adamw_kernel[total_blocks,](p_ptrs, g_ptrs, m_ptrs, v_ptrs, base, sizes_t, float(clip_coef), float(lr), float(beta1), float(beta2), float(eps), float(weight_decay), int(step), BLOCK=BLOCK)