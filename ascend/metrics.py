"""Whole-step training metrics for dense, causal BF16 Qwen3 on two Ascend NPUs.

FLOPs count the model's matrix products, including their backward passes. Time
also includes communication, uncounted pointwise work and the optimizer update.
"""

import math
from statistics import median


# Ascend 950 NPU architecture white paper, Table 3-1, 32-core 950DT.
# Use the BF16 Cube peak alone. Each visible 9582 has all 32 Cube cores.
BF16_CUBE_TFLOPS = 432


def _model_cost(work, nparams):
    """Check parameter coverage independently of the model's tied embedding."""
    if work.get('model') != 'Qwen3' or work.get('dtype') != 'bf16':
        raise ValueError('expected dense BF16 Qwen3')
    for key in ('layers', 'hidden_size', 'intermediate_size', 'heads', 'kv_heads',
                'vocab_size', 'seq', 'batch', 'world_size', 'steps'):
        if type(work.get(key)) is not int or work[key] < 1:
            raise ValueError(f'invalid {key}')
    d, tied = work.get('head_dim', 64), work.get('tied', False)
    if type(d) is not int or d < 1 or type(tied) is not bool:
        raise ValueError('invalid head_dim or tied')
    if work['heads'] % work['kv_heads'] or work['world_size'] != 2:
        raise ValueError('invalid GQA or world size')

    layers, hidden = work['layers'], work['hidden_size']
    q, kv = work['heads'] * d, work['kv_heads'] * d
    # Q, K, V, output, SwiGLU gate, up and down. No biases.
    per_layer = 2 * hidden * (q + kv) + 3 * hidden * work['intermediate_size']
    vocab_matrix = hidden * work['vocab_size']
    matrices = layers * per_layer + vocab_matrix
    # Two residual RMSNorms and Q/K norms per block, plus the final RMSNorm.
    norms = layers * (2 * hidden + 2 * d) + hidden
    expected = matrices + norms + (0 if tied else vocab_matrix)
    if type(nparams) is not int or nparams != expected:
        raise ValueError(f'Qwen3 parameter count mismatch: expected {expected}, got {nparams}')

    # FMA counts as 2 FLOPs. Each projection requires one forward and two
    # backward GEMMs. The output projection is counted once even when tied.
    linear = 6 * matrices
    # QK^T and PV each use S(S+1)/2 causal pairs for a sequence of length S.
    attention = 6 * layers * q * (work['seq'] + 1)
    return linear, attention


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def summarize(work, times, nparams, device, cube_cores):
    """Derive MFU and global throughput from the median steady window latency.

    Each entry in times is one global window already reduced across the ranks.
    P50 and P95 use nearest ranks of the pooled steady step samples. Historical
    runs with just window means have no step percentiles.
    """
    if device != 'Ascend950DT_9582' or type(cube_cores) is not int or cube_cores != 32:
        raise ValueError(f'unknown BF16 peak for {device} with {cube_cores} Cube cores')
    linear, attention = _model_cost(work, nparams)
    if type(work.get('warmup')) is not int or not 0 <= work['warmup'] < work['steps']:
        raise ValueError('invalid warmup')
    if not isinstance(times, (list, tuple)) or not times:
        raise ValueError('missing timing windows')
    count = work['steps'] - work['warmup']
    samples = []
    for row in times:
        if not isinstance(row, dict) or not all(_positive(row.get(k)) for k in
                                                ('steady_ms', 'e2e_ms', 'peak_gib')):
            raise ValueError('invalid timing window')
        if 'step_ms' in row:
            steps = row['step_ms']
            if (not isinstance(steps, (list, tuple)) or len(steps) != count
                    or not all(map(_positive, steps))):
                raise ValueError('invalid steady step samples')
            samples.extend(steps)
    if samples and len(samples) != count * len(times):
        raise ValueError('missing step samples in some windows')
    samples.sort()

    def percentile(percent):
        return samples[(percent * len(samples) + 99) // 100 - 1] if samples else None

    step_ms = median(row['steady_ms'] for row in times)
    global_tokens = work['world_size'] * work['batch'] * work['seq']
    tokens_s = global_tokens * 1000 / step_ms
    per_device = tokens_s / work['world_size']
    achieved = (linear + attention) * per_device / 1e12
    return dict(mfu_pct=100 * achieved / BF16_CUBE_TFLOPS,
                step_ms=step_ms, p50_ms=percentile(50), p95_ms=percentile(95),
                step_samples=len(samples), e2e_ms=median(row['e2e_ms'] for row in times),
                tokens_s=tokens_s, tokens_s_per_device=per_device, global_tokens=global_tokens,
                linear_flops_per_token=linear, attention_flops_per_token=attention,
                flops_per_token=linear + attention, flops_per_step=global_tokens * (linear + attention),
                peak_tflops_per_device=BF16_CUBE_TFLOPS, achieved_tflops_per_device=achieved,
                peak_gib=max(row['peak_gib'] for row in times))
