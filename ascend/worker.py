"""Trusted FSDPTurbo worker. Run only via torchrun inside a two-card lease."""
import argparse
import faulthandler
import hashlib
import os
import sys
import time
from pathlib import Path

from ascend.task import AUDIT, SPLIT, WORK, LARGE, FOUR, EIGHT, STAGES, fsdp_units, validate_recipe, validate_large, validate_eight
from ascend.optim import step as optimizer_step
from evolve import write


def local(tensor):
    return tensor.detach().to_local().flatten()


def state_hash(model, opt):
    digest = hashlib.sha256()
    for name, p in model.named_parameters():
        state = opt.state[p]
        digest.update(name.encode())
        for t in (p, state['exp_avg'], state['exp_avg_sq']):
            digest.update(memoryview(local(t).contiguous().cpu().numpy()))
        digest.update(str(int(state['step'].item())).encode())
    return digest.hexdigest()


def coordinates(model):
    for name, p in model.named_parameters():
        if name.endswith(('layers.0.self_attn.q_proj.weight', 'layers.3.self_attn.v_proj.weight',
                          'layers.5.mlp.up_proj.weight', 'layers.7.mlp.down_proj.weight',
                          'layers.7.post_attention_layernorm.weight',
                          'embed_tokens.weight' if model.model.config.tie_word_embeddings else 'lm_head.weight')):
            size = local(p).numel()
            yield name, p, (0, size // 3, size - 1)


def observe(points, opt, before):
    records = {}
    for name, p, offsets in points:
        state = opt.state.get(p)
        for i in offsets:
            row = {"before" if before else "after": local(p)[i].item()}
            for k, field in (('m', 'exp_avg'), ('v', 'exp_avg_sq')):
                row[k + ('0' if before else '')] = local(state[field])[i].item() if state else 0.
            if before:
                row['grad'] = local(p.grad)[i].item()
            else:
                row['opt_step'] = int(state['step'].item())
            records[f'{name}[{i}]'] = row
    return records


def model_config(w, large):
    from transformers import Qwen3Config
    extra = (dict(rope_theta=1_000_000., rms_norm_eps=1e-6, bos_token_id=151643,
                  eos_token_id=151645, max_position_embeddings=40960) if large else
             dict(bos_token_id=1, eos_token_id=2, max_position_embeddings=w['seq']))
    return Qwen3Config(num_hidden_layers=w['layers'], hidden_size=w['hidden_size'],
                         intermediate_size=w['intermediate_size'], vocab_size=w['vocab_size'],
                         num_attention_heads=w['heads'], num_key_value_heads=w['kv_heads'],
                         head_dim=w.get('head_dim', 64), use_cache=False,
                         tie_word_embeddings=w.get('tied', False), attention_dropout=0.,
                         attn_implementation=w.get('attention', 'eager'),
                         pad_token_id=0, **extra)


def train(args, device, rank):
    import torch
    import torch.distributed as dist
    from transformers import Qwen3ForCausalLM
    from fsdp_turbo.fsdp_turbo import FSDPTurbo
    from fsdp_turbo.fsdp_turbo_config import FSDPTurboConfig, DistributedConfig, FSDPPlanConfig
    from fsdp_turbo.utils.random import set_seed

    if (args.four or args.eight) and not args.large:
        raise ValueError('model size requires --large')
    if not args.eight and (args.split_head or args.partial):
        raise ValueError('head and partial options require 8B')
    work = EIGHT if args.eight else FOUR if args.four else LARGE if args.large else WORK
    w = dict(work, seed=args.seed)
    set_seed(args.seed, set_deterministic=True)
    recipe = validate_recipe(dict(forward=args.forward, backward=args.backward))
    if args.large:
        recipe = validate_large(dict(recipe, optimizer=args.optimizer, keep=args.keep))
    elif args.keep or args.optimizer != 'dtensor':
        raise ValueError('Use --large for alternate sharding or optimizer settings')
    if args.eight:
        recipe = validate_eight(dict(recipe, split_head=args.split_head, partial=args.partial))
    config = model_config(w, args.large)
    # Cache only a campaign's CPU initialization, never a trained candidate.
    if args.initial is not None and args.initial.exists():
        from transformers.initialization import no_init_weights
        with no_init_weights():
            network = Qwen3ForCausalLM(config)
        initial = torch.load(args.initial, weights_only=True, mmap=True, map_location='cpu')
        if initial['work'] != w:
            raise ValueError('initialization cache does not match the workload')
        network.load_state_dict(initial['weights'], strict=True, assign=True)
        del initial
    else:
        network = Qwen3ForCausalLM(config)
        if args.initial is not None:
            if rank == 0:
                torch.save(dict(work=w, weights=network.state_dict()), args.initial.with_suffix('.tmp'))
                args.initial.with_suffix('.tmp').replace(args.initial)
            dist.barrier()
    network = network.train().to(device)
    if w.get('tied'):
        network.lm_head.weight = network.model.embed_tokens.weight
    nparams = sum(p.numel() for p in network.parameters())
    plan = FSDPPlanConfig(apply_modules=fsdp_units(recipe, work), param_dtype='bf16', reduce_dtype='fp32',
                          num_to_forward_prefetch=args.forward, num_to_backward_prefetch=args.backward,
                          fsdp_implementation='native')
    cfg = FSDPTurboConfig(distributed=DistributedConfig(fully_shard_parallel_size=2, fsdp_plan=plan))
    print(f'rank {rank}: sharding {nparams} parameters', flush=True)
    model = FSDPTurbo(cfg, network)
    print(f'rank {rank}: sharding complete', flush=True)
    shard_size = sum(local(p).numel() for p in model.parameters())
    if shard_size * 2 != nparams or any(p.dtype != torch.float32 for p in model.parameters()):
        raise RuntimeError('Expected FP32 master parameters fully sharded across 2 ranks')
    def run(one, **kw):
        trajectory(one, device, rank, w, model, config, nparams, shard_size, recipe, **kw)

    if args.program_queue:
        if not args.eight or args.oracle and not args.save:
            raise ValueError("invalid evolution task")
        from evo8_plan import series
        series(args, model, rank, run)
    else:
        run(args)


def trajectory(args, device, rank, w, model, config, nparams, shard_size, recipe,
               *, program=None, optimizer_step=optimizer_step, state_hash=state_hash):
    import torch
    import torch.distributed as dist
    from fsdp_turbo.fsdp_turbo_config import DataConfig
    from fsdp_turbo.training.checkpoint import Checkpointer, dataset_fingerprint
    from fsdp_turbo.training.clip_grads import clip_grad_norm

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(.9, .95), eps=1e-8,
                            weight_decay=.1, foreach=False, fused=False)
    points = list(coordinates(model))
    if len(points) != 6:
        raise RuntimeError('Unexpected Qwen3 parameter layout')
    data_cfg = DataConfig(dataset_path=f"fixed-v1/{args.seed}/{w['seq']}/{w['vocab_size']}/2",
                          batch_size=w['batch'])
    ckpt = Checkpointer(str(args.out / 'dcp'))
    start = 0
    if args.resume:
        saved = ckpt.load(str(args.resume), model, opt, None, strict=True)
        start = saved['global_step']
        if (start != SPLIT or saved['consumed_samples'] != start * w['batch']
                or saved['dataset_fingerprint'] != dataset_fingerprint(data_cfg)):
            raise ValueError('Incompatible checkpoint or data cursor')
    # Step-addressable global data stream. The two ranks get disjoint rows.
    length = AUDIT + args.windows * w['steps']
    data = torch.randint(3, w['vocab_size'], (length, 2, w['batch'], w['seq'] + 1),
                         generator=torch.Generator().manual_seed(args.seed + 1))
    batches = data[:, rank].contiguous().to(device)

    oracle = {}
    profile = []
    if args.eight:
        torch.npu.empty_cache()

    def update(step, audit):
        ids = batches[step-1]
        x, y = ids[:, :-1].contiguous(), ids[:, 1:].contiguous()
        # Sample only the audit. Synchronization here must not enter the timed windows.
        sample = args.eight and audit and step > SPLIT
        if sample:
            def mark():
                torch.accelerator.synchronize()
                return time.perf_counter()
            begin = mark()
        logits = model(input_ids=x).logits
        if logits.dtype != torch.bfloat16:
            raise RuntimeError(f"Unexpected logits dtype {logits.dtype}")
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
        if sample:
            fw = mark()
        loss.backward()
        if sample:
            bw = mark()
        del logits
        if args.oracle and step == 1:
            from ascend.oracle import verify
            oracle.update(verify(config, model, x, y, loss, args.seed))
            if args.eight:
                torch.npu.empty_cache()
            print(f"rank {rank}: dense reference {oracle}", flush=True)
        if audit:
            before = observe(points, opt, True)
        if sample:
            start_clip = mark()
        norm = clip_grad_norm(model, 1.)
        if sample:
            clipped = mark()
        optimizer_step(opt, args.optimizer)
        opt.zero_grad(set_to_none=True)
        model.on_step_end()
        if sample:
            durations = (fw-begin, bw-fw, clipped-start_clip, mark()-clipped)
            profile.append(dict(zip(STAGES, [t*1000 for t in durations], strict=True)))
        if not audit:
            return loss.detach(), norm
        after = observe(points, opt, False)
        avg = loss.detach().clone()
        dist.all_reduce(avg)
        digest = hashlib.sha256(x.cpu().numpy().tobytes() + y.cpu().numpy().tobytes())
        return dict(rank=rank, step=step, batch_hash=digest.hexdigest(), tokens=y.numel(),
                    loss=avg.item()/2, grad_norm=norm,
                    samples=[dict(name=k, **before[k], **after[k]) for k in before])

    audit = []
    for step in range(start+1, AUDIT+1):
        row = update(step, True)
        audit.append(row)
        if rank == 0:
            print(f"audit {step} loss={row['loss']:.7f} norm={row['grad_norm']:.7f}", flush=True)
        if step == SPLIT and getattr(args, 'prefix', None) is not None:
            from fast_gate import stop
            if stop(args, rank, program, audit, dist):
                return
        if step == SPLIT and args.save:
            dist.barrier()
            ckpt.save(model, opt, None, step, data_cfg=data_cfg, consumed_samples=step*w['batch'])
            dist.barrier()
    digest = state_hash(model, opt)
    times = []
    for window in range(args.windows):
        torch.accelerator.synchronize()
        dist.barrier()
        torch.accelerator.reset_peak_memory_stats()
        samples = []
        begin = time.perf_counter()
        for j in range(w['steps']):
            if j == w['warmup']:
                torch.accelerator.synchronize()
                mid = previous = time.perf_counter()
            loss, norm = update(AUDIT + window*w['steps'] + j + 1, False)
            if j >= w['warmup']:
                torch.accelerator.synchronize()
                stop = time.perf_counter()
                samples.append((stop - previous)*1000)
                previous = stop
        torch.accelerator.synchronize()
        end = time.perf_counter()
        stats = torch.tensor([(end-mid)*1000 / (w['steps']-w['warmup']),
                              (end-begin)*1000/w['steps'], torch.accelerator.max_memory_allocated()/2**30, *samples],
                             device=device, dtype=torch.float32)
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        steady, e2e, peak, *samples = stats.tolist()
        dist.all_reduce(loss)
        times.append(dict(steady_ms=steady, e2e_ms=e2e, peak_gib=peak, loss=loss.item()/2, norm=norm))
        times[-1]['step_ms'] = samples
        if rank == 0:
            print(f'window {window} steady={steady:.3f}ms all={e2e:.3f}ms peak={peak:.2f}GiB', flush=True)
    props = torch.npu.get_device_properties(rank)
    write(args.out / f'rank{rank}.json', dict(rank=rank, work=w, recipe=recipe, nparams=nparams,
          shard_size=shard_size, cube_cores=props.cube_core_num, memory_bytes=props.total_memory,
          device=torch.accelerator.get_device_name(rank), torch=torch.__version__,
          final_state_sha256=state_hash(model, opt) if times else digest,
          **(dict(program=program) if program else {}),
          **(dict(profile=profile) if args.eight else {}),
          audit=audit, oracle=oracle, resume_step=start, audit_state_sha256=digest, times=times))
    dist.barrier()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=WORK['seed'])
    parser.add_argument('--forward', type=int, default=0)
    parser.add_argument('--backward', type=int, default=0)
    parser.add_argument('--windows', type=int, default=3)
    parser.add_argument('--program-queue', type=Path)
    parser.add_argument('--initial', type=Path)
    parser.add_argument('--large', action='store_true')
    size = parser.add_mutually_exclusive_group()
    size.add_argument('--four', action='store_true')
    size.add_argument('--eight', action='store_true')
    parser.add_argument('--split-head', action='store_true')
    parser.add_argument('--partial', action='store_true')
    parser.add_argument('--keep', action='store_true')
    parser.add_argument('--optimizer', choices=['dtensor', 'local', 'foreach', 'packed'], default='dtensor')
    parser.add_argument('--oracle', action='store_true')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--save', action='store_true')
    group.add_argument('--resume', type=Path)
    args = parser.parse_args()
    if not os.getenv('NPU_POOL_LEASE') or int(os.environ.get('WORLD_SIZE', '0')) != 2:
        raise RuntimeError('This task requires a two-card npu-run lease and torchrun')
    faulthandler.dump_traceback_later(270, repeat=True)
    # The a5411 toolkit scans restricted custom-operator directories during
    # optional sparse-op registration. Dense Qwen3 uses PyTorch SDPA only.
    # Mark just that optional package unavailable, leaving CANN / torch_npu
    # and the standard operator paths intact.
    if os.environ.get('RSI_DENSE_ONLY') == '1':
        sys.modules['cann_ops_transformer'] = None
    import torch
    import torch.distributed as dist
    from fsdp_turbo.utils.device import set_accelerator_compatible
    import torch_npu
    set_accelerator_compatible(torch.npu)
    rank = int(os.environ['LOCAL_RANK'])
    torch.accelerator.set_device(rank)
    dist.init_process_group(backend='cpu:gloo,npu:hccl')
    try:
        device = torch.device('npu', rank)
        value = torch.tensor([rank + 1.0], device=device)
        dist.all_reduce(value)
        if value.item() != 3.0:
            raise RuntimeError("HCCL verification failed")
        print(f"rank {rank}: HCCL ready", flush=True)
        sample = torch.full((4194304,), rank + 1., dtype=torch.bfloat16, device=device)
        gathered = torch.empty((8388608,), dtype=torch.bfloat16, device=device)
        dist.all_gather_into_tensor(gathered, sample)
        if gathered[0].item() != 1 or gathered[-1].item() != 2:
            raise RuntimeError("Bad all-gather")
        print(f"rank {rank}: all-gather ready", flush=True)
        del gathered, sample
        train(args, device, rank)
    finally:
        dist.destroy_process_group()
        faulthandler.cancel_dump_traceback_later()


if __name__ == '__main__':
    main()
