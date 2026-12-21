"""First-step cross-check against an unsharded Qwen3 on each rank."""

import math
from copy import deepcopy


def verify(network_config, model, x, y, loss, seed):
    """Collectively compare the pre-clip FSDP gradients to a dense FP32 rank mean.

    Both ranks must call this after the first backward, before any optimizer step.
    The loss is local. All gradient error metrics cover the caller's entire shard.
    """
    import torch
    import torch.distributed as dist
    from torch.distributed.tensor import DTensor, Shard
    from transformers import Qwen3ForCausalLM

    rank = dist.get_rank()
    if dist.get_world_size() != 2 or network_config.attention_dropout != 0:
        raise ValueError("The first-step oracle requires two ranks and zero dropout")

    # Isolate CPU initialization from the training RNG. Casting the whole model
    # to BF16 would also round the FP32 rotary frequency buffers, unlike FSDP2.
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.default_generator.manual_seed(seed)
        dense = Qwen3ForCausalLM(deepcopy(network_config)).train()
    reference = dict(dense.named_parameters())
    sharded = dict(model.model.named_parameters())
    if not reference or sharded.keys() != reference.keys():
        raise ValueError(f"rank={rank} parameter mismatch: {sharded.keys() ^ reference.keys()}")

    nparams = sum(p.numel() for p in reference.values())
    shard_size = 0
    for name, p in reference.items():
        actual = sharded[name]
        for tensor in (actual, actual.grad):
            if (not isinstance(tensor, DTensor) or tensor.placements != (Shard(0),)
                    or tensor.device_mesh.size() != 2 or tensor.device_mesh.get_local_rank() != rank
                    or tensor.shape != p.shape or tensor.dtype != torch.float32):
                raise ValueError(f"rank={rank} {name}: expected FP32 Shard(0) parameter and gradient")
        initial = p.detach().chunk(2, dim=0)[rank]
        local = actual.detach().to_local()
        if p.dtype != torch.float32 or not torch.isfinite(initial).all() or not torch.equal(local.cpu(), initial):
            raise ValueError(f"rank={rank} {name}: initial FP32 shard differs from seed={seed}")
        if actual.grad.to_local().shape != local.shape:
            raise ValueError(f"rank={rank} {name}: gradient and parameter shard shapes differ")
        shard_size += local.numel()
    if nparams == 0 or 2 * shard_size != nparams:
        raise ValueError(f"rank={rank} incomplete parameter coverage: {shard_size=} {nparams=}")

    dense.to(x.device)
    if network_config.tie_word_embeddings:
        dense.lm_head.weight = dense.model.embed_tokens.weight
    for p in dense.parameters():
        p.data = p.detach().bfloat16()
    logits = dense(input_ids=x).logits
    if logits.dtype != torch.bfloat16:
        raise ValueError(f"rank={rank} unexpected dense logits dtype {logits.dtype}")
    dense_loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
    dense_loss.backward()

    # Use an independent CPU collective, in chunks to avoid multi-GB Gloo messages.
    error_sq = reference_sq = max_abs = 0.0
    worst = None
    count = 0
    for name, p in dense.named_parameters():
        if p.grad is None or p.grad.shape != p.shape or p.grad.dtype != torch.bfloat16:
            raise ValueError(f"rank={rank} {name}: missing or invalid dense BF16 gradient")
        grad = sharded[name].grad.to_local().detach().flatten()
        for owner, portion in enumerate(p.grad.chunk(2, dim=0)):
            offset = 0
            for block in portion.flatten().split(2**23):
                mean = block.cpu().float()
                dist.all_reduce(mean, op=dist.ReduceOp.SUM)
                if owner == rank:
                    expected = mean.mul_(0.5).double()
                    diff = grad.narrow(0, offset, block.numel()).cpu().double() - expected
                    error_sq += diff.square().sum().item()
                    reference_sq += expected.square().sum().item()
                    peak = diff.abs().max().item()
                    if peak > max_abs:
                        max_abs, worst = peak, name
                    count += block.numel()
                offset += block.numel()
    if count != shard_size or not reference_sq or not math.isfinite(error_sq + reference_sq):
        raise ValueError(f"rank={rank} invalid dense gradient coverage or nonfinite values")
    actual_loss, reference_loss = loss.detach().item(), dense_loss.item()
    if not math.isfinite(actual_loss) or not math.isfinite(reference_loss):
        raise ValueError(f"rank={rank} nonfinite loss: {actual_loss=} {reference_loss=}")
    loss_abs = abs(actual_loss - reference_loss)
    result = dict(rank=rank, tensors=len(reference), nparams=nparams, shard_size=shard_size,
                  actual_loss=actual_loss, reference_loss=reference_loss,
                  loss_abs=loss_abs, max_abs=max_abs, worst_parameter=worst,
                  reference_l2=math.sqrt(reference_sq), relative_l2=math.sqrt(error_sq / reference_sq))
    if not (loss_abs <= 1e-6 and max_abs <= 1e-6 and result["relative_l2"] <= 1e-5):
        raise ValueError(f"Dense gradient oracle mismatch: {result}")
    return result
