"""Deterministic real-corpus and synthetic workload generator for standalone RSI v3.

Supports arbitrary world_size >= 1, micro-batch, grad_accum, and sequence length.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any


def build_corpus_tokens(
    sources: list[Path],
    *,
    num_tokens: int,
    vocab_size: int = 151936,
    tokenizer_path: Path | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Build a deterministic natural-language/code token stream from local corpus files."""
    if not sources:
        raise ValueError("at least one corpus source path is required")
    texts: list[str] = []
    source_hashes: list[dict[str, str]] = []
    for p in sorted(Path(s) for s in sources):
        if p.is_dir():
            files = sorted(f for f in p.rglob("*") if f.is_file() and f.suffix in (".md", ".py", ".txt", ".json"))
        elif p.is_file():
            files = [p]
        else:
            continue
        for f in files:
            raw = f.read_bytes()
            source_hashes.append({"path": f.name, "sha256": hashlib.sha256(raw).hexdigest()[:16]})
            texts.append(raw.decode("utf-8", errors="ignore"))

    joined = "\n\n".join(t for t in texts if t.strip())
    if len(joined) < 1024:
        raise ValueError("corpus text too small (< 1024 chars)")

    mode = "hf_tokenizer"
    token_ids: list[int] = []
    if tokenizer_path is not None and Path(tokenizer_path).exists():
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        token_ids = tok.encode(joined, add_special_tokens=False)
    else:
        mode = "deterministic_word_hash_v1"
        pieces = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[\u4e00-\u9fff]|[^\sA-Za-z0-9_\u4e00-\u9fff]|\s+", joined)
        usable = vocab_size - 16
        for piece in pieces:
            h = int.from_bytes(hashlib.blake2b(piece.encode("utf-8"), digest_size=8).digest(), "little")
            token_ids.append(3 + (h % usable))

    if not token_ids:
        raise ValueError("empty token stream produced from corpus")

    stream: list[int] = []
    while len(stream) < num_tokens:
        need = num_tokens - len(stream)
        stream.extend(token_ids[:need])
        if len(stream) < num_tokens:
            stream.append(2)

    stream = stream[:num_tokens]
    digest = hashlib.sha256(
        ",".join(map(str, stream[:4096])).encode("ascii") + f":{len(stream)}".encode("ascii")
    ).hexdigest()
    meta = {
        "mode": mode,
        "num_tokens": len(stream),
        "unique_tokens": len(set(stream)),
        "vocab_size": vocab_size,
        "sources_count": len(source_hashes),
        "fingerprint": digest,
    }
    return stream, meta


def load_or_build_corpus_tensor(
    corpus_path: Path | None,
    *,
    length: int,
    world_size: int,
    batch: int,
    seq: int,
    vocab_size: int,
    seed: int,
    fallback_sources: list[Path] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Return a [length, world_size, batch, seq + 1] LongTensor of real-corpus sequences."""
    import torch

    total_needed = length * world_size * batch * (seq + 1)
    if corpus_path is not None and Path(corpus_path).is_file() and Path(corpus_path).suffix == ".pt":
        blob = torch.load(corpus_path, weights_only=True, map_location="cpu")
        flat = blob["tokens"] if isinstance(blob, dict) else blob
        flat = flat.to(torch.long).reshape(-1)
        if flat.numel() < total_needed:
            reps = (total_needed + flat.numel() - 1) // flat.numel()
            flat = flat.repeat(reps)
        flat = flat[:total_needed]
        meta = {
            "mode": "pretokenized_pt",
            "path": str(corpus_path),
            "num_tokens": int(flat.numel()),
            "vocab_size": vocab_size,
            "fingerprint": hashlib.sha256(flat[:4096].numpy().tobytes()).hexdigest(),
        }
    else:
        sources: list[Path] = []
        if corpus_path is not None and Path(corpus_path).exists():
            sources.append(Path(corpus_path))
        elif fallback_sources:
            sources.extend(fallback_sources)
        stream, meta = build_corpus_tokens(sources, num_tokens=total_needed, vocab_size=vocab_size)
        flat = torch.tensor(stream, dtype=torch.long)

    seqs = flat.view(length * world_size * batch, seq + 1)
    perm = torch.randperm(seqs.size(0), generator=torch.Generator().manual_seed(seed + 17))
    packed = seqs[perm].view(length, world_size, batch, seq + 1).contiguous()
    meta["seed"] = seed
    return packed, meta


def build_batches(
    work: dict[str, Any],
    *,
    length: int,
    rank: int,
    device: Any,
    corpus_path: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Build deterministic per-rank micro-batches [length * grad_accum, batch, seq + 1]."""
    import torch

    world_size = int(work.get("world_size", 2))
    ga = int(work.get("grad_accum", 1))
    total_micro = length * ga
    if work.get("dataset") == "corpus":
        repo_root = Path(__file__).resolve().parents[1]
        fallback = [p for p in (repo_root / "ascend", repo_root / "rsi_v3", repo_root / "README.md") if p.exists()]
        data, meta = load_or_build_corpus_tensor(
            corpus_path,
            length=total_micro,
            world_size=world_size,
            batch=int(work["batch"]),
            seq=int(work["seq"]),
            vocab_size=int(work["vocab_size"]),
            seed=int(work["seed"]),
            fallback_sources=fallback,
        )
        batches = data[:, rank].contiguous().to(device)
        return batches, meta

    data = torch.randint(
        3,
        int(work["vocab_size"]),
        (total_micro, world_size, int(work["batch"]), int(work["seq"]) + 1),
        generator=torch.Generator().manual_seed(int(work["seed"]) + 1),
    )
    batches = data[:, rank].contiguous().to(device)
    return batches, {"mode": "synthetic", "seed": int(work["seed"]), "total_micro": total_micro}
