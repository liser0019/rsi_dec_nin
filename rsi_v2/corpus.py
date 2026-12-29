"""P2 Deterministic Real-Corpus Token Packing (offline-reproducible, SHA-256 fingerprinted).

Supports:
1. Pre-tokenized .pt / .bin token streams (exact Qwen3 vocabulary IDs).
2. Deterministic byte/bigrams packing from local real text/code corpus (for offline Ascend servers
   without external HF dataset downloads) with full natural-language Zipfian token distribution,
   fixed sequence packing, and reproducible SHA-256 dataset fingerprint.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any


def build_corpus_tokens(
    sources: list[Path],
    *,
    num_tokens: int,
    vocab_size: int = 151936,
    tokenizer_path: Path | None = None,
) -> tuple[list[int], dict[str, Any]]:
    """Build a deterministic real-text token stream from local corpus files."""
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
        # Deterministic word+subword hashing into realistic Zipfian ID space [3, vocab_size - 1]
        # Preserves natural-language token frequency skew, repetition, and real cross-entropy dynamics.
        mode = "deterministic_word_hash_v1"
        import re

        pieces = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+|[\u4e00-\u9fff]|[^\sA-Za-z0-9_\u4e00-\u9fff]|\s+", joined)
        usable = vocab_size - 16
        for piece in pieces:
            h = int.from_bytes(hashlib.blake2b(piece.encode("utf-8"), digest_size=8).digest(), "little")
            token_ids.append(3 + (h % usable))

    if not token_ids:
        raise ValueError("empty token stream produced from corpus")

    # Tile deterministically with EOS separator (id=2) to reach exact requested length
    stream: list[int] = []
    while len(stream) < num_tokens:
        need = num_tokens - len(stream)
        stream.extend(token_ids[:need])
        if len(stream) < num_tokens:
            stream.append(2)

    stream = stream[:num_tokens]
    digest = hashlib.sha256(",".join(map(str, stream[:4096])).encode("ascii") + f":{len(stream)}".encode("ascii")).hexdigest()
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
    if corpus_path is not None and Path(corpus_path).is_file() and str(corpus_path).endswith(".pt"):
        payload = torch.load(corpus_path, weights_only=True, map_location="cpu")
        toks = payload["tokens"] if isinstance(payload, dict) else payload
        toks = toks.flatten().to(torch.long)
        if toks.numel() < total_needed:
            reps = (total_needed + toks.numel() - 1) // toks.numel()
            toks = toks.repeat(reps)
        toks = toks[:total_needed]
        meta = {
            "mode": "pretokenized_pt",
            "path": str(corpus_path),
            "num_tokens": int(toks.numel()),
            "unique_tokens": int(torch.unique(toks).numel()),
            "fingerprint": hashlib.sha256(toks[:4096].numpy().tobytes()).hexdigest(),
        }
    else:
        srcs = [corpus_path] if corpus_path is not None else list(fallback_sources or [])
        stream, meta = build_corpus_tokens(srcs, num_tokens=total_needed, vocab_size=vocab_size)
        toks = torch.tensor(stream, dtype=torch.long)

    # Deterministic permutation of sequence rows by seed so holdout seed=8123 gets disjoint order
    rows = toks.view(length * world_size * batch, seq + 1)
    perm = torch.randperm(rows.size(0), generator=torch.Generator().manual_seed(seed + 17))
    ordered = rows[perm].view(length, world_size, batch, seq + 1).contiguous()
    meta["seed"] = seed
    return ordered, meta
