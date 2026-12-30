"""Standalone Delivery Bundle Exporter for Ascend RSI v3 (InfraRSI `apply` / RSIBench-Infra style).

Packages an AI-authored winning candidate into a clean, auditable, directly-deployable artifact:
  delivery_bundle/
    optimization.patch       # Standard git-apply unified diff vs plain_baseline.py
    ascend_rsi_plugin.py     # Standalone importable plugin exposing setup_model/compute_loss/clip_and_step
                             # + export_canonical_hf_state_dict() for vLLM/SGLang/HF compatibility
    manifest.json            # Full provenance, SHA-256 digests, TaskSpec, verification verdicts & cost ledger
    reproduce.sh             # Reproducible verification & benchmark script
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any

from rsi_v3.archive import compute_unified_diff
from rsi_v3.io_utils import write_json


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


CANONICAL_UNMERGE_FOOTER = '''

# ---------------------------------------------------------------------------
# Auto-appended by rsi_v3.exporter: Canonical HuggingFace Checkpoint Adapter
# Ensures physically merged weights (gate_up_proj / qkv_proj) export back to
# standard Qwen3ForCausalLM state_dict keys for training resume & serving.
# ---------------------------------------------------------------------------
def export_canonical_hf_state_dict(model):
    """Return a canonical HuggingFace Qwen3ForCausalLM CPU state_dict (unmerging qkv/gate_up)."""
    cfg = model.model.config if hasattr(model, "model") else model.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(cfg.num_key_value_heads)
    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // num_heads))
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim

    canon = {}
    for raw_k, p in model.named_parameters():
        t = p.detach().full_tensor().cpu().contiguous() if hasattr(p, "full_tensor") else p.detach().cpu().contiguous()
        k = raw_k[6:] if raw_k.startswith("model.model.") or raw_k.startswith("model.lm_head.") else raw_k
        if k.endswith(".mlp.gate_up_proj.weight"):
            prefix = k[: -len("gate_up_proj.weight")]
            half = t.shape[0] // 2
            canon[prefix + "gate_proj.weight"] = t[:half].contiguous()
            canon[prefix + "up_proj.weight"] = t[half:].contiguous()
        elif k.endswith(".self_attn.qkv_proj.weight"):
            prefix = k[: -len("qkv_proj.weight")]
            canon[prefix + "q_proj.weight"] = t[:q_dim].contiguous()
            canon[prefix + "k_proj.weight"] = t[q_dim : q_dim + kv_dim].contiguous()
            canon[prefix + "v_proj.weight"] = t[q_dim + kv_dim :].contiguous()
        else:
            canon[k] = t
    return canon
'''


def export_delivery_bundle(
    *,
    out_dir: Path,
    base_code: Path,
    best_code: Path,
    campaign: dict[str, Any],
    checkpoint_gate: dict[str, Any] | None = None,
    long_converge: dict[str, Any] | None = None,
    confirmation: dict[str, Any] | None = None,
) -> Path:
    """Export a clean production-ready optimization bundle from a verified RSI v3 campaign."""
    bundle_dir = Path(out_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    base_txt = Path(base_code).read_text(encoding="utf-8")
    best_txt = Path(best_code).read_text(encoding="utf-8")

    # 1. Full, untruncated git-apply-valid unified diff patch against baseline
    import difflib

    diff_lines = list(
        difflib.unified_diff(
            base_txt.splitlines(keepends=True),
            best_txt.splitlines(keepends=True),
            fromfile="a/rsi_v3/seeds/plain_baseline.py",
            tofile="b/rsi_v3/seeds/plain_baseline.py",
            n=3,
        )
    )
    patch_txt = "".join(diff_lines)
    if patch_txt and not patch_txt.endswith("\n"):
        patch_txt += "\n"
    patch_path = bundle_dir / "optimization.patch"
    patch_path.write_text(patch_txt, encoding="utf-8")

    # 2. Standalone deployable plugin with canonical HF weight export helper
    plugin_txt = best_txt.rstrip() + "\n" + CANONICAL_UNMERGE_FOOTER.lstrip("\n")
    plugin_path = bundle_dir / "ascend_rsi_plugin.py"
    plugin_path.write_text(plugin_txt, encoding="utf-8")

    # 3. Reproducible verification script
    cfg = campaign.get("config") or {}
    ws = int(cfg.get("world_size", 2))
    repro_txt = f"""#!/usr/bin/env bash
set -euo pipefail
# Reproducible verification for exported Ascend RSI v3 optimization plugin
# Requires an active {ws}-card NPU lease (e.g. `npu-run submit {ws} --minutes 15 -- bash reproduce.sh`)
REPO_ROOT="${{REPO_ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}}"
cd "$REPO_ROOT"
export RSI_DENSE_ONLY=1 PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

torchrun --standalone --nproc-per-node={ws} -m rsi_v3.harness \\
  --code "$(dirname "$0")/ascend_rsi_plugin.py" \\
  --out /tmp/rsi_v3_repro_eval \\
  --initial runs/evo-init/8123.pt \\
  --seed 8123 --batch {cfg.get('batch', 2)} --grad-accum {cfg.get('grad_accum', 1)} --seq {cfg.get('seq', 2048)} \\
  --windows 2 --steps 11 --warmup 3 --dataset {cfg.get('dataset', 'corpus')}
"""
    repro_path = bundle_dir / "reproduce.sh"
    repro_path.write_text(repro_txt, encoding="utf-8")
    os.chmod(repro_path, 0o755)

    # 4. Full provenance & verification manifest
    nodes = campaign.get("nodes") or []
    passing = [n for n in nodes if n.get("status") in ("baseline", "improved", "passed") and n.get("score") is not None]
    winner = max(passing, key=lambda n: float(n["score"])) if passing else (nodes[0] if nodes else {})

    manifest = {
        "version": "rsi-v3-delivery-bundle-1",
        "source_campaign": campaign.get("version", "rsi-v3"),
        "winner_node": {
            "id": winner.get("id"),
            "mfu_pct": winner.get("mfu_pct"),
            "step_ms": winner.get("step_ms"),
            "tokens_s": winner.get("tokens_s"),
            "peak_gib": winner.get("peak_gib"),
            "triton_kernels": (winner.get("ast_meta") or {}).get("triton_kernels", []),
            "rationale": winner.get("rationale", ""),
        },
        "environment": campaign.get("environment") or {},
        "config": cfg,
        "cost_accounting": campaign.get("cost_accounting") or {},
        "verifications": {
            "holdout_confirmed": bool((confirmation or campaign.get("holdout_confirmation") or {}).get("confirmed", False)),
            "long_converge_passed": bool((long_converge or {}).get("converged", False)),
            "checkpoint_gate_passed": bool((checkpoint_gate or {}).get("passed", False)),
            "canonical_hf_strict_load": bool((checkpoint_gate or {}).get("canonical_hf_strict_load", False)),
        },
        "artifacts": {
            "optimization.patch": {"sha256": _sha256_text(patch_txt), "bytes": len(patch_txt.encode("utf-8"))},
            "ascend_rsi_plugin.py": {"sha256": _sha256_text(plugin_txt), "bytes": len(plugin_txt.encode("utf-8"))},
            "reproduce.sh": {"sha256": _sha256_text(repro_txt), "bytes": len(repro_txt.encode("utf-8"))},
        },
    }
    write_json(bundle_dir / "manifest.json", manifest)
    return bundle_dir
