"""Declarative TaskSpec (`task.yaml` / JSON), environment auto-detection, and `doctor` diagnostics.

Eliminates hardcoded chip names, CANN versions, model shapes, and world_size across rsi_v3.
Supports minimal built-in YAML subset parsing (zero external PyYAML requirement) plus JSON.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

AUDIT_STEPS = 6
EARLY_GATE_SPLIT = 3

# Known Ascend BF16 Cube peak TFLOPS per card (auto-overridden if TaskSpec specifies peak_tflops_per_card)
KNOWN_ASCEND_PEAK_TFLOPS = {
    "950": 432.0,
    "910b": 280.0,
    "910c": 376.0,
}


@dataclass
class TaskSpec:
    """Declarative optimization task contract (inspired by RSIBench-Infra & InfraRSI)."""

    name: str = "qwen3_8b_2npu"
    model_name: str = "qwen3-8b"
    model_family: str = "qwen3"
    layers: int = 36
    hidden_size: int = 4096
    intermediate_size: int = 12288
    vocab_size: int = 151936
    heads: int = 32
    kv_heads: int = 8
    head_dim: int = 128
    tied: bool = False
    attention: str = "sdpa"
    max_position_embeddings: int = 40960
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6

    world_size: int = 2
    batch: int = 2
    grad_accum: int = 1
    seq: int = 2048
    seed: int = 7123
    holdout_seed: int = 8123
    windows: int = 1
    steps: int = 11
    warmup: int = 3
    dataset: str = "corpus"

    lr: float = 3e-4
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0

    peak_tflops_per_card: float = 432.0
    seed_code: str = "rsi_v3/seeds/plain_baseline.py"
    initial_checkpoint: str = "runs/evo-init/7123.pt"
    holdout_checkpoint: str = "runs/evo-init/8123.pt"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def betas(self) -> tuple[float, float]:
        return (self.beta1, self.beta2)

    @property
    def global_tokens_per_step(self) -> int:
        return int(self.world_size) * int(self.batch) * int(self.grad_accum) * int(self.seq)

    def to_work_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "model_family": self.model_family,
            "layers": int(self.layers),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "vocab_size": int(self.vocab_size),
            "heads": int(self.heads),
            "kv_heads": int(self.kv_heads),
            "head_dim": int(self.head_dim),
            "tied": bool(self.tied),
            "attention": str(self.attention),
            "max_position_embeddings": int(self.max_position_embeddings),
            "rope_theta": float(self.rope_theta),
            "rms_norm_eps": float(self.rms_norm_eps),
            "world_size": int(self.world_size),
            "batch": int(self.batch),
            "grad_accum": int(self.grad_accum),
            "seq": int(self.seq),
            "seed": int(self.seed),
            "steps": int(self.steps),
            "warmup": int(self.warmup),
            "dataset": str(self.dataset),
            "dtype": "bf16",
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TaskSpec":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        kwargs: dict[str, Any] = {}
        extra: dict[str, Any] = {}
        # Flatten optional nested sections (model / workload / optimizer / hardware / paths)
        flat: dict[str, Any] = {}
        for k, v in raw.items():
            if isinstance(v, dict) and k in ("model", "workload", "optimizer", "hardware", "paths"):
                for sk, sv in v.items():
                    flat[sk] = sv
            else:
                flat[k] = v
        int_fields = {
            "layers", "hidden_size", "intermediate_size", "vocab_size", "heads", "kv_heads", "head_dim",
            "max_position_embeddings", "world_size", "batch", "grad_accum", "seq", "seed", "holdout_seed",
            "windows", "steps", "warmup",
        }
        float_fields = {
            "rope_theta", "rms_norm_eps", "lr", "beta1", "beta2", "eps", "weight_decay",
            "max_grad_norm", "peak_tflops_per_card",
        }
        bool_fields = {"tied"}
        for k, v in flat.items():
            if k in known and k != "extra":
                if k in int_fields and v is not None:
                    v = int(v)
                elif k in float_fields and v is not None:
                    v = float(v)
                elif k in bool_fields and isinstance(v, str):
                    v = v.strip().lower() in ("true", "1", "yes")
                kwargs[k] = v
            else:
                extra[k] = v
        if extra:
            kwargs["extra"] = extra
        return cls(**kwargs)


def _parse_scalar(val: str) -> Any:
    s = val.strip()
    if not s or s.lower() in ("null", "none", "~"):
        return None
    if (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
        return s[1:-1]
    if s.lower() == "true":
        return True
    if s.lower() == "false":
        return False
    if re.fullmatch(r"[-+]?\d+", s):
        return int(s)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\.\d+|\d+(?:[eE][-+]?\d+))", s):
        return float(s)
    return s


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse 2-level YAML mapping (key: value and section:\\n  key: value) with zero third-party deps."""
    out: dict[str, Any] = {}
    section: str | None = None
    for raw_ln in text.splitlines():
        # Strip inline comments outside quotes
        ln = re.sub(r"\s+#.*$", "", raw_ln) if ('"' not in raw_ln and "'" not in raw_ln) else raw_ln
        if not ln.strip() or ln.lstrip().startswith("#"):
            continue
        indent = len(ln) - len(ln.lstrip(" "))
        if ":" not in ln:
            continue
        k, v = ln.strip().split(":", 1)
        k = k.strip()
        v = v.strip()
        if indent == 0:
            if not v:
                section = k
                out.setdefault(section, {})
            else:
                section = None
                out[k] = _parse_scalar(v)
        elif section is not None:
            out[section][k] = _parse_scalar(v)
    return out


def load_task_spec(path: Path | str | None) -> TaskSpec:
    """Load TaskSpec from a .yaml / .yml / .json file (or return default Qwen3-8B 2-NPU spec)."""
    if path is None:
        return TaskSpec()
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        try:
            import yaml  # type: ignore

            raw = yaml.safe_load(text)
        except Exception:
            raw = _parse_simple_yaml(text)
    if not isinstance(raw, dict):
        raise ValueError(f"TaskSpec file {p} must define a mapping")
    return TaskSpec.from_dict(raw)


def build_hf_model_config(work: dict[str, Any]) -> Any:
    """Build HuggingFace Qwen3Config directly from work dict (no legacy ascend.worker import)."""
    from transformers import Qwen3Config

    return Qwen3Config(
        num_hidden_layers=int(work["layers"]),
        hidden_size=int(work["hidden_size"]),
        intermediate_size=int(work["intermediate_size"]),
        vocab_size=int(work["vocab_size"]),
        num_attention_heads=int(work["heads"]),
        num_key_value_heads=int(work["kv_heads"]),
        head_dim=int(work.get("head_dim", 128)),
        use_cache=False,
        tie_word_embeddings=bool(work.get("tied", False)),
        attention_dropout=0.0,
        attn_implementation=str(work.get("attention", "sdpa")),
        pad_token_id=0,
        bos_token_id=151643,
        eos_token_id=151645,
        rope_theta=float(work.get("rope_theta", 1_000_000.0)),
        rms_norm_eps=float(work.get("rms_norm_eps", 1e-6)),
        max_position_embeddings=int(work.get("max_position_embeddings", 40960)),
    )


def _detect_cann_version() -> str:
    """Auto-detect installed CANN toolkit version from env or standard Ascend install metadata."""
    for env_k in ("CANN_VERSION", "ASCEND_CANN_VERSION"):
        v = os.environ.get(env_k, "").strip()
        if v:
            return v
    candidates = []
    toolkit = os.environ.get("ASCEND_TOOLKIT_HOME") or os.environ.get("ASCEND_HOME_PATH")
    if toolkit:
        candidates.extend([
            Path(toolkit) / "version.cfg",
            Path(toolkit) / "aarch64-linux" / "ascend_toolkit_install.info",
            Path(toolkit) / "x86_64-linux" / "ascend_toolkit_install.info",
        ])
    candidates.extend([
        Path("/usr/local/Ascend/ascend-toolkit/latest/version.cfg"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/aarch64-linux/ascend_toolkit_install.info"),
        Path("/usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info"),
    ])
    for p in candidates:
        if p.is_file():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"(?:runtime_running_version|version)\s*[=:]\s*\[?([0-9]+\.[0-9]+(?:\.[A-Za-z0-9._-]+)?)", txt, re.I)
            if m:
                return m.group(1)
    return "unknown"


def infer_peak_tflops(device_name: str, fallback: float = 432.0) -> float:
    low = (device_name or "").lower()
    for tag, tflops in KNOWN_ASCEND_PEAK_TFLOPS.items():
        if tag in low:
            return tflops
    return fallback


def detect_environment(
    *,
    device_hint: str | None = None,
    torch_hint: str | None = None,
    cube_cores: int | None = None,
    memory_bytes: int | None = None,
) -> dict[str, Any]:
    """Probe live software & hardware stack and compute a stable env_fingerprint for drift detection."""
    cann = _detect_cann_version()
    torch_ver = torch_hint or "unknown"
    torch_npu_ver = "unknown"
    triton_ver = "unknown"
    transformers_ver = "unknown"
    device = device_hint or "unknown"

    if torch_ver == "unknown":
        try:
            import torch

            torch_ver = str(torch.__version__)
            if device == "unknown" and hasattr(torch, "npu") and torch.npu.is_available():
                device = str(torch.npu.get_device_name(0))
                props = torch.npu.get_device_properties(0)
                cube_cores = cube_cores or getattr(props, "cube_core_num", None)
                memory_bytes = memory_bytes or getattr(props, "total_memory", None)
        except Exception:
            pass
    try:
        import torch_npu

        torch_npu_ver = str(getattr(torch_npu, "__version__", "unknown"))
    except Exception:
        pass
    try:
        import triton

        triton_ver = str(getattr(triton, "__version__", "unknown"))
    except Exception:
        pass
    try:
        import transformers

        transformers_ver = str(getattr(transformers, "__version__", "unknown"))
    except Exception:
        pass

    fp_raw = f"{device}|{cann}|{torch_ver}|{torch_npu_ver}|{triton_ver}|{transformers_ver}"
    env_fp = hashlib.sha256(fp_raw.encode("utf-8")).hexdigest()[:16]
    return {
        "device": device,
        "cann": cann,
        "torch": torch_ver,
        "torch_npu": torch_npu_ver,
        "triton": triton_ver,
        "transformers": transformers_ver,
        "cube_cores": int(cube_cores) if cube_cores else 32,
        "memory_gib": round(memory_bytes / (2**30), 2) if memory_bytes else 91.75,
        "peak_tflops_per_card": infer_peak_tflops(device),
        "env_fingerprint": env_fp,
    }
