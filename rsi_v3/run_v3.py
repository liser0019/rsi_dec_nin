"""Ascend RSI v3: Open-Ended Code-Level & Triton-Ascend Recursive Self-Improvement Controller.

Key differences from v2 (structured knob search):
1. ZERO pre-built optimization switches. The LLM edits real Python / torch_npu / Triton-Ascend source code.
2. Execution-Feedback Self-Repair loop: syntax/AST, Triton compile, OOM, and judge errors are fed back
   so the LLM debugs and fixes its own code patches before discarding an idea.
3. True evolutionary tree supporting both Mutation and 2-Parent Code Crossover.
4. Live 5-step Ascend Level1 Dynamic Profiler closed-loop on AI-authored code milestones.
5. True LLM-driven Outer-Loop Meta-Evolver rewriting the engineering playbook and search policy.
6. Immutable isolated dual-NPU harness + CPU double-precision AdamW replay + 8.19B layout-invariant judge.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Any

from evolve import read, write
from rsi_v2.dyn_profile import DynamicProfilerTrigger, export_and_cleanup_dynamic_trace
from rsi_v2.llm import DEFAULT_MODEL, chat_completion
from rsi_v2.sol import parse_profiler_dir
from rsi_v3.archive import CodeArchive, CodeNode, code_sha256, compute_unified_diff
from rsi_v3.judge import evaluate_code_run
from rsi_v3.memory import ExperienceMemory, platform_bucket_key, workload_bucket_key
from rsi_v3.meta_agent import (
    MetaStrategy,
    compute_stage_telemetry,
    evolve_meta_strategy_llm,
    pareto_judge_meta,
    save_meta_ledger,
)
from rsi_v3.sandbox import extract_scope_view, splice_scoped_patch, validate_candidate_source


def build_platform_api_card(*, batch: int = 2, grad_accum: int = 1, seq: int = 2048) -> str:
    global_tokens = 2 * int(batch) * int(grad_accum) * int(seq)
    return f"""=== 目标平台与硬约束 ===
1. 硬件: 2 × Ascend 950DT (Ascend950DT_9582), 每卡 32 Cube 核 (432 TFLOPS BF16), 单卡物理 HBM 91.75 GiB。
2. 软件栈: CANN 9.2.1, PyTorch 2.10.0, torch_npu 2.10.0, Triton-Ascend 3.6.0 (支持 @triton.jit), transformers 5.19.0, FSDPTurbo (native FSDP2)。
3. 模型: Qwen3-8B (36 层, hidden=4096, intermediate=12288, 32 Q-heads / 8 KV-heads, head_dim=128, vocab=151936, total_params=8,190,735,360)。
4. 负载: batch={batch}, grad_accum={grad_accum}, seq={seq} (每步双卡 {global_tokens:,} tokens), BF16 参数 / FP32 梯度规约, 标准解耦 AdamW (lr=3e-4, betas=(0.9,0.95), eps=1e-8, wd=0.1, max_norm=1.0)。

=== 可用底层接口速查（无现成封装开关，需自行编写正确实现与反向） ===
- 模型结构路径说明:
  - FSDPTurbo 包装前: `network.model.layers[0..35]`, `network.model.norm`, `network.lm_head`
  - FSDPTurbo 包装后 (`model = FSDPTurbo(fsdp_cfg, network)`): `model.model.model.layers[0..35]`, `model.model.model.norm`, `model.model.lm_head`
  - `transformers 5.19.0` 中 `Qwen3DecoderLayer.forward` 直接返回单个 tensor `hidden_states`（非 tuple）；`Qwen3Attention` 使用 `self.config.num_attention_heads` / `self.config.num_key_value_heads` / `self.head_dim`（无 `self.num_heads` 属性）
- FSDP2 调度 (包装后的 `layers = model.model.model.layers` 及 `model.model`):
  - `layer.set_modules_to_forward_prefetch([layers[j], ...])`（支持逐层非对称窗口）
  - `layer.set_modules_to_backward_prefetch([layers[j], ...])`（支持逐层非对称窗口）
  - `layer.set_reshard_after_forward(bool, recurse=False)`
  - `model.model.set_force_sum_reduction_for_comms(True)` 与 `layer.set_force_sum_reduction_for_comms(True)`
- torch_npu 融合算子与异步流 (禁止 import fsdp_turbo.ops.*，避免权限报错):
  - 重要性能提示：`npu_fusion_attention`、`npu_rms_norm`、`npu_swiglu` 在 `torch_npu 2.10` 中**已内置原生 C++ NPU 反向**，直接调用即可获得融合反向；切勿用自定义 Python `torch.autograd.Function` 包裹它们（手写 Python 反向会退化为大量 Mul/Add/Cast/SplitV 碎片算子，损失 >150ms）。仅 `npu_add_rms_norm` 与 `npu_rotary_mul` 需自定义 `torch.autograd.Function` 反向。
  - 异步多流重叠: 可用 `torch.npu.Stream(device=device)` 或 `torch.accelerator.Stream(device=device)`（按 device 缓存，勿每步新建）配合 `torch.npu.Event()` 在 `lm_head` 分块矩阵乘（Cube 流）与 Triton 在线 Softmax 向量流（Vector 流）之间重叠；注意遵守全局梯度裁剪契约——`max_norm=1.0` 要求全参数梯度就绪后统一缩放，禁止在反向中途提前执行 `opt.step()`。
  - FlashAttention: 通过 `transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS.register(name, fn)` 注册后设 `network.config._attn_implementation = name`；
    `fn(module, query, key, value, attention_mask=None, *, scaling=None, dropout=0.0, is_causal=True, **kwargs) -> (out, None)`，内部调用:
    `mask = torch.triu(torch.ones((2048, 2048), device=query.device), diagonal=1).bool()` (按 device 缓存；**CANN 9.2.1 硬性要求**：`sparse_mode=3` 压缩因果模式下，无论实际序列长度 `s` 是 64、2048 还是 4096，`atten_mask` 形状都必须固定为 `(2048, 2048)`，否则报 `EZ0010`),
    `out = torch_npu.npu_fusion_attention(query, key, value, query.shape[1], "BNSD", pse=None, padding_mask=None, atten_mask=mask if is_causal else None, actual_seq_qlen=None, actual_seq_kvlen=None, scale=scaling, keep_prob=1.0-dropout, inner_precise=0, sparse_mode=3 if is_causal else 0)[0].transpose(1, 2)`
    [注意: `npu_fusion_attention` 原生支持 GQA（直接传 Q 与 KV 头，无需 `repeat_interleave`）；若重写 `Qwen3Attention.forward`，必须严格保持 Qwen3 原顺序：**先对 Q/K 执行 `q_norm`/`k_norm`，再转 BNSD 执行 RoPE**]
  - RMSNorm: 直接调用 `torch_npu.npu_rms_norm(x, layer.weight, epsilon=layer.variance_epsilon)[0]`（自带原生融合反向）
  - Fused Add+RMSNorm: `output, rstd, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)`（需自定义 `torch.autograd.Function` 在 FP32 中计算精确反向，返回 `(output, summed)`，反向把 `grad_sum + dx_norm` 同时传给 `x` 和 `residual`）
  - Fused RoPE: 替换 `transformers.models.qwen3.modeling_qwen3.apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1)`，先做 `c = cos.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()`, `s = sin.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()`，前向 `torch_npu.npu_rotary_mul(x.contiguous(), c, s, rotary_mode="half")`，反向用 `-s`
  - SwiGLU: 直接调用 `torch_npu.npu_swiglu(gate_up_cat, dim=-1)`（自带原生融合反向；输入最后一维为 `[gate, up]`）
  - 融合 AdamW: `torch_npu.npu_apply_adam_w(beta1**(t-1), beta2**(t-1), lr, wd, beta1, beta2, eps, g, None, False, False, out=(w, m, v))`
    [注意: 传入 `beta^(t-1)` 而非 `beta^t`；首次 step 调一次 `opt.step()` 初始化所有 DTensor 状态，后续步在 `with torch.no_grad():` 下原地更新 `p.to_local()`, `exp_avg.to_local()`, `exp_avg_sq.to_local()` 并将 `s["step"].add_(1)`；1D 向量参数可拼成连续 buffer 更新后再 `torch._foreach_copy_` 写回]
- 权重结构级优化 (必须在 `FSDPTurbo(fsdp_cfg, network)` 之前执行，严格保持总参数量 8,190,735,360 且动态读取模块维度以兼容同构小模型探针):
  - `mlp.gate_proj` + `mlp.up_proj` -> 单 `gate_up_proj` GEMM + 直接 `torch_npu.npu_swiglu`
  - `q_proj/k_proj/v_proj` -> 单 `qkv_proj` GEMM（严格先 `q_norm/k_norm` 后转 BNSD 执行 RoPE + 原生 GQA）
- 自定义 Triton-Ascend 算子 (`triton 3.6.0` 原生运行于 Ascend 950DT AI Vector 核):
  - 允许 `import triton`, `import triton.language as tl` 编写 `@triton.jit` 算子（标准 `tl.program_id`, `tl.arange`, `tl.load`, `tl.store`, `tl.max`, `tl.sum`, `tl.exp`, `tl.where`, `tl.constexpr`）
  - 典型高收益方向：(1) 词表分块在线 Softmax / Cut Cross-Entropy（Cube 算 `h @ W_tile.T`，`@triton.jit` 在 Vector 核做在线 logsumexp 合并与反向梯度 `softmax - one_hot`，彻底省掉 `grad_checkpoint` 重算与全量 FP32 logits 峰值）；(2) 自定义 `@triton.jit` 融合多张量 AdamW 或元素级算子（注意 Ascend 单核 UB 有限，每块 tile 宜控制在 `BR=32..64, BV=256..1024` 或 1D `BLOCK=1024..4096`，且张量 `.contiguous()`）
- 同步消除的批量梯度裁剪:
  - 对本地 FP32 梯度分片用 `torch._foreach_norm(grads)` + `dist.all_reduce(local_sq, SUM)` + `clip_coeff = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)` + `torch._foreach_mul_(grads, clip_coeff)`；仅当 `return_norm=True` 时调用 `.item()`

=== 不可绕过的评测契约 ===
1. 必须导出三个顶层函数:
   - setup_model(network, fsdp_cfg, device, rank) -> (fsdp_model, optimizer)
   - compute_loss(model, x, y) -> scalar_loss_tensor (requires_grad=True)
   - clip_and_step(model, opt, max_norm=1.0, return_norm=True) -> float
2. 禁止修改 lr/betas/wd/eps/参数量/batch，禁止文件 I/O、网络、subprocess 或 time 模块。
3. 评测器将做: (a) AST 安全检查; (b) 可选 5 秒单算子微基准预检与非平凡随机权重探针（打破初始 norm=1 退化）; (c) 第 1–6 步双卡审计 + CPU 双精度 AdamW 逐坐标复演; (d) 全量 8.19B 参数全局同构 L2 与余弦校验 (>=0.9999); (e) 稳态窗口均值 loss 与 P95 校验。"""


PLATFORM_API_CARD = build_platform_api_card()


def build_code_system_prompt(*, batch: int = 2, grad_accum: int = 1, seq: int = 2048, scope: str = "full") -> str:
    card = build_platform_api_card(batch=batch, grad_accum=grad_accum, seq=seq)
    if scope == "full":
        return f"""你是昇腾 950DT 分布式大模型训练系统与 NPU 算子专家。
你要通过直接改写真实 Python / torch_npu / Triton-Ascend 代码，持续提升 Qwen3-8B 在 2×Ascend 950DT 上的稳态训练速度与 MFU。

{card}

=== 输出格式要求（严格遵守） ===
返回一个 JSON 对象（可用 ```json 包裹，或直接输出纯 JSON）：
{{
  "rationale": "简明阐述本次代码改动的瓶颈依据与核心思路（1-3句中文）",
  "code": "完整的、可直接独立运行的候选模块 Python 源码（必须包含完整的 setup_model, compute_loss, clip_and_step）"
}}
注意：code 必须是完整文件源码，不得省略任何已有有效优化或用 `...` 占位。"""

    scope_hint = {
        "loss": (
            "本次为局部算子聚焦模式（scope=loss）：主干 400+ 行（Attention/MLP/FSDP2/AdamW）已冻结不变，"
            "你只需编写更高效的 `lm_head_loss(hidden_states, weight, targets) -> scalar_loss`（鼓励使用 `@triton.jit` "
            "实现词表分块在线 Softmax / Cut Cross-Entropy + 自定义 `torch.autograd.Function` 精确反向，或配合异步流重叠）"
            "以及新的 `compute_loss(model, x, y)`（在首次调用时将 `model.model.lm_head.forward` 绑定到 `lm_head_loss`）。"
            "系统将先用 5 秒单卡微基准直接验算 `lm_head_loss` 的前反向精度与延迟，通过后再跑双卡 8B。"
        ),
        "optim": (
            "本次为局部算子聚焦模式（scope=optim）：模型前反向主干已冻结不变，"
            "你只需重写 `_FUSED_STATE`、`_fused_adamw_step`、`clip_and_step` 及其配套辅助函数或 `@triton.jit` 融合优化器核函数，"
            "重点压低 Profiler 中的 `ApplyAdamW` 与 `ForeachCopy` 耗时，并严格满足 PyTorch AdamW 数值精度（`max_abs <= 1e-6`）与全局 L2 裁剪。"
        ),
        "attn": (
            "本次为局部算子聚焦模式（scope=attn）：只需重写注意力与 RoPE 相关函数，严格保持先 `q_norm/k_norm` 后转 BNSD 再执行 RoPE 与原生 GQA。"
        ),
    }[scope]

    return f"""你是昇腾 950DT NPU 底层算子与 Triton-Ascend 专家。
{scope_hint}

{card}

=== 局部补丁输出格式要求（严格遵守） ===
返回一个 JSON 对象（可用 ```json 包裹），或先写 `RATIONALE: ...` 再跟 ```python 代码块：
{{
  "rationale": "简明阐述本次局部算子改动的瓶颈依据与核心思路（1-3句中文）",
  "code": "仅包含所需新增 import（如 import triton, import triton.language as tl）、新 @triton.jit 核函数 / autograd.Function 辅助类，以及要替换的目标顶层函数源码（不要重复输出未修改的主干函数）"
}}"""


CODE_SYSTEM_PROMPT = build_code_system_prompt()


def extract_code_proposal(reply_text: str) -> tuple[str, str]:
    """Robustly extract (rationale, full_python_code) from LLM reply (JSON or fenced fallback)."""
    text = reply_text.strip()
    # Try direct JSON or ```json ... ``` fenced block
    json_blob = text
    m_json = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if m_json:
        json_blob = m_json.group(1)
    elif not text.startswith("{"):
        first_brace = text.find("{")
        last_brace = text.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            json_blob = text[first_brace : last_brace + 1]

    try:
        obj = json.loads(json_blob)
        if isinstance(obj, dict) and isinstance(obj.get("code"), str) and obj["code"].strip():
            rationale = str(obj.get("rationale", "")).strip() or "code_revision"
            return rationale[:500], obj["code"].strip() + "\n"
    except json.JSONDecodeError:
        pass

    # Fallback: extract ```python ... ``` block if JSON escaping broke or model preferred fenced Python
    m_py = re.search(r"```python\s*(.*?)```", text, re.S)
    if m_py:
        m_rat = re.search(r"RATIONALE\s*:\s*(.+)", text[: m_py.start()])
        if m_rat:
            rationale = m_rat.group(1).strip()[:500]
        else:
            pre = [ln.strip() for ln in text[: m_py.start()].strip().splitlines() if ln.strip()]
            rationale = pre[-1][:300] if pre else "python_fenced_revision"
        return rationale, m_py.group(1).strip() + "\n"

    raise ValueError("unable to parse JSON {rationale, code} or ```python block from LLM reply")


def _build_harness_env(seed: int) -> dict[str, str]:
    env = dict(os.environ)
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("HCCL_DETERMINISTIC", "True")
    env.setdefault("CLOSE_MATMUL_K_SHIFT", "1")
    env.setdefault("PYTHONHASHSEED", str(seed))
    env.setdefault("TASK_QUEUE_ENABLE", "2")
    env.setdefault("HCCL_OP_EXPANSION_MODE", "AI_CPU")
    env.setdefault("GLOO_SOCKET_IFNAME", "lo")
    env.setdefault("HCCL_ALGO", "allgather:mesh;reducescatter:mesh")
    env.setdefault("HCCL_CONNECT_TIMEOUT", "600")
    env.setdefault("HCCL_EXEC_TIMEOUT", "600")
    env["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"
    env["RSI_DENSE_ONLY"] = "1"
    fsdp_root = os.environ.get("FSDPTURBO_ROOT") or str(Path(__file__).resolve().parents[2] / "FSDPTurbo")
    repo_root = str(Path(__file__).resolve().parents[1])
    pp = [p for p in [repo_root, fsdp_root, env.get("PYTHONPATH", "")] if p]
    env["PYTHONPATH"] = ":".join(pp)
    env.pop("OPENMLE_LLM_API_KEY", None)
    return env


class ResidentHarnessPool:
    """Manages a persistent dual-NPU rsi_v3.harness --serve-queue worker with auto-respawn.

    Pays torch_npu + HCCL + 32GB initial-weight cold startup ONCE (~3 min), then runs each
    candidate `.py` on a freshly instantiated Qwen3ForCausalLM in ~45-60s. Automatically
    terminates and respawns a pristine process on OOM, timeout, or fatal NPU/HCCL crash.
    """

    def __init__(
        self,
        *,
        work_root: Path,
        initial: Path,
        seed: int,
        batch: int,
        grad_accum: int,
        seq: int,
        windows: int,
        steps: int,
        warmup: int,
        dataset: str,
        corpus: Path | None,
    ) -> None:
        self.work_root = work_root
        self.initial = initial
        self.seed = seed
        self.batch = batch
        self.grad_accum = grad_accum
        self.seq = seq
        self.windows = windows
        self.steps = steps
        self.warmup = warmup
        self.dataset = dataset
        self.corpus = corpus
        self._proc: subprocess.Popen[str] | None = None
        self._log_file: Any = None
        self._qdir: Path | None = None
        self._job_idx = 0
        self._gen = 0

    def _start(self) -> None:
        self.close()
        self._gen += 1
        self._job_idx = 0
        self._qdir = self.work_root / f"_resident_q{self._gen}"
        self._qdir.mkdir(parents=True, exist_ok=True)
        log_path = self._qdir / "worker.log"
        self._log_file = log_path.open("w", encoding="utf-8")
        cmd = [
            "torchrun", "--standalone", "--nproc-per-node=2",
            "-m", "rsi_v3.harness",
            "--serve-queue", str(self._qdir),
            "--initial", str(self.initial),
            "--seed", str(self.seed),
            "--batch", str(self.batch),
            "--grad-accum", str(self.grad_accum),
            "--seq", str(self.seq),
            "--windows", str(self.windows),
            "--steps", str(self.steps),
            "--warmup", str(self.warmup),
            "--dataset", self.dataset,
        ]
        if self.corpus:
            cmd.extend(["--corpus", str(self.corpus)])
        t0 = time.monotonic()
        self._proc = subprocess.Popen(
            cmd,
            env=_build_harness_env(self.seed),
            stdin=subprocess.DEVNULL,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        ready = self._qdir / "ready.json"
        deadline = time.monotonic() + 360.0
        while not ready.is_file():
            if self._proc.poll() is not None:
                tail = log_path.read_text(encoding="utf-8", errors="ignore")[-2000:]
                raise RuntimeError(f"resident harness exited during startup (rc={self._proc.returncode}): {tail}")
            if time.monotonic() > deadline:
                self.close()
                raise TimeoutError("resident harness startup exceeded 360s")
            time.sleep(0.25)
        print(f"[v3:pool] resident worker gen={self._gen} ready in {time.monotonic() - t0:.1f}s", flush=True)

    def run_job(
        self,
        *,
        code_path: Path,
        out_dir: Path,
        prefix_file: Path | None = None,
        dyn_profile_raw: Path | None = None,
        inline_dyn_profile_raw: Path | None = None,
        windows: int | None = None,
        microbench_scope: str | None = None,
        microbench_only: bool = False,
        run_probe: bool = False,
        timeout_s: int = 360,
    ) -> tuple[int, float, str, dict[str, Any] | None]:
        out_dir.mkdir(parents=True, exist_ok=True)
        if self._proc is None or self._proc.poll() is not None:
            self._start()
        assert self._qdir is not None and self._proc is not None
        idx = self._job_idx
        self._job_idx += 1
        payload: dict[str, Any] = {
            "code": str(code_path),
            "out": str(out_dir),
            "windows": int(windows if windows is not None else self.windows),
        }
        if prefix_file and prefix_file.is_file():
            payload["prefix_file"] = str(prefix_file)
        if dyn_profile_raw is not None:
            payload["dyn_profile_raw"] = str(dyn_profile_raw)
        if inline_dyn_profile_raw is not None:
            payload["inline_dyn_profile_raw"] = str(inline_dyn_profile_raw)
        if microbench_scope:
            payload["microbench_scope"] = str(microbench_scope)
        if microbench_only:
            payload["microbench_only"] = True
        if run_probe:
            payload["run_probe"] = True

        t0 = time.monotonic()
        write(self._qdir / f"job{idx}.json", payload)
        done_path = self._qdir / f"done{idx}.json"
        deadline = time.monotonic() + float(timeout_s)
        crashed = False
        timed_out = False
        while not done_path.is_file():
            if self._proc.poll() is not None:
                crashed = True
                break
            if time.monotonic() > deadline:
                timed_out = True
                break
            time.sleep(0.2)
        elapsed = round(time.monotonic() - t0, 2)
        log_tail = ""
        log_path = self._qdir / "worker.log"
        if log_path.is_file():
            log_tail = log_path.read_text(encoding="utf-8", errors="ignore")[-8000:]

        err_info = None
        for r in (0, 1):
            ep = out_dir / f"error_rank{r}.json"
            if ep.is_file():
                err_info = read(ep)
                break

        if timed_out:
            self.close()
            return 124, elapsed, log_tail, err_info or {
                "kind": "runtime_error",
                "message": f"candidate job timed out after {timeout_s}s",
                "traceback": log_tail[-2000:],
            }

        if done_path.is_file():
            done = read(done_path)
            if done.get("fatal"):
                # Wait briefly for graceful worker exit so NPU memory releases completely
                try:
                    self._proc.wait(timeout=30)
                except Exception:
                    pass
                self.close()
            if done.get("ok"):
                return 0, elapsed, log_tail, None
            return 1, elapsed, log_tail, err_info or {
                "kind": "runtime_error",
                "message": "resident candidate reported failure",
                "traceback": log_tail[-2000:],
            }

        # Worker crashed unexpectedly without writing done{idx}.json
        rc = self._proc.returncode if self._proc else 1
        self.close()
        if err_info is None:
            low = log_tail.lower()
            kind = "npu_oom" if ("out of memory" in low or "err00006" in low) else "runtime_error"
            err_info = {
                "kind": kind,
                "message": f"resident worker exited unexpectedly (rc={rc})",
                "traceback": log_tail[-2000:],
            }
        return (rc if rc else 1), elapsed, log_tail, err_info

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._qdir is not None:
                    write(self._qdir / f"job{self._job_idx}.json", None)
                    self._proc.wait(timeout=20)
            except Exception:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=10)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
            self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


def _run_harness_subprocess(
    *,
    code_path: Path,
    out_dir: Path,
    initial: Path,
    seed: int,
    batch: int,
    grad_accum: int,
    seq: int,
    windows: int,
    steps: int,
    warmup: int,
    dataset: str,
    corpus: Path | None,
    prefix_file: Path | None = None,
    dyn_profile_raw: Path | None = None,
    timeout_s: int = 360,
) -> tuple[int, float, str, dict[str, Any] | None]:
    """Execute one candidate `.py` in an isolated dual-NPU torchrun process."""
    out_dir.mkdir(parents=True, exist_ok=True)
    env = _build_harness_env(seed)

    cmd = [
        "torchrun", "--standalone", "--nproc-per-node=2",
        "-m", "rsi_v3.harness",
        "--code", str(code_path),
        "--out", str(out_dir),
        "--initial", str(initial),
        "--seed", str(seed),
        "--batch", str(batch),
        "--grad-accum", str(grad_accum),
        "--seq", str(seq),
        "--windows", str(windows),
        "--steps", str(steps),
        "--warmup", str(warmup),
        "--dataset", dataset,
    ]
    if corpus:
        cmd.extend(["--corpus", str(corpus)])
    if prefix_file and prefix_file.is_file():
        cmd.extend(["--prefix-file", str(prefix_file)])
    if dyn_profile_raw is not None:
        cmd.extend(["--dyn-profile-raw", str(dyn_profile_raw)])

    t0 = time.monotonic()
    proc = subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_s,
    )
    elapsed = round(time.monotonic() - t0, 2)
    log_out = proc.stdout or ""
    (out_dir / "harness.log").write_text(log_out[-40_000:], encoding="utf-8")

    # Prefer structured error_rank0.json / error_rank1.json written by harness.py
    err_info = None
    for r in (0, 1):
        ep = out_dir / f"error_rank{r}.json"
        if ep.is_file():
            err_info = read(ep)
            break
    if proc.returncode != 0 and err_info is None:
        low = log_out.lower()
        kind = "npu_oom" if ("out of memory" in low or "err00006" in low) else "runtime_error"
        err_info = {
            "kind": kind,
            "message": f"torchrun exited rc={proc.returncode}",
            "traceback": log_out[-2000:],
        }
    return proc.returncode, elapsed, log_out, err_info


def run_holdout_v3(
    out_dir: Path,
    *,
    base_code: Path,
    best_code: Path,
    initial_holdout: Path,
    seed: int = 8123,
    batch: int = 2,
    grad_accum: int = 1,
    seq: int = 2048,
    windows: int = 2,
    steps: int = 11,
    warmup: int = 3,
    dataset: str = "corpus",
    corpus: Path | None = None,
) -> dict[str, Any]:
    """Independent seed-8123 AB/BA holdout verification comparing plain seed code vs AI-authored winner."""
    hdir = out_dir / "holdout"
    hdir.mkdir(parents=True, exist_ok=True)
    jobs = [("base1", base_code), ("cand1", best_code), ("cand2", best_code), ("base2", base_code)]
    pool = ResidentHarnessPool(
        work_root=hdir,
        initial=initial_holdout,
        seed=seed,
        batch=batch,
        grad_accum=grad_accum,
        seq=seq,
        windows=windows,
        steps=steps,
        warmup=warmup,
        dataset=dataset,
        corpus=corpus,
    )
    try:
        for name, cpath in jobs:
            rc, dt, _log, err = pool.run_job(
                code_path=cpath,
                out_dir=hdir / name,
                windows=windows,
                timeout_s=360,
            )
            if rc != 0:
                raise RuntimeError(f"holdout {name} failed (rc={rc}): {err}")
            print(f"[v3:holdout] {name} done in {dt:.1f}s", flush=True)
    finally:
        pool.close()

    b1 = evaluate_code_run(hdir / "base1")
    c1 = evaluate_code_run(hdir / "cand1", reference=b1)
    c2 = evaluate_code_run(hdir / "cand2", reference=b1)
    b2 = evaluate_code_run(hdir / "base2", reference=b1)

    fwd_gain = 100.0 * (b1["metrics"]["step_ms"] / c1["metrics"]["step_ms"] - 1.0)
    rev_gain = 100.0 * (b2["metrics"]["step_ms"] / c2["metrics"]["step_ms"] - 1.0)
    base_ms = 0.5 * (b1["metrics"]["step_ms"] + b2["metrics"]["step_ms"])
    cand_ms = 0.5 * (c1["metrics"]["step_ms"] + c2["metrics"]["step_ms"])
    comb_gain = 100.0 * (base_ms / cand_ms - 1.0)
    base_p95 = max(b1["metrics"]["p95_ms"], b2["metrics"]["p95_ms"])
    cand_p95 = max(c1["metrics"]["p95_ms"], c2["metrics"]["p95_ms"])
    confirmed = fwd_gain > 0.0 and rev_gain > 0.0 and cand_p95 <= base_p95 * 1.05

    confirm = {
        "seed": seed,
        "confirmed": confirmed,
        "forward_gain_pct": round(fwd_gain, 3),
        "reverse_gain_pct": round(rev_gain, 3),
        "combined_gain_pct": round(comb_gain, 3),
        "base_step_ms": round(base_ms, 3),
        "cand_step_ms": round(cand_ms, 3),
        "base_tokens_s": round(0.5 * (b1["metrics"]["tokens_s"] + b2["metrics"]["tokens_s"]), 2),
        "cand_tokens_s": round(0.5 * (c1["metrics"]["tokens_s"] + c2["metrics"]["tokens_s"]), 2),
        "base_mfu_pct": round(0.5 * (b1["metrics"]["mfu_pct"] + b2["metrics"]["mfu_pct"]), 3),
        "cand_mfu_pct": round(0.5 * (c1["metrics"]["mfu_pct"] + c2["metrics"]["mfu_pct"]), 3),
        "base_p95_ms": round(base_p95, 3),
        "cand_p95_ms": round(cand_p95, 3),
        "cand_peak_gib": round(max(c1["metrics"]["peak_gib"], c2["metrics"]["peak_gib"]), 3),
        "cand_file": best_code.name,
        "cand_verdicts": c1["verdicts"],
    }
    write(hdir / "confirmation.json", confirm)
    write(out_dir / "confirmation.json", confirm)
    return confirm


def run_v3_campaign(args: argparse.Namespace) -> dict[str, Any]:
    if not os.getenv("NPU_POOL_LEASE"):
        raise RuntimeError("run_v3_campaign requires an active 2-card npu-run lease")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = out_dir / "candidates"
    cand_dir.mkdir(exist_ok=True)

    seed_src = Path(args.seed_code).read_text(encoding="utf-8")
    seed_meta = validate_candidate_source(seed_src)
    seed_copy = cand_dir / "seed.py"
    seed_copy.write_text(seed_src, encoding="utf-8")

    trace_tmp_root = Path(args.trace_tmp_dir) if args.trace_tmp_dir else (out_dir / "_dyn_raw_tmp")
    want_inline_base_prof = bool(args.profile_baseline and not (args.profile_dir and Path(args.profile_dir).is_dir()))
    base_raw_dir = (trace_tmp_root / "dyn_seed") if want_inline_base_prof else None

    pool = ResidentHarnessPool(
        work_root=out_dir,
        initial=Path(args.initial),
        seed=args.seed,
        batch=args.batch,
        grad_accum=args.grad_accum,
        seq=args.seq,
        windows=args.windows,
        steps=args.steps,
        warmup=args.warmup,
        dataset=args.dataset,
        corpus=args.corpus,
    )

    try:
        # 1. Run immutable baseline seed once (with optional inline 5-step profiler right after timing)
        print(f"[v3] evaluating baseline seed: {args.seed_code} (inline_profile={want_inline_base_prof})", flush=True)
        rc, base_dt, _log, err = pool.run_job(
            code_path=seed_copy,
            out_dir=out_dir / "seed",
            inline_dyn_profile_raw=base_raw_dir,
            timeout_s=360,
        )
        if rc != 0:
            raise RuntimeError(f"baseline seed failed (rc={rc}): {err}")

        ev0 = evaluate_code_run(out_dir / "seed")
        base_ms = ev0["metrics"]["step_ms"]
        base_mfu = ev0["metrics"]["mfu_pct"]
        prefix_path = out_dir / "ref_prefix.json"
        write(prefix_path, [r for r in ev0["rows"] if r["step"] <= 3])
        print(f"[v3] baseline PASS ({base_dt:.1f}s): ms={base_ms:.2f} mfu={base_mfu:.2f}% peak={ev0['metrics']['peak_gib']:.2f}GiB", flush=True)

        archive = CodeArchive()
        archive.add(CodeNode(
            id="seed",
            parent_ids=[],
            op_type="seed",
            code_file="candidates/seed.py",
            code_sha256=code_sha256(seed_src),
            ast_meta=seed_meta,
            status="baseline",
            rationale=f"起点源码（{Path(args.seed_code).name}）",
            score=1.0,
            step_ms=base_ms,
            p95_ms=ev0["metrics"]["p95_ms"],
            tokens_s=ev0["metrics"]["tokens_s"],
            mfu_pct=base_mfu,
            peak_gib=ev0["metrics"]["peak_gib"],
            reserved_gib=ev0["metrics"]["reserved_gib"],
            stage_ms=ev0["metrics"]["stage_ms"],
            elapsed_s=base_dt,
        ))

        # Parse initial profiler seed (provided dir OR inline baseline 5-step trace)
        dynamic_profiles: list[dict[str, Any]] = []
        profile_summary = None
        if args.profile_dir and Path(args.profile_dir).is_dir():
            try:
                profile_summary = parse_profiler_dir(Path(args.profile_dir))
            except Exception:
                profile_summary = None
        elif base_raw_dir is not None:
            compact_dir = out_dir / "dyn_profile_seed"
            try:
                parsed = export_and_cleanup_dynamic_trace(base_raw_dir, compact_dir, keep_raw=False)
                parsed["captured_at_round"] = "seed"
                parsed["captured_score"] = 1.0
                parsed["captured_mfu_pct"] = round(base_mfu, 3)
                parsed["trigger_reason"] = "baseline_seed_profile"
                profile_summary = parsed
                archive.nodes[0].dyn_profiled = True
                dynamic_profiles.append(parsed)
                write(compact_dir / "dyn_summary.json", parsed)
                print(
                    f"[v3:dyn-profile] baseline trace ready: shares={parsed.get('wall_shares_pct')} "
                    f"top3={[o['op'] for o in parsed.get('top_ops_ms', [])[:3]]}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[v3:dyn-profile] baseline parse skipped: {exc}", flush=True)

        milestones = tuple(m for m in (40.0, 47.0, 51.0, 53.0, 55.0, 58.0) if m > base_mfu + 1.0)
        dyn_trigger = DynamicProfilerTrigger(
            rel_gain_trigger=0.10,
            mfu_milestones=milestones,
            max_captures=args.max_dyn_profiles,
        ) if args.dyn_profile else None

        # Two-tier bucketed ExperienceMemory (cross-workload platform lessons + same-workload strategy)
        memory_bank: ExperienceMemory | None = None
        memory_ctx: dict[str, Any] = {}
        p_bucket = platform_bucket_key(device=str(ev0["info"].get("device", "Ascend950DT")), cann="9.2.1", torch_ver=str(ev0["info"].get("torch", "2.10")))
        w_bucket = workload_bucket_key(
            device=str(ev0["info"].get("device", "Ascend950DT")),
            cann="9.2.1",
            model="qwen3-8b",
            batch=args.batch,
            grad_accum=args.grad_accum,
            seq=args.seq,
        )
        strategy = MetaStrategy(max_repairs=args.max_repairs)
        if args.memory_file:
            memory_bank = ExperienceMemory(Path(args.memory_file))
            memory_ctx = memory_bank.query(p_key=p_bucket, w_key=w_bucket, max_lessons=8)
            sw = memory_ctx.get("same_workload_frontier") or {}
            if sw.get("strategy"):
                loaded_s = MetaStrategy.from_dict(sw["strategy"])
                strategy = MetaStrategy(
                    version=loaded_s.version,
                    crossover_prob=loaded_s.crossover_prob,
                    max_repairs=max(args.max_repairs, loaded_s.max_repairs),
                    temperature=loaded_s.temperature,
                    playbook=loaded_s.playbook,
                    diagnosis=f"warm_from_same_bucket({sw.get('source', '')})",
                )
            print(
                f"[v3:memory] loaded platform_lessons={len(memory_ctx.get('platform_lessons', []))} "
                f"same_workload_hit={bool(sw)} bucket={w_bucket}",
                flush=True,
            )

        meta_records: list[dict[str, Any]] = []
        n_stages = max(1, int(args.meta_stages))
        rounds_per_stage = max(1, args.rounds // n_stages)

        def _choose_round_scope(round_idx: int) -> str:
            sc = getattr(args, "scope", "full")
            if sc != "auto":
                return sc
            # Auto-scope: once frontier >= 48% MFU, alternate loss/optim kernel focus with full rounds
            cur_best_mfu = float(archive.best_node().mfu_pct or base_mfu)
            if cur_best_mfu < 48.0:
                return "full"
            cycle = ("loss", "optim", "full")
            return cycle[(round_idx - 1) % len(cycle)]

        def _call_llm(messages: list[dict[str, str]], *, temperature: float, thinking: bool) -> tuple[str, dict[str, Any]]:
            return chat_completion(
                messages,
                model=args.model,
                max_tokens=16384 if thinking else 10240,
                temperature=temperature,
                timeout=240,
                disable_thinking=not thinking,
            )

        def _build_propose_messages(op_type: str, parents: list[CodeNode], active_scope: str) -> list[dict[str, str]]:
            p1 = parents[0]
            p1_code = (out_dir / p1.code_file).read_text(encoding="utf-8")
            sys_prompt = build_code_system_prompt(
                batch=args.batch,
                grad_accum=args.grad_accum,
                seq=args.seq,
                scope=active_scope,
            )
            ctx: dict[str, Any] = {
                "operation": op_type,
                "edit_scope": active_scope,
                "meta_strategy_version": strategy.version,
                "engineering_playbook": strategy.playbook,
                "baseline_metrics": {"step_ms": base_ms, "mfu_pct": base_mfu},
                "leaderboard": archive.leaderboard(top_k=4),
                "failure_lessons": archive.failure_lessons(max_items=6),
                "platform_memory_lessons": memory_ctx.get("platform_lessons", []),
                "profiler_bottlenecks": profile_summary,
            }
            if active_scope != "full":
                view = extract_scope_view(p1_code, active_scope)
                ctx["parent_1"] = {
                    "id": p1.id,
                    "mfu_pct": p1.mfu_pct,
                    "step_ms": p1.step_ms,
                    "peak_gib": p1.peak_gib,
                    "reserved_gib": p1.reserved_gib,
                    "stage_ms": p1.stage_ms,
                    "editable_symbols": view["editable_names"],
                    "editable_code": view["editable_code"],
                    "frozen_backbone_signatures": view["frozen_signatures"],
                }
                ctx["instruction"] = (
                    f"请仅针对 scope={active_scope} 输出新的局部实现代码（强烈鼓励探索 @triton.jit 融合算子或异步流重叠），"
                    "无需重复未修改的主干函数。框架将通过 AST 自动拼装回完整文件，并先运行 5 秒微基准精度与耗时预检。"
                )
            else:
                ctx["parent_1"] = {
                    "id": p1.id,
                    "mfu_pct": p1.mfu_pct,
                    "step_ms": p1.step_ms,
                    "peak_gib": p1.peak_gib,
                    "reserved_gib": p1.reserved_gib,
                    "stage_ms": p1.stage_ms,
                    "code": p1_code,
                }
                if op_type == "crossover" and len(parents) >= 2:
                    p2 = parents[1]
                    ctx["parent_2"] = {
                        "id": p2.id,
                        "mfu_pct": p2.mfu_pct,
                        "step_ms": p2.step_ms,
                        "diff_vs_its_parent": p2.diff_vs_parent,
                        "code": (out_dir / p2.code_file).read_text(encoding="utf-8"),
                    }
                    ctx["instruction"] = "请融合 parent_1 与 parent_2 中互补的高效代码改动，输出一份干净、完整的新源码。"
                else:
                    ctx["instruction"] = "请在 parent_1 的源码基础上做出有明确性能收益的代码/算子级优化，避免重复 failure_lessons 中的错误。"

            return [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(ctx, ensure_ascii=False)},
            ]

        def _build_repair_messages(
            buggy_code: str,
            parent_code: str,
            err: dict[str, Any],
            rationale: str,
            active_scope: str,
        ) -> list[dict[str, str]]:
            sys_prompt = build_code_system_prompt(
                batch=args.batch,
                grad_accum=args.grad_accum,
                seq=args.seq,
                scope=active_scope,
            )
            if active_scope != "full":
                ctx = {
                    "operation": "scoped_repair",
                    "edit_scope": active_scope,
                    "original_rationale": rationale,
                    "error": err,
                    "buggy_scoped_patch": buggy_code,
                    "fallback_parent_scope": extract_scope_view(parent_code, active_scope)["editable_code"],
                    "instruction": (
                        "上述局部算子补丁在 AST 拼接、微基准预检、探针或双卡评测中失败。请依据 error 中的精确报错堆栈与数值偏差，"
                        "修复局部补丁代码（仅返回该局部作用域的新增 import、@triton.jit 核函数与目标函数，不要输出无关主干）。"
                    ),
                }
            else:
                ctx = {
                    "operation": "repair",
                    "original_rationale": rationale,
                    "error": err,
                    "buggy_code": buggy_code,
                    "fallback_parent_code": parent_code,
                    "instruction": (
                        "上述候选代码在沙箱、非平凡权重探针或双卡实机运行/验证失败。请依据 error 中的精确堆栈或校验偏差，"
                        "定位根因并修复 buggy_code（尽量保留原优化意图；若是显存 OOM 请适当提高 recompute 或改用更省显存实现）。"
                        "返回完整的修复后 JSON {rationale, code}。"
                    ),
                }
            return [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": json.dumps(ctx, ensure_ascii=False)},
            ]

        def _eval_and_record(
            node_id: str,
            op_type: str,
            parents: list[CodeNode],
            rationale: str,
            code_text: str,
            tokens_used: int,
            *,
            mb_scope: str | None = None,
        ) -> CodeNode:
            cpath = cand_dir / f"{node_id}.py"
            cpath.write_text(code_text, encoding="utf-8")
            p0 = parents[0]
            p0_code = (out_dir / p0.code_file).read_text(encoding="utf-8")
            diff_str = compute_unified_diff(p0_code, code_text, p0.code_file, f"candidates/{node_id}.py")

            try:
                ast_meta = validate_candidate_source(code_text)
            except ValueError as exc:
                node = CodeNode(
                    id=node_id,
                    parent_ids=[p.id for p in parents],
                    op_type=op_type,
                    code_file=f"candidates/{node_id}.py",
                    code_sha256=code_sha256(code_text),
                    ast_meta={},
                    status="sandbox_rejected",
                    rationale=rationale,
                    diff_vs_parent=diff_str,
                    error={"kind": "sandbox_rejected", "message": str(exc)},
                    tokens_used=tokens_used,
                    thinking_enabled=args.thinking,
                    meta_version=strategy.version,
                )
                archive.add(node)
                print(f"[v3] {node_id} SANDBOX_REJECTED: {exc}", flush=True)
                return node

            rc, dt, _log, err_info = pool.run_job(
                code_path=cpath,
                out_dir=out_dir / node_id,
                prefix_file=prefix_path,
                microbench_scope=mb_scope,
                run_probe=bool(args.probe),
                timeout_s=300,
            )

            # Check Step-3 early stop verdict
            vpath = out_dir / node_id / "verdict.json"
            if vpath.is_file() and read(vpath).get("stop"):
                reason = read(vpath).get("reason", "step3_early_stop")
                node = CodeNode(
                    id=node_id,
                    parent_ids=[p.id for p in parents],
                    op_type=op_type,
                    code_file=f"candidates/{node_id}.py",
                    code_sha256=code_sha256(code_text),
                    ast_meta=ast_meta,
                    status="verify_failed",
                    rationale=rationale,
                    diff_vs_parent=diff_str,
                    error={"kind": "verify_failed", "message": reason},
                    tokens_used=tokens_used,
                    elapsed_s=dt,
                    thinking_enabled=args.thinking,
                    meta_version=strategy.version,
                )
                archive.add(node)
                print(f"[v3] {node_id} EARLY_STOP_VERIFY_FAIL ({dt:.1f}s): {reason}", flush=True)
                return node

            if rc != 0:
                kind = (err_info or {}).get("kind", "runtime_error")
                node = CodeNode(
                    id=node_id,
                    parent_ids=[p.id for p in parents],
                    op_type=op_type,
                    code_file=f"candidates/{node_id}.py",
                    code_sha256=code_sha256(code_text),
                    ast_meta=ast_meta,
                    status=kind,
                    rationale=rationale,
                    diff_vs_parent=diff_str,
                    error=err_info or {"kind": kind, "message": f"rc={rc}"},
                    tokens_used=tokens_used,
                    elapsed_s=dt,
                    thinking_enabled=args.thinking,
                    meta_version=strategy.version,
                )
                archive.add(node)
                print(f"[v3] {node_id} EXEC_FAIL ({kind}, {dt:.1f}s): {(err_info or {}).get('message', '')[:160]}", flush=True)
                return node

            try:
                ev = evaluate_code_run(out_dir / node_id, reference=ev0)
                m = ev["metrics"]
                score = round(base_ms / m["step_ms"], 6)
                p95_ok = m["p95_ms"] <= ev0["metrics"]["p95_ms"] * 1.05
                prev_best = float(archive.best_node().score or 1.0)
                if not p95_ok:
                    st = "p95_warn"
                elif score > prev_best:
                    st = "improved"
                else:
                    st = "passed"
                node = CodeNode(
                    id=node_id,
                    parent_ids=[p.id for p in parents],
                    op_type=op_type,
                    code_file=f"candidates/{node_id}.py",
                    code_sha256=code_sha256(code_text),
                    ast_meta=ast_meta,
                    status=st,
                    rationale=rationale,
                    diff_vs_parent=diff_str,
                    score=score,
                    step_ms=m["step_ms"],
                    p95_ms=m["p95_ms"],
                    tokens_s=m["tokens_s"],
                    mfu_pct=m["mfu_pct"],
                    peak_gib=m["peak_gib"],
                    reserved_gib=m["reserved_gib"],
                    stage_ms=m["stage_ms"],
                    verdicts=ev["verdicts"],
                    tokens_used=tokens_used,
                    elapsed_s=dt,
                    thinking_enabled=args.thinking,
                    meta_version=strategy.version,
                )
                archive.add(node)
                fs = ev["verdicts"].get("final_state", {})
                print(
                    f"[v3] {node_id} {st.upper()} ({dt:.1f}s) ms={m['step_ms']:.2f} mfu={m['mfu_pct']:.2f}% "
                    f"peak={m['peak_gib']:.2f}/{m['reserved_gib']:.2f}GiB pcos={fs.get('param_cosine')} "
                    f"triton={ast_meta.get('triton_kernels')} | {rationale[:80]}",
                    flush=True,
                )
                return node
            except Exception as exc:
                node = CodeNode(
                    id=node_id,
                    parent_ids=[p.id for p in parents],
                    op_type=op_type,
                    code_file=f"candidates/{node_id}.py",
                    code_sha256=code_sha256(code_text),
                    ast_meta=ast_meta,
                    status="verify_failed",
                    rationale=rationale,
                    diff_vs_parent=diff_str,
                    error={"kind": "verify_failed", "message": str(exc)},
                    tokens_used=tokens_used,
                    elapsed_s=dt,
                    thinking_enabled=args.thinking,
                    meta_version=strategy.version,
                )
                archive.add(node)
                print(f"[v3] {node_id} VERIFY_FAIL ({dt:.1f}s): {exc}", flush=True)
                return node

        def _maybe_dynamic_profile(node: CodeNode) -> None:
            nonlocal profile_summary
            if dyn_trigger is None or node.status not in ("improved", "passed") or node.score is None or node.mfu_pct is None:
                return
            should, trig_reason = dyn_trigger.should_capture(score=float(node.score), mfu_pct=float(node.mfu_pct))
            if not should:
                return
            raw_dir = trace_tmp_root / f"dyn_{node.id}"
            compact_dir = out_dir / f"dyn_profile_{node.id}"
            print(f"[v3:dyn-profile] triggered at {node.id} ({trig_reason}, mfu={node.mfu_pct:.2f}%)", flush=True)
            rc, dt, _log, err = pool.run_job(
                code_path=out_dir / node.code_file,
                out_dir=compact_dir,
                dyn_profile_raw=raw_dir,
                windows=1,
                timeout_s=300,
            )
            if rc != 0:
                print(f"[v3:dyn-profile] skipped at {node.id}: {err}", flush=True)
                return
            try:
                parsed = export_and_cleanup_dynamic_trace(raw_dir, compact_dir, keep_raw=False)
                enriched = dyn_trigger.record_capture(
                    round_id=node.id,
                    score=float(node.score),
                    mfu_pct=float(node.mfu_pct),
                    summary=parsed,
                    prev_summary=profile_summary,
                )
                enriched["trigger_reason"] = trig_reason
                profile_summary = enriched
                node.dyn_profiled = True
                dynamic_profiles.append(enriched)
                write(compact_dir / "dyn_summary.json", enriched)
                print(
                    f"[v3:dyn-profile] refreshed at {node.id}: shares={enriched.get('wall_shares_pct')} "
                    f"top3={[o['op'] for o in enriched.get('top_ops_ms', [])[:3]]}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[v3:dyn-profile] parse skipped at {node.id}: {exc}", flush=True)

        # 2. Multi-stage inner code evolution + outer LLM meta-evolution loop
        t_campaign_start = time.monotonic()
        max_wall_s = float(args.max_wall_minutes) * 60.0 if args.max_wall_minutes and args.max_wall_minutes > 0 else 0.0
        deadline_hit = False
        cur_round = 1
        prev_tel: dict[str, Any] | None = None
        prev_strategy = strategy

        for stage_i in range(n_stages):
            if deadline_hit:
                break
            stage_start_idx = len(archive.nodes)
            stage_rounds = (args.rounds - cur_round + 1) if stage_i == n_stages - 1 else rounds_per_stage

            for _ in range(stage_rounds):
                if max_wall_s > 0.0 and (time.monotonic() - t_campaign_start) >= max_wall_s:
                    print(f"[v3] soft wall-clock deadline reached ({args.max_wall_minutes:.1f} min); finalizing cleanly", flush=True)
                    deadline_hit = True
                    break
                rid = f"r{cur_round:02d}"
                active_scope = _choose_round_scope(cur_round)
                cur_round += 1
                op_type, parents = archive.select_parents(crossover_prob=0.0 if active_scope != "full" else strategy.crossover_prob)
                p0_code = (out_dir / parents[0].code_file).read_text(encoding="utf-8")
                msgs = _build_propose_messages(op_type, parents, active_scope)

                # Generate valid, non-duplicate code (splicing scoped patch via AST when active_scope != 'full')
                rationale, raw_patch_or_code, code_text, tok_used = "", "", "", 0
                for gen_try in range(2):
                    try:
                        reply, usage = _call_llm(msgs, temperature=strategy.temperature, thinking=args.thinking)
                    except Exception as exc:
                        print(f"[v3] {rid} LLM call error (try {gen_try+1}): {exc}", flush=True)
                        continue
                    tok_used += int(usage.get("total_tokens", 0))
                    try:
                        rationale, raw_patch_or_code = extract_code_proposal(reply)
                        if active_scope != "full":
                            code_text = splice_scoped_patch(p0_code, raw_patch_or_code, scope=active_scope)
                        else:
                            code_text = raw_patch_or_code
                        if archive.has_code(code_text):
                            msgs.append({"role": "assistant", "content": reply[:1500]})
                            msgs.append({"role": "user", "content": "该代码与历史节点完全重复，请提出一个不同的实质性优化代码改动。"})
                            continue
                        break
                    except ValueError as exc:
                        msgs.append({"role": "assistant", "content": reply[:1000]})
                        msgs.append({
                            "role": "user",
                            "content": (
                                f"回复解析或 AST 拼装失败（{exc}）。请严格返回合法 JSON {{\"rationale\": \"...\", \"code\": \"...\"}}，"
                                "或先写一行 `RATIONALE: 一句话说明` 再紧跟一个完整的 ```python ... ``` 代码块。"
                            ),
                        })
                else:
                    print(f"[v3] {rid} skipped: unable to get unique parseable code", flush=True)
                    continue

                # Optional rapid 5-second single-kernel micro-bench pre-gate + fast self-repair loop
                mb_scope = active_scope if (args.microbench and active_scope in ("loss", "optim")) else None
                if mb_scope is not None:
                    mb_fix = 0
                    while mb_fix <= args.max_mb_repairs:
                        tmp_path = cand_dir / f"_{rid}_mb{mb_fix}.py"
                        tmp_path.write_text(code_text, encoding="utf-8")
                        mb_rc, mb_dt, _log_mb, mb_err = pool.run_job(
                            code_path=tmp_path,
                            out_dir=out_dir / f"_{rid}_mb{mb_fix}",
                            microbench_scope=mb_scope,
                            microbench_only=True,
                            timeout_s=90,
                        )
                        if mb_rc == 0:
                            mb_info = read(out_dir / f"_{rid}_mb{mb_fix}" / "microbench.json") or {}
                            print(
                                f"[v3:microbench] {rid} PASS (try {mb_fix}, {mb_dt:.1f}s) "
                                f"scope={mb_scope} info={ {k: v for k, v in mb_info.items() if k in ('cand_ms','ref_ms','loss_rel','grad_h_cos','max_p_err')} }",
                                flush=True,
                            )
                            break
                        print(
                            f"[v3:microbench] {rid} FAIL (try {mb_fix}, {mb_dt:.1f}s): "
                            f"{(mb_err or {}).get('message', '')[:160]}",
                            flush=True,
                        )
                        if mb_fix >= args.max_mb_repairs:
                            break
                        mb_fix += 1
                        rep_msgs = _build_repair_messages(
                            raw_patch_or_code if active_scope != "full" else code_text,
                            p0_code,
                            mb_err or {"kind": "microbench_failed", "message": f"rc={mb_rc}"},
                            rationale,
                            active_scope,
                        )
                        try:
                            rep_reply, rep_usage = _call_llm(rep_msgs, temperature=0.2, thinking=args.thinking)
                            tok_used += int(rep_usage.get("total_tokens", 0))
                            rationale, raw_patch_or_code = extract_code_proposal(rep_reply)
                            code_text = (
                                splice_scoped_patch(p0_code, raw_patch_or_code, scope=active_scope)
                                if active_scope != "full"
                                else raw_patch_or_code
                            )
                        except Exception as exc:
                            print(f"[v3:microbench] {rid} repair parse error: {exc}", flush=True)
                            break

                node = _eval_and_record(
                    rid,
                    f"scoped_{active_scope}" if active_scope != "full" else op_type,
                    parents,
                    rationale,
                    code_text,
                    tok_used,
                    mb_scope=mb_scope,
                )

                # Execution-Feedback Self-Repair Loop if candidate failed compile / OOM / runtime / probe / verify
                repair_k = 0
                while node.status not in ("improved", "passed", "p95_warn") and repair_k < strategy.max_repairs:
                    if max_wall_s > 0.0 and (time.monotonic() - t_campaign_start) >= max_wall_s:
                        deadline_hit = True
                        break
                    repair_k += 1
                    fix_id = f"{rid}_fix{repair_k}"
                    rep_msgs = _build_repair_messages(
                        raw_patch_or_code if active_scope != "full" else code_text,
                        p0_code,
                        node.error,
                        rationale,
                        active_scope,
                    )
                    try:
                        rep_reply, rep_usage = _call_llm(rep_msgs, temperature=0.2, thinking=args.thinking)
                        fix_tok = int(rep_usage.get("total_tokens", 0))
                        fix_rat, fix_raw = extract_code_proposal(rep_reply)
                        fix_code = (
                            splice_scoped_patch(p0_code, fix_raw, scope=active_scope)
                            if active_scope != "full"
                            else fix_raw
                        )
                        if archive.has_code(fix_code):
                            break
                        raw_patch_or_code = fix_raw
                        code_text = fix_code
                        rationale = fix_rat
                        node = _eval_and_record(
                            fix_id,
                            "repair",
                            [node],
                            fix_rat,
                            fix_code,
                            fix_tok,
                            mb_scope=mb_scope,
                        )
                    except Exception as exc:
                        print(f"[v3] {fix_id} repair generation error: {exc}", flush=True)
                        break

                _maybe_dynamic_profile(node)

                # Persist checkpoint after every round so long runs never lose progress
                write(out_dir / "campaign_v3.json", {
                    "version": "rsi-v3-code",
                    "config": {
                        "rounds": args.rounds,
                        "meta_stages": n_stages,
                        "batch": args.batch,
                        "grad_accum": args.grad_accum,
                        "seq": args.seq,
                        "dataset": args.dataset,
                        "model": args.model,
                        "thinking": args.thinking,
                        "seed_code": str(args.seed_code),
                        "memory_limit_gib": round(ev0["info"]["memory_bytes"] / (2**30), 2),
                    },
                    "strategy_final": strategy.to_dict(),
                    "meta_evolution": meta_records,
                    "dynamic_profiles": dynamic_profiles,
                    "nodes": archive.to_list(),
                })

            # Stage audit + True LLM Outer-Loop Meta-Evolution
            stage_nodes = [n.to_dict() for n in archive.nodes[stage_start_idx:]]
            tel = compute_stage_telemetry(stage_nodes, base_mfu=base_mfu)
            stage_entry: dict[str, Any] = {
                "stage": stage_i,
                "strategy": strategy.to_dict(),
                "telemetry": tel,
            }
            if prev_tel is not None:
                accepted, decision = pareto_judge_meta(prev_strategy, strategy, prev_tel, tel)
                stage_entry["pareto_accepted"] = accepted
                stage_entry["pareto_decision"] = decision
                print(f"[v3:meta] stage={stage_i} {decision}", flush=True)
                if not accepted:
                    strategy = prev_strategy
                else:
                    prev_tel = tel
                    prev_strategy = strategy
            else:
                prev_tel = tel
                prev_strategy = strategy

            if stage_i < n_stages - 1 and not deadline_hit:
                try:
                    nxt_strat, meta_info = evolve_meta_strategy_llm(
                        strategy,
                        stage_telemetry=tel,
                        leaderboard=archive.leaderboard(top_k=4),
                        failure_lessons=archive.failure_lessons(max_items=6),
                        profiler_summary=profile_summary,
                        llm_call=lambda ms: _call_llm(ms, temperature=0.25, thinking=args.thinking),
                    )
                    stage_entry["next_strategy"] = nxt_strat.to_dict()
                    stage_entry["meta_llm"] = meta_info
                    print(
                        f"[v3:meta] stage={stage_i} LLM evolved v{strategy.version}->v{nxt_strat.version}: "
                        f"{nxt_strat.diagnosis[:120]}",
                        flush=True,
                    )
                    strategy = nxt_strat
                except Exception as exc:
                    print(f"[v3:meta] meta-evolution skipped: {exc}", flush=True)

            meta_records.append(stage_entry)
            save_meta_ledger(out_dir / "meta_ledger.jsonl", stage_entry)

    finally:
        pool.close()

    result = {
        "version": "rsi-v3-code",
        "config": {
            "rounds": args.rounds,
            "meta_stages": n_stages,
            "batch": args.batch,
            "grad_accum": args.grad_accum,
            "seq": args.seq,
            "dataset": args.dataset,
            "model": args.model,
            "thinking": args.thinking,
            "scope": args.scope,
            "probe": bool(args.probe),
            "microbench": bool(args.microbench),
            "seed_code": str(args.seed_code),
            "memory_limit_gib": round(ev0["info"]["memory_bytes"] / (2**30), 2),
        },
        "strategy_final": strategy.to_dict(),
        "meta_evolution": meta_records,
        "dynamic_profiles": dynamic_profiles,
        "nodes": archive.to_list(),
    }
    write(out_dir / "campaign_v3.json", result)

    if memory_bank is not None:
        ing = memory_bank.ingest_campaign(
            result,
            source_name=out_dir.name,
            device=str(ev0["info"].get("device", "Ascend950DT")),
            cann="9.2.1",
            torch_ver=str(ev0["info"].get("torch", "2.10")),
        )
        memory_bank.save()
        print(f"[v3:memory] persisted {ing} to {args.memory_file}", flush=True)

    # Optional independent seed-8123 AB/BA Holdout confirmation
    best = archive.best_node()
    if args.holdout_initial and Path(args.holdout_initial).is_file() and best.id != "seed":
        confirm = run_holdout_v3(
            out_dir,
            base_code=seed_copy,
            best_code=out_dir / best.code_file,
            initial_holdout=Path(args.holdout_initial),
            seed=args.holdout_seed,
            batch=args.batch,
            grad_accum=args.grad_accum,
            seq=args.seq,
            windows=args.windows,
            steps=args.steps,
            warmup=args.warmup,
            dataset=args.dataset,
            corpus=args.corpus,
        )
        result["holdout_confirmation"] = confirm
        write(out_dir / "campaign_v3.json", result)

    # Auto-render static data-driven code-diff acceptance report
    try:
        from rsi_v3.report_v3 import parse_v3_dir, render_v3_html
        parsed = parse_v3_dir(out_dir)
        if parsed:
            (out_dir / "report.html").write_text(render_v3_html([parsed]), encoding="utf-8")
    except Exception:
        pass

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Ascend RSI v3: Open-ended Code-Level RSI CLI")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed-code", type=Path, default=Path(__file__).resolve().parent / "seeds/plain_baseline.py")
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--holdout-initial", type=Path, default=None)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--meta-stages", type=int, default=2)
    parser.add_argument("--max-repairs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7123)
    parser.add_argument("--holdout-seed", type=int, default=8123)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--windows", type=int, default=2)
    parser.add_argument("--steps", type=int, default=11)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--dataset", choices=["synthetic", "corpus"], default="corpus")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument("--profile-dir", type=Path, default=None)
    parser.add_argument("--profile-baseline", action="store_true")
    parser.add_argument("--trace-tmp-dir", type=Path, default=None)
    parser.add_argument("--max-dyn-profiles", type=int, default=2)
    parser.add_argument("--max-wall-minutes", type=float, default=0.0)
    parser.add_argument("--scope", choices=["full", "loss", "optim", "attn", "auto"], default="full")
    parser.add_argument("--microbench", action="store_true")
    parser.add_argument("--max-mb-repairs", type=int, default=3)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--memory-file", type=Path, default=None)
    parser.add_argument("--holdout-only", action="store_true")
    parser.add_argument("--best-code", type=Path, default=None)
    parser.add_argument("--no-dyn-profile", action="store_true")
    parser.add_argument("--model", type=str, default=os.environ.get("RSI_CODE_MODEL", DEFAULT_MODEL))
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--no-thinking", action="store_true")
    args = parser.parse_args()
    args.dyn_profile = not args.no_dyn_profile
    args.thinking = bool(args.thinking and not args.no_thinking)

    if args.holdout_only:
        out_dir = Path(args.out)
        base_code = Path(args.seed_code)
        best_code = Path(args.best_code) if args.best_code else None
        if best_code is None:
            camp = read(out_dir / "campaign_v3.json")
            passing = [n for n in camp["nodes"] if n.get("status") in ("baseline", "improved", "passed") and n.get("score") is not None]
            winner = max(passing, key=lambda n: float(n["score"]))
            best_code = out_dir / winner["code_file"]
        confirm = run_holdout_v3(
            out_dir,
            base_code=base_code,
            best_code=best_code,
            initial_holdout=Path(args.holdout_initial or args.initial),
            seed=args.holdout_seed,
            batch=args.batch,
            grad_accum=args.grad_accum,
            seq=args.seq,
            windows=args.windows,
            steps=args.steps,
            warmup=args.warmup,
            dataset=args.dataset,
            corpus=args.corpus,
        )
        camp_p = out_dir / "campaign_v3.json"
        if camp_p.is_file():
            camp = read(camp_p)
            camp["holdout_confirmation"] = confirm
            write(camp_p, camp)
        print(
            f"RSI_V3_HOLDOUT confirmed={confirm['confirmed']} gain=+{confirm['combined_gain_pct']:.2f}% "
            f"mfu={confirm['base_mfu_pct']:.2f}%->{confirm['cand_mfu_pct']:.2f}% "
            f"ms={confirm['base_step_ms']:.2f}->{confirm['cand_step_ms']:.2f}",
            flush=True,
        )
        return

    res = run_v3_campaign(args)
    nodes = res["nodes"]
    passing = [n for n in nodes if n["status"] in ("baseline", "improved", "passed") and n["score"] is not None]
    best = max(passing, key=lambda n: float(n["score"]))
    print(
        f"RSI_V3_DONE nodes={len(nodes)-1} best={best['id']} score={best['score']:.4f} "
        f"mfu={best['mfu_pct']:.2f}% ms={best['step_ms']:.2f} "
        f"triton={best['ast_meta'].get('triton_kernels', [])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
