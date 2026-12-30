"""Dynamic prompt builders & robust code proposal parser for standalone Ascend RSI v3.

Renders hardware, software stack, model geometry, and workload dynamically from TaskSpec +
auto-detected runtime environment, plus supports anti-repetition dead-end ban injection.
"""
from __future__ import annotations

import json
import re
from typing import Any

from rsi_v3.archive import CodeArchive, CodeNode
from rsi_v3.meta_agent import MetaStrategy
from rsi_v3.sandbox import extract_scope_view
from rsi_v3.task_spec import TaskSpec


def build_platform_api_card(
    *,
    batch: int = 2,
    grad_accum: int = 1,
    seq: int = 2048,
    spec: TaskSpec | None = None,
    env_info: dict[str, Any] | None = None,
) -> str:
    sp = spec or TaskSpec(batch=batch, grad_accum=grad_accum, seq=seq)
    b = int(batch if spec is None else sp.batch)
    ga = int(grad_accum if spec is None else sp.grad_accum)
    s = int(seq if spec is None else sp.seq)
    ws = int(sp.world_size)
    global_tokens = ws * b * ga * s
    env = env_info or {}
    dev = env.get("device") if env.get("device") not in (None, "", "unknown") else "Ascend950DT_9582"
    cann = env.get("cann") if env.get("cann") not in (None, "", "unknown") else "9.2.1"
    torch_v = env.get("torch") if env.get("torch") not in (None, "", "unknown") else "2.10.0"
    triton_v = env.get("triton") if env.get("triton") not in (None, "", "unknown") else "3.6.0"
    tf_v = env.get("transformers") if env.get("transformers") not in (None, "", "unknown") else "5.19.0"
    cores = env.get("cube_cores") or 32
    mem_gib = env.get("memory_gib") or 91.75
    peak_tf = sp.peak_tflops_per_card

    return f"""=== 目标平台与硬约束 ===
1. 硬件: {ws} × {dev}, 每卡 {cores} Cube 核 ({peak_tf:.0f} TFLOPS BF16), 单卡物理 HBM {mem_gib:.2f} GiB。
2. 软件栈: CANN {cann}, PyTorch {torch_v}, Triton-Ascend {triton_v} (支持 @triton.jit), transformers {tf_v}, FSDPTurbo (native FSDP2)。
3. 模型: {sp.model_name} ({sp.layers} 层, hidden={sp.hidden_size}, intermediate={sp.intermediate_size}, {sp.heads} Q-heads / {sp.kv_heads} KV-heads, head_dim={sp.head_dim}, vocab={sp.vocab_size})。
4. 负载: world_size={ws}, batch={b}, grad_accum={ga}, seq={s} (每步全局 {global_tokens:,} tokens), BF16 参数 / FP32 梯度规约, 标准解耦 AdamW (lr={sp.lr}, betas={sp.betas}, eps={sp.eps}, wd={sp.weight_decay}, max_norm={sp.max_grad_norm})。

=== 可用底层接口速查（无现成封装开关，需自行编写正确实现与反向） ===
- 模型结构路径说明:
  - FSDPTurbo 包装前: `network.model.layers[0..{sp.layers - 1}]`, `network.model.norm`, `network.lm_head`
  - FSDPTurbo 包装后 (`model = FSDPTurbo(fsdp_cfg, network)`): `model.model.model.layers[0..{sp.layers - 1}]`, `model.model.model.norm`, `model.model.lm_head`
  - `transformers 5.x` 中 `Qwen3DecoderLayer.forward` 直接返回单个 tensor `hidden_states`（非 tuple）；`Qwen3Attention` 使用 `self.config.num_attention_heads` / `self.config.num_key_value_heads` / `self.head_dim`（无 `self.num_heads` 属性）
- FSDP2 调度 (包装后的 `layers = model.model.model.layers` 及 `model.model`):
  - `layer.set_modules_to_forward_prefetch([layers[j], ...])`（支持逐层非对称窗口）
  - `layer.set_modules_to_backward_prefetch([layers[j], ...])`（支持逐层非对称窗口）
  - `layer.set_reshard_after_forward(bool, recurse=False)`
  - `model.model.set_force_sum_reduction_for_comms(True)` 与 `layer.set_force_sum_reduction_for_comms(True)`
- torch_npu 融合算子与异步流 (禁止 import fsdp_turbo.ops.*，避免权限报错):
  - 重要性能提示：`npu_fusion_attention`、`npu_rms_norm`、`npu_swiglu` 在 `torch_npu 2.10` 中**已内置原生 C++ NPU 反向**，直接调用即可获得融合反向；切勿用自定义 Python `torch.autograd.Function` 包裹它们（手写 Python 反向会退化为大量 Mul/Add/Cast/SplitV 碎片算子，损失 >150ms）。仅 `npu_add_rms_norm` 与 `npu_rotary_mul` 需自定义 `torch.autograd.Function` 反向。
  - 异步多流重叠: 可用 `torch.npu.Stream(device=device)`（按 device 缓存，勿每步新建）配合 `torch.npu.Event()` 在 `lm_head` 分块矩阵乘（Cube 流）与 Triton 在线 Softmax 向量流（Vector 流）之间重叠；严格遵守全局梯度裁剪契约——`max_norm={sp.max_grad_norm}` 要求全参数梯度就绪后统一缩放，禁止在反向中途提前执行 `opt.step()`。
  - FlashAttention: 通过 `transformers.modeling_utils.ALL_ATTENTION_FUNCTIONS.register(name, fn)` 注册后设 `network.config._attn_implementation = name`；
    `fn(module, query, key, value, attention_mask=None, *, scaling=None, dropout=0.0, is_causal=True, **kwargs) -> (out, None)`，内部调用:
    `mask = torch.triu(torch.ones((2048, 2048), device=query.device), diagonal=1).bool()` (按 device 缓存；**CANN 9.2.1 硬性要求**：`sparse_mode=3` 压缩因果模式下，无论实际序列长度 `s` 是 64、2048 还是 4096，`atten_mask` 形状都必须固定为 `(2048, 2048)`，否则报 `EZ0010`),
    `out = torch_npu.npu_fusion_attention(query, key, value, query.shape[1], "BNSD", pse=None, padding_mask=None, atten_mask=mask if is_causal else None, actual_seq_qlen=None, actual_seq_kvlen=None, scale=scaling, keep_prob=1.0-dropout, inner_precise=0, sparse_mode=3 if is_causal else 0)[0].transpose(1, 2)`
    [注意: `npu_fusion_attention` 原生支持 GQA（直接传 Q 与 KV 头，无需 `repeat_interleave`）；若重写 `Qwen3Attention.forward`，必须严格保持 Qwen3 原顺序：**先对 Q/K 执行 `q_norm`/`k_norm`，再转 BNSD 执行 RoPE**]
  - RMSNorm: 直接调用 `torch_npu.npu_rms_norm(x, layer.weight, epsilon=layer.variance_epsilon)[0]`（自带原生融合反向）
  - Fused Add+RMSNorm: `output, rstd, summed = torch_npu.npu_add_rms_norm(x, residual, weight, eps)`（须谨慎实现自定义 FP32 精确反向；若无明显收益不建议强行手写以防残差梯度断流）
  - Fused RoPE: 替换 `transformers.models.qwen3.modeling_qwen3.apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1)`，先做 `c = cos.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()`, `s = sin.unsqueeze(unsqueeze_dim).to(q.dtype).contiguous()`，前向 `torch_npu.npu_rotary_mul(x.contiguous(), c, s, rotary_mode="half")`，反向用 `-s`
  - SwiGLU: 直接调用 `torch_npu.npu_swiglu(gate_up_cat, dim=-1)`（自带原生融合反向；输入最后一维为 `[gate, up]`）
  - 融合 AdamW: `torch_npu.npu_apply_adam_w(beta1**(t-1), beta2**(t-1), lr, wd, beta1, beta2, eps, g, None, False, False, out=(w, m, v))`
    [注意: 传入 `beta^(t-1)` 而非 `beta^t`；首次 step 调一次 `opt.step()` 初始化所有 DTensor 状态，后续步在 `with torch.no_grad():` 下原地更新 `p.to_local()`, `exp_avg.to_local()`, `exp_avg_sq.to_local()` 并将 `s["step"]` 递增 1]
- 权重结构级优化 (必须在 `FSDPTurbo(fsdp_cfg, network)` 之前执行，严格保持总参数量不变且动态读取模块维度以兼容同构小模型探针):
  - `mlp.gate_proj` + `mlp.up_proj` -> 单 `gate_up_proj` GEMM + 直接 `torch_npu.npu_swiglu`
  - `q_proj/k_proj/v_proj` -> 单 `qkv_proj` GEMM（严格先 `q_norm/k_norm` 后转 BNSD 执行 RoPE + 原生 GQA）
- 自定义 Triton-Ascend 算子 (`triton {triton_v}` 原生运行于 Ascend AI Vector 核):
  - 允许 `import triton`, `import triton.language as tl` 编写 `@triton.jit` 算子（标准 `tl.program_id`, `tl.arange`, `tl.load`, `tl.store`, `tl.max`, `tl.sum`, `tl.exp`, `tl.where`, `tl.constexpr`）
  - 典型高收益方向：(1) 词表分块在线 Softmax / Cut Cross-Entropy（Cube 算 `h @ W_tile.T`，`@triton.jit` 在 Vector 核做在线 logsumexp 合并与反向梯度 `softmax - one_hot`，彻底省掉 `grad_checkpoint` 重算与全量 FP32 logits 峰值）；(2) 自定义 `@triton.jit` 融合多张量 AdamW 或元素级算子（注意 Ascend 单核 UB 有限，2D tile 宜控制在 `BR=32..64, BV=256..1024`，1D `BLOCK=1024..4096`，且张量 `.contiguous()`）
- 同步消除的批量梯度裁剪:
  - 对本地 FP32 梯度分片用 `torch._foreach_norm(grads)` + `dist.all_reduce(local_sq, SUM)` + `clip_coeff = torch.clamp(max_norm / (total_norm + 1e-6), max=1.0)` + `torch._foreach_mul_(grads, clip_coeff)`；仅当 `return_norm=True` 时调用 `.item()`

=== 不可绕过的评测契约 ===
1. 必须导出三个顶层函数:
   - setup_model(network, fsdp_cfg, device, rank) -> (fsdp_model, optimizer)
   - compute_loss(model, x, y) -> scalar_loss_tensor (requires_grad=True)
   - clip_and_step(model, opt, max_norm=1.0, return_norm=True) -> float
2. 禁止修改 lr/betas/wd/eps/参数量/batch，禁止文件 I/O、网络、subprocess 或 time 模块。
3. 评测器将做: (a) AST 安全检查; (b) 可选 5 秒单算子微基准预检与非平凡随机权重探针（打破初始 norm=1 退化）; (c) 第 1–6 步全卡审计 + CPU 双精度 AdamW 逐坐标复演; (d) 全量参数全局同构 L2 与余弦校验 (>=0.9999); (e) 稳态窗口均值 loss 与 P95 校验。"""


PLATFORM_API_CARD = build_platform_api_card()


def build_code_system_prompt(
    *,
    batch: int = 2,
    grad_accum: int = 1,
    seq: int = 2048,
    scope: str = "full",
    spec: TaskSpec | None = None,
    env_info: dict[str, Any] | None = None,
) -> str:
    card = build_platform_api_card(batch=batch, grad_accum=grad_accum, seq=seq, spec=spec, env_info=env_info)
    if scope == "full":
        return f"""你是昇腾 NPU 分布式大模型训练系统与底层算子专家。
你要通过直接改写真实 Python / torch_npu / Triton-Ascend 代码，持续提升目标模型在昇腾集群上的稳态训练速度与 MFU。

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
            "实现词表分块在线 Softmax / Cut Cross-Entropy + 自定义 `torch.autograd.Function` 精确反向，彻底消除 `grad_checkpoint` 重算，"
            "或配合 `torch.npu.Stream` 异步重叠 Cube GEMM 与 Vector Softmax）以及新的 `compute_loss(model, x, y)`"
            "（在首次调用时将 `model.model.lm_head.forward` 绑定到 `lm_head_loss`）。"
            "系统将先用 5 秒单卡微基准直接验算 `lm_head_loss` 的前反向精度与延迟，通过后再跑全量模型。"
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

    return f"""你是昇腾 NPU 底层算子与 Triton-Ascend 专家。
{scope_hint}

{card}

=== 局部补丁输出格式要求（严格遵守） ===
返回一个 JSON 对象（可用 ```json 包裹），或先写 `RATIONALE: ...` 再跟 ```python 代码块：
{{
  "rationale": "简明阐述本次局部算子改动的瓶颈依据与核心思路（1-3句中文）",
  "code": "仅包含所需新增 import（如 import triton, import triton.language as tl）、新 @triton.jit 核函数 / autograd.Function 辅助类，以及要替换的目标顶层函数源码（不要重复输出未修改的主干函数）"
}}"""


def extract_code_proposal(reply_text: str) -> tuple[str, str]:
    """Robustly extract (rationale, python_code) from LLM reply (JSON or fenced fallback)."""
    text = reply_text.strip()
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


def format_profiler_section(dyn_profiles: list[dict[str, Any]]) -> str:
    if not dyn_profiles:
        return "（尚未采集硬件 Level1 Profiler 热点，可基于 stage_ms 分段耗时定位瓶颈）"
    latest = dyn_profiles[-1]
    ws = latest.get("wall_shares_pct") or {}
    ops = latest.get("top_ops_ms") or []
    non_mm = latest.get("top_non_matmul_ops_ms") or []
    comm_ops = latest.get("comm_ops_ms") or []
    top_str = ", ".join(f"{o['op']}({o['ms']:.1f}ms)" for o in ops[:8])
    non_mm_str = ", ".join(f"{o['op']}({o['ms']:.1f}ms)" for o in non_mm[:8])
    comm_str = ", ".join(f"{o['op']}({o['ms']:.1f}ms)" for o in comm_ops[:6])
    shift = latest.get("bottleneck_shift_pct")
    shift_str = f"\n- 较上次画像变化: {shift}" if shift else ""
    extra = ""
    if non_mm_str:
        extra += f"\n- Top 非矩阵算子(可融合/Triton 重点目标): {non_mm_str}"
    if comm_str:
        extra += f"\n- 通信细分算子(AllGather/ReduceScatter/HCCL): {comm_str}"
    return (
        f"最近一次 5 步 Ascend Level1 硬件画像（节点 {latest.get('captured_at_round')}, MFU={latest.get('captured_mfu_pct')}%）：\n"
        f"- 时间占比: Computing={ws.get('computing_pct')}% | Unoverlapped Comm={ws.get('unoverlapped_comm_pct')}% | Free={ws.get('free_host_bubble_pct')}%\n"
        f"- Top 算子耗时: {top_str}{extra}{shift_str}"
    )


def format_dead_end_bans(banned_patterns: list[str]) -> str:
    if not banned_patterns:
        return ""
    lines = "\n".join(f"- 禁止重复已连续失败的错误模式: {p}" for p in banned_patterns[-4:])
    return f"\n\n=== 本轮已触发的死胡同拦截（严禁重复） ===\n{lines}"


def build_mutation_prompt(
    *,
    archive: CodeArchive,
    parent: CodeNode,
    parent_code: str,
    strategy: MetaStrategy,
    dyn_profiles: list[dict[str, Any]],
    round_idx: int,
    total_rounds: int,
    scope: str = "full",
    memory_text: str = "",
    banned_patterns: list[str] | None = None,
    noise_floor_pct: float = 0.15,
) -> str:
    mem_block = f"\n\n{memory_text}" if memory_text else ""
    ban_block = format_dead_end_bans(banned_patterns or [])
    if scope != "full":
        scoped_view = extract_scope_view(parent_code, scope)
        return f"""当前轮次: Round {round_idx}/{total_rounds}（局部算子聚焦模式: scope={scope}）
外层策略 Playbook (v{strategy.version}):
{strategy.playbook}

集群噪声标定显著性下限: +{noise_floor_pct:.2f}%（需明确超过噪声底噪才计为有效提升）

{format_profiler_section(dyn_profiles)}

历史进化摘要:
{archive.compact_history(max_rows=10)}{mem_block}{ban_block}

当前最优父代节点 ({parent.id}):
- step_ms={parent.step_ms} ms | MFU={parent.mfu_pct}% | peak_gib={parent.peak_gib} GiB | reserved_gib={parent.reserved_gib} GiB
- stage_ms={parent.stage_ms} | 已有 Triton 核: {parent.ast_meta.get('triton_kernels', [])}

当前需要你聚焦重写的局部源码（其余主干函数已冻结，将由 AST 自动无损拼接）：
```python
{scoped_view}
```

请针对当前 scope={scope} 提出一项高收益、数值精确的算子级优化（优先使用 `@triton.jit` 或消除多余拷贝/重算），仅输出新增 import、辅助核函数与目标函数代码（返回 JSON `{{"rationale": "...", "code": "..."}}`）。"""

    return f"""当前轮次: Round {round_idx}/{total_rounds}（进化变异模式）
外层策略 Playbook (v{strategy.version}):
{strategy.playbook}

集群噪声标定显著性下限: +{noise_floor_pct:.2f}%

{format_profiler_section(dyn_profiles)}

历史进化摘要（含最近失败经验，避免重蹈覆辙）:
{archive.compact_history(max_rows=12)}{mem_block}{ban_block}

当前选定父代节点 ({parent.id}):
- step_ms={parent.step_ms} ms | MFU={parent.mfu_pct}% | peak_gib={parent.peak_gib} GiB | reserved_gib={parent.reserved_gib} GiB
- stage_ms={parent.stage_ms}
- 已有 Triton 核: {parent.ast_meta.get('triton_kernels', [])}

父代完整源码 ({parent.code_file}):
```python
{parent_code}
```

请基于瓶颈分析，对父代源码提出一项高杠杆、结构清晰的真实代码改进（可引入 `torch_npu` 融合算子、物理权重合并、FSDP2 非对称预取/保留策略、异步流重叠、无同步梯度裁剪、自定义 `@triton.jit` 算子或显存-重计算重平衡），返回完整可运行的 JSON `{{"rationale": "...", "code": "..."}}`。"""


def build_crossover_prompt(
    *,
    archive: CodeArchive,
    p1: CodeNode,
    code1: str,
    p2: CodeNode,
    code2: str,
    strategy: MetaStrategy,
    dyn_profiles: list[dict[str, Any]],
    round_idx: int,
    total_rounds: int,
    memory_text: str = "",
    banned_patterns: list[str] | None = None,
) -> str:
    mem_block = f"\n\n{memory_text}" if memory_text else ""
    ban_block = format_dead_end_bans(banned_patterns or [])
    return f"""当前轮次: Round {round_idx}/{total_rounds}（双父代代码交叉模式: Crossover）
外层策略 Playbook (v{strategy.version}):
{strategy.playbook}

{format_profiler_section(dyn_profiles)}

历史进化摘要:
{archive.compact_history(max_rows=10)}{mem_block}{ban_block}

父代 A ({p1.id}): step_ms={p1.step_ms} ms, MFU={p1.mfu_pct}%, peak={p1.peak_gib} GiB, stage_ms={p1.stage_ms}
```python
{code1}
```

父代 B ({p2.id}): step_ms={p2.step_ms} ms, MFU={p2.mfu_pct}%, peak={p2.peak_gib} GiB, stage_ms={p2.stage_ms}
```python
{code2}
```

请深度分析父代 A 与父代 B 各自最有效的底层优化（互补吸收二者优点，去除冗余开销并兼顾显存安全边界），融合并生成一份更强、完整可运行的单文件候选代码，返回 JSON `{{"rationale": "...", "code": "..."}}`。"""


def build_repair_prompt(
    *,
    failed_code: str,
    rationale: str,
    error_kind: str,
    error_msg: str,
    traceback_tail: str,
    scope: str = "full",
    attempt: int = 1,
) -> str:
    if scope != "full":
        return f"""你刚才为 scope={scope} 编写的局部算子补丁在预检/评测中失败（自修复第 {attempt} 次）。

原始意图: {rationale}
错误分类: {error_kind}
错误摘要: {error_msg}
详细堆栈 / 微基准诊断:
```
{traceback_tail[-1800:]}
```

你提交的局部补丁源码:
```python
{failed_code}
```

请精准定位根因（若为 Triton UB 溢出请缩小 BLOCK/BR/BV；若为反向梯度余弦偏低请核对 softmax 数值稳定与 BF16/FP32 精度路径；若为 AdamW 精度偏差请核对 `beta^(t-1)` 与偏差修正），直接输出修复后的局部补丁 JSON `{{"rationale": "简述根因与修复方式", "code": "修复后的局部补丁源码"}}`。"""

    return f"""你刚才提交的候选代码在沙箱校验或 NPU 执行/正确性评测中失败（自修复第 {attempt} 次）。

原始修改意图: {rationale}
错误分类: {error_kind}
错误摘要: {error_msg}
详细堆栈 / 评测输出:
```
{traceback_tail[-2000:]}
```

你提交的失败代码:
```python
{failed_code}
```

请精准定位根因并修复（若是 OOM 请减小中间峰值显存或微调重计算层数；若是 Triton 编译错误请修正块大小/指针掩码/类型转换；若是梯度或数值偏差请核对反向传播公式、缩放系数或 `beta^(t-1)` 语义；若是探针报 `q_norm/k_norm` 错序请确保先 norm 后 RoPE），输出修复后的完整代码 JSON `{{"rationale": "简述根因与修复方式", "code": "完整可运行的修复后源码"}}`。"""
