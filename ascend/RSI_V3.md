# Ascend RSI v3：独立工程化代码级递归自我改进框架与实测验收

## 1. 范式演进与独立工程架构

`ascend-rsi-v2`（51.13% MFU 复测）已验证双卡昇腾 950DT 上的分层精度门禁与硬件性能空间，但其搜索动作本质上是对 14 个预实现工程开关的组合寻优。`ascend-rsi-v3`（`rsi_v3/`）面向真实 RSI 与生产级工程落地（对标 RSIBench-Infra / AscendInfraBench / RedRSI-Serve / RedRSI-RL / InfraRSI / RSI-Drift / OpenMLE）完成重构，严格固定单模型 `volcengine/deepseek-v4.1-flash` 驱动全部代码演化与元策略更新：

1. **零历史反向依赖的模块化独立包**：
   - 彻底切断 `rsi_v3` 对 `rsi_v2`、`ascend` 和根目录 `evolve.py` 的反向依赖（由 `test_rsi_v3_zero_legacy_imports` AST 单测永久守护）；
   - 将原 1,439 行单文件控制器拆分为职责清晰的独立模块：`task_spec.py`（声明式 `task.yaml` + `--doctor` 自动环境/噪声标定）、`orchestrator.py`（进化主控）、`pool.py`（按 PID 隔离队列目录的 N 卡常驻进程池）、`prompts.py`（动态负载 API 卡与死胡同拦截）、`ledger.py`（逐节点 JSONL 事件账本 + 全成本核算 + `--resume`）、`checkpoint_gate.py`（跨进程 Checkpoint 保存/恢复与标准 HF 权重反合并门禁）、`exporter.py`（标准交付包导出）、`gates.py`、`sol_metrics.py`、`workload.py`、`profiler.py`、`llm_client.py`、`io_utils.py`，顶层入口 `run_v3.py` 收敛至 179 行。
2. **零预制开关与三道不可绕过正确性防线**：
   - 候选代码仅从 100 行无优化的 `rsi_v3/seeds/plain_baseline.py` 起步，AST 白名单沙箱（`sandbox.py`）拦截文件 I/O、网络、计时器、`eval/exec` 与 `rsi_v2`/`fsdp_turbo.ops`；
   - **36 层非均匀扰动权重探针（`--probe`）**：向全部 RMSNorm / `q_norm` / `k_norm` 注入 `1.0 + N(0, 0.25)` 权重，2–8 秒检查 218 个锚点梯度，打破初始 `norm_weight == 1.0` 退化（实机捕获 Track 2 `r10.py` `q_norm`-after-RoPE 错序，余弦 `0.4862` vs 干净 `r06.py >= 0.9979`）；
   - **6 步 CPU 双精度 AdamW 复演 + 全量 8.19B 结构无关指纹（`judge.py`）** + **200 步独立种子长程收敛（`long_converge_v3.py`）** + **跨进程 Checkpoint 保存/恢复与标准 HF 权重兼容门禁（`checkpoint_gate.py`）**。
3. **AST 局部算子聚焦、5 秒单核微基准与异步 CPU–NPU 重叠**：
   - `--scope full|loss|optim|attn|auto` 抽取 60–120 行热点函数视图供模型编写 `@triton.jit` 算子并由 AST 无损回拼；`--microbench` 在 1–5 秒内拦截错误核并强制 `scope=loss` 校验顶层 `lm_head_loss`；
   - `--async-prefetch` 在 NPU 评测候选 `k` 期间由后台 CPU 线程预生成并静态检查候选 `k+1`，压缩串行等待空泡；连续两次相同失败签名触发死胡同防重复拦截；
   - 逐节点原子落盘 `events.jsonl` 与 `campaign_v3.json`，支持 `--resume` 断点续跑并统一核算 NPU 卡·时（有效/失败占比）、异步节省时长与 Token 成本。
4. **抗静默漂移两层分桶经验库 + 动态画像 + 标准交付包**：
   - `memory.py` 按 `(device, CANN, torch)` 共享平台避坑经验，按 `(device, CANN, model, batch, grad_accum, seq)` 严格隔离负载前沿，新增 `env_fingerprint` 静默漂移检测（`check_drift`）、TTL 衰减与高失效率自动淘汰；
   - `exporter.py` 将胜出候选打包为可直接 `git apply --check` 的 `optimization.patch`、自带 `export_canonical_hf_state_dict()` 适配器的 `ascend_rsi_plugin.py`、`manifest.json`（含 SHA-256、全部验证结论与成本账本）及 `reproduce.sh`。

## 2. 硬件环境与声明式任务契约

- **自动探测环境（`--doctor`）**：`Ascend950DT_9582`（32 Cube 核、432 TFLOPS BF16/卡、91.75 GiB HBM/卡）、CANN `9.2.1`、PyTorch `2.10.0`、`torch_npu 2.10.0.post7`、Triton-Ascend `3.6.0`、`transformers 5.19.0`、`env_fingerprint=715b8d402623fbb1`。
- **声明式任务契约**：`rsi_v3/tasks/qwen3_8b_2npu.yaml`（Qwen3-8B，36 层，8.19B 参数，支持命令行覆写 `world_size/batch/grad_accum/seq`）；全部实验固定单模型 `volcengine/deepseek-v4.1-flash`。

## 3. 实机演化轨迹（全部源码与 `@triton.jit` 内核由 DeepSeek 自主编写）

| 阶段 | 负载 / 起点源码 | 评测节点 | 自修复成功 | 最优节点 | 稳态步时 (ms) | MFU (%) | 全量 8.19B 余弦 | 关键自主代码发现与框架事件 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Track 1 (`track1_scratch`) | `b2_ga1_s2048` / `plain_baseline.py` (`29.79%`) | 19 | 1 / 5 | `r09` | 999.66 | 44.79% | 0.99999996 | 自主写出 FA2、`npu_rms_norm`、`npu_rotary_mul` 反向、`npu_swiglu`、FSDP2 预取、`foreach` 裁剪、`npu_apply_adam_w`（修正 `beta^(t-1)`），重计算 `18->12`，分块 CE `512->1024`；Meta-LLM Stage 1 晋级（有效率 `10%->33.3%`） |
| Track 2 (`track2_from_r09`) | `b2_ga1_s2048` / `r09.py` (`44.86%`) | 15 | 4 / 5 | `r10` | 979.97 | 45.69% | 0.99999972 | 自主提出 `qkv_proj` + `gate_up_proj` 双物理合并（v2 无此项），自主修复 15.26 GiB OOM；36 层扰动权重探针捕获 `_patch_qkv` 中 `q_norm/k_norm` 置于 RoPE 之后（`k_norm` 余弦 `0.4862`）与冗余 Python 反向 |
| Track 3 (`track3_frontier`) | `b2_ga1_s2048` / `r09.py` (`44.81%`) | 11 | 3 / 3 | `r06` | 888.37 | 50.40% | 0.99999999 | 补齐原生 C++ 反向与 GQA 文档后自主去冗余反向，严格先 `q_norm/k_norm` 后 RoPE + 原生 GQA，双物理合并 `qkv_proj` + `gate_up_proj`，`recompute=8`、`retain=6` + 1D 连续 buffer 批量 AdamW；动态 Profiler 捕获 `Mul` 退出 Top-3；Stage 1 诚实回滚 |
| Track 4 (`track4_kernel_triton`) | `b2_ga1_s2048` / `r06.py` (`50.19%`) | 10 | 1 / 2 | `r08` | **887.57** | **50.45%** | **1.00000000** | 启用 `--scope auto --microbench --probe --memory-file`；**首次自主编写通过微基准（1.4–2.6s, `max_p_err<=2.4e-7`）、36 层探针与双卡 8B 校验的 `@triton.jit` 1D 原地 AdamW 核 `_adamw_1d_kernel` + `_foreach_add_` 批量递增 step**；Meta-LLM Stage 1 晋级（`0.20->0.60`） |
| Track 5 (`track5_ga2_16k`) | `b2_ga2_s2048` (16K tok/step) / `plain_baseline.py` (`31.05%`) | 14 | 1 / 8 | `r01_fix1` | **1,933.01** | **46.33%** | **0.99999996** | 跨负载分桶验证：`ExperienceMemory` 隔离新桶（`same_workload_hit=False`，零 RSI-Drift）；36 层探针 4.0s 捕获 `o_proj` 缺梯度并驱动首轮自修复达 **+49.18%**（计算占比 `61.09% -> 85.10%`、未掩盖通信 `36.69% -> 13.88%`），随后 4–8s 内拦截 7 例 `_FusedAddRMSNorm` 残差反向错误 |
| Track 6 (`track6_eng_triton_loss`) | `b2_ga1_s2048` / `r08.py` (`50.32%`) | 4 | — | `r03` | **887.86** | **50.43%** | **1.00000000** | 独立工程流水线全链路实机验证：`task.yaml` + `--doctor` 噪声标定（`CV=0.576%`, 自适应下限 `+0.86%`）+ 强制 `scope=loss` 5s 微基准拦截 8 次错误内核（零 8B 失败浪费，有效 NPU 占比 **88.59%**，总耗 `0.150` 卡·时）+ 实机 `--resume`（`resumed_sessions=1`，PID 隔离进程池）+ 异步预取重叠（节省 `6.68s`）；`r03`/`r04` 首次通过标定后 `0.998` `loss` 微基准（`loss_rel<=3e-6`, `grad_h_cos=0.99879`）与 8B 校验，自主实现无 `grad_checkpoint` 重算的词表分块在线 logsumexp 交叉熵 |

## 4. 三项独立工程级验证（Seed 8123）

### 4.1 独立种子 AB/BA 交叉复测（`plain_baseline.py` vs `track3_frontier/candidates/r06.py`）

完整数据见 `evidence/v3/track3_frontier/confirmation.json`（`windows=2`，每 leg 16 稳态步）：

| 指标 | 基线 `plain_baseline.py` | AI 自主源码 `r06.py` | 变化 / 结论 |
| --- | ---: | ---: | --- |
| 稳态步时 / P95 (ms) | 1,499.19 / 1,758.44 | **888.98 / 892.31** | **+68.64%**（正序 +69.69% / 反序 +67.60%） |
| 双卡吞吐 / MFU | 5,464.5 tok/s / 29.87% | **9,215.0 tok/s / 50.36%** | **+20.50 pp MFU**，峰值显存 69.85 GiB |
| Step-6 / Step-28 参数对齐 | 参考 | `1.00000000` / `0.99999997` | `L2_rel=1.20e-7` / `1.03e-5`，**`confirmed = true`** |

### 4.2 200 步真实语料长程收敛（`plain_baseline.py` vs Triton `track4_kernel_triton/candidates/r08.py`）

双独立进程隔离运行 200 步（`1,655,592` 真实语料 tokens，见 `evidence/v3/track4_kernel_triton/long_converge.json`）：

| 指标 | 基线 `plain_baseline.py` | Triton 自主源码 `r08.py` | 变化 / 结论 |
| --- | ---: | ---: | --- |
| 200 步稳态步时 / MFU | 1,493.75 ms / 29.97% | **889.03 ms / 50.36%** | **+68.02%** 持续提速（双卡 `9,214.5 tok/s`） |
| 峰值 / 预留显存 (GiB) | 67.85 / — | **69.85 / 89.22** | Step 20–200 恒定 69.85 GiB，无显存泄漏 |
| Loss 轨迹（Step 1 → 100 → 200） | `12.626 → 4.563 → 3.736` | `12.625 → 4.601 → 3.652` | 全程均差 `1.02%`，末步差 `2.23%` |
| Step-200 全量 8.19B 参数对齐 | 参考 | **`cosine=0.99999816`** | `L2_rel=5.72e-5`，**`converged = true`** |

### 4.3 跨进程 Checkpoint 保存/恢复与标准 HF 权重兼容门禁（`r08.py`）

对标 `AscendInfraBench`，在两个独立 `torchrun` 进程间验证 Step 4 保存 → 物理合并权重反合并为标准 HuggingFace `Qwen3ForCausalLM`（`strict=True` 加载）→ 全新进程加载恢复 → Step 5 续训对齐（完整数据见 `evidence/v3/track4_kernel_triton/checkpoint_gate.json`）：

| 检查项 | 实测结果 | 结论 |
| --- | --- | --- |
| 标准 HF `Qwen3ForCausalLM.load_state_dict(..., strict=True)` | `true`（`8,190,735,360` 参数无损还原） | **通过** |
| 自动反合并规则 | `qkv_proj->q_proj+k_proj+v_proj`, `gate_up_proj->gate_proj+up_proj` | 可无缝导出至标准推理/续训引擎 |
| 续训 Step-5 Loss 对齐 | 连续 `28.720798` vs 恢复 `28.720798`（`loss_rel = 2e-8`） | **通过** |
| 续训 Step-5 梯度范数对齐 | 连续 `63.257572` vs 恢复 `63.257572`（`grad_norm_rel = 0.0`） | **通过** |
| 续训后全量 8.19B 参数 / AdamW 一阶矩余弦 | `param_cosine = 1.00000000` (`L2_rel = 0.0`), `exp_avg_cosine = 1.0` | **`passed = true`** |

## 5. 客观边界与后续方向

1. **自主 Triton CCE 性能差距**：Track 6 中 `r03`/`r04` 已通过标定后的 `0.998` `loss` 微基准（`grad_h_cos = 0.99879`）并消除 `grad_checkpoint` 重算，但纯 PyTorch 分块循环仍存在小核发射开销（`887.86 ms`，与 `r08.py` 持平）；后续若让模型把词表分块循环下沉进 `@triton.jit` 融合核并配合双流重叠，仍有望把单机 2 卡进一步推向 `52%+ MFU`。
2. **硬件与场景覆盖**：当前全部实机验证基于单机 2 卡 `Ascend 950DT` + 稠密 `Qwen3-8B`；`harness.py` / `judge.py` / `task_spec.py` 已解除 2 卡硬编码支持 `world_size=N`，下一步可自然扩展至 4 卡/8 卡、MoE 架构或推理引擎（vLLM-Ascend / SGLang）任务。
3. **沙箱边界**：当前候选代码隔离为进程内 AST 白名单 + 常驻子进程，若面向多租户非可信代码执行，建议在外层再叠加只读挂载容器 / OCI 层部署协议（对标 `RSIBench-Infra`）。

## 6. 交付产物与复现入口

- **可部署交付包**（已通过 `git apply --check`）：`evidence/v3/delivery_bundle/`（含 `optimization.patch`、`ascend_rsi_plugin.py`（内置 `export_canonical_hf_state_dict`）、`manifest.json`、`reproduce.sh`）。
- **静态数据解析验收报告**（6 场实验 + 200 步收敛 + Checkpoint 门禁 + 成本账本）：`evidence/v3/index.html`（同步副本 `site/v3.html`）：
  ```bash
  python3 -m rsi_v3.report_v3 --scan evidence/v3 --out evidence/v3/index.html --serve --port 8766
  ```
- **一键诊断与运行**：
  ```bash
  python3 -m rsi_v3.run_v3 --task rsi_v3/tasks/qwen3_8b_2npu.yaml --doctor
  python3 -m unittest test_rsi_v3 test_rsi_v2 test_infra8 test_fast_ab test_adaptive_ab test_profile_pair test_cold_ab test_long_ab -v
  ```
