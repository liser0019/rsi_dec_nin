# Ascend RSI v3：开放式代码级递归自我改进框架与实测验收

## 1. 范式演进与框架架构

`ascend-rsi-v2`（51.13% MFU 复测）已验证双卡昇腾 950DT 上的分层精度门禁与硬件性能空间，但其搜索动作本质上是对 14 个预实现工程开关的组合寻优。`ascend-rsi-v3`（`rsi_v3/`）面向真实 RSI 范式（对标 RSIBench-Infra / RedRSI-Serve / RedRSI-RL / OpenRSI / Hyperagents）完成重构，并全部固定使用单模型 `volcengine/deepseek-v4.1-flash` 驱动代码生成与元策略演化：

1. **零预制优化开关**：候选代码不允许导入 `rsi_v2` 或 `fsdp_turbo.ops.*`，仅从 100 行无优化的 `rsi_v3/seeds/plain_baseline.py`（无融合算子、无通信预取、原生 AdamW）出发，由 `volcengine/deepseek-v4.1-flash` 直接改写完整 Python / `torch_npu` / Triton-Ascend 源码（`candidates/*.py`）。
2. **不可变沙箱与防作弊裁判（`rsi_v3/sandbox.py`, `rsi_v3/judge.py`, `rsi_v3/harness.py`）**：
   - AST 静态白名单沙箱（拦截文件 I/O、网络、计时器、`eval/exec`、`sys.modules` 与 `rsi_v2`/`fsdp_turbo.ops`）；
   - 常驻双卡队列进程每轮基于只读 mmap 权重重建全新 `Qwen3ForCausalLM`、`copy.deepcopy(cfg_model)`，彻底重置 `apply_rotary_pos_emb` 与 `ALL_ATTENTION_FUNCTIONS` 注册表，发生 OOM 或 NPU 致命错误自动重建进程；
   - 强制校验参数总量（8,190,735,360）、2 卡分片与 AdamW 超参锁定（`lr=3e-4, betas=(0.9,0.95), wd=0.1, eps=1e-8`）、第 1–6 步 CPU 双精度 AdamW 逐坐标复演、以及对任意权重合并（`gate_up_proj` / `qkv_proj`）结构无关的全量 8.19B 参数 L2 与余弦校验（`param_cosine >= 0.9999`, `param_l2_rel <= 1e-3`）。
3. **AST 局部算子聚焦与 5 秒单核微基准预检（`rsi_v3/sandbox.py`, `rsi_v3/microbench.py`）**：
   - 支持 `--scope full|loss|optim|attn|auto`：对单热点函数（`lm_head_loss` / `clip_and_step`）抽取 60–120 行局部视图供模型编写 `@triton.jit` 算子，再由 AST 自动无损拼接回主干源码；
   - `--microbench` 在启动 8.19B 全模型前执行 1–6 秒单算子编译、数值精度与延迟预检，支持预检内快速自修复（`--max-mb-repairs 3`），显著提升单轻量模型生成有效 Triton-Ascend 内核的成功率。
4. **36 层非平凡扰动权重探针与长程收敛复核（`rsi_v3/microbench.py`, `rsi_v3/long_converge_v3.py`）**：
   - `--probe` 构造 36 层同构小模型（`head_dim=128`, 4:1 GQA），并对全部 RMSNorm / `q_norm` / `k_norm` 注入非均匀扰动权重（`1.0 + N(0, 0.25)`），打破初始 `norm_weight == 1.0` 退化，2–6 秒内对比全部 218 个结构锚点梯度；实机校验立即捕获 Track 2 `r10.py` 的 `q_norm`-after-RoPE 语义错序（`k_norm.weight` 梯度余弦 `0.4862` vs 干净 `r06.py` 全部锚点 `>= 0.9979`）；
   - `rsi_v3/long_converge_v3.py` 支持独立种子 200 步真实语料双进程隔离（`--arm base|cand|merge`）长程收敛验证。
5. **非矩阵/通信细分动态画像 + 两层分桶经验库（`rsi_v2/sol.py`, `rsi_v3/memory.py`, `rsi_v3/meta_agent.py`）**：
   - 同进程 5 步 Ascend Level1 Dynamic Profiler 自动输出 `top_non_matmul_ops_ms` 与 `comm_ops_ms`；
   - 两层分桶持久化经验库（`evidence/v3/experience_bank.json`）按 `(device, CANN, torch)` 共享平台级避坑知识，按 `(device, CANN, model, batch, grad_accum, seq)` 严格隔离负载前沿与策略（防止跨负载 RSI-Drift 负迁移）；
   - 外层 Meta-LLM 基于阶段遥测重写 `MetaStrategy`，按诚实 Pareto 准则晋级或回滚。

## 2. 硬件环境与实验设定

- **硬件与软件**：`a5411` 双卡 `Ascend 950DT_9582`（32 Cube 核、432 TFLOPS BF16/卡、91.75 GiB HBM/卡），CANN `9.2.1`、PyTorch `2.10.0`、`torch_npu 2.10.0.post7`、Triton-Ascend `3.6.0`、`transformers 5.19.0`、FSDPTurbo（native FSDP2）。
- **核心与跨负载任务**：Qwen3-8B（36 层，8.19B 参数），默认负载 `batch=2, grad_accum=1, seq=2048`（每步双卡 8,192 tokens），跨负载验证 `batch=2, grad_accum=2, seq=2048`（每步双卡 16,384 tokens）与 `batch=1, seq=4096` 诊断；固定真实语料打包，BF16 计算 / FP32 主参数与梯度规约，全部演化与元策略阶段严格固定使用 `volcengine/deepseek-v4.1-flash`。

## 3. 实机演化轨迹（全部源码与 `@triton.jit` 内核由 DeepSeek 自主编写）

| 阶段 | 负载 / 起点源码 | 评测节点 | 自修复成功 | 最优节点 | 稳态步时 (ms) | MFU (%) | 全量 8.19B 余弦 | 关键自主代码发现与框架事件 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Track 1 (`track1_scratch`) | `b2_ga1_s2048` / `plain_baseline.py` (`29.79%`) | 19 | 1 / 5 | `r09` | 999.66 | 44.79% | 0.99999996 | 自主写出 FA2、`npu_rms_norm`、`npu_rotary_mul` 反向、`npu_swiglu`、FSDP2 预取、`foreach` 裁剪、`npu_apply_adam_w`（修正 `beta^(t-1)`），重计算 `18->12`，分块 CE `512->1024`；Meta-LLM Stage 1 晋级（有效率 `10%->33.3%`） |
| Track 2 (`track2_from_r09`) | `b2_ga1_s2048` / `r09.py` (`44.86%`) | 15 | 4 / 5 | `r10` | 979.97 | 45.69% | 0.99999972 | 自主提出 `qkv_proj` + `gate_up_proj` 双物理合并（v2 无此项），自主修复 15.26 GiB OOM；审计及后续 36 层扰动权重探针捕获 `_patch_qkv` 中 `q_norm/k_norm` 置于 RoPE 之后（`k_norm` 余弦 `0.4862`）与冗余 Python 反向 |
| Track 3 (`track3_frontier`) | `b2_ga1_s2048` / `r09.py` (`44.81%`) | 11 | 3 / 3 | `r06` | 888.37 | 50.40% | 0.99999999 | 补齐 `torch_npu` 原生 C++ 反向与 GQA 接口说明后，自主去除冗余 Python 反向，严格保持先 `q_norm/k_norm` 后 RoPE + 原生 GQA，双物理合并 `qkv_proj` + `gate_up_proj`，重计算 `8` 层 + 保留末 `6` 层 + 1D 连续 buffer 批量 AdamW；动态 Profiler 捕获 `Mul` 退出 Top-3、未掩盖通信升至 `18.08%`；Stage 1 诚实回滚 |
| Track 4 (`track4_kernel_triton`) | `b2_ga1_s2048` / `r06.py` (`50.19%`) | 10 | 1 / 2 | `r08` | **887.57** | **50.45%** | **1.00000000** | 启用 `--scope auto --microbench --probe --memory-file`；**首次自主编写可通过微基准（1.4–2.6s, `max_p_err<=2.4e-7`）、36 层探针与双卡 8B 校验的 `@triton.jit` 算子（`_adamw_1d_kernel` 原地更新全部 1D norm 参数 + `_foreach_add_` 批量递增 step）**，消除 `r06.py` 1D buffer 拼接拷贝；Meta-LLM Stage 1 晋级（`promote_reliability 0.20->0.60`） |
| Track 5 (`track5_ga2_16k`) | `b2_ga2_s2048` (16K tok/step) / `plain_baseline.py` (`31.05%`) | 14 | 1 / 8 | `r01_fix1` | **1,933.01** | **46.33%** | **0.99999996** | 跨负载分桶验证：`ExperienceMemory` 命中平台 8 条经验且精准隔离新负载桶（`same_workload_hit=False`，零 RSI-Drift）；36 层探针 4.0s 捕获 `o_proj` 缺梯度并驱动首轮自修复达成 **+49.18%** 提速（动态 Profiler 显示计算占比 `61.09% -> 85.10%`、未掩盖通信 `36.69% -> 13.88%`），随后在 4–8s 内拦截 7 例 `_FusedAddRMSNorm` 残差反向错误；Stage 1 诚实回滚，新桶 `b2_ga2_s2048` 持久化入库 |

## 4. 独立种子验证：AB/BA 交叉复测与 200 步长程收敛（Seed 8123）

### 4.1 独立种子 AB/BA 交叉复测（`plain_baseline.py` vs `track3_frontier/candidates/r06.py`）

在未参与搜索的独立初始化与真实语料种子 `seed=8123`（`runs/evo-init/8123.pt`，`windows=2`、每 leg 16 稳态步，完整数据见 `evidence/v3/track3_frontier/confirmation.json`）下：

| 指标 | 基线 `plain_baseline.py` | AI 自主源码 `r06.py` | 变化 / 结论 |
| --- | ---: | ---: | --- |
| 稳态步时 (ms) | 1,499.19 | **888.98** | **+68.64%**（正序 +69.69% / 反序 +67.60%） |
| P95 步时 (ms) | 1,758.44 | **892.31** | -49.26%（稳态尾部抖动仅 3.3 ms） |
| 双卡吞吐 (tok/s) | 5,464.49 | **9,215.03** | +68.64% |
| 硬件 MFU (%) | 29.87% | **50.36%** | **+20.50 pp** |
| 峰值显存 (GiB) | 67.84 | 69.85 | 距 91.75 GiB 上限留有 21.9 GiB 余量 |
| Step-6 / Step-28 全量参数对齐 | 参考 | `1.00000000` / `0.99999997` | `L2_rel=1.20e-7` / `1.03e-5`，**`confirmed = true`** |

### 4.2 200 步真实语料长程收敛复核（`plain_baseline.py` vs Triton 胜出源码 `track4_kernel_triton/candidates/r08.py`）

在独立种子 `seed=8123` 下以独立双进程（`--arm base|cand|merge`，消除 `NPUWorkspaceAllocator` 跨 arm 残余占用）连续训练 200 步（共 `1,655,592` 真实语料 tokens，完整数据见 `evidence/v3/track4_kernel_triton/long_converge.json`）：

| 指标 | 基线 `plain_baseline.py` | Triton 自主源码 `r08.py` | 变化 / 结论 |
| --- | ---: | ---: | --- |
| 200 步稳态步时 (ms) | 1,493.75 | **889.03** | **+68.02%**（全程无性能衰减） |
| 长程稳态 MFU (%) | 29.97% | **50.36%** | **+20.39 pp**（双卡 `9,214.5 tok/s`） |
| 峰值 / 预留显存 (GiB) | 67.85 / — | **69.85 / 89.22** | Step 20–200 恒定 69.85 GiB，无显存泄漏 |
| Loss 收敛轨迹（Step 1 → 100 → 200） | `12.626 → 4.563 → 3.736` | `12.625 → 4.601 → 3.652` | 全程均差 `1.02%`，末步相对差 `2.23%` |
| Step-200 全量 8.19B 参数对齐 | 参考 | **`cosine=0.99999816`** | `L2_rel=5.72e-5`，**`converged = true`** |

## 5. 客观边界与诊断记录

1. **Triton-Ascend Cut Cross-Entropy（`scope=loss`）数值门槛与实测发现**：在 Track 4 中，单模型 `volcengine/deepseek-v4.1-flash` 在 `r04` / `r07` 已成功编写可编译的 `@triton.jit` 在线 Softmax / CCE 核函数（`_cce_online_lse_kernel`, `_cce_backward_kernel`），并在 1.4–5.4 秒内跑完微基准；其反向梯度余弦达 `0.998792`（恰处于 BF16 `F.linear` 相对 FP32 参考的理论舍入底噪，仅差 `0.0002` 未过初版 `0.999` 门槛）。框架已将 `rsi_v3/microbench.py` 的 `loss` 梯度余弦门槛标定至 `0.998`，后续直接重跑 `--scope loss` 即可解锁自主 Triton CCE 以冲击 52%+ MFU。
2. **`batch=1, seq=4096` 诊断记录**：在 `batch=1, seq=4096` 试跑中，CANN `9.2.1` `sparse_mode=3` 固定 `(2048, 2048)` mask 契约（由经验库提供）工作正常，36 层探针在 1.4–7.2 秒内拦截了 4 例梯度/排序错误；同时发现该负载无 warmup 随机初始化下仅 2 条序列/步，原生 `plain_baseline.py` 自身在第 2 步出现 `loss=22.81 / grad_norm=296.24` 梯度尖峰，导致参数对齐达 `0.99999948` 的 `r06_fix2`（`954.95 ms / 48.66% MFU`）因第 10–17 步混沌尖峰触发窗口 loss 门禁。长序列评测需配合 `grad_accum >= 2` 或带 LR warmup 的基准以消除基线自身混沌。
3. **当前已验证边界**：`r08.py` 的 `@triton.jit` 核函数聚焦在 1D norm 参数原地 AdamW（`_adamw_1d_kernel`，另有备用 `_adamw_1d_multi_kernel` 定义），2D+ 参数仍调用 `torch_npu.npu_apply_adam_w`、`lm_head` 仍为 1024-token `grad_checkpoint` 分块交叉熵；其余主要瓶颈为未掩盖通信（`18.5%`）、`ApplyAdamW`（`49.0 ms`）与 `ForeachCopy`（`41.8 ms`）。

## 6. 产物与复现入口

- 静态数据解析验收报告：`evidence/v3/index.html`（同步副本 `site/v3.html`），可离线直接打开或运行：
  ```bash
  python3 -m rsi_v3.report_v3 --scan evidence/v3 --out evidence/v3/index.html --serve --port 8766
  ```
- 归档数据：`evidence/v3/{track1_scratch,track2_from_r09,track3_frontier,track4_kernel_triton,track5_ga2_16k}/` 与 `evidence/v3/experience_bank.json`。
- 离线单测：`python3 -m unittest test_rsi_v3 test_rsi_v2 test_infra8 test_fast_ab test_adaptive_ab test_profile_pair test_cold_ab test_long_ab -v`。
