# Ascend RSI v3：开放式代码级递归自我改进框架与实测验收

## 1. 范式演进：从 v2 开关组合到 v3 源码自演化

`ascend-rsi-v2`（51.13% MFU 复测）已验证双卡昇腾 950DT 上的分层精度门禁与硬件性能空间，但其搜索动作本质上是对 14 个预实现工程开关的组合寻优。`ascend-rsi-v3`（`rsi_v3/`）面向真实 RSI 范式（对标 RSIBench-Infra / RedRSI-Serve / RedRSI-RL / OpenRSI / Hyperagents）完成重构：

1. **零预制优化开关**：候选代码不允许导入 `rsi_v2` 或 `fsdp_turbo.ops.*`，仅从 100 行无优化的 `rsi_v3/seeds/plain_baseline.py`（无融合算子、无通信预取、原生 AdamW）出发，由 `volcengine/deepseek-v4.1-flash` 直接改写完整 Python / `torch_npu` / Triton-Ascend 源码（`candidates/*.py`）。
2. **不可变沙箱与防作弊裁判（`rsi_v3/sandbox.py`, `rsi_v3/judge.py`, `rsi_v3/harness.py`）**：
   - AST 静态白名单沙箱（拦截文件 I/O、网络、计时器、`eval/exec`、`sys.modules` 与 `rsi_v2`/`fsdp_turbo.ops`）；
   - 常驻双卡队列进程每轮基于只读 mmap 权重重建全新 `Qwen3ForCausalLM`、`copy.deepcopy(cfg_model)`，彻底重置 `apply_rotary_pos_emb` 与 `ALL_ATTENTION_FUNCTIONS` 注册表，发生 OOM 或 NPU 致命错误自动重建进程；
   - 强制校验参数总量（8,190,735,360）、2 卡分片与 AdamW 超参锁定（`lr=3e-4, betas=(0.9,0.95), wd=0.1, eps=1e-8`）、第 1–6 步 CPU 双精度 AdamW 逐坐标复演、以及对任意权重合并（`gate_up_proj` / `qkv_proj`）结构无关的全量 8.19B 参数 L2 与余弦校验（`param_cosine >= 0.9999`, `param_l2_rel <= 1e-3`）。
3. **执行反馈自修复 + 进化代码树 + 动态画像 + 外层 Meta-LLM**：
   - 捕获精确异常分类（`npu_oom`、`triton_compile_error`、`contract_error`、`verify_failed`、`runtime_error`）并回传堆栈驱动模型自主修 Bug；
   - 支持变异（Mutation）与双父代代码交叉（2-Parent Crossover）；
   - 同进程 5 步 Ascend Level1 Dynamic Profiler 自动追踪瓶颈迁移；
   - 外层 Meta-LLM（`rsi_v3/meta_agent.py`）基于阶段遥测重写 `MetaStrategy`（`playbook`、`crossover_prob`、`max_repairs`、`temperature`），按诚实 Pareto 准则晋级或回滚。

## 2. 硬件环境与实验设定

- **硬件与软件**：`a5411` 双卡 `Ascend 950DT_9582`（32 Cube 核、432 TFLOPS BF16/卡、91.75 GiB HBM/卡），CANN `9.2.1`、PyTorch `2.10.0`、`torch_npu 2.10.0.post7`、Triton-Ascend `3.6.0`、`transformers 5.19.0`、FSDPTurbo（native FSDP2）。
- **任务负载**：Qwen3-8B（36 层，8.19B 参数），`batch=2, seq=2048`（每步双卡 8,192 tokens），固定真实语料打包，BF16 计算 / FP32 主参数与梯度规约，自主代码生成与元演化模型均固定为 `volcengine/deepseek-v4.1-flash`。

## 3. 实机演化轨迹（全部源码由 DeepSeek 自主编写）

| 阶段 | 起点源码 | 评测节点 | 自修复成功 | 最优节点 | 稳态步时 (ms) | MFU (%) | 全量 8.19B 余弦 | 关键自主代码发现与框架事件 |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| Track 1 (`track1_scratch`) | `plain_baseline.py` (`29.79%`) | 19 | 1 / 5 | `r09` | 999.66 | 44.79% | 0.99999996 | 自主写出 FA2、`npu_rms_norm`、`npu_rotary_mul` 反向、`npu_swiglu`、FSDP2 预取、`foreach` 裁剪、`npu_apply_adam_w`（修正 `beta^(t-1)`），重计算 `18->12`，分块 CE `512->1024`；Meta-LLM Stage 1 晋级（有效率 `10%->33.3%`） |
| Track 2 (`track2_from_r09`) | `r09.py` (`44.86%`) | 15 | 4 / 5 | `r10` | 979.97 | 45.69% | 0.99999972 | 自主提出 `qkv_proj` + `gate_up_proj` 双物理合并（v2 无此项），自主修复 15.26 GiB OOM；人工代码审计发现 `_patch_qkv` 中 `q_norm/k_norm` 置于 RoPE 之后以及手写 Python 反向浪费约 196 ms |
| Track 3 (`track3_frontier`) | `r09.py` (`44.81%`) | 11 | 3 / 3 | `r06` | 888.37 | 50.40% | 0.99999999 | 补齐 `torch_npu` 原生 C++ 反向与 GQA 接口说明后，自主去除冗余 Python 反向，严格保持先 `q_norm/k_norm` 后 RoPE + 原生 GQA，双物理合并 `qkv_proj` + `gate_up_proj`，重计算 `8` 层 + 保留末 `6` 层 + 1D 参数连续 buffer 批量 AdamW；动态 Profiler 捕获 `Mul` 退出 Top-3、未掩盖通信升至 `18.08%`；Stage 1 诚实执行 `rollback_no_pareto_advance` |

## 4. 独立种子 AB/BA 交叉复测（Seed 8123）

在未参与搜索的独立初始化与数据种子 `seed=8123`（`runs/evo-init/8123.pt`，真实语料，`windows=2`、每 leg 16 个稳态步）下，直接对比原始无优化基线 `rsi_v3/seeds/plain_baseline.py` 与 Track 3 自主演化胜出源码 `evidence/v3/track3_frontier/candidates/r06.py`（完整数据见 `evidence/v3/track3_frontier/confirmation.json`）：

| 指标 | 基线 `plain_baseline.py` | AI 自主源码 `r06.py` | 变化 / 结论 |
| --- | ---: | ---: | --- |
| 稳态步时 (ms) | 1,499.19 | **888.98** | **+68.64%**（正序 +69.69% / 反序 +67.60%） |
| P95 步时 (ms) | 1,758.44 | **892.31** | -49.26%（稳态尾部抖动仅 3.3 ms） |
| 双卡吞吐 (tok/s) | 5,464.49 | **9,215.03** | +68.64% |
| 硬件 MFU (%) | 29.87% | **50.36%** | **+20.50 pp** |
| 峰值显存 (GiB) | 67.84 | 69.85 | 距 91.75 GiB 上限留有 21.9 GiB 余量 |
| Step-6 全量参数对齐 | 参考 | `cosine=1.00000000`, `L2_rel=1.20e-7` | 通过（CPU 双精度 AdamW 6 步复演通过） |
| Step-28 全量参数对齐 | 参考 | `cosine=0.99999997`, `L2_rel=1.03e-5` | **复测结论：`confirmed = true`** |

## 5. 客观边界与后续方向

1. **与 v2 预制 Triton CCE 方案的差距（50.36% vs 51.13% MFU）**：`r06.py` 在没有任何预制开关的前提下，凭自主编写的 `qkv_proj` + `gate_up_proj` 合并与连续档位重计算/保留策略逼近 v2 人工集成上限（仅差 0.77 pp）；剩余差距主要来自 `lm_head` 仍使用 `grad_checkpoint` 分块交叉熵（1024 tokens）而非多流 `@triton.jit` Cut Cross-Entropy。
2. **自定义 Triton-Ascend 算子探索率**：在三场均使用轻量模型 `volcengine/deepseek-v4.1-flash` 的实测中，模型优先选择了高确定性的 `torch_npu` 融合与权重合并，尚未主动编写完整的 `@triton.jit` 算子（沙箱与加载器已通过 Triton 3.6.0 单测支持）。引入更强代码推理模型或设置专门的 `lm_head` / `ApplyAdamW` 算子级子任务，是突破 52%+ MFU 的主要路径。
3. **验证覆盖范围**：当前验证覆盖 2 卡单机 Qwen3-8B 的 6 步审计与 28 步独立 AB/BA 复测；200 步以上长程语料收敛回归与针对注意力内部算子次序（如 `q_norm` 相对 RoPE 位置）的静态/长程约束仍待后续补齐。

## 6. 产物与复现入口

- 静态数据解析验收报告：`evidence/v3/index.html`（同步副本 `site/v3.html`），可离线直接打开或运行：
  ```bash
  python3 -m rsi_v3.report_v3 --scan evidence/v3 --out evidence/v3/index.html --serve --port 8766
  ```
- 归档数据：`evidence/v3/{track1_scratch,track2_from_r09,track3_frontier}/`（含 `campaign_v3.json`、`candidates/*.py`、`meta_ledger.jsonl`、`dyn_profile_*/dyn_summary.json` 与 `confirmation.json`）。
- 离线单测：`python3 -m unittest test_rsi_v3 -v`。
