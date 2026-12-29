# Ascend RSI v2 · 分层校验、高杠杆算子空间与统一自演化控制器

本目录文档记录 `ascend-rsi-v2` 分支针对昇腾 950DT 双卡 Qwen3-8B（FSDPTurbo / FSDP2）所完成的 P0 / P1 / P2 全栈框架升级。

> **核心原则（零作弊、零代劳）**：框架只负责暴露安全可校验的硬件能力开关、客观采集 Profiler 瓶颈、实施防作弊分层校验和引导排序；所有具体的优化配置组合与逐轮算法演化均由外部大模型 API（默认 `volcengine/deepseek-v4.1-flash`）从零冷启动自主提出，完整保留每轮 API 原始请求与回复供离线回放审计。

---

## 一、P0-1：双卡 NPU Profiler 瓶颈定位与 SOL 理论天花板

使用 `profile_pair.py` 在双卡 Ascend 950DT 上采集 Native vs D20（历史 L1 最佳，25.3% MFU）的 5 步预热 + 5 步 Level1 Trace（归档于 `evidence/v2/profile_d20/`）：

| 维度 | Native 原生 | D20（L1 最佳） | 诊断结论 |
| --- | ---: | ---: | --- |
| Computing（总计算） | 517.90 ms (44.7%) | 521.04 ms (58.5%) | 真正做矩阵乘的 `MatMulV3` 仅占 **229.23 ms** |
| Communication（总通信） | 709.65 ms | **713.07 ms** | 8.19B 全参 AllGather + ReduceScatter 固定通信量构成强通信墙 |
| 未与计算重叠的通信 | 591.31 ms (51.0%) | **365.15 ms (41.0%)** | 仍有 41% 整步时间暴露在通信等待中 |
| Free（Host 空泡） | 49.86 ms (4.3%) | **4.56 ms (0.5%)** | 预取已基本消除 Host 空泡 |

**算子热点与物理天花板结论**：
1. 常规 `AdamW` 被拆成大量零散 Vector 算子（`Mul` 51 ms、`ForeachCopy` 33 ms、`Addcdiv` 28 ms、`Lerp` 22 ms、`RealDiv` 19 ms、`Addcmul` 17 ms、`Sqrt` 16 ms 等），合计吃掉 **106+ ms/步**。
2. 在 `batch=1, seq=2048`（全局 4,096 tok/step）下，固定 713 ms 通信 > 521 ms 总计算，纯 L1 调度的物理天花板被锁死在约 31% MFU 以下；必须同时解放 **融合算子 / 融合 AdamW** 与 **显存释放（`chunk_ce` + 选择性 `recompute`）解锁更大 micro-batch**，才能突破 40%–50% MFU。

---

## 二、P0-2：L1 / L2 分层校验门禁与高杠杆优化空间

### 1. 分层正确性校验（`rsi_v2/gates.py`）

借鉴 `RedRSI-Serve` §4.1，将候选自动划入两档门禁，防止用调度级逐字节哈希误杀合法的 BF16 融合算子，同时绝不放松防作弊底线：

- **L1（调度/通信类改动）**：继续保持逐字节全分片 SHA-256 `tree_hash` + `1e-6` 严苛数值容差。
- **L2（融合算子/分块 CE/重计算/融合 AdamW）**：
  - **绝不放宽的工作量硬约束**：`batch_hash`、每步有效 token 数、`opt_step` 连续性、模型参数与分片规模 100% 严格一致；**强制执行 CPU 双精度独立 AdamW 公式重放**（曾直接抓出 `npu_apply_adam_w` 传入 `beta^t` 而非 `beta^(t-1)` 导致的 `4.12e-5` 数学偏差）。
  - **BF16 合理噪声上界与全局状态锁**：第 1–6 步审计 loss 相对差 $\le 1\%$、全分片 8.19B 参数 L2 相对差 $\le 10^{-3}$、64 维确定性稀疏投影余弦相似度 $\ge 0.9999$（实测融合算子可达 `0.9999999–1.0000000`）、稳态窗口 loss 相对差 $\le 5\%$ 且防 10× 梯度爆炸/坍缩。
  - **第 3 步双卡早停门**同时支持 L1 与 L2 自动分级判定。

### 2. 新增高杠杆接口（`rsi_v2/space.py`）

在完全向下兼容旧 7 字段的基础上，向大模型开放 4 项新维度与 1 项融合优化器（零外部 `cann_ops_transformer` 权限依赖）：
- `attn`: `"sdpa"` | `"fa2"`（原生 `torch_npu.npu_fusion_attention`，BNSD + `sparse_mode=3` 因果掩码）
- `swiglu`: `bool`（`torch_npu.npu_swiglu` 融合 MLP）
- `chunk_ce`: `0 | 256 | 512 | 1024`（FSDP2 透明 `lm_head` 分块线性交叉熵，省掉 ~1.16 GiB/micro-batch 巨型 FP32 logits 峰值）
- `recompute`: `0 | 9 | 18 | 27 | 36`（前 $k$ 层选择性激活重计算，释放显存解锁 `batch=2` 及以上微批）
- `opt`: 新增 `"npu_fused"`（单内核 `torch_npu.npu_apply_adam_w`，实测将优化器耗时从 **106.5 ms 降至 44.6 ms**，降幅 **58%**）

---

## 三、P1：搜索器三大硬伤修复与模型分级（`rsi_v2/surrogate.py`）

1. **统一机制族口径**：`select_parent_unified` 与 `RiskAwareSurrogate` 共用唯一的 `mechanism_family(program)`，修复旧版父代选择仅按 `forward/backward` 分族导致新颖度失效的问题。
2. **风险感知贝叶斯 UCB + 删失峰值显存模型**：不再丢弃 `numeric_failure` 与 `npu_oom` 样本，基于特征级 Beta 后验估计失败概率 $p_{\text{fail}}(x)$ 并结合 OOM 删失下界拟合显存增量，避免 UCB 把高风险雷区误当高不确定性宝藏去反复试错。
3. **紧凑 Prompt 压缩 + Profiler 注入 + 模型分级路由**：固定发送 `native + parent + top-3 + 最近 3 轮 + 失败归因表 + 已测紧凑签名 + 真实 Profiler 瓶颈摘要`；支持 `fast_model`（默认 `volcengine/deepseek-v4.1-flash`）与可选 `strong_model` 在停滞/重试/补丁阶段自动升级。

---

## 四、P2：统一控制器、异步预检、分桶经验库与真实语料

- **统一可配置控制器**（`rsi_v2/controller.py` + `rsi_v2/run_v2.py`）：通过 CLI 开关自由组合 L1/L2、早停、自适应调度、异步预检、多批量与真实语料，替代零散的 `*_ab.py` 分叉脚本。
- **CPU 异步提案预检重叠**（`AsyncProposalPrefetcher`）：双卡运行当前候选的同时后台生成并静态校验下一轮候选，带 `(history_version, parent_id)` 版本标签，若当前轮刷新最优则自动丢弃过期预检。
- **防 `RSI-Drift` 严格分桶经验库**（`rsi_v2/memory.py`）：按 `(device, cube_cores, cann_version, torch_version, fsdp_commit, model_shape, workload_tokens, tier)` 严格隔离，跨桶仅作 `cross_scope_hypothesis_only` 提示，并自动检测基线漂移（`> 3σ` 标为 `stale_needs_reverify`）。
- **确定性真实语料打包**（`rsi_v2/corpus.py`）：支持离线预分词 `.pt` 与本地真实文本/代码语料确定性打包，保留真实自然语言 Zipf 分布与收敛特性。

---

## 五、纯 `volcengine/deepseek-v4.1-flash` 自主演化实机验证（2026-12-29，真实语料）

在 `a5411` 双卡 Ascend 950DT 上，采用**零预置冷启动**（仅给原生/最小防 OOM 基线 + 客观 P0-1 Profiler 瓶颈数据，100% 由 `volcengine/deepseek-v4.1-flash` 自主提案与演化），完整证据归档于 `evidence/v2/e2e_deepseek/`：

### 1. Campaign 1（`batch=1`, 4,096 tok/step，真实语料，6 轮）
- **搜索成本**：共 6 次 API 调用、**0 次退回**、总计仅 **11,529 token**（输入 8,092 / 输出 3,437，均值 1,921 tok/轮，较旧版降幅明显）。
- **CPU 异步预检**：`launched=5, hits=5, errors=0`（5/5 命中）。
- **换种子 `8123` AB/BA 独立复测**：在线入围 L1 方案（`f=[1,1,1] b=[1,1,1]`）确认提速 **+24.73%**（`1,129.10 → 905.25 ms`，`3,628 → 4,525 tok/s`，`19.83% → 24.73% MFU`）；DeepSeek 在 R01/R02 自主提出的 L2 融合方案在分步容差复核下分别达 **861.99 ms（+29.34%，25.97% MFU）** 和 **842.48 ms（+32.34%，26.57% MFU，`param_cosine=0.99999999`）**。

### 2. Campaign 2（`batch=2`, 8,192 tok/step，真实语料，6 轮）
- **搜索成本**：共 8 次 API 调用、2 次去重退回、总计 **18,480 token**（输入 13,544 / 输出 4,936）；CPU 异步预检因多轮刷新最优安全丢弃 5 次过期预检（`stale_drops=5, errors=0`）。
- **DeepSeek 自主演化轨迹**（零人工干预）：
  - 基线（`chunk_ce=512, recompute=18`）：`1,507.74 ms`（29.70% MFU）
  - R01（`warm`）：借鉴跨桶 `cross_scope_hypothesis_only` 提示先开 `f/b=[1,1,1]` → **`1,089.51 ms`（41.10% MFU）**
  - R02（`diversify`）：叠加 `sum=True` → **`1,085.37 ms`（41.25% MFU）**
  - R03（`explore`）：结合 Profiler 算子热点自主组合 `retain=2 + opt=npu_fused + rms=True + attn=fa2 + swiglu=True` → **`956.55 ms`（46.81% MFU，峰值显存反降至 66.83 GiB）**
  - R05 → R06（`refine` → `escape`）：实测 `recompute=27` 变慢后，DeepSeek 利用显存余量主动把 `recompute` 降至 `9` → **`948.87 ms`（47.19% MFU）**
- **换种子 `8123` AB/BA 独立复测（正式通过，见 `evidence/v2/e2e_deepseek/c2_b2_corpus/confirmation.json`）**：

| 指标 | 基线（`batch=2` 防 OOM 基线） | DeepSeek R06 自主演化方案 | 变化 |
| --- | ---: | ---: | ---: |
| 稳态步时 | 1,492.58 ms | **952.62 ms** | **-36.18%** |
| 双卡吞吐 | 5,488.49 tok/s | **8,599.46 tok/s** | **+56.68%**（正序 +56.28% / 反序 +57.08%） |
| MFU（同 `ascend/metrics.py` 口径） | 30.00% | **47.00%** | **+17.00 个百分点**（相对原生 `batch=1` 20.1% 提升 **2.34×**） |
| P95 步时 | 1,502.15 ms | **977.83 ms** | 优于基线（无尾延迟退化） |
| 峰值显存 | 67.84 GiB | **67.87 GiB** | 持平（远低于 91.75 GiB 上限） |
| 第 26 步双卡全参数校验 | — | Rank0/1 `param_cosine = 1.0000000`，`param_l2_rel = 1.41e-5 / 1.38e-5` | **PASS（L2）** |

- **防漂移分桶经验库**：`scoped_experience_bank.jsonl` 自动记录 12 条经验并严格隔离在 2 个独立 `ScopeKey` 桶（`70dafca1abd1c1a2` 对应 4,096 tok 桶 6 条，`2ad7ced352d65485` 对应 8,192 tok 桶 6 条）。

---

## 六、运行与离线验证命令

### 本地离线单元测试（无需 NPU 或密钥）
```bash
OPENRSI_ROOT=../OpenRSI python3 -B -m unittest test_rsi_v2 test_infra8 test_fast_ab test_adaptive_ab test_profile_pair
```

### 在 `a5411` 上提交纯 DeepSeek 自主演化（带换种子 8123 AB/BA 独立复测）
```bash
npu-run submit 2 --minutes 28 -- bash -lc '
  cd ~/ascend_rsi/rsi_v2 && source ascend/a5411.sh
  python3 -B -m rsi_v2.run_v2 \
    --out /data/h30085347/rsi_v2_runs/my_run \
    --initial runs/evo-init/7123.pt \
    --holdout-initial runs/evo-init/8123.pt \
    --rounds 6 --batch 2 --grad-accum 1 --windows 2 --dataset corpus \
    --profile-dir /data/h30085347/rsi_v2_trace/out_d20/candidate \
    --bank /data/h30085347/rsi_v2_runs/bank.jsonl \
    --fast-model volcengine/deepseek-v4.1-flash
'
```
