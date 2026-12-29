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

## 五（续）、Phase 2 系统能力扩宽与闭环自演化实机验证（2026-12-29，51.7% MFU）

在 Phase 1 基础上继续在 `ascend-rsi-v2` 分支完成了底层算子扩宽、动态 Profiler 闭环、深度思考分级路由、受控 AST 补丁沙箱、外层工作流元演化及静态数据驱动验收报告（仅限双卡 Ascend 950DT + Qwen3-8B）：

### 1. Phase 2 新增框架能力
- **底层高杠杆算子接口**（`rsi_v2/ops_npu.py` + `rsi_v2/space.py` + `rsi_v2/worker.py`）：
  - `rope`：`torch_npu.npu_rotary_mul` 融合旋转位置编码（正反向复用缓存 `-sin`）；
  - `add_rms`：`torch_npu.npu_add_rms_norm` 融合 Attention 残差加与 `post_attention_layernorm`；
  - `ce_mode`：新增原生双流 Triton Cut Cross-Entropy（`"cce"` 免保存 logits / `"cce_store"` 缓存 logits 消除反向重算），零 `cann_ops_transformer` 权限依赖；
  - `fused_gate_up`：在 FSDP2 封装前物理合并 `gate_proj` 与 `up_proj` 为 `gate_up_proj`，单次大 GEMM 直接接 `npu_swiglu` 消除每步 `torch.cat` 拷贝；配合 `gates.py` 跨卡全局同构指纹映射（`isomorphic_global=True`），合并与未合并权重布局全量 8.19B 参数校验完全同构；
  - `fast_clip`：稳态训练步零 D2H `.item()` 同步的批量梯度裁剪；
  - `recompute` 细粒度扩展至 `(0, 3, 6, 9, 12, 18, 27, 36)`，同步上报 `reserved_gib` 分配器预留水位。
- **RSI 框架闭环升级**：
  - **动态 Profiler 闭环**（`rsi_v2/dyn_profile.py`）：跨越 MFU 台阶后自动在热 worker 上补抓 5 步（2 warmup + 3 active）双卡 Level1 Trace，34 秒内完成解析、计算瓶颈迁移差值并自动清理原始 trace，实时更新下一轮 Prompt；
  - **深度思考分级 + 受控 AST 补丁**（`rsi_v2/llm.py` + `rsi_v2/code_patch.py`）：常规轮次走 `volcengine/deepseek-v4.1-flash`（`thinking=disabled`），停滞/逃逸/重试自动切换深度思考模式（`thinking=enabled`）并开放白名单 AST `mlp_patch`；
  - **外层工作流元演化**（`rsi_v2/meta_evolve.py`）：基于阶段遥测 $\Psi_t$ 自动演化工作流配置 $W_t \to W_{t+1}$，按单调 Pareto 准则晋升或回退并记录 `workflow_ledger.jsonl`；
  - **纯静态 JSON 解析验收报告**（`rsi_v2/report_v2.py`）：零手工文案，自动解析单场或批量 `campaign_v2.json` / `confirmation.json` / `long_converge.json` 生成 `report.html` 与 `evidence/v2/index.html`。

### 2. Campaign 3（Phase 2 `p2_b2_meta`：`batch=2` 真实语料，10 轮 / 2 阶段外层元演化）
完整证据归档于 `evidence/v2/e2e_deepseek/p2_b2_meta/`：
- **纯 `volcengine/deepseek-v4.1-flash` 自主演化轨迹**（10 轮共 12 次 API 调用、38,137 token、零预置优解）：
  - 基线（`chunk_ce=512, recompute=18`）：`1,491.71 ms`（`30.02% MFU`，`67.84 / 86.97 GiB`）
  - `r01`：`1,413.96 ms`（`31.66% MFU`）— 启用 `fa2 + rms + add_rms + rope + swiglu + fused_gate_up + fast_clip`
  - `r02`：`1,012.43 ms`（`44.22% MFU`）— 叠加 `f/b=[1,1,1] + sum=True` → **触发动态 Profiler #1**（回报 `Computing 86.3% (+27.8pp)`、`Unoverlapped Comm 13.7% (-27.3pp)`）
  - `r03`：**`892.98 ms`（`50.14% MFU`，首次突破 50%）** — 结合动态画像自主叠加 `ce_mode=cce + opt=npu_fused` → **触发动态 Profiler #2**（回报 `Unoverlapped Comm` 反弹 `+1.87pp` 至 `15.56%`）
  - `r04`：**`889.98 ms`（`50.31% MFU`）** — 针对通信反弹加上 `retain=2`
  - `r06`：**`883.87 ms`（`50.66% MFU`）** — 下探 `recompute=9`（`66.83 / 85.66 GiB`）
  - `r08`：**`870.66 ms`（`51.42% MFU`）** — 切换 `ce_mode=cce_store` 缓存 logits 消除反向重算（`67.98 / 86.81 GiB`）
  - `r09`：探测 `cce_store + recompute=6` 触及 `91.75 GiB` 显存墙 OOM，`ResidentWorkerManager` 自动拉起新 worker 恢复
  - `r10`：**`865.37 ms`（`51.74% MFU`，`9,467 tok/s`，`+72.31%`）** — 保持 `recompute=9` 并将 `retain` 增至 `4`（`68.70 / 87.54 GiB`）；外层元演化触发 Pareto 晋升（`50.31% → 51.74%`）
- **独立种子 `8123` AB/BA Holdout 复测（正式通过，`confirmation.json`）**：

| 指标 | 基线（`batch=2`） | DeepSeek `r10` 方案 | 变化 / 校验 |
| --- | ---: | ---: | --- |
| 稳态步时 | 1,522.35 ms | **875.81 ms** | **-42.47%** |
| 双卡吞吐 | 5,381.4 tok/s | **9,354.5 tok/s** | **+73.82%**（正序 +70.98% / 反序 +76.72%） |
| MFU | 29.41% | **51.13%** | **+21.72 pp**（相对原生 `batch=1` 20.12% 提升 **2.54×**） |
| P95 步时 / 峰值显存 | 1,804.5 ms / 67.84 GiB | **1,135.3 ms / 68.70 GiB** | P95 降 37.1%，显存安全 |
| 全量 8.19B 参数同构校验（Step 36） | — | `param_cosine = 0.99999998`，`param_l2_rel = 2.06e-6` | **PASS（L2 同构）** |

- **200 步真实语料长程收敛对齐（`seed=8123`，`long_converge.md` / `long_converge.json`）**：
  - 连续 200 步稳态中位数：`1,494.27 ms`（`29.96% MFU`）→ **`866.25 ms`（`51.69% MFU`，`9,456.8 tok/s`，持续提速 `+72.50%`）**，峰值显存全程稳定 `68.70 GiB` 无泄漏；
  - Loss 轨迹高度重合：全 200 步平均相对误差 **`1.45%`**（最大 `3.18%`），第 200 步终值 **`3.45600` vs `3.46647`**（差 `0.30%`）；
  - 第 200 步全量 8.19B 参数全局同构对齐：**`param_cosine = 0.99999518`**，**`param_l2_rel = 7.16e-5`**。

---

## 六、运行与离线验证命令

### 本地离线单元测试（无需 NPU 或密钥）
```bash
OPENRSI_ROOT=../OpenRSI python3 -B -m unittest test_rsi_v2 test_infra8 test_fast_ab test_adaptive_ab test_profile_pair test_cold_ab test_long_ab
```

### 生成纯静态数据驱动验收报告
```bash
# 单场实验验收报告
python3 -m rsi_v2.report_v2 --campaign evidence/v2/e2e_deepseek/p2_b2_meta
# 扫描目录下全部实验并生成多场次切换页面
python3 -m rsi_v2.report_v2 --scan evidence/v2 --out evidence/v2/index.html --sync-site
```

### 在 `a5411` 上提交纯 DeepSeek 自主演化（带动态 Profiler、两阶段元演化与换种子 8123 复测）
```bash
npu-run submit 2 --minutes 25 -- bash -lc '
  cd ~/ascend_rsi/rsi_v2 && source ascend/env.sh
  python3 -B -m rsi_v2.run_v2 \
    --out /data/h30085347/rsi_v2_runs/my_run \
    --initial runs/evo-init/7123.pt \
    --holdout-initial runs/evo-init/8123.pt \
    --rounds 10 --meta-stages 2 --batch 2 --grad-accum 1 --windows 2 --dataset corpus \
    --profile-dir /data/h30085347/rsi_v2_trace/out_d20/candidate \
    --bank /data/h30085347/rsi_v2_runs/bank.jsonl \
    --fast-model volcengine/deepseek-v4.1-flash
'
```
