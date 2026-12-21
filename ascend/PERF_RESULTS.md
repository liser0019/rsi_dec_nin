# 2026-12-16 · Qwen3-1.7B 双卡训练实测

**建议在本次负载上采用前向预取 2 层、关闭反向预取、保留前向聚合权重和本地分片 AdamW 的组合。** 同一对 Ascend 950DT、同一模型和相同 token 数下，换种子交叉复测的吞吐提高 59.88%，稳态步时降低 37.45%，MFU 增加 13.42 个百分点。每卡峰值显存分配增加约 2.63 GiB。

[切换初筛与复测，查看单步时延分布](../evidence/ascend/perf-1p7b/index.html) · [原始决策记录](../evidence/ascend/perf-1p7b/campaign.json) · [运行和计算口径](PERF.md)

## 主结果

| 指标 | 基线 | 入围配置 | 变化 |
|---|---:|---:|---:|
| 训练 MFU | 22.40% | 35.82% | +13.42 个百分点 |
| 稳态步时 | 466.68 ms | 291.89 ms | −37.45% |
| 双卡吞吐 | 17,554 token/s | 28,065 token/s | +59.88% |
| P95 步时 | 545.18 ms | 356.73 ms | −34.57% |
| 单卡有效矩阵算力 | 96.79 TFLOPS | 154.75 TFLOPS | +57.96 TFLOPS |
| 每卡峰值分配 | 31.07 GiB | 33.70 GiB | +2.63 GiB |

每个配置合并 2 次运行的 6 个稳态窗口，取窗口平均步时的中位数。P95 从每组 48 个单步样本计算。MFU 是有效模型矩阵 FLOP 除以整步用时和两卡 BF16 Cube 合计峰值 864 TFLOPS 的估算值。主表按未舍入数值计算变化。

## 初筛与交叉复测

[Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json) 结构共 1,720,574,976 个参数，模型随机初始化，使用合成 token。每卡 2 条序列，每条 2,048 token，全局每步 8,192 token。两种实现均用 SDPA、FSDPTurbo 原生 FSDP2、相同 BF16 前后向与 FP32 主参数和规约。基线在前向后重新分片，使用默认的逐张量 DTensor AdamW，预取深度为 0。

OpenMLE-Evo 从历史节点选择父代，`dashscope/deepseek-v4.1-flash` 从 18 个预先限定的配置中提案。首轮选中本地分片 AdamW、保留权重、前向预取 1 层。第二轮基于首轮实测把前向预取改成 2 层。两轮网关合计 2,567 个 token。两轮都使用反向预取 0，保留权重后无需再按层聚合反向权重。

| 种子 7123 初筛 | MFU | 步时 ms | 双卡 token/s | P95 ms | 相对第二次基线的吞吐变化 |
|---|---:|---:|---:|---:|---:|
| [第一次基线](../evidence/ascend/perf-1p7b/base/verified.json) | 24.13% | 433.38 | 18,903 | 441.24 | — |
| [第二次基线](../evidence/ascend/perf-1p7b/repeat/verified.json) | 26.50% | 394.60 | 20,760 | 399.96 | — |
| [预取 1 层](../evidence/ascend/perf-1p7b/trial1/verified.json) | 41.00% | 255.04 | 32,120 | 263.36 | +54.72% |
| [预取 2 层](../evidence/ascend/perf-1p7b/trial2/verified.json) | 41.81% | 250.06 | 32,760 | 254.78 | +57.80% |

两次基线吞吐相差 9.83%。按预设规则计算的晋级门槛为 19.65%。预取 2 层比 1 层的初筛吞吐只高约 1.99%，尚无证据表明两层本身一定优于一层。控制器按初筛吞吐选出第二轮组合单独复测。

| 种子 8123，按执行顺序 | MFU | 步时 ms | 双卡 token/s | P95 ms |
|---|---:|---:|---:|---:|
| [A1 基线](../evidence/ascend/perf-1p7b/confirm_a1/verified.json) | 19.95% | 524.17 | 15,628 | 618.94 |
| [B1 候选](../evidence/ascend/perf-1p7b/confirm_b1/verified.json) | 41.33% | 252.96 | 32,384 | 257.93 |
| [B2 候选](../evidence/ascend/perf-1p7b/confirm_b2/verified.json) | 30.80% | 339.50 | 24,129 | 418.38 |
| [A2 基线](../evidence/ascend/perf-1p7b/confirm_a2/verified.json) | 23.31% | 448.51 | 18,265 | 482.32 |

正序 A1→B1 吞吐增加 107.21%，反序 B2→A2 中 B2 相对 A2 增加 32.11%。两组均更快，合并吞吐提升超过门槛，P95 也下降。控制器将 `trial2` 记为通过。**正反序的增幅差距很大**，当前记录不足以把波动归因到某个硬件或软件因素。不能据此承诺长期训练固定提速 59.88%。

## 分项实验

用第三个种子 9123 在同一对卡上另开一份租约。下表各方案都与该轮首尾两次基线合并后的结果比较。每个单项测一次，共 3 个稳态窗口。原始记录见[分项汇总](../evidence/ascend/ablate-1p7b/ablation.json)，服务器目录为 `runs/ablate-1p7b-01`。

| 配置 | MFU | 步时 ms | 双卡 token/s | P95 ms | 每卡峰值 GiB | 吞吐变化 |
|---|---:|---:|---:|---:|---:|---:|
| [基线 A1](../evidence/ascend/ablate-1p7b/a1/verified.json) 与 [A2](../evidence/ascend/ablate-1p7b/a2/verified.json) 合并 | 24.86% | 420.66 | 19,474 | 457.88 | 31.07 | — |
| [仅本地分片 AdamW](../evidence/ascend/ablate-1p7b/local/verified.json) | 29.95% | 349.16 | 23,462 | 351.28 | 31.07 | +20.48% |
| [仅保留权重与前向预取两层](../evidence/ascend/ablate-1p7b/communication/verified.json) | 32.87% | 318.11 | 25,752 | 323.22 | 33.70 | +32.24% |
| [二者合用](../evidence/ascend/ablate-1p7b/both/verified.json) | 39.85% | 262.39 | 31,221 | 264.73 | 33.70 | +60.32% |

单独调整通信策略的收益更大。保留前向聚合的权重可省去反向再次聚合，代价是每卡多占 2.63 GiB。若显存紧张，可以先用本地分片 AdamW，实测峰值与基线相同。在通信策略已调整的情况下，加上本地分片 AdamW 又缩短了 55.72 ms/步。组合在第三个种子上再次领先，增幅接近正式交叉复测。

两次基线分别为 401.50 和 442.53 ms/步，后一次吞吐比前一次低 9.27%。本轮按 A1、本地分片 AdamW、组合、通信策略、A2、foreach 的顺序运行，各单项增幅不宜直接相加。实验没有进一步拆分权重保留和预取深度的贡献。

**排除的变体**　保持相同的权重保留和预取策略，改用本地 `foreach=True` 批量更新。两进程 CPU 小样本对照通过，但在昇腾上，[rank 1](../evidence/ascend/ablate-1p7b/foreach/rank1.json) 第 2 步的采样参数已出现约 5.82×10⁻¹¹ 的差异。第 3 步的全局平均损失与基线相差约 1.07×10⁻⁴，两卡在第 6 步和第 36 步的完整状态哈希均与基线不同。控制器判为 `numeric_failure`，未计入性能排名。当前证据不足以定位具体的算子或舍入原因。

## 正确性

- 每个 rank 实际持有 860,287,488 个 FP32 主参数。基线和入围候选的独立参考各覆盖 310 个张量。首步和相同种子的未分片模型对照，两卡本地损失误差、梯度最大绝对误差和相对 L2 误差均为 0。
- 每条 6 步审计轨迹在两个 rank 共重算 216 个 AdamW 坐标更新。搜索和复测中的参数最大绝对误差低于 7.56×10⁻⁸。相同种子下各候选与基线第 6 步和第 36 步的参数、两个矩和优化器步数的完整分片 SHA-256 均相同。
- [基线恢复](../evidence/ascend/perf-1p7b/restart/verified.json)和[候选恢复](../evidence/ascend/perf-1p7b/confirm_restart/verified.json)均从第 3 步的 DCP 重启。第 4–6 步实际输入哈希、损失、梯度范数、采样状态与连续训练一致。该验证覆盖固定输入流，不涉及原始 BaseTrainer 跨 epoch 的数据采样器。
- 每个实验使用独立的双进程 torchrun，在同一容器与同一双卡租约中顺序测量。正式搜索位于服务器 `~/ascend_rsi/rsi_dec_nin/runs/perf-1p7b-01`。完整 DCP 留在服务器，已将 JSON、代码指纹和离线报告归档至本地。
