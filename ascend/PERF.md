# 以 MFU、步时和吞吐评测双卡训练

目前在 a5411 上优先运行 [Qwen3-4B](QWEN4.md)。本页的 1.7B 实测为历史数据。

从项目根目录使用 `ascend/run.sh perf` 运行。大模型模式复用原来的 FSDPTurbo 训练、DCP 恢复、OpenMLE-Evo 选父和数值校验，扩展了优化器与分片策略。旧的小模型入口和归档仍可使用。

## 在 a5411 运行 1.7B

现有容器内的目录是 `~/ascend_rsi/rsi_dec_nin`。每次选择一个新目录。先看 `npu-run status`，避免与同一账户的其他作业重叠。首次大模型运行需要为分片检查点和初始权重缓存预留空间，双种子搜索建议至少有 70 GiB 空余。中间的初始化缓存随控制器退出清理，两份 DCP 默认保留。

仅跑双卡基线、DCP 恢复与第二次基线，不调用模型网关。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && source ascend/a5411.sh && bash ascend/run.sh perf runs/qwen17-base'
```

开启两轮优化。密钥从本机交互输入，经 SSH 标准输入送到控制器。AI 提案进程只能选择已经验证过格式的参数。密钥不写入命令参数、训练进程环境、日志或实验 JSON。

```bash
read -rs -p 'Gateway key: ' key
printf '\n'
printf '%s\n' "$key" | ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && source ascend/a5411.sh && bash ascend/run.sh perf runs/qwen17-search --rounds 2'
unset key
```

不使用网关时，也可单独测试某个配置。下面的例子将基线和本次入围配置放在同一租约内对比。后者保留前向聚合权重、前向预取两层，并在本地分片上执行 AdamW。单向 A→B 适合快速检查，不参与正式晋级。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && source ascend/a5411.sh && bash ascend/run.sh pair runs/qwen17-pair --large --recipe 2 0 --keep --optimizer local'
```

完整搜索脚本使用卡池租约，单次两卡、28 分钟，在同一个容器内依次启动不同实验。显式设置前向与反向预取层数，不指定物理卡号。任一子进程超时会结束整轮任务，以便释放资源。计时不含排队和初始化。如果卡池服务连接中断，可先查询排队和租约状态，避免重复申请。

分项实验使用第三个种子 9123。它在一份独立租约内依次测量基线、本地分片 AdamW、两类改动合用、仅调整通信策略、重复基线和额外的 foreach 变体。各项都和同种子首次基线进行逐步审计与完整状态哈希比较。此入口无需网关，也不重复生成检查点。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && source ascend/a5411.sh && npu-run submit 2 --minutes 16 -- python3 -u -m ascend.ablate runs/qwen17-ablate --depth 2'
```

## 工作量

- 采用 [Qwen3-1.7B 官方配置](https://huggingface.co/Qwen/Qwen3-1.7B/blob/main/config.json) 的层数、投影尺寸、RoPE 参数和词表大小，随机初始化训练。28 个解码层，隐藏维度 2,048，SwiGLU 中间维度 6,144，16 个查询头，8 个 KV 头，头维度 128。输入嵌入与输出投影共享参数，词表为 151,936。实际参数总量必须等于 1,720,574,976。
- 每卡每步两条长度 2,048 的合成序列，两个 rank 消费不同样本。所有目标均有效，全局每步固定 8,192 token。采用因果 SDPA，BF16 前后向，FP32 主参数及规约。权重衰减、学习率、裁剪和 AdamW 超参数见 [worker.py](worker.py)。
- 每条完整轨迹先审计 6 步，然后连续运行 3 个 10 步窗口，各去掉前 2 步预热。每次完整运行共更新 36 步，24 个稳态样本参与延迟分布。所有实现都执行相同工作量，不能通过缩短序列、修改批量或跳过更新提高排名。

## 三项指标的计算

[metrics.py](metrics.py) 按模型配置和实际参数总量交叉核对。训练 FLOP 数以矩阵乘加为主，1 次 FMA 记 2 FLOPs，前向及两次反向共 3 份。

| 组成 | 每个有效 token 的训练 FLOPs |
|---|---:|
| 注意力 Q、K、V、输出投影和 SwiGLU 的三个投影，加一次词表输出投影 | 10,322,706,432 |
| 因果注意力 QKᵀ 与 PV，按下三角有效位置计 | 704,987,136 |
| 合计 | 11,027,693,568 |

令层数为 L，隐藏维为 H，查询投影宽度为 Q，KV 投影宽度为 K，SwiGLU 中间宽度为 I，词表大小为 V，序列长度为 S。每 token 的主矩阵训练量为 `6 × [L × (2H(Q+K) + 3HI) + HV] + 6LQ(S+1)`。输入查表不重复计为矩阵乘，忽略归一化、激活函数、损失和优化器等点运算的 FLOP，计时包含这些操作。重计算和填充操作不会增加有效 FLOP。

| 指标 | 计算与单位 |
|---|---|
| 稳态步时 | 各 rank 在窗口边界同步，取两卡较大的每步平均耗时，再取所有稳态窗口的中位数，单位 ms/步 |
| P50 和 P95 步时 | 每个稳态步结束同步，两个 rank 的单步时间取较大值，合并样本按最近秩取分位数 |
| 双卡吞吐 | `8,192 × 1,000 / 稳态步时`，单位 token/s |
| 单卡有效 TFLOPS | `双卡吞吐 × 11,027,693,568 / (2 × 10¹²)` |
| 训练 MFU | `单卡有效 TFLOPS / 432 × 100%` |
| 单卡峰值分配 | 重置窗口峰值后，取两卡所有窗口中最大的 PyTorch 分配量，单位 GiB，不含驱动和框架之外的分配 |

设备名和 Cube 核数从每个 rank 的运行时属性读取。两张 Ascend950DT_9582 都是 32 个 Cube 核，CANN 9.2.1 平台配置给出 1,650 MHz 和 16 × 16 × 16 的矩阵块。按 [华为《昇腾 950 NPU 架构白皮书》表 3-1](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf#page=14)，本机采用单卡 BF16 Cube 密集矩阵峰值 432 TFLOPS。未知规格会报错，需核对后再扩展峰值表。

MFU 衡量完整训练步中有效矩阵计算量与理论峰值的比值。计时包含设备同步、前反向、HCCL、梯度裁剪和优化器，输入预先驻留于 NPU。计时排除模型初始化、参考模型、DCP、日志、哈希和离线数据准备，不能直接代替包含真实数据读取的整场训练耗时。

## 搜索空间和验收

1. 控制器给模型的候选来自 [large_propose.py](large_propose.py) 的 18 种组合。可改变前向和反向预取，或保留前向聚合后的权重至反向，减少反向重聚合。保留权重时反向预取固定为 0。优化器可选标准 DTensor AdamW、本地分片 AdamW 和本地 foreach AdamW。第一步保留原生优化器初始化，后续两条本地路径直接使用原始分片与动量状态。
2. 所有候选均须和固定基线逐步核对审计数据、更新与第 6 步及第 36 步完整状态哈希。基线和入围候选另外执行全模型首步独立梯度校验，按参数分块用 CPU Gloo 规约，独立于训练所用的 HCCL ReduceScatter。在第 3 步保存 DCP，启动新进程恢复到第 6 步。
3. 三项核心指标来自同一固定工作量。使用吞吐比打分一次，避免三重计分。初筛使用种子 7123 的第二次基线作分母。晋级门槛为 1 加以下三者的最大值，分别是 2%、两次基线的吞吐比离 1 的绝对偏差的两倍、三个对应稳态窗口时间比离 1 的绝对偏差中位数的两倍。
4. 入围候选用种子 8123 按 A1、B1、B2、A2 顺序复测。A 是基线，B 是候选，每组共 6 个窗口、48 个单步样本。初筛、合并复测均须超过门槛，正序和反序都要更快，合并 P95 的增幅不得超过 5%。门槛属于工程筛选规则，短时对照不提供统计显著性保证。

## 离线复核

从代码仓库根目录执行。前两项重算记录与生成报告只使用 Python 标准库。完整单元测试需要可读的 OpenRSI 上游选父模块。额外的两进程 CPU 分片优化器对照需要 PyTorch。

```bash
python3 -B -m ascend.perf evidence/ascend/perf-1p7b --replay
python3 -B -m ascend.ablate evidence/ascend/ablate-1p7b --replay
python3 -B -m ascend.report evidence/ascend/perf-1p7b evidence/ascend/perf-1p7b/index.html
python3 -B -m unittest discover
python3 -B -m ascend.check_optimizer_cpu
```

重放从原始双卡 JSON 重新验证指标和晋级决策，无法在没有原始训练张量的情况下重新计算全量状态哈希。线上轨迹与离线复核共同构成实验记录。
