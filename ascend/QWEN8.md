# a5411 上的 Qwen3-8B 双卡训练

[迭代与收益归因](ITERATIONS.md) · [8B 实测结果](QWEN8_RESULTS.md) · [交互报告](../evidence/ascend/perf-8b/index.html)

本入口复用 4B 的单容器 OpenMLE-Evo 搜索、FSDPTurbo 原生 FSDP2、两次基线和独立种子交叉复测。每次提交由卡池分配两张 NPU，结束后自动归还。本轮每份租约均申请 30 分钟。推荐把初筛和复测分开。代码和日志在 a5411 的 `~/ascend_rsi/rsi_dec_nin`，环境见 [a5411 运行说明](QWEN4.md)。不需要新容器或系统级修改。

## a5411 的租约

2026 年 12 月 16 日核对本机 `npu-run guide`、`npu-run --help` 和 `npu-run pool`。8 张卡全部纳管，可分配不连续的卡，按先到先得排队。工具帮助列出的默认时长为 5 分钟。帮助声称最长 60 分钟，但本机服务端拒绝了 55 分钟的请求，并明确返回时长需在 1–30 分钟。当前提交入口据此限制为 1–30 分钟。实际分配与续期以 `npu-run status` 为准。帮助指向的 `/home/.npu-pool/README.md` 在此次登录的容器中不存在。规则可能调整，提交前先查当前机器。

| 场景 | 命令与行为 |
|---|---|
| 提交单次作业 | `npu-run submit 2 --minutes 30 -- 命令`，执行结束自动归还。项目入口已经调用它。 |
| 反复调试 | `npu-run run --cards 2 --minutes 30 命令`，结束后保留租约。整批跑完执行 `npu-run release`。 |
| 查看和续期 | `npu-run status` 查看剩余时长，`npu-run extend 10` 申请续期 10 分钟，需再次确认实际剩余时间。 |
| 闲置与到期 | 连续 1 分钟无负载警告，2 分钟无负载回收。到期仍占用租约卡的进程会被强制终止。 |
| 设备选择 | 由卡池注入租约信息，不要手动设置 `ASCEND_RT_VISIBLE_DEVICES` 直接启动。 |

## 从本地提交

下列命令按首次复现实验编写。重新运行时使用新的实验名称。两个阶段的 CPU 初始化缓存可以共用。每个种子约 31 GiB，两个分片检查点共约 184 GiB，建议额外预留缓冲空间。先在 CPU 上初始化两个种子的随机权重，避免在两份租约中重复等待。缓存只含初始权重和冻结的负载配置，训练前验证配置和键，首步未分片模型独立重新初始化。也可省略缓存准备和后续命令中的 `--initial-dir`，让控制器在租约中临时生成权重。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && npu-run status && df -h .'
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && source ascend/a5411.sh && OMP_NUM_THREADS=6 python3 -B -m ascend.prepare8 runs/8b-init-01'
```

只验证基线、DCP 恢复和重复基线时，用下方命令。完整初筛也会运行这些检查，可以直接跳到初筛。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && python3 -B submit4.py 8b-base-01 --model 8b --initial-dir runs/8b-init-01'
```

本次 30 分钟的首次初筛遇到到期回收。提交入口现支持 `--minutes` 调整时长，默认仍为 30 分钟。建议分阶段提交。如用 `bash ascend/scale.sh` 前台运行，等价选项为 `RSI_LEASE_MINUTES=30`。

初筛先测试 4B 胜出方案，再通过模型网关提案两次。密钥由标准输入传递，训练进程不会接收密钥。提交命令返回后，控制器在独立会话中排队或运行。提交成功与任务完成分别确认。

```bash
read -rs -p 'Gateway key: ' key
printf '\n'
printf '%s\n' "$key" | ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && python3 -B submit4.py 8b-screen-01 --model 8b --minutes 30 --initial-dir runs/8b-init-01 --screen-only --rounds 2'
unset key
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && npu-run status && tail -n 12 runs/8b-screen-01.submit.log'
```

### 跨租约续跑与复测

每个阶段都在上一份租约结束后提交。先用 `npu-run status` 确认没有活跃租约，再检查提交日志。即使提交命令返回成功，也要检查 `campaign.json` 中每个候选的 `failure` 字段。若某一次 torchrun 因到期中止且控制器已写出 `screen_only` 与 `finalist`，可复用原提案和完成的轨迹。下方扩展命令也适用于没有中断的初筛。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && python3 -B -m ascend.perf runs/8b-screen-01 --replay'
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && python3 -B submit4.py 8b-extend-01 --model 8b --initial-dir runs/8b-init-01 --extend-from 8b-screen-01'
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && npu-run status && tail -n 12 runs/8b-extend-01.submit.log'
```

扩展阶段先重算之前的结果，在新租约上重跑同种子基线 `bridge`。其吞吐相对重复基线的偏差超过晋级门槛时中止，避免拼接明显不同的环境。控制器重试标记为 `runtime_error` 的提案，保留数值失败记录，再补齐三个未测试的对照组合，已有配置会被跳过。

| 对照 | 保留的解码层 | 前向 / 反向预取 | AdamW |
|---|---|---|---|
| 局部保留 | 后 18 层 | 1 / 0 | 向量打包 |
| 浅预取 | 无 | 1 / 1 | 向量打包 |
| 深预取 | 无 | 2 / 2 | 向量打包 |

复测无需再次调用模型网关。若未运行扩展，可将下方 `8b-extend-01` 换成 `8b-screen-01`。控制器复制并再次核对原始记录，在一份新租约内完整重测 A1、B1、B2、A2 和 B1 恢复。只有 `complete` 为真时 `accepted` 才是最终结论。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && python3 -B -m ascend.perf runs/8b-extend-01 --replay'
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && python3 -B submit4.py 8b-verify-01 --model 8b --initial-dir runs/8b-init-01 --confirm-from 8b-extend-01'
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && npu-run status && tail -n 12 runs/8b-verify-01.submit.log'
```

## 负载与性能口径

按 [Qwen3-8B 官方配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) 随机初始化 36 个解码层，隐藏维度 4,096，SwiGLU 中间维度 12,288，32 个查询头和 8 个 KV 头，头维度 128，词表 151,936。输入嵌入与输出头独立。每卡 1 × 2,048，共 4,096 个有效 token。合成输入在计时前驻留设备。FP32 主参数与规约，BF16 前反向。所有方案均使用可扩展显存分配段。

| 取值 | 数量 |
|---|---:|
| 可训练参数 | 8,190,735,360 |
| 每个 rank 的分片参数 | 4,095,367,680 |
| 投影与词表训练 FLOPs/token | 45,408,583,680 |
| 因果注意力训练 FLOPs/token | 1,812,824,064 |
| 合计训练 FLOPs/token | 47,221,407,744 |
| 双卡每步训练 FLOPs | 193,418,886,119,424 |

[指标计算方式](PERF.md#三项指标的计算)沿用双卡 BF16 Cube 合计峰值 864 TFLOPS。输入查表只计参数量，输出投影计一次前向和两次反向。每条完整轨迹训练 36 步，含 6 步审计和 3 个 10 步窗口，各窗口剔除前 2 步预热。稳态步时取窗口平均步时的中位数。P95 按每一步两卡中较慢值的最近秩统计。相同负载下 MFU、吞吐和步时互相换算，筛选只计一次吞吐分数。

## 本轮搜索与校验

- [搜索空间](large_propose.py)有 38 个离散组合，控制器从中筛选未尝试项，并基于实测选择父代。第一项来自 4B 的 `trial3`，保留全部解码层前向聚合权重，前向预取一层，反向不预取，本地分片打包一维向量执行 AdamW。4B 分数不参与 8B 排名。
- `split_head` 将 622,329,856 个参数的 `lm_head` 作为独立 FSDP 单元，前向后保留该单元权重，尝试让输出头梯度规约与解码层反向重叠。只有输入输出权重不共享的 8B 实验开放该选项。`partial` 仅保留后 18 层的聚合权重，给显存紧张的组合提供候选。其余选项含前向和反向预取以及本地分片更新策略。
- [训练进程](worker.py)只在第 4–6 步审计期间于各阶段边界同步。每项取两个进程中更长的耗时，再取三步中位数。前向含交叉熵，反向含通信等待，更新含清空梯度和步末清理。分段同步会改变重叠关系，分段耗时不应相加替代稳态步时。这些数据用于指导后续提案，不参与计时排名。
- 基线与入围方案首步分别与独立未分片模型比较。两卡用 CPU Gloo 对参考梯度做 FP32 平均，覆盖 399 个张量。每次审计抽样 216 个 AdamW 更新。第 6 步和第 36 步比较 FP32 分片全参数、两个矩和步数的哈希。在第 3 步保存 DCP，在独立进程恢复至第 6 步。
- 初筛种子 7123，复测种子 8123。初筛的相对分数以重复基线为分母，门槛按[历史规则](PERF.md#搜索空间和验收)从两次基线的波动计算。复测按 A1、B1、B2、A2 顺序运行，A 为原生基线，B 为初筛选出的组合。只有两种执行顺序均更快、初筛与合并复测都超过门槛、P95 增幅不超过 5% 且正确性检查通过时才晋级。

## 离线重放

以下命令从双卡 JSON 重新计算指标、核验两个 rank 的审计轨迹与摘要，并重建候选排名和晋级结论。无需 NPU 和模型密钥。离线比对基于已经记录的全量状态哈希，无法从哈希还原模型。

```bash
python3 -B -m ascend.perf evidence/ascend/perf-8b --replay
python3 -B -m ascend.report evidence/ascend/perf-8b evidence/ascend/perf-8b/index.html
python3 -B -m unittest test_eight
```

### 核对历史版本

三个补丁都从当前工作目录版本出发，在单独副本中用 `patch -p1` 应用其中之一。复测结束后，提交入口增加了时长选项。用[复测版本补丁](../evidence/ascend/restore-8b-confirm.patch)可复原当时的固定 30 分钟入口。初筛用[首次初筛还原补丁](../evidence/ascend/restore-8b-screen.patch)或[续跑还原补丁](../evidence/ascend/restore-8b-extend.patch)之一。后两份补丁分别对应 [screen.json](../evidence/ascend/perf-8b/screen.json) 与 [extension.json](../evidence/ascend/perf-8b/extension.json) 的 `files` 字段。三阶段的训练、候选空间、优化器、评测和计时实现一致，变化涉及提交流程、控制器和报告。复现 4B 请参阅[历史版本说明](QWEN4.md#历史版本)。

## 读取本轮选中配置

在仓库根目录运行下方代码，先完成原始记录校验，再读取最终通过的配置。若本轮没有候选晋级，`accepted` 会指向 `base`。不应把仅完成初筛的 `finalist` 当成默认配置。

```python
from pathlib import Path
from ascend.perf import replay
from ascend.task import EIGHT, fsdp_units, validate_eight

result = replay(Path("evidence/ascend/perf-8b"))
assert result["complete"]
selected = next(h for h in result["history"] if h["id"] == result["accepted"])
recipe = validate_eight(selected["recipe"])
print(recipe)
print(fsdp_units(recipe, EIGHT))
```

[训练入口](worker.py)将 `fsdp_units` 的结果传给 `FSDPPlanConfig.apply_modules`，将 `forward`、`backward` 分别映射到 `num_to_forward_prefetch`、`num_to_backward_prefetch`。保持 BF16 参数计算、FP32 规约、FP32 主参数和两卡原生 FSDP2。更新时调用 [ascend.optim.step](optim.py)，第二个参数为 `recipe["optimizer"]`。打包实现需要稠密梯度、所有参数步数一致、非融合的 AdamW 状态。它依赖本轮的模型与优化器约束，换用其他模型或训练设置需要重新验证。
