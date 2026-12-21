# a5411 双卡 Qwen3-4B 自主优化

[4B 实测结果](QWEN4_RESULTS.md) · [交互报告](../evidence/ascend/perf-4b/index.html)

在 `a5411` 的现有容器中使用两张 Ascend 950DT。项目根目录为 `~/ascend_rsi/rsi_dec_nin`，同级目录放置 FSDPTurbo 和 OpenRSI。新机器默认登录环境是系统 Python 3.11。[环境脚本](a5411.sh) 切到机内预装的 Python 3.12.16 和 CANN 9.2.1，使用 PyTorch 2.10.0、torch_npu 2.10.0.post7 和 Transformers 5.19.0。脚本只作用于当前任务，无需修改系统环境或创建容器。

这个账号无法读取系统 `opp/vendors`。FSDPTurbo 导入可选的 Lightning Indexer 时，`cann_ops_transformer` 会提前扫描该目录。环境脚本开启 `RSI_DENSE_ONLY=1`，本任务的 Python 进程把这个可选包标为不可用。稠密 Qwen3 使用 PyTorch SDPA，沿用系统 CANN、torch_npu 与 HCCL。需要稀疏注意力扩展的其他模型不适用这个设置。

## 复现

从本地确认账号没有运行中或已排队的任务。下面两种运行方式择一执行，每次使用新的输出目录。当前卡池会对全部 8 张卡分配租约。入口默认使用 `npu-run submit 2 --minutes 30`，排队等待可用卡，结束时由卡池回收。不要手动设置设备可见性。

```bash
ssh -T a5411 'npu-run status'
```

只跑新基线、检查点恢复和重复基线，不调用模型。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && bash ascend/scale.sh runs/4b-base-01'
```

先验证从 1.7B 迁移的配置，再进行两轮新的 AI 提案和交叉复测。仅交互式读取网关密钥。建议预留 150 GiB 磁盘空间，训练进程不接收密钥。

```bash
read -rs -p 'Gateway key: ' key
printf '\n'
printf '%s\n' "$key" | ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && bash ascend/scale.sh runs/4b-search-01 --rounds 2'
unset key
```

网络不稳定时使用下方的独立提交命令，和上方前台搜索二选一。它仅改变 SSH 与控制器的生命周期，仍然通过同一个卡池入口申请和归还设备。提交后查看日志确认是否获卡与最终退出状态。若 SSH 超时，先查日志与 `npu-run status`，避免重复申请。重名提交会失败以保护已有日志。

```bash
read -rs -p 'Gateway key: ' key
printf '\n'
printf '%s\n' "$key" | ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && python3 -B submit4.py 4b-batch-01 --rounds 2'
unset key
ssh -T a5411 'npu-run status && tail -n 12 ~/ascend_rsi/rsi_dec_nin/runs/4b-batch-01.submit.log'
```

## 分两次租约运行

冷启动、未分片参考和两次全量检查点会占用较多时间。如果担心整轮超过 30 分钟，推荐把初筛和复测拆成两份独立租约。先执行初筛，检查日志包含全部候选、任务退出码为 0、`campaign.json` 含 `finalist` 且 `screen_only` 为真。初筛完成时 `complete` 仍为假，尚无最终晋级结论。

```bash
read -rs -p 'Gateway key: ' key
printf '\n'
printf '%s\n' "$key" | ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && python3 -B submit4.py 4b-screen-01 --rounds 2 --screen-only'
unset key
```

确认前一任务已退出并归还租约后，再执行复测。也可指定已完成初筛、但复测中断的目录。复测无需密钥，重新核验源文件指纹、初筛原始记录、重新计算的门槛和候选选择，再从头执行完整的 A1、B1、B2、A2 和候选恢复。同一组交叉复测的数据始终来自同一份租约。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && python3 -B submit4.py 4b-verify-01 --confirm-from 4b-screen-01'
```

## 4B 模型与指标

采用 [Qwen3-4B 的官方形状](https://huggingface.co/Qwen/Qwen3-4B/blob/main/config.json)，随机初始化。36 层，隐藏宽度 2,560，SwiGLU 中间宽度 9,728，32 个查询头、8 个 KV 头，头维 128，词表 151,936，输入和输出嵌入共享。参数量 4,022,468,096，每个 rank 持有 2,011,234,048 个 FP32 主参数。查询投影实际宽度为 4,096，计算 FLOPs 时按头数与头维的乘积计算。

| 口径 | 取值 |
|---|---:|
| 每卡批量 × 序列长度 | 2 × 2,048 |
| 每步双卡有效 token | 8,192 |
| 线性层与词表投影训练 FLOPs/token | 24,133,632,000 |
| 有效因果注意力训练 FLOPs/token | 1,812,824,064 |
| 合计训练 FLOPs/token | 25,946,456,064 |
| 每步双卡训练 FLOPs | 212,553,368,076,288 |

[指标定义](PERF.md#三项指标的计算)沿用前一轮的有效矩阵 FLOPs 和双卡 BF16 Cube 峰值。MFU 与吞吐在本轮固定工作量下均和步时成反比，吞吐比只计分一次。整步计时包含前反向、通信、裁剪和参数更新，输入已在设备上。每个完整实验先审计 6 步，再测 3 个 10 步窗口，剔除每个窗口前 2 步，留下 24 个稳态单步样本。第 6 和 36 步校验完整参数与优化器状态。固定合成输入只验证性能和数值一致性。

## 自主迭代

1. 在同一机器上重建 4B 的原生 DTensor AdamW 基线，使用独立未分片模型与 CPU Gloo 核对首步全梯度。保存第 3 步 DCP，启动新进程恢复至第 6 步。再重复一次基线，按两次运行的波动设定晋级门槛。
2. 首个候选迁移上一轮的权重保留、前向预取两层、本地分片 AdamW。历史分数不参与本轮排名。
3. 从 18 个受限组合中顺序提案。每轮把本轮实测数值、配置与通过或失败状态交给 OpenMLE-Evo 选父和模型网关。上一轮出现状态偏差的 foreach 已从 4B 搜索空间排除。新加入的 [packed 路径](optim.py) 在首次创建标准 AdamW 状态后，将各层一维权重、梯度和两个矩按相同顺序拼接，按单张量 AdamW 更新后写回原分片。矩阵仍独立更新。缺少梯度、步数不一致或审计失败的候选均不能晋级。
4. 初筛最优候选换种子，按原生基线 A、入围方案 B、B、A 的顺序复测，重新验证未分片梯度和检查点恢复。初筛和复测都要超过噪声门槛，正反顺序均须更快，合并 P95 不能恶化超过 5%。比较新候选与迁移配置时必须区分初筛差距与交叉复测证据。

## 离线复核

在代码仓库根目录执行以下命令。重放程序从两卡记录重算正确性、计时、筛选和晋级结论，无需申请租约，也不访问网关。JSON 中只包含状态哈希，无法脱离训练张量重新生成哈希。完整检查点保存在服务器上。

```bash
python3 -B -m ascend.perf evidence/ascend/perf-4b --replay
python3 -B -m ascend.report evidence/ascend/perf-4b evidence/ascend/perf-4b/index.html
python3 -B -m unittest test_scale
```

## 历史版本

旧版结果仍可离线重放。若需核对历史训练代码指纹，在单独的副本中先应用 [4B 复测版补丁](../evidence/ascend/restore-4b.patch)。然后可应用 [4B 初筛版补丁](../evidence/ascend/restore-4b-screen.patch)，或从 4B 复测版继续应用 [1.7B 版本补丁](../evidence/ascend/restore-1p7b.patch)，再按[小模型记录](RESULTS.md)的说明复原更早版本。
