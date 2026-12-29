# 双卡 Qwen3-8B 自适应探索对照

## 研究问题

在相同初始配置、API 和完整评测预算下，限制连续探索的轮数能否降低达标成本，或提高最终独立复测的训练速度？以 D 为对照。E 只改动阶段调度。两组沿用上一轮逐项去重、第三步双卡数值早停、OpenMLE-Evo 父代及同一套贝叶斯候选排序。

## 调度规则

- D 沿用原来的 `mode`。两次未出现相对既往最好超过停滞阈值的增益便进入 escape。单次阈值为 exp(max(0.02, 2σ))。
- E 在首批头三次采用 warm、diversify、explore，第四次 refine。有效配置的吞吐超过固定参照的 exp(max(0.003, 2σ)) 倍时才更新进度参照并清零停滞次数。小幅改进可累计，P95 不合格或数值失败均不能更新参照。σ 来自当前两次原生测量的对数时延波动。
- 两次未达到进度阈值后可进入 escape，至多两次。检测到实质进展时提前结束本段探索，随后至少两次 refine。第二个十轮批次重新校准原生，以两次 refine 开始。各阶段改变发送的模式提示和已有 UCB 系数。父代选择算法不变，refine 仍由模型决定具体提案。
- 所用常数是本轮待检验的设计。排序和选择不能访问复测结果，没有预置获胜配置。未合并提示压缩、父代更换或额外的数值风险降权。

## 运行和成本

每对采用独立的 API 请求和搜索历史。只在同一对、同一轮且尝试序号与消息完全一致时共享回复。每轮先锁定两组的选择，然后交替顺序实测，奇数对以 D 开始、偶数对以 E 开始。配置完全一致时共享双卡测量，包括相同的失败。候选目录名前缀 D 表示两组都启用早停。例如 DE08 是 E 组第 8 轮提交的物理任务。每组各自承担逻辑请求和候选成本，另列实际去重后用量。

本轮固定 5 对，每组 20 轮，温度 0.3，每轮请求上限 8 次，每次恰好提供 2 个方案，使用 dashscope/deepseek-v4.1-flash。每对两个初筛阶段和一个复测阶段，分开使用双卡租约，阶段号从 0 到 14。固定使用同一训练种子和复测种子，观察的是搜索轨迹差异。第 6 和 36 步全状态摘要检查、P95 限制以及换种子正反复测沿用[历史对照协议](FAST_SELECTION.md)。两组分别考察首次初筛超过 20%、首次初筛超过 25%、初筛最佳三类候选。越线成本只在独立验收成功时成立。未越线或验收失败均保留，不能按 20 轮达标处理。

在项目根目录执行，需设置 FSDPTURBO_ROOT、OPENRSI_ROOT、OPENMLE_LLM_BASE_URL 并准备两份固定初始权重。只需向标准输入传入密钥，使用已有容器，不手动选择设备。控制器串行申请，每段结束自动释放。出现中断时先查看 controller 和对应 lease 日志，确认原作业已经结束后对原目录再次提交。回放会校验代码和输入，复用完成的阶段和已有原始记录。

```bash
source ascend/a5411.sh
read -rs gateway_key
printf '%s\n' "$gateway_key" | python3 -B adaptive_ab.py runs/new-study --submit
unset gateway_key
```

回放和汇总在本地执行，无需租约及 API 密钥。例子中的阶段 2 表示首对复测完成。最后一阶段为 14。

```bash
python3 -B -m unittest test_adaptive_ab test_profile_pair
python3 -B adaptive_ab.py runs/phase-01 --replay 2
python3 -B adaptive_report.py runs/phase-01 --stage 2
```

## 独立性能采集

采集使用另一个进程，比较原生和已通过实测的 API 方案。复核配置后还原初始化，采集第 7 至 16 步，其中前 5 步预热、后 5 步记录。两个 rank 各自导出 CPU 和 NPU Level1 数据。采集阶段绝不进入搜索、正式测速或达标判断。单独租约中运行采集，结束后再解析。下例中 RUN_DIR 是项目绝对路径，TRACE_PARENT 是本次新建的私有临时目录。

```bash
export RUN_DIR="$PWD"
TRACE_PARENT=$(mktemp -d /tmp/rsi-trace.XXXXXXXX)
npu-run submit 2 --minutes 20 -- bash -c 'cd "$RUN_DIR" && source ascend/a5411.sh && exec python3 -B profile_pair.py collect "$1" runs/fast-01/D20.json' trace "$TRACE_PARENT/raw"
python3 -B profile_pair.py export "$TRACE_PARENT/raw" runs/trace-01
python3 -B profile_pair.py report runs/trace-01
```

临时目录中保留原始采集数据，只有在完成两卡校验并保留汇总表后才能清理本次临时文件。op_statistic.csv 中的算子时长相加不能替代真实步时。step_trace_time.csv 的未重叠通信列用于定位性能瓶颈，不能直接当作可消除时间。
