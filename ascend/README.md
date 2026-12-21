# 单容器双卡 FSDPTurbo 实验

> **12 月 17 日 · Infra8 双卡 20 轮**　[实测与验收](INFRA8_RESULTS.md) · [逐轮交互报告](../evidence/ascend/infra8-20/index.html)

> **Infra8 · 昇腾训练自主优化**　[新控制器、模型提案与复现方式](INFRA8.md)

**当前入口为 [a5411 上的 Qwen3-8B 持续进化](EVOLUTION.md)。** [新增 20 轮实测](EVOLUTION_RESULTS.md) · [逐轮交互报告](../evidence/ascend/evo20/index.html)

历史实验包括 [8B 首轮](QWEN8.md)、[4B](QWEN4.md)、[1.7B 运行方法](PERF.md)和 [1.7B 实测数据](PERF_RESULTS.md)。下文保留 33.56M 小模型流程。

这套入口在已有容器中运行。沿用原 GPU 项目的训练形状、计时窗口、原子化 JSON 写入和评分函数，使用 OpenRSI 的 OpenMLE-Evo 选父代。控制器只接受两个整数，分别映射到 FSDPTurbo 的前向和反向预取深度。训练实现、输入、评测和计时均由受信任的本地进程控制。

[首轮实测与限制](RESULTS.md) · [训练入口](worker.py) · [独立参考](oracle.py) · [评测](evaluate.py) · [控制器](campaign.py)

## 直接运行

服务器已部署到 `~/ascend_rsi/rsi_dec_nin`。从本机运行下列命令之一。每次使用新的输出目录，避免覆盖旧实验。默认形状为每卡 2 × 512，检查当前 shell 未设置其他 `T01_SHAPE`。卡池按用户管理租约，开始前查看 `npu-run status`，避免与同一账号正在运行的任务重叠。

```bash
ssh a5411 'npu-run status'
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && source ascend/a5411.sh && bash ascend/run.sh runs/base-01'
```

基线模式不需要模型密钥。带提案的实验可以从本地以隐藏输入方式传入密钥。外部只收到任务白名单指标、已测配置、分数和反馈类别。控制器在每次模型请求结束后清空密钥环境变量，训练子进程关闭标准输入且剔除该变量。

```bash
read -rs -p 'Gateway key: ' key
printf '\n'
printf '%s\n' "$key" | ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && source ascend/a5411.sh && bash ascend/run.sh runs/search-01 --rounds 2'
unset key
```

复测固定配置（无需密钥），参数依次为前向、反向预取深度。

```bash
ssh -T a5411 'cd ~/ascend_rsi/rsi_dec_nin && source ascend/a5411.sh && bash ascend/run.sh pair runs/pair-01 --recipe 2 2'
```

[run.sh](run.sh) 执行 `npu-run submit 2 --minutes 20`。租约由卡池分配和回收。每次训练用独立的 `torchrun --standalone --nproc-per-node=2`。所有进程使用同一容器，无需 Docker 服务、特权或手工指定物理卡。若将目录放到其他主机，需要提供其卡池启动方式与兼容的昇腾环境。

## 版本与配置

- 底座为 [rsi_dec_nin](https://github.com/liser0019/rsi_dec_nin/tree/ff438ba0b3e9985c640b6df74b4fb7206dade446) 的 `experiment/contract.py` 和 `evolve.py`。保留原有 GPU 路径，昇腾只需这两个文件及 `ascend/`。
- [FSDPTurbo](https://gitcode.com/Ascend/FSDPTurbo) 固定在 `dafb3d2c5d97453f553f34cfe66cf13bde21a178`，默认读取同级目录 `../FSDPTurbo`，可通过 `FSDPTURBO_ROOT` 指定。
- [OpenRSI](https://github.com/FrontisAI/OpenRSI/tree/796f97fe727ecca29b5f4a72f0c722fa5ad8141d) 读取 `OpenMLE-Evo/third_party/aira-evo/src/dojo/solvers/evo/experience.py`，默认从 `../OpenRSI` 读取，可指定 `OPENRSI_ROOT`。服务器保留该模块与许可文件。直接调用上游父代效用和 softmax，按预取方向统计多样性。这里使用 OpenMLE-Evo 的选父逻辑和本项目的受限搜索循环，未部署完整的 OpenRSI 多容器服务。
- 已测环境为 Ascend 950DT_9582、CANN 9.2.1、Python 3.12.16、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post7、transformers 5.19.0。PyTorch 版本字符串含 cpu，实际设备由 torch_npu 提供。
- 在运行控制器的服务器环境中设置 `OPENMLE_LLM_BASE_URL`（HTTPS 接口地址，含 `/v1`）。模型名见 [propose.py](propose.py)。每轮最多重试一次格式错误的提案，未通过白名单的响应不进入训练。API 失败时保留本轮已有记录，不伪造候选。
- [env.sh](env.sh) 单机使用 Gloo loopback，HCCL 固定 `allgather:mesh;reducescatter:mesh`。本机诊断发现大张量默认并发路径会等待，固定 mesh 后通过。这个选择只在本机验证过，参考 [HCCL_ALGO 说明](https://raw.gitcode.com/cann/hccl/raw/v9.2.0/docs/zh/user_guide/hccl_env/HCCL_ALGO.md)。

## 评测协议

1. 使用随机初始化的 8 层 Qwen3，隐藏维度 512，MLP 1536，8 个查询头，4 个 KV 头，词表 8192，禁用 dropout 和 KV 缓存。固定种子的合成 token 按全局步索引和 rank 分配，输入与目标错开一位。每步全局 2048 个有效 token，数据在计时前移入设备。用此任务比较吞吐与状态一致性，无法判断自然语言学习效果。
2. FSDPTurbo 原生 FSDP2 按解码层和根模块分片。FP32 主参数和梯度规约，BF16 前后向。AdamW 使用固定学习率 0.0003、β=(0.9, 0.95)、ε=1e-8、权衰减 0.1，按全局 L2 范数裁剪到 1。
3. 审计 6 步。基线和入围候选分别用相同初始化的未分片模型独立重算首步，NPU 反传后用 Gloo 在 CPU 上算全局 FP32 均值并核对所有梯度。每卡每步从注意力、MLP、归一化和输出层采 18 个坐标，用 CPU 双精度重算更新。第 3 步用 FSDPTurbo Checkpointer 保存 DCP，另启两个进程严格恢复并和连续轨迹比对。按 step 生成数据，未覆盖原 BaseTrainer 的跨 epoch 采样器。
4. 审计后连续跑 3 个窗口，每个 20 步，前 5 步作预热。计时两端同步，取两个 rank 用时的最大值。steady 用后 15 步，e2e 用窗口全部 20 步，不含启动、审计、落盘和评测。峰值是每个窗口内 PyTorch 分配的显存，无法反映进程全部设备占用。
5. 使用 `evolve.scores`。各窗口按相同序号计算基线时间除以候选时间，分别取中位数，综合分为 steady 的 0.8 次方乘 e2e 的 0.2 次方。晋级门槛在搜索前设为 1 加 2%、两倍 A/A 综合分绝对偏差、两倍 A/A 各窗口稳态绝对偏差中位数三者的最大值。该经验规则不代表置信区间。
6. 按最高有效分选出一个配置，用新种子执行 ABBA，其中 A 为基线，B 为候选。搜索和确认综合分均需超过门槛，正序和倒序综合分都必须大于 1。当前版本另要求确认稳态比超过门槛，并比较所有窗口结束后的完整参数和 AdamW 哈希。具体版本差异见[实测报告](RESULTS.md)。

## 离线验收

在本地 `rsi_dec_nin` 根目录执行。重放只使用标准库，提案器的单元测试还需要同级或 `../references/OpenRSI` 下的上游代码。无需 NPU 或网关密钥。

```bash
python3 -B -m unittest discover -s ascend
python3 -B -m ascend.replay evidence/ascend/search
python3 -B -m ascend.pair evidence/ascend/pair
```

`campaign.json` 保存搜索树、用量、每个窗口的比值、代码指纹和晋级结果。每个子目录保留两卡的原始审计记录和经评测的摘要。离线重放可复算记录中的更新与决策，模型前后向、设备计时和原始状态摘要需要实机复测。
