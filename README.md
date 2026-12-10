# GB10 上的 OpenRSI 研发与 TorchTitan 评测容器

两个本地 ARM64 镜像共用 Docker Official Images 的 `buildpack-deps:noble`。两个 Dockerfile 的 `FROM` 固定了 ARM64 manifest 摘要。宿主机通过 NVIDIA CDI 把第 0 张 GPU 提供给评测服务。

| 服务 | 源码 | Python 运行环境 | 默认检查 |
|---|---|---|---|
| `agent` | 本地 OpenRSI 的 OpenMLE-Evo 和 TorchTitan 代码 | `py12_base` + 已安装的 OpenMLE-Evo `.venv` | 通过 Evo 实际使用的 LiteLLM 客户端请求外部模型，验证回答 |
| `evaluator` | 本地 TorchTitan 及随仓库提供的测试数据和 tokenizer | `torchtitan` Conda 环境，包括 CUDA 版 PyTorch | 在单张 GB10 上离线运行确定性连续训练和断点续训 |

## 仓库内容与运行前置

这个仓库是**实验框架和源码**，不是自包含的镜像。克隆后可以直接阅读、跑 CPU 自检，但要真正训练/测速，还需要下面这些本机环境。

**入库的内容：** 控制器（`evolve.py` / `stages.py`）、评测器与契约（`check_stage.py`、`verify.py`、`experiment/`）、自检（`test_stages.py`、`evaluator_suite.py`）、仪表盘模板（`site/index.html`）、随仓库固定的 Qwen3 tokenizer，以及离线自检用的一份 6 步审计样本（`tests/fixtures/`）。

**不入库的内容：**

| 路径 | 原因 |
|---|---|
| `runs/` | 实验原始输出（checkpoint、trace、日志），本机约 56 GB |
| `site/data.json`、`site/report.html`、`site/archive/` | 由 `export_report.py` 从 `runs/` 重新生成 |
| `__pycache__/`、`*.pyc` | Python 缓存 |
| 凭据文件 | 见下方“凭据” |

**外部依赖（`build.sh` 从相邻目录打包，本仓库不复制它们的源码）：**

- `../OpenRSI/`：OpenMLE-Evo，提供模型客户端和父代选择效用；其许可为 **CC BY-NC 4.0（非商业）**，本仓库只通过 `import` 使用，不重新分发。
- `../learn_torchtitan/torchtitan/`：训练框架。
- 本机 Conda 环境 `py12_base`（agent）和 `torchtitan`（evaluator）。
- Docker + NVIDIA CDI（`nvidia.com/gpu=0`）、ARM64 Linux。

**凭据：** 网关密钥只放在仓库外的配置文件里，通过 `MODEL_CONFIG_FILE` 指定（默认 `../我的ai信息.md`）。Compose 只把它作为只读 secret 挂给 `agent`；评测容器无网络、无凭据。**不要把密钥写进代码、报告或提交历史。**

配置文件是四行一组、共三组：

```text
key
<你的密钥>
网关
https://<你的网关地址>
model
<模型 ID>
```

`agent.py` 只读取这三节，并校验网关必须是 HTTPS、不含内嵌用户名/密码/查询参数。

**不需要 GPU 的自检：**

```bash
python3 -B -m unittest test_stages        # 状态机、预算、去重
python3 -B evaluator_suite.py             # 无需 GPU：离线 9 项 + hook 静态检查 5 项
python3 -B evaluator_suite.py --gpu       # 需要本机 evaluator 镜像和 GB10
```

离线自检只依赖 `tests/fixtures/` 里的审计样本，因此全新克隆也能跑。`--gpu` 默认用 `pretrain-infra/evaluator:local`，可用 `EVALUATOR_IMAGE` 覆盖。

**关于历史结果：** 已归档的 r30–r155 阶段和 `check_stage.py` 的逐项复核依赖 `runs/` 原始数据，这些数据没有入库；仓库只保留结论和重新生成报告的能力。`runs/` 下的实验数字不能脱离对应的 `campaign.json` 单独引用。

## 构建与运行

```bash
cd ~/workspace/pretrain-infra
./build.sh
mkdir -p -m 700 runs
docker compose run --rm agent
docker compose run --rm evaluator
```

可以用 `./build.sh agent` 或 `./build.sh evaluator` 单独重建。脚本从相邻仓库用 `git archive HEAD` 导出源码，只打包各自环境中的运行文件；本地修改、Git 历史、训练输出和工作区根目录不在构建上下文中。镜像保留环境原始路径以兼容 editable 安装、Python 软链接和可执行脚本的 shebang。两个镜像是这台机器运行环境的快照；若改变本地依赖，重建后需重新验收。

```bash
docker image inspect pretrain-infra/agent:local pretrain-infra/evaluator:local \
  --format '{{.RepoTags}} {{.Id}} {{.Architecture}} {{json .Config.Labels}}'
```

`agent` 的模型配置默认来自相邻的 `我的ai信息.md`，可以通过宿主机环境变量 `MODEL_CONFIG_FILE` 改成另一个文件。Compose 仅把该文件作为只读 secret 挂给 `agent`；入口进程读取其中的 `key`、`网关`、`model` 三节，设置 OpenMLE-Evo 对应的运行时环境变量。该网关的 `/compatible` 和 `/v1` 使用不同的响应格式，Evo 使用同一主机的 `/v1` Chat Completions 接口。直接传入命令（例如 `docker compose run --rm agent python scripts/evaluate_naturebench.py --help`）也会使用相同的配置。模型探测会产生一次真实 API 调用。

`evaluator` 不挂载凭据或 Docker socket，无外部网络。默认运行 `llama3_debugmodel_ce_loss`，固定 seed 42、batch 1、序列长度 128 和六步学习率计划。连续训练六步，对照组在第三步保存 checkpoint 后结束进程，在新进程中从第四步继续；每步 loss 和裁剪前梯度范数须精确一致。每次运行在 `runs/resume-*/` 下生成独立日志、checkpoint、TensorBoard 事件和成功时的 `result.json`。此检查用于验证镜像内的可信基线，不是候选补丁的性能评分。

## Qwen3 实现搜索与展示

```bash
cd ~/workspace/pretrain-infra
./run.sh 5
# 同一训练契约切换到较大的架构；20 轮为研发模型的提案数
T01_MODEL=1.7B ./run.sh 20
# 中断后使用同一轮数恢复已有测量（目录名见 site/data.json），并完成复核及导出
./run.sh 5 runs/<实验目录>
```

可选模型规模为 `0.6B`（默认）和 `1.7B`。模型标识随每个实验冻结；恢复时无需重新指定，如果显式指定，必须与原实验一致。20 轮实验还会对照前 5 轮和全预算的初测首选；不同实现使用四组同卡配对，同一实现直接记录身份一致。跨模型的绝对吞吐量不作为加速比。

`evolve.py` 持有本机实验锁，负责校验候选、管理 GPU 和发布结果。每次运行固定镜像 ID、源码快照、tokenizer 的 revision 和哈希。`experiment/propose.py` 读取前序开发反馈，用 OpenMLE-Evo 的父代选择效用和模型客户端提出新实现；每个候选只能更改 `experiment/contract.py` 声明的三个字段。交叉熵表达式经过 AST 白名单检查后才在隔离容器中使用。模型不能编辑测量代码。正式结果是**固定负载上的系统实现优化**，不是语言能力评测，也不是训练外部 Agent 的权重。

正确性运行逐步比对 loss、裁剪前范数、实际输入/标签/位置哈希，以及 8 个参数张量各 4 个坐标的梯度、权重、AdamW 一二阶矩和更新次数。测速运行关闭这些张量探针，仍校验每步标量和消费量。每对都在新进程运行；稳态从第 5 步结束到第 20 步结束，端到端包括 Docker 启动和训练进程退出。多轮中每个提案先进行一对初测；独立复验只对初测第一名进行。所有原始轮次（包括失败）都在 `runs/<实验目录>` 下留存。

实时页面只服务 `site/`，默认只监听回环：

```bash
python3 dashboard.py --port 8765
```

已启动时直接访问 <http://127.0.0.1:8765/>。实验台将最近一次训练日志的阶段和步数附在状态栏中：搜索轮数到达上限后，数值自检、父子对照和预算对照仍会占用 GPU。归档的报告是快照，导出的 `site/report.html` 可直接双击阅读，不需要服务器或外部资源。

`verify.py` 在搜索结束后用 CPU 标量公式独立重算抽样 AdamW 更新，用原始时间重建正式分数，复放五种被刻意破坏的观测，并在 GB10 上实际执行一份漏掉 log-softmax 的错误 CE，确认它会被拒绝。该候选不计入模型提案。若通过复验的最优候选有非基线父代，还会在同一张卡上交替跑四对父子版本，单独判断这代改动的收益。结果位于 `verification.json`。`export_report.py` 同时导出 `best/recipe.json`、相对基线的 `best/implementation.patch` 和镜像/任务身份信息。如果没有超出噪声门槛的有效候选，导出的最优实现就是基线，补丁为空。

## 从已归档的任务继续，而不是重新搜索

在本机实验台底部的归档列表中打开一场实验，选 **继续优化**。也可以执行：

```bash
./run.sh --extend t01-qwen17-20-7U0oFhtE --add 10 --control-rounds 5
```

同一来源、同一追加轮数对应一个阶段目录。重发请求不会创建第二份工作；中断后用同一命令和预算恢复。GPU 忙时网页返回冲突，原进程继续运行。原 `campaign.json`、报告和最优补丁保持不动。新阶段继承任务和全部父代记录，以前一阶段的**已验证最优**为速度比的分母。继续已完成的新阶段可再追加轮次。网页按钮仅在回环地址的实时页面上可用，离线 HTML 为只读快照。

- **瓶颈分析**：独立运行 TorchTitan Profiler，保存第 5、6 步的 CPU/CUDA trace。按 PyTorch operator 归属汇总 CUDA kernel 时长，未归属项仍计入分母；有并发时这些百分比不是墙钟耗时占比。矩阵乘达到累计 kernel 时间的 5% 时，允许候选试 `blas_backend=cublaslt`。这是后端偏好，不改变数学契约，也不保证每次 GEMM 都会切换。正式测速不开 profiler。
- **模型输入**：只发送当前父代的完整实现、最多两条开发集对照、一条相关错误和热点摘要；不会把全部历史或上一阶段的留出验证结果发送给外部 API。主控负责全量哈希去重。`proposal-<节点>.json` 保存实际消息、父代、模型、上下文字节数和 token 消耗，便于核查。
- **Debug 与廉价预检**：小张量测试在无 GPU、断网的评测容器运行，覆盖带 `-100` 的标签、FP32/BF16 logits、步幅布局、标量 loss 及反向梯度。可针对失败节点发起一次仅修改 CE 的 Debug，有效修复先去重，再过同样的 GPU 数值门槛；重复修复不占用 GPU。小张量测试不能验证 AdamW 或整步数值等价。
- **晋升**：初测用于搜索；首次超过门槛的候选及阶段初测首选有资格复验（同一节点只复验一次）。必须相对上一阶段最优完成四组配对并超过本阶段重新测得的 A/A 门槛，同时通过留出数据、独立 AdamW 核算和新进程续训，才能取代它。没有新收益也是实验结果。
- **同预算对照**：追加实验以外另开两组，每组默认 5 个提案，都从同一已验证实现及同一 profile 开始，不继承前 20 轮得分。独立组每次从固定起点提案；演化组可使用本组开发反馈和 Debug。GPU 串行，按轮次交换先后顺序。每组 GPU 搜索预算为 `170 秒 × 提案数`、确认预算 1,500 秒；占用以 GPU 容器调用墙钟（含启动、失败）计算，CPU 小考、模型 API 和公共校准不计入该数。模型、单次最大生成长度和修复重试上限受控，实际 token 消耗单独记录。报告同时给出首次确认提速的轮次/占用时间，以及**两组实际占用时间较小值处**各自已经确认的最佳。若这两个实现不同，另做四对直接对跑。单条对照轨迹不等于一般性的搜索算法结论。

一场追加实验的主要产物是 `campaign.json`、`gpu-ledger.json`、`proposal-*.json`、`trials/profile-incumbent/`、`verification.json`、`acceptance.json` 和 `report.html`。可运行 `python3 check_stage.py runs/<阶段编号>` 复核上阶段快照哈希、轮次与父代、实际模型输入、独立组隔离、GPU 账本、直接测量结果。

Debug 的回复格式为 `{"hypothesis":"为何这样修","ce":"修复后的表达式"}`。评测侧和适配器均限制其余字段保持不变。若新 CE 与已通过 GPU 数值检查的方案完全一致，页面显示“修复通过 · 复用已有实现”，并记录证据来源；此类节点没有新测速成绩，不参与排名。改进与独立提案仍使用完整 `recipe`。

## T02：按契约开放实现范围（`T01_IMPL=2`）

原 T01 候选只有三个开关。T02 把候选改为**实现方案**（implementation plan），由评测程序负责执行，模型不提交可执行代码：

| 字段 | 允许值 | 说明 |
|---|---|---|
| `activation_checkpoint` | none / selective / full | 激活重计算 |
| `optimizer_impl` | fused / foreach | AdamW 实现 |
| `blas_backend` | default / cublaslt | 矩阵乘后端偏好 |
| `data_transfer` | eager / pinned / prefetch | 主机到显卡的数据搬运方式（pinned memory / 后台线程预取） |
| `gc_interval` | 50 / 200 | Python 垃圾回收间隔 |
| `fsdp_reshard_after_forward` | default / never | 前向之后是否释放已聚合的 bf16 参数；`never` 让反向不再重新聚合（数值逐位相同，多用约 2.5 GiB 显存） |
| `grad_reduce_impl` | fsdp / alias | 单卡时的梯度汇总；`alias` 只拷贝一次，省掉“除以 1”和再拷贝一遍（数值逐位相同，少用约 6.8 GiB 显存） |
| `ce` | 白名单表达式 | 交叉熵写法 |

模型、数据顺序、批量、精度、学习率、更新次数、损失与优化器数学、评测与计时均不可修改。每个开关在开放前都单独跑过与基线的逐步数值对比；**数值不一致或环境不支持的不开放**：`grad_clipping_impl=per_tensor`（浮点求和顺序不同，数值偏离）和 `compile=blocks`（镜像缺少 Triton 编译组件）已被移出允许列表，待环境修复并重新验证后再加入。

worker 会回读实际生效的配置并写入审计结果；验收脚本逐项核对“计划的开关 = 实际安装的开关”，防止某个开关被静默忽略。继承自 T01 阶段的节点在创建 T02 阶段时按原语义迁移（`optimizer` → `optimizer_impl`），并用迁移后的方案在 GPU 上重放，确认与原审计数值完全一致后才作为起点。

```bash
T01_IMPL=2 ./run.sh --extend <已归档阶段编号> --add 10 --control-rounds 5
```

### 搜索策略调整

- **探索力度可调**：父代选择的新颖度权重由 0.25 降到 0.1；某个分支连续产生两个及以上未超过噪声门槛的子代后，其权重进一步下降。离线用 60 个随机种子核对：1.03× 的节点被选 33 次，0.99× 的节点被选 4 次。
- **Crossover**：每第 4 轮、且存在至少两个数值有效的不同方案时触发。模型拿到两个父代的完整方案，合并各自有效的开关。新方案必须与两个父代都不同，并从每个父代各继承至少一项不同设置，否则退回 Improve。
- **平台期提示**：连续 5 轮没有初测超过“当前最优 + 噪声门槛”时，页面提示可优化范围可能接近上限。这是提示而非自动停止。

每个阶段记录自己使用的契约版本，验收脚本按该版本核对；归档的 T01 阶段不会因为 T02 的引入而失效。

## T03：放开实现层（`T01_IMPL=3`）

T02 仍是"从开关里选"。T03 按 AscendInfraBench 的做法固定**数学层**、放开**实现层**：模型直接提交 Python 函数源码，由评测程序在训练的固定位置调用。

**不能动的（由评测程序控制，候选无法触及）：** 模型结构与初始权重、输入数据及顺序、批量与序列长度、精度、学习率与更新次数、损失与优化器的数学定义、评测与计时代码。

**可以写的 hook：**

| hook | 作用 | 约束 |
|---|---|---|
| `transfer_batch(inputs, labels, device)` | 把一批输入搬到显卡 | 必须原样返回 `labels`；输入的数值和顺序不能变 |
| `loss(pred, labels)` | 交叉熵的实现 | 返回 FP32 标量总和；结果须与基线在容差内一致 |
| `on_step_end(step, trainer)` | 每步更新后的宿主侧回调 | 不得访问优化器、参数、数据迭代器或配置 |
| `adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay)` | 优化器更新内核（占 GPU 时间约 26%） | **每个参数组每步只调用一次**：前四个入参是等长的**列表**（第 i 项是第 i 个张量的本地分片），`step` 是整数；四个列表里的张量都必须原地更新 |

**候选提交格式：** `{"hypothesis": "...", "claim": "...", "hooks": {"loss": "def loss(pred, labels): ..."}}`。`hypothesis` 说明改了什么、为什么可能更快；`claim` 说明为什么认为不改变训练数学。`claim` 只作为日志记录和审核参考，**不是批准条件**。

**静态检查（AST 白名单）：** 只能 import `torch` / `triton` 及其子模块（以及 `gc`）；可用 `torch`、`F`、`gc`（仅 `gc.collect()`）、`triton`、`tl` 及纯数据内建函数；不能读写文件、不能执行动态代码、不能 import `os`/`sys`/`subprocess`；不能读取或修改 `trainer` 的任何属性，不能访问任何双下划线内部属性（如 `__traceback__`、`__globals__`）。后两条是 v6 新增的：候选代码与评测程序运行在同一进程，这些入口原本可以让候选代码摸到评测记录。违反的提交在消耗 GPU 之前被拒绝。

**运行时检查（与 T02 相同）：** 逐步 loss / 梯度范数 / 输入哈希 / 工作量对比、AdamW 独立重算、四组配对测速、留出数据、跨进程续训。另外验收脚本核对每个提交的 hook 都被实际调用过（防止提交空函数）。

已实测：合法的 `transfer_batch`（pinned memory）、`loss` 改写、`on_step_end`（清空缓存）均能安装、每步调用一次，并与 `n16` 的审计逐位一致；两个故意写错的 `loss`（求平均、漏掉 log-softmax）在第 1 步被数值门槛拒绝；试图移动 `labels`、读写文件、访问优化器的 hook 在静态检查阶段被拒绝。

**与 T02 的关系：** T03 阶段以 T02 阶段为起点，先把当前最优（如 `n16`）的 T02 设置应用上，再叠加 hook。因此测得的仍是"相对当前最优的提速"。

**`adamw_step` 的接口为什么是"整组一次"（v5）：** 早期版本按**单个张量**调用，一步 310 次。实测代价很大：纯 PyTorch 的逐张量 AdamW 直接慢 31%（0.69×），Triton 逐张量内核也只能勉强打平（≈1.01×）。v5 改成每个参数组每步调用一次，模型可以写一个 multi-tensor 内核、一次启动覆盖全部张量（参考实现在 `evaluator_suite.py` 的 `ADAMW_TEMPLATE`，已被验收为通过）。

**但 AdamW 追不出收益（实测结论）：** 即使做了正确的 multi-tensor 内核，四组测速仍是 0.989×（略慢于原生 fused）。原因是物理下限：一步要搬 7 遍 6.9 GB（p/g/m/v 读 + p/m/v 写）≈ 48 GB，GB10 的内存带宽约 273 GB/s，也就是每步至少约 0.18 s——原生 `_fused_adamw_` 已经贴着这条带宽线，换实现无法突破。**结论：这个 26% 的热点只能在"减少搬运"上做文章，不能在"换内核"上做文章。**

```bash
T01_IMPL=3 ./run.sh --extend <T02 阶段编号> --add 10 --control-rounds 1

**v6：让模型看到失败原因并自行换方向。** v4 及更早的版本里，控制器保存失败原因的字段名与提示词读取的字段名不一致，模型收到的每次失败都是“失败，无原因”；同时提示词写着“请优先针对占比最高的操作”，把模型持续引向 AdamW（r155 的 20 轮全部如此）。v6 起：

- `history` 的每一行带当时的思路（`hypothesis`）和被拒绝的原因（`feedback`），未通过静态检查的提交也会带上原因；
- `directions` 给出每个方向已尝试的次数、通过数值检查的次数和最好成绩，提示词要求：某方向已有通过检查的实现但最好成绩不超过 1.01× 时，除非有机制上不同的思路，否则换方向；
- 实现去重：`code_identity` 只对 hook 源码计算哈希，仅改说明文字的重复提交不占用 GPU；
- 源码审核对 hook 提交使用独立的审核提示（此前 T02 的字段检查会先执行并直接报错，T03 候选无法被审核）。

## `copy_` 的来源与新开关（T02 v3）

对 r155 归档的 profiler trace 按调用位置重新归类后，`aten::copy_`（占累计 GPU 内核时间 21.5%）几乎全部来自 **FSDP 的参数聚合**，而不是数据搬运或交叉熵的精度转换：

| 调用位置 | 占全部内核时间 | 内容 |
|---|---:|---|
| `FSDP::pre_backward` | 14.7% | 反向前把各层参数从 FP32 分片重新转换并聚合为 bf16 |
| `FSDP::post_backward_reduce`（`div`、`_chunk_cat`） | 12.5% | 梯度汇总 |
| `FSDP::pre_forward` | 4.9% | 前向前的参数聚合 |
| 交叉熵 logits 的 FP32↔BF16 转换 | 约 0.5% | 可忽略 |

单卡运行时，前向结束后释放已聚合的参数、反向再聚合一次，并不改变任何数值。把它作为 T02 开放（`fsdp_reshard_after_forward=never`）后：

| 检查 | 结果 |
|---|---|
| 6 步数值审计 | loss、梯度范数与此前最优逐位相同 |
| 显存峰值 | 33.3 GiB → 35.8 GiB |
| 手动探针，四组交替测速 | 1.0700 / 1.0697 / 1.0914 / 1.0778，中位数 1.074× |

**让模型自己找到它，还需要告诉它耗时发生在哪一步。** 开放开关后的第一个阶段（r81，6 轮加 2 个对照）里，模型一次也没有选它：它从操作名 `aten::copy_` 推断这些拷贝来自数据搬运，于是反复尝试 `data_transfer`。此后 `profile_summary` 增加了 `call_sites`（每个耗时操作按调用位置的分解），并要求模型先看清位置再决定改哪个字段。第二个阶段（r91，10 轮加 2 个对照）的结果：

- 12 个提案里 9 个选择了该开关；
- `n87` 通过完整确认：四组测速 1.0760 / 1.0869 / 1.0937 / 1.0730，综合 **1.0732×**、稳态 1.0814×（相对上一阶段最优 n16），留出数据、断点续训、独立审核均通过，成为新的最优；
- 另有一个提案 `n83` 数值与续训检查通过，但审核模型返回了格式不合规的结论（引用了不存在的准则），按规则不自动晋升。

n87 相对最初原版的直接对比（手动，两组）：1.1193 / 1.1191，即约 **+11.9%**。

这一项超过了此前全部 155 轮得到的 4.8%。它此前找不到，是因为 T02 的开关和 T03 的 hook 都够不到并行策略；这说明**剩余的提升空间主要在训练框架自身的开销里，而不在算子内核里**。

## 梯度汇总：第二个框架开销开关（T02 v4）

新最优方案运行时，`aten::div`（7.2%）和 `aten::_chunk_cat`（5.2%）全部位于 `FSDP::post_backward_reduce`。原因是 PyTorch 的 FSDP 在单卡上仍按多卡流程处理梯度：先把各参数的梯度拷贝进一块缓冲区，再把缓冲区除以梯度缩放系数（TorchTitan 把它设为 1.0）得到第二块缓冲区，最后拷贝进第三块。除以 1 和两次拷贝都不改变任何数值。

`grad_reduce_impl=alias` 在“单卡、无额外归约组、缩放系数为 1、不变换精度”时只保留第一步，其余情况仍走 PyTorch 原实现：

| 检查 | 结果 |
|---|---|
| 6 步数值审计 | loss、梯度范数逐位相同 |
| 手动探针，四组交替测速 | 1.1767 / 1.1744 / 1.1796 / 1.1781，中位数 1.177× |
| 显存峰值 | 35.8 GiB → 29.0 GiB |

开放后的阶段 r97（6 轮加 2 个对照）里，6 个有效提案全部选择了它；`n92` 通过完整确认（四组 1.1808 / 1.1725 / 1.1721 / 1.1734，综合 1.1586×、稳态 1.1729×，相对 n87），`n93`、演化组和独立组的提案也各自通过确认，新最优为 `n93`（综合 1.1606×、稳态 1.1753×）。

当前最优 n93 相对最初原版的直接对比（手动，两组）：1.3206 / 1.3240，即约 **+32%**；稳态步时约 16.3 s → 12.4 s（20 步训练的计时窗口），显存峰值 33.3 GiB → 29.0 GiB。

**这两项收益的来源需要说清楚：** 它们来自“单张显卡上不需要多卡流程”，因此只在单卡上成立，不能直接外推到多卡训练；关闭激活检查点则依赖显存余量。两个开关都是先由人工定位框架开销、再作为契约选项开放，随后由模型在提示词引导下选中的；第一个开关开放之初模型并没有选它，直到性能信息里给出了按调用位置的分解。
```
