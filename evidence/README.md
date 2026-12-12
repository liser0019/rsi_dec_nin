# 实验证据包

这个目录保存已归档实验的关键记录，供核对 README 中报告的结果。由仓库根目录的 `python3 export_evidence.py` 生成，不要手工修改。

## 内容

| 路径 | 内容 |
|---|---|
| `manifest.json` | 收录的实验阶段、各自的记录文件哈希、契约版本和保留的最优方案 |
| `performance/summary.json` | 每次通过完整确认的提速及其四组测速原始数据；当前最优相对最初原版的直接测速；未通过确认的四组复验记录 |
| `implementations/` | 各个被保留的方案的完整配置或 hook 源码，以及它依赖的基础配置 |
| `audits/` | 这些方案的数值审计记录（逐步 loss、梯度范数，以及抽样参数的梯度、权重和优化器状态） |
| `candidates.json` | 全部候选方案的摘要：改了什么、结果如何、为什么被拒绝 |
| `profiles.json` | 各阶段起点的性能热点和按调用位置的分解 |
| `ablation/investigation-tools.json` | 调查工具对照实验的汇总 |
| `ablation/experience-transfer.json` | 在新任务（Qwen3-0.6B）上“有经验库”与“无经验库”的对照实验汇总 |
| `acceptance/` | 每个阶段的验收记录 |
| `tolerance-profiles.json` | 各阶段判定候选时使用的数值容差，以及它是由哪些已知正确的实现测出来的 |
| `evaluator/` | 评测器自检的结果 |
| `validation/` | 更长训练与启动开销的验证结果，由 `validate_long_run.py` 生成（需要显卡） |

## 不包含的内容

- 训练检查点、完整的性能分析原始文件和运行日志（体积很大）。
- 发给外部模型的完整提示词原文（`candidates.json` 里有摘要）。
- 模型网关地址和任何凭据。导出脚本会检查这些内容，发现即中止。

## 能用它做什么

可以核对每一次提速的原始测速数据、数值审计和验收记录。但仅凭这个目录不能独立重跑实验：重跑还需要 README 里说明的 Docker 镜像、相邻的训练框架代码和模型接口。
