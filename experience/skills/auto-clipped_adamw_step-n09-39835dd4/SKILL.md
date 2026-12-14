# 技能：auto-clipped_adamw_step-n09-39835dd4

**作用：** 把梯度裁剪的缩放并入 AdamW 更新内核。（自动提取自 t01-stage-10b3d0b7601e-r11 的 n09）

**适用条件：** 契约允许实现 hook clipped_adamw_step，且训练设置与提取时的条件相近。适用范围尚未经人工确认。

**原理：** 程序未归纳原理。提出该实现的模型当时的说明：在父代 n06 的 clipped_adamw_step 基础上修正数值失败来源：n07/n08 在 step 4/5 出现 loss drift 超标，很可能来自缓存键判定失误导致误用旧指针/元数据，或 BLOCK 变化后 owner/starts 与块数不一致。本方案改为不缓存任何跨步状态、每步重建元数据但用纯 Python 内建函数（不用 str、不用 .item() 之外的同步），并通过在第一个 host 端统计 total_blocks 时仅使用 Python int 累加（counts 是 Python 列表，不触发 D2H 同步），同时保留 BLOCK=4096 以减少 program 数。内核数学与父代完全一致。

**用法：** 实现是 hook clipped_adamw_step 的源码，可以直接复用或改写；改写后必须重新通过数值检查和独立重算。

**接口：** T03 hook clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef)

**验证记录**（每次都是在该阶段独立通过完整确认的测量，不继承任何旧成绩）：

| 阶段 | 方案 | 模型 | 提速 | 稳态提速 | 对比基准 |
|---|---|---|---:|---:|---|
| t01-stage-10b3d0b7601e-r11 | n09 | 1.7B | 1.0906 | 1.1151 | n03 |

**来源：** 自动提取：t01-stage-10b3d0b7601e-r11 的冠军方案 n09 通过了完整确认。说明文字由程序根据记录生成，未经人工复核。

本文件由 `build_skills.py` 生成；验证记录每次重新从实验记录中统计。
