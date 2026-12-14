# 技能：auto-clipped_adamw_step-n11-ffe5331d

**作用：** 把梯度裁剪的缩放并入 AdamW 更新内核。（自动提取自 t01-stage-ff3309d86493-r11 的 n11）

**适用条件：** 契约允许实现 hook clipped_adamw_step，且训练设置与提取时的条件相近。适用范围尚未经人工确认。

**原理：** 程序未归纳原理。提出该实现的模型当时的说明：当前 n07 已是 clipped_adamw_step 方向的较优实现（1.084×），保留其内核结构，只做一处纯内核侧开销削减：把每 block 重复的整数运算 owner/starts/sizes 间接寻址保持不变（这是 n06 编译失败教训后的正确机制），改为在宿主端把 starts 与 sizes 合并成一个 sizes 数组，并让内核只用 pid 直接计算块内偏移；同时把 BLOCK 从 2048 保持为 2048 以维持数值行为。真正的新机制：宿主端把每个参数组的 block 起始偏移预展开为 per-block 的 base 数组（每块一个标量），内核仅 tl.load(base + pid) 一次即可得到全局 offs 基准，省掉 owner→starts 两次间接加载与一次整数乘，从而减少每个 program 的索引开销。

**用法：** 实现是 hook clipped_adamw_step 的源码，可以直接复用或改写；改写后必须重新通过数值检查和独立重算。

**接口：** T03 hook clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef)

**验证记录**（每次都是在该阶段独立通过完整确认的测量，不继承任何旧成绩）：

| 阶段 | 方案 | 模型 | 提速 | 稳态提速 | 对比基准 |
|---|---|---|---:|---:|---|
| t01-stage-496bc1ff86a8-r7 | n04 | 1.7B | 1.1133 | 1.1412 | n03 |
| t01-stage-ff3309d86493-r11 | n11 | 1.7B | 1.0975 | 1.1226 | n03 |

**来源：** 自动提取：t01-stage-ff3309d86493-r11 的冠军方案 n11 通过了完整确认。说明文字由程序根据记录生成，未经人工复核。

本文件由 `build_skills.py` 生成；验证记录每次重新从实验记录中统计。
