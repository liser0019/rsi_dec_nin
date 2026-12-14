# 技能：auto-loss-n11

**作用：** 改写交叉熵的实现写法：数学定义不变，换一种等价写法减少多余的张量拷贝和类型转换。（自动提取自 t01-stage-8e275d13f2c9-r15 的 n11）

**适用条件：** 契约允许实现 hook loss，且训练设置与提取时的条件相近。适用范围尚未经人工确认。

**原理：** 程序未归纳原理。提出该实现的模型当时的说明：重写 loss hook，用 F.cross_entropy 的 reshape+float 版做求和交叉熵（与 base_plan 的 ce 一致），不使用任何 while 循环；同时对 pred 先做 reshape(-1, V).float() 再 in-place 计算，避免额外中间张量。该实现仅替代父代 ce 的等价数学表达，减少 flatten/layout 开销。

**用法：** 实现是 hook loss 的源码，可以直接复用或改写；改写后必须重新通过数值检查和独立重算。

**接口：** T03 hook clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef)

**验证记录**（每次都是在该阶段独立通过完整确认的测量，不继承任何旧成绩）：

| 阶段 | 方案 | 模型 | 提速 | 稳态提速 | 对比基准 |
|---|---|---|---:|---:|---|
| t01-stage-8e275d13f2c9-r15 | n11 | 0.6B | 1.0629 | 1.0694 | n06 |

**没有收益或未通过检查的记录**（同样是从实验记录中统计的）：

- 模型 1.7B，t01-stage-10b3d0b7601e-r11（batch 1，seq 512），方案 n10：scout，速度比 1.0882
- 模型 1.7B，t01-stage-e69185e4948a-r11（batch 1，seq 512），方案 n11：scout，速度比 1.0735

在这些条件下，除非方案包含了记录中没有的新机制，否则不建议复用。

**来源：** 自动提取：t01-stage-8e275d13f2c9-r15 的冠军方案 n11 通过了完整确认。说明文字由程序根据记录生成，未经人工复核。

本文件由 `build_skills.py` 生成；验证记录每次重新从实验记录中统计。
