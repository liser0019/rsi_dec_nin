# 技能：fused-clip-adamw

**作用：** 把梯度裁剪的缩放并入 AdamW 更新内核，省掉“把全部梯度乘以系数再写回”的一遍内存读写。

**适用条件：** 训练程序在裁剪时只对梯度乘一个全局系数，且允许替换优化器更新内核（契约 T03 v7 及以上的 clipped_adamw_step）。

**原理：** 全局范数必须先算完才能确定缩放系数，但缩放本身只是一次乘法。训练程序继续计算并上报梯度范数，不再改写梯度；内核读入未缩放的梯度和系数，先计算 g = g * clip_coef，再按 AdamW 公式更新。第一步仍由原生流程完成，用来初始化优化器状态。

**用法：** 实现是一个 hook：clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef)。四个列表的元素是各参数张量的本地分片（长度可以不同），必须原地更新。可以直接复用，也可以改写；改写后必须重新通过数值检查和独立重算。

**接口：** T03 hook clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef)

**验证记录**（每次都是在该阶段独立通过完整确认的测量，不继承任何旧成绩）：

| 阶段 | 方案 | 模型 | 提速 | 稳态提速 | 对比基准 |
|---|---|---|---:|---:|---|
| t01-stage-a253b09f038a-r11 | n04 | 1.7B | 1.0786 | 1.1028 | n03 |
| t01-stage-dd48a12b3a4e-r115 | n111 | 1.7B | 1.0663 | 1.0860 | n93 |
| t01-stage-e69185e4948a-r11 | n04 | 1.7B | 1.0822 | 1.1055 | n03 |
| t01-stage-ff3309d86493-r11 | n04 | 1.7B | 1.0794 | 1.1036 | n03 |

**没有收益或未通过检查的记录**（同样是从实验记录中统计的）：

- 模型 1.7B，t01-stage-10b3d0b7601e-r11（batch 1，seq 512），方案 n04：scout，速度比 1.0792
- 模型 1.7B，t01-stage-10b3d0b7601e-r11（batch 1，seq 512），方案 e01：scout，速度比 1.0824
- 模型 1.7B，t01-stage-10b3d0b7601e-r11（batch 1，seq 512），方案 d01：scout，速度比 1.0871
- 模型 0.6B，t01-stage-8e275d13f2c9-r15（batch 2，seq 512），方案 n10：step 7 grad_norm drift 1.32e+00 exceeds 1e+00
- 模型 0.6B，t01-stage-8e275d13f2c9-r15（batch 2，seq 512），方案 e01：step 7 grad_norm drift 1.32e+00 exceeds 1e+00
- 模型 0.6B，t01-stage-8e275d13f2c9-r15（batch 2，seq 512），方案 d01：step 7 grad_norm drift 1.32e+00 exceeds 1e+00
- 模型 1.7B，t01-stage-e69185e4948a-r11（batch 1，seq 512），方案 n04：scout，速度比 1.0804
- 模型 1.7B，t01-stage-e69185e4948a-r11（batch 1，seq 512），方案 e01：scout，速度比 1.0847
- 模型 1.7B，t01-stage-ff3309d86493-r11（batch 1，seq 512），方案 n04：scout，速度比 1.0778
- 模型 1.7B，t01-stage-ff3309d86493-r11（batch 1，seq 512），方案 e01：scout，速度比 1.0735
- 模型 1.7B，t01-stage-ff3309d86493-r11（batch 1，seq 512），方案 d01：scout，速度比 1.0817

在这些条件下，除非方案包含了记录中没有的新机制，否则不建议复用。

**来源：** 实现由研发模型在人工给出内核写法说明后写出（节点 n111），通过了完整确认；由人工选定并整理为技能。

本文件由 `build_skills.py` 生成；验证记录每次重新从实验记录中统计。
