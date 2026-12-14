# 技能：auto-clipped_adamw_step-n04-56619cb3

**作用：** 把梯度裁剪的缩放并入 AdamW 更新内核。（自动提取自 t01-stage-a4f853246ace-r11 的 n04）

**适用条件：** 契约允许实现 hook clipped_adamw_step，且训练设置与提取时的条件相近。适用范围尚未经人工确认。

**原理：** 程序未归纳原理。提出该实现的模型当时的说明：当前 n03 的瓶颈已经转移到 aten::_fused_adamw_（38.68%，全部来自 AdamW.step），其次是 _foreach_mul_/_foreach_norm（梯度裁剪缩放与范数）。基线计划 grad_clipping_impl=foreach 意味着裁剪需要对全部梯度做一遍 _foreach_mul_ 写回，然后再由原生 fused AdamW 读一遍。把推理得到的 fused-clip-adamw 技能用于本配置：改用 clipped_adamw_step hook，在 Triton 内核里把 clip_coef 折进 g 的第一步计算，省掉对全部梯度的一遍读写（约 11.5% 的 _foreach_mul_ 中的裁剪部分），同时用单个 multi-tensor 内核替代 aten::_fused_adamw_ 的 per-tensor 调度开销。

**用法：** 实现是 hook clipped_adamw_step 的源码，可以直接复用或改写；改写后必须重新通过数值检查和独立重算。

**接口：** T03 hook clipped_adamw_step(params, grads, exp_avg, exp_avg_sq, step, lr, beta1, beta2, eps, weight_decay, clip_coef)

**验证记录**（每次都是在该阶段独立通过完整确认的测量，不继承任何旧成绩）：

| 阶段 | 方案 | 模型 | 提速 | 稳态提速 | 对比基准 |
|---|---|---|---:|---:|---|
| t01-stage-a4f853246ace-r11 | n04 | 1.7B | 1.0805 | 1.1034 | n03 |

**来源：** 自动提取：t01-stage-a4f853246ace-r11 的冠军方案 n04 通过了完整确认。说明文字由程序根据记录生成，未经人工复核。

本文件由 `build_skills.py` 生成；验证记录每次重新从实验记录中统计。
