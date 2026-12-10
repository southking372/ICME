# 骨架基线与 TSTM 的片段级融合

本实验在 BERD 和 KDAE 上，分别比较 DIEMA Region-Aware、ST-GCN、2s-S-STGCN 的单独预测与加入 TSTM 后的预测。TSTM 分支使用原顺序的 61 路连续数值和单个 1D CNN。骨架分支使用已有的标准化骨架与 64 帧输入。BERD 在骨架分支将原 150 帧线性重采样到 64 帧，KDAE 使用已处理好的 64 帧。各分支保留自身时间表示，在片段级对齐七类输出。

## 对齐和评估

- 用原始路径恢复片段 ID。BERD 用组名加文件名，KDAE 用 BVH 文件名。每段核对两个分支的标签、路径、被试和划分。融合之前再次核对两个预测文件里验证及测试片段的顺序。
- BERD 沿用 3,360 训练、840 验证、1,960 测试的拆分。ST-GCN 使用已有验证集权重。Region-Aware 与 2s-S-STGCN 以种子 42 重训 40 轮，在验证集检查点中取宏 F1 最佳者。
- KDAE 三条基线使用现有种子 42 的权重。三条权重都用 F10、F11、M02 验证。TSTM 在这个拆分上重新训练，保证融合参数所用被试对两路分支都是训练外被试，正式测试为 290 段。
- 两条分支在验证集各选一个温度，使负对数似然最小。随后在验证集以 0.1 为步长选择 TSTM 概率的混合权重，优化七类宏 F1。温度与权重固定后才计算正式测试分数。基线对照使用同一份骨架分支输出。
- 主差值为融合减对应骨架基线。附带与 TSTM 单独的比较以及按测试被试重采样的差值区间。区间只描述这些已拟合模型的测试被试波动，KDAE 仅四位测试被试。

## 正式测试结果

| 数据集 | 基线 | 基线宏 F1 | TSTM 宏 F1 | 融合宏 F1 | 融合减基线 | TSTM 权重 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| BERD | DIEMA Region-Aware | 36.24% | 49.60% | 48.61% | +12.36 pp | 0.6 |
| BERD | ST-GCN | 39.03% | 49.60% | 50.60% | +11.57 pp | 0.6 |
| BERD | 2s-S-STGCN | 48.92% | 49.60% | 52.73% | +3.81 pp | 0.4 |
| KDAE | DIEMA Region-Aware | 41.76% | 50.39% | 56.16% | +14.40 pp | 0.4 |
| KDAE | ST-GCN | 41.78% | 50.39% | 50.81% | +9.03 pp | 0.8 |
| KDAE | 2s-S-STGCN | 48.92% | 50.39% | 56.85% | +7.93 pp | 0.4 |

差值从未舍入的分数计算。2s-S-STGCN 融合在两库均超过各自的两条单独分支。对比骨架基线的配对区间分别为 BERD +1.89 至 +5.97 pp、KDAE +2.67 至 +13.97 pp。BERD 的 Region-Aware 融合低于 TSTM 单独预测。KDAE 的 ST-GCN 融合减基线的区间包含零。

逐段文件包含验证和测试的片段 ID、标签、被试及七类分数。ST-GCN 与 Region-Aware 保存原始分类分数，2s-S-STGCN 保存官方双流概率平均值的对数，便于统一做温度缩放。可用以下命令从预测文件复算全部指标。

```powershell
python -m time_series_tabular_motion.baseline_clip_fusion compare out/time_series_tabular_motion/baseline_fusion_predictions --out out/recomputed_fusion.json
```

[实验代码](baseline_clip_fusion.py) · [完整指标](../out/time_series_tabular_motion/baseline_clip_fusion.json) · [两库逐段预测](../out/time_series_tabular_motion/baseline_fusion_predictions)
