# frozen10_noqwen：无 Qwen 消融臂（骨架+CNN 冻结特征 → 小头）

状态 2026-11-30 09:30：**完成。** test job 933274（5/5 单测 + 12 worker
smoke + KDAE 定点）通过后，full job 933322 以 12 并行跑完 60/60 头
fits，用时 5m28s，exit 0。三臂消融（全部同一诚实协议、10 配对种子、
val-selected TEST）：

| 数据集(主骨架) | 原方法 | +CNN | +CNN+Qwen |
|---|---|---|---|
| BERD (stgcn) | 0.4329±0.016 | **0.4866±0.024 (+5.4)** | 0.4858±0.011 (**−0.1**) |
| KDAE (region-aware) | 0.4311±0.023 | 0.5435±0.022 (+11.2) | **0.5750±0.038 (+3.2)** |

结论：增益主要来自 CNN 运动支（+5～+11 点）；**Qwen 特征在 BERD 上
增益为零（三骨架均持平或微降，噪声内），在 KDAE 上 +3.2 点真实有效**。
分臂逐骨全表见 runs_noqwen/summary.json 与 frozen10 summary。

目的：补齐 staged-frozen 消融表的中间臂。三臂全部同一诚实协议
（从零分支训练、VAL 选 checkpoint、冻结倒数层表征、10 配对种子、
val-selected TEST、test best 仅作诊断）：

1. **原方法** = 三骨架原生基线（frozen10 bone_native）；
2. **+CNN** = 本包（bone+CNN 两支冻结特征 → 头，无 Qwen）；
3. **+CNN+Qwen** = frozen10 frozen_head。

输入完全复用 frozen10 的已冻结产物：60 份骨架特征 + 20 份胜者 CNN
（w48do）特征 + 选择文件，**每个文件 sha256 钉死在 manifest**，缓存
标签同样钉死；本包不重训任何分支、不触碰 frozen10 的冻结源与结果。

- 作业：3 骨架 × 10 种子 × 2 数据集 = 60 头 fits；
- 头结构与 frozen10 完全一致（每支 Linear→LayerNorm→GELU→Dropout(.5)
  投影 128 → concat → 256 隐层 → 7），仅去掉 Qwen 投影；
- 配对：head 种子 s 用骨架 s、CNN s 的冻结特征；
- 汇报：每 (数据集, 骨架) val-selected TEST mean±std（主）+
  test best（诊断）。

运行（集群 source_noqwen 下）：

```bash
python -m sensorllm_audit.experiments.frozen10_noqwen_20261130.run \
  --make-manifest --manifest /ABS/experiment_noqwen.json --output /ABS/runs_noqwen \
  --features-root /ABS/runs/features --berd-cache /ABS/data/berd.npz \
  --kdae-cache /ABS/data/kdae.npz --selection-file /ABS/runs/selection.json

python -m sensorllm_audit.experiments.frozen10_noqwen_20261130.run \
  --manifest /ABS/experiment_noqwen.json --output /ABS/runs_noqwen \
  --stage A --worker 0 --workers 12 --device cuda:0

python -m sensorllm_audit.experiments.frozen10_noqwen_20261130.run \
  --manifest /ABS/experiment_noqwen.json --output /ABS/runs_noqwen --stage report
```

生产提交同样先 test job（单测 + 12 worker smoke + 定点 KDAE 覆盖）
后 full job。
