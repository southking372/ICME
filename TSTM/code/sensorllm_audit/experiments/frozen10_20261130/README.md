# 冻结分支十分子融合（frozen10）：先分支后拼接的两阶段计划

状态更新 2026-11-30 03:50：**生产运行完成。** 集群 smoke 929970
（8/8 单测 + 全链路 12 worker）通过后，full job 930001 在 ACD1-25
（H100）以 12 并行跑完 200/200 fits，用时 1h12m，exit 0。
CNN 选择规则输出 **w48do**（seeds 42-44 等权 VAL 0.6438）。
冻结融合（val-selected TEST，10 配对种子）：

| 数据集 | 主骨架 | test mean±std | test best |
|---|---|---|---|
| BERD | stgcn-official | **0.4858 ± 0.0112** | 0.5030 |
| KDAE | region-aware | **0.5750 ± 0.0375** | 0.6176 |

对照：联合从零训练（fusion12 同数据同协议）BERD 0.4395 / KDAE 0.5102
→ staged-frozen 分别 **+4.6 / +6.5 点**；CNN 单支诚实数字（BERD
0.4637 / KDAE 0.5881）本身已超过联合模型，证实短路效应真实存在。
分支基线（10 种子，val-selected）：berd 骨架 sstgcn 0.4444 >
stgcn 0.4329 > region-aware 0.3898；CNN 候选 w48do 双库最佳。
完整表在 runs/summary.json；本地存档
`D:/icme27/out/frozen10_hpc12_20261130/`。

以下为原始预声明计划。

目标：在小数据上回避联合从零训练的"短路效应"。分支各自独立训练到
VAL 最优并冻结在**各自分类头前的表征**（时间池化后、最终线性层前，
与 Qwen 最后特征层对等），拼接后只训一个小 MLP 头。

## 阶段 A：分支训练（诚实 VAL 选择，≤4 条件）

- **骨架**（3 个方法，无超参变体）：region-aware、stgcn-official、sstgcn-2s。
  原生结构+原生头，从零训练：60 epochs、batch 32、AdamW、wd 0.01、
  骨架 lr 0.001、梯度裁剪 1、bf16。
- **TSTM CNN**（最多 4 个候选）：w48do、w48、k9、w64（与历史
  strong_readout_search.CONFIGS 逐字段一致，集群单测钉死）。单臂
  Conv1d 栈 → masked 时间 mean|max 池化 → 线性分类头；lr 按候选自带。
- 训练种子 **42–51 全训**（选择只用 42–44，见下），两数据集全跑：
  骨架 3×10×2=60 fits，CNN 4×10×2=80 fits。
- 每个 fit 的 checkpoint 由 **VAL macro F1** 选（val_best.pt），
  test_peak.pt 仅存档；任何选择不接触 TEST。

## 预声明的选择规则

- CNN 胜者 = 两数据集等权的 seeds 42–44 平均 VAL macro F1 的 argmax。
- 骨架主汇报 = 每数据集 10 种子平均 VAL 的 argmax（三臂全跑全报）。

## 阶段 B：冻结提取 + 小头（10 种子配对）

- 提取：加载各 fit 的 val_best.pt，**严格剥离原生分类头**（被丢键必须
  恰好等于该骨架的头参数集合，多一个少一个都报错），前向得
  train/val/test 表征；每分支用 TRAIN 拟合 StandardScaler。
- 头（F08 镜像结构）：每分支 Linear→LayerNorm→GELU→Dropout(.5) 投影到
  128 → concat → Linear(384→256)+LN+GELU+Dropout(.5) → Linear(256→7)。
- 配对：head 种子 s 用骨架 s、CNN 胜者 s 的特征 + 缓存 qwen_mean。
- 60 epochs、AdamW lr 0.001、wd 0.01、VAL 选轮；3 骨架 × 10 种子 ×
  2 数据集 = 60 头 fits。

## 汇报口径

- 主数字：每 (数据集, 骨架) 的 **val-selected TEST mean±std（10 种子）**；
- 诊断（单独列出，不作选择）：**test best**（10 种子里 val-selected test
  的最大值）、TEST-peak；
- 附带产出：三骨架原生基线的诚实 10 种子表、4 个 CNN 候选的诚实
  10 种子表、CNN 搜索子集表（42–44）。

## 运行

从 `D:/icme27`（或归档源码根目录）：

```bash
python -m sensorllm_audit.experiments.frozen10_20261130.run \
  --make-manifest --manifest /ABS/experiment.json --output /ABS/runs \
  --berd-cache /ABS/data/berd.npz --kdae-cache /ABS/data/kdae.npz \
  --bone-root /ABS/external_bones

python -m sensorllm_audit.experiments.frozen10_20261130.run \
  --manifest /ABS/experiment.json --output /ABS/runs --stage A --worker 0 --workers 12 --device cuda:0

python -m sensorllm_audit.experiments.frozen10_20261130.run \
  --manifest /ABS/experiment.json --output /ABS/runs --stage extract

python -m sensorllm_audit.experiments.frozen10_20261130.run \
  --manifest /ABS/experiment.json --output /ABS/runs --stage B --worker 0 --workers 12 --device cuda:0

python -m sensorllm_audit.experiments.frozen10_20261130.run \
  --manifest /ABS/experiment.json --output /ABS/runs --stage report
```

生产提交由 `frozen_pipeline.py` 编排（12 worker、单卡 12 核、
stage A → extract → stage B → report 单作业完成）；先交 smoke
测试作业，通过后交全量作业。manifest 钉死实验源码与 tstm 依赖的
SHA256；worker 端每次校验。续跑按 result.json complete 标志与
trajectory 哈希。本目录在提交前为 PREPARED 状态。
