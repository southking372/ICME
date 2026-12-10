# 三种时序输入的 1D CNN 对照

三种输入使用同一批原始骨架、七类标签以及已有的被试隔离训练和测试划分。所有表示通过测量或固定规则生成。模型读取数值张量或类别编码，无需 LLM、词向量或自然语言模型。

| 输入 | 时间单位 | 每步编码 |
| --- | --- | --- |
| 连续数值 | 原始顺序的 0.1 秒槽 | 61 路实数。训练样本估计均值和标准差，缺失值映射到标准化后的零 |
| 固定窗口档位 | 原始顺序的 0.1 秒槽 | 每通道五档，从很低到很高，外加缺失档。分位点只在相应的拟合集计算，重复切点使用中间档位。每档用独热向量表示 |
| 可变长事件段 | 活跃状态集合的变化点 | 同时活跃的规则状态用多热向量表示，另加短、中、长的时长档。模型读取区间的次序和时长类别 |

## 事件序列如何组织

先通过同一套动作规则生成可以互相重叠的事件。按起止时间扫描，把各时刻同时生效的动作状态归入一个集合。集合变化才产生新段，连续同集合的区间合并。状态区间使用左闭右开约定，并覆盖片段的首尾。空状态集合仍可表示一个没有触发句式的区间。示例中的 ID 可以按字段字典转成句子。

```json
[
  {"start_s":0.0,"end_s":0.8,"states":["left_knee_flex.hold.bent"]},
  {"start_s":0.8,"end_s":1.5,"states":["hand_gap.decrease","left_knee_flex.hold.bent"]},
  {"start_s":1.5,"end_s":2.0,"states":["left_knee_flex.hold.bent"]}
]
```

第二段可以读成“左膝保持弯曲，同时双腕间距缩短”。存档保留精确边界，CNN 输入只有状态和时长档。短段至多 0.3 秒，中段大于 0.3 秒且至多 1 秒，其余为长段。事件边界沿用当前检测器的 0.1 秒证据网格。CNN 的输入序列按事件集合变化推进，几个数值槽可以成为一个事件段。事件检测和剪裁均沿用默认 `smd-body`，因此比较同时包含规则筛选掉的信息。

## 选择模型

BERD 用既有 840 段验证集选配置。KDAE 从官方训练集的 14 位被试中固定抽取 4 位验证，验证完成后用全部 14 位训练被试重训。两库分别选择配置。测试集始终按原官方划分保留。

粗搜比较 8 个卷积配置，覆盖卷积核宽度、特征通道数、扩张卷积、保留长程位置的分段池化、学习率及个别配置的 dropout，在第 15、35、55 轮比较验证宏 F1。六组粗搜最优点都在最早的第 15 轮，所以对验证最优的两个配置补搜早期检查点，另测宽度为 32 和 64 的单层卷积。精搜后只用验证宏 F1 选最终配置和轮数。每个入选配置用三个独立种子训练，报告单模型均值和各次结果。验证筛选使用一个固定种子。

## 全量结果

两张 5090 并行处理三个实验分支。每库、每种表示在 10 个 CNN 配置的 40 个配置与轮数组合中按验证宏 F1 选模型。下表报告在正式测试集上三次单模型训练的宏 F1 均值。

| 输入 | BERD 测试宏 F1 | BERD 入选宽度 / 轮数 | KDAE 测试宏 F1 | KDAE 入选宽度 / 轮数 |
| --- | ---: | ---: | ---: | ---: |
| 连续数值 | 45.80% | 48 / 10 | 57.51% | 64 / 25 |
| 固定窗口档位 | 45.31% | 64 / 25 | 56.39% | 48 / 25 |
| 可变长事件段 | 41.32% | 32 / 5 | 51.30% | 48 / 15 |

六组入选配置都使用宽度为 5 的单层卷积核、学习率 0.003 与全局均值和最大值池化。KDAE 的连续数值均值比未调参基线高 2.88 个百分点。BERD 的均值高 0.44 个百分点。BERD 连续数值粗搜入选的 48 通道、15 轮在测试集为 47.76%。精搜入选的 10 轮验证更高，测试表现低于粗搜。这次以验证排名决定最终结果。KDAE 只有 4 个正式测试被试，跨表示的分差应视作点估计。

事件序列的训练段数中位数为 BERD 37、KDAE 53，原始窗口的中位数分别为 50 和 71.5。各表示的参数量随输入宽度而变。事件结果还受默认规则的句子筛选以及持续时间分档影响。

[完整搜索与单模型结果](../out/time_series_tabular_motion/cnn_representation_sweep.json) · [两库真实事件段示例](../out/time_series_tabular_motion/cnn_event_segment_examples.json) · [数据清单](../out/time_series_tabular_motion/cnn_representation_manifest.json)

## 复现入口

- [sequence_event_cache.py](sequence_event_cache.py) 从 BERD CSV 与 KDAE BVH 提取连续量和确定性事件。准备好的缓存可供三种输入共用。
- [sequence_cnn_search.py](sequence_cnn_search.py) 训练、验证并输出每个卷积配置的结果。可用 `--prior` 基于粗搜验证记录补搜。需要 CPU 或 CUDA 版 PyTorch。

```powershell
python -m time_series_tabular_motion.sequence_event_cache cnn_representation_manifest.json --data-root "Dataset" --out "cache"
python -m time_series_tabular_motion.sequence_cnn_search cache/berd.npz --representation events --out events-berd.json --device cuda:0
python -m time_series_tabular_motion.sequence_cnn_search cache/berd.npz --representation events --prior events-berd.json --out final-events-berd.json --device cuda:0
```

将 `berd` 替换成 `kdae` 可运行另一库。输入选项为 `raw`、`ordinal` 和 `events`。三种输入的通道数和模型参数量可能不同。比较的是各表示通过同一搜索流程后的单模型表现。
