# Time-Series Tabular Motion

Time-Series Tabular Motion（TSTM）是一种从带时间信息的三维人体骨架生成的三层动作表示。它把每段动作同时表示为定性句子、带数值的句子和 0.1 秒粒度的多通道数值序列。前两层一行对应同一个动作事件，第三层提供可回查的时序证据。BERD Expertise 定义共享骨架接口，KDAE BVH 通过适配器进入同一套测量和描述规则。

| 文件 | 用途 |
| --- | --- |
| [METHOD.md](METHOD.md) | 可用于论文或项目介绍的定义、文献来源、处理流程与三层格式 |
| [FIELDS.md](FIELDS.md) | 61 条通道的列号、单位、定义、默认句式与组合关系 |
| [skeleton.py](skeleton.py) | BERD CSV 提取、KDAE BVH 解析及前向运动学、共享坐标接口 |
| [convert.py](convert.py) | 原始骨架到数值通道、事件切分、规则判定和句式注册 |
| [three_layer.py](three_layer.py) | 单段和批量三层导出，也可以单独导出共享骨架 |
| [audit.py](audit.py)、[rate_audit.py](rate_audit.py)、[pair_validation.py](pair_validation.py) | 事件证据检查、采样率比较、候选关系验证 |
| [test_convert.py](test_convert.py)、[test_three_layer.py](test_three_layer.py) | 转换及三层格式回归测试 |

## 运行

使用 Python 3.10 或以上。将整个目录保留为 `time_series_tabular_motion`，在其父目录执行命令。BERD 输入为 Expertise 的原始 18 点 CSV，KDAE 输入为原始 BVH。两个输出目录需为新路径。

```powershell
python -m pip install -r time_series_tabular_motion/requirements.txt
python -m time_series_tabular_motion.three_layer clip "data/berd_clip.csv" --out "out/berd_bundle"
python -m time_series_tabular_motion.three_layer clip "data/kdae_clip.bvh" --out "out/kdae_bundle"
python -m time_series_tabular_motion.three_layer extract "data/kdae_clip.bvh" --out "out/kdae_skeleton.json"
```

`extract` 同样接受 BERD CSV。它输出共享的 18 点骨架、来源映射、源帧号、时间、米制坐标和有效性掩码。源帧率和片段长度保留在骨架中。三层导出统一在下游创建 0.1 秒网格。

批量输入为 JSON 数组。每行包含 `dataset`、相对 `--data-root` 的 `path`、`subject` 和 `split`。可选 `label` 只写入溯源文件。批量导出检查同库同一被试是否跨拆分和同一文件是否重复。

```json
[
  {"dataset":"berd","path":"berd/clip.csv","subject":"b01","split":"dev"},
  {"dataset":"kdae","path":"kdae/clip.bvh","subject":"k01","split":"dev"}
]
```

```powershell
python -m time_series_tabular_motion.three_layer batch "manifest.json" --data-root "data" --out "out/tstm"
python -m unittest time_series_tabular_motion.test_convert time_series_tabular_motion.test_three_layer -q
```

输出根目录包含 `catalog.json` 和 `provenance.json`。每段的子目录包含 `layer1.txt`、`layer2.txt`、`layer3.json` 和 `events.json`。给模型输入时读取所需层即可。需要时间、字段名、数值解释或来源时，读取对应的配套文件。

## 用 TabDLM 合成 TSTM 事件

使用[官方 TabDLM 仓库](https://github.com/ilikevegetable/TabDLM)及其依赖。输入是带情绪标签和显式 train、valid、test 划分的三层批量导出目录。每行是一个事件，包含起点、时长、最多两组测量、事件类型及测量定义、情绪、模板句子。单位随事件定义保存，未用测量槽的零值是填充。保留真实行的片段与受试者映射，同一数据集的同一被试无法跨拆分。可用 `--split dev=train` 等选项显式映射外部划分。

```powershell
python -m time_series_tabular_motion.tabdlm prepare out/tstm --upstream path/to/TabDLM --name tstm_events
python -m time_series_tabular_motion.tabdlm run --upstream path/to/TabDLM --model path/to/LLaDA-8B-Base --run-name tstm_v1 --output out/tstm_v1 --check
python -m time_series_tabular_motion.tabdlm run --upstream path/to/TabDLM --model path/to/LLaDA-8B-Base --run-name tstm_v1 --output out/tstm_v1
python -m time_series_tabular_motion.tabdlm evaluate --dataset path/to/TabDLM/data/tabular/tstm_events --generated out/tstm_v1/synthetic.csv --output out/tstm_v1/clip_metrics.json
```

运行入口调用官方 LLaDA-8B 训练和采样，共用可学习的数值噪声调度与文本掩码，沿用 LoRA、训练集分位数变换、数值损失 warmup 和联合去噪。以论文文本实验的 75 轮、有效批大小 16 和文本温度 0.8 为起点，按实际 tokenizer 检查长度并使用验证损失最佳检查点。官方采样目标是与真实训练事件同量，默认采样超时为四小时。当前入口联合采样情绪，不接受外部指定情绪。

`finalize` 先核对生成时间与测量关系，再报告上游已接受事件中的原始文本匹配率。默认把通过结构检查的事件按数值重新渲染后加入训练表。启用 `--require-text-match` 可只保留生成文本也通过检查的行。句子、`event_schema` 和情绪字段一起输出，`parse_sentence` 可根据事件定义恢复数值字段。修复后的句子一致性由模板保证，原始匹配率衡量的是模型本身的表现。

评估比较仅真实、仅合成、真实加同类同量重采样、真实加合成四组。用同一 Logistic 从事件预测情绪，对留出的**真实片段**平均事件概率后计算 macro-F1。独立生成的事件用于事件级增强，输出中没有合成片段 ID，也没有建模整段的事件顺序或重叠。

## 第三层情绪分类小实验

[sequence_emotion.py](sequence_emotion.py) 比较整段汇总岭分类、保留顺序的岭分类及单层 1D CNN。输入为第三层 61 路测量值。这个实验额外需要 CPU 版 PyTorch，转换和导出本身仍只依赖 NumPy。

```powershell
python -m time_series_tabular_motion.sequence_emotion pilot_manifest.json confirmation_manifest.json --data-root "data" --out "out/numeric_sequence_emotion.json"
```

两份清单的被试必须互斥，每段额外需要数据集原始 `label`。岭模型在拟合被试内调正则，CNN 使用固定配置。顺序对照在每个片段内用同一个时间置换同步打乱所有通道。报告包含七类宏平均 F1、准确率、混淆矩阵及按被试配对重采样的差值区间。

两库分别用 56 段、8 名被试拟合。确认集为 BERD 84 段、12 名新被试和 KDAE 42 段、6 名新被试。下表是七类宏平均 F1。

| 分类器 | BERD | KDAE |
| --- | ---: | ---: |
| 岭分类，逐通道取整段中位数和百分位跨度 | 34.62% | 38.06% |
| 岭分类，按相对进度采到 32 个时点展平 | 25.86% | 22.47% |
| 岭分类，同步打乱时间槽后展平 | 22.80% | 27.92% |
| 单层 1D CNN，原始 0.1 秒顺序 | 27.02% | 47.51% |
| 单层 1D CNN，同步打乱时间槽 | 27.89% | 40.68% |

CNN 使用宽度为 5 的卷积核、16 个输出通道及全局均值和最大值池化。主结果平均三个随机初始化的预测概率。KDAE 上原顺序 CNN 的单次宏平均 F1 为 35.50% 至 43.35%。原顺序 CNN 相对打乱的差值在 KDAE 为 +6.83 个百分点，在 BERD 为 −0.86 个百分点。两库按被试配对重采样的 95% 区间都包含零。本轮结果支持纯数值通道具有分类信息，时序顺序的增益还未在两库得到一致验证。 [完整指标](../out/time_series_tabular_motion/numeric_sequence_emotion.json)

### 和旧 tabular-motion 的同片段对照

[sequence_gap_audit.py](sequence_gap_audit.py) 重新提取旧表示的原始量，并把旧序数分箱放进每个训练折内重新拟合。使用相同的 56 段训练和相同确认片段时，TSTM 中位数及分位距的岭分类宏 F1 在 BERD、KDAE 分别为 34.62%、38.06%。旧 129 维连续量为 27.66%、40.84%，旧 155 维为 29.03%、35.84%。与 TSTM 的四个差值区间均包含零。完整结果同时记录了使用同一口径的 L2 Logistic 及 TSTM 的额外汇总实验。

固定确认片段，旧 129 维增加每位训练被试的片段并重新在训练内选正则，BERD 用 1,120 段达到 41.06%，KDAE 用 487 段达到 60.20%。进一步使用缓存里其他满足被试隔离的样本，BERD 用 4,480 段达到 44.94%，KDAE 用 777 段达到 65.17%。这个扩容对照只覆盖旧 129 维，TSTM 汇总加岭分类的同规模结果尚无。 [完整对照和置信区间](../out/time_series_tabular_motion/numeric_representation_gap.json)

### 全量原顺序 1D CNN

[full_sequence_cnn.py](full_sequence_cnn.py) 在旧实验的 `train` 和 `test` 拆分上训练同一个单层 CNN。BERD 按旧严格训练口径保留独立验证拆分。输入是原顺序的 61 路 0.1 秒观测，标准化只拟合训练片段。模型对局部卷积响应做全局均值和最大值池化。使用 5090、35 轮、批量大小 64、AdamW 和三个固定种子。按固定轮数完成训练后评估。

| 数据集 | 训练 / 测试片段 | 单模型均值 acc / 宏 F1 | 三模型概率平均 acc / 宏 F1 |
| --- | ---: | ---: | ---: |
| BERD | 3,360 / 1,960 | 45.78% / 45.36% | 48.52% / 47.89% |
| KDAE | 834 / 290 | 54.71% / 54.63% | 56.21% / 55.95% |

输入路径相对原始 `Dataset` 目录。 [全量清单](../out/time_series_tabular_motion/full_cnn_manifest.json) · [完整结果](../out/time_series_tabular_motion/full_sequence_cnn.json)

```powershell
python -m time_series_tabular_motion.full_sequence_cnn full_cnn_manifest.json --data-root "Dataset" --out "out/full_sequence_cnn.json" --device cuda:0
```

[三种时序输入对照](SEQUENCE_REPRESENTATIONS.md) 给出固定窗口档位、可变长度事件段、原始数值 CNN 搜索的定义和全量结果。

[骨架基线与 TSTM 的片段级融合](BASELINE_FUSION.md) 记录了 DIEMA Region-Aware、ST-GCN 和 2s-S-STGCN 加入 TSTM 后的对齐协议和正式测试结果。

[REPORT_PEAK_FUSION](../docs/REPORT_PEAK_FUSION.md) 在同一融合管线上做暴力搜索（12 配置 × 16 种子 × 逐轮记录 × 9 种对齐/融合方法），给出 clean 对照与 test-peak 协议下的上界：BERD 最高 55.18、KDAE 最高 69.11 宏 F1；并对比五种时间粒度（0.1s 原顺序、0.1s 分档、0.5s 窗口、1s 窗口、整段统计值），粗粒度几乎不掉点。整段统计值表示的正式定义见 [condition-stats](../docs/condition-stats.md)。搜索入口为 [port/peak_fusion_search.py](../port/peak_fusion_search.py) 与 [port/peak_fusion_ensemble.py](../port/peak_fusion_ensemble.py)。
