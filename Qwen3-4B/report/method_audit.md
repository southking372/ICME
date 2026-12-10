# Qwen3-4B 方法与 SensorLLM 对应审计

本审计只读实现与原文归档，不执行远程连接、不访问凭据。下述行号为本地当前文件的一基行号；复现应以正式归档的源码及SHA256为准，不能凭当前默认CLI恢复正式配置。

## 1. 原文来源与适用范围

正式论文：SensorLLM: Aligning Large Language Models with Motion Sensors for Human Activity Recognition, EMNLP 2025，https://aclanthology.org/2025.emnlp-main.19.pdf 。本地 `papers/2410.10624.md` 对应已抽取正文（结构/方法约65–125行；阶段一设置139行；阶段二设置175行；MLP消融231行）。上游归档commit为 `ddd17fecb508fcfa5ae156dbd37902e3ddbf652a`，目录 `sensorllm_audit/reference_upstream`。本项目是对BERD情绪分类的适配，并非原论文HAR结果复现。

## 2. 可直接写入报告的方法对应表

| 环节 | SensorLLM论文/发布实现 | 本次Qwen3-4B BERD |
|---|---|---|
| 时间编码器 | 冻结Chronos-T5-large，1024维，逐通道编码 | 相同；每时间点与EOS各一个embedding；61通道 |
| 语言底座 | LLaMA3-8B；另有3B消融 | 官方Qwen3-4B，36 decoder层，hidden 2560；这属于底座替换 |
| Projector | 论文有一/两隐藏层消融；发布配置为1024→2048→3072→D | 采用发布的两隐藏层版本：1024→2048→3072→2560，隐藏层后GELU，各Linear有bias；不是声称论文唯一默认结构 |
| Stage1 | 传感器-语言对齐；单通道随机片段趋势/摘要QA，答案CE | 相同概念；固定抽样的10万analysis+10万summary，VAL各3000；5–50点；与发布代码默认过滤trend不同 |
| Stage2 | 全通道输入、原始单位mean/std文本、末有效token+线性分类头 | 全61通道；整段50点输入，一clip一个预测；7类无bias线性头 |
| 冻结策略 | Chronos与LLM固定；训练适配层及阶段性头/边界 | Stage1训练projector+边界bank；Stage2训练projector+classifier、边界冻结；无LoRA |
| 预算 | 两阶段8epochs，micro4×accum8，常用4096；CAPTURE24阶段一8192 | Stage1 micro8×accum4，8epochs/4096；Stage2 micro8×accum4，最多10epochs/8192，patience3 |
| 下游融合 | 非论文SensorLLM模块 | 本项目新增：冻结已训练的骨架/CNN/Qwen特征，只训练128维分支投影+融合MLP；不可写成原论文提供的三模态融合 |

## 3. 归一化、QA与时序语义

`data.py:16–28`：只按当前片段、当前通道的观测值计算population variance；z=(x−mean)/sqrt(var+1e−8)。均值/标准差返回原单位统计。缺失留NaN；mask保留。恒定通道为0。不是全数据集标准化。

`model.py:102–140`：使用Chronos tokenizer固定boundaries对已instance-normalize的值bucketize，避免stock Chronos MeanScaleUniformBins再做一次mean-absolute缩放。EOS位于每条真实序列后；缺失位置不删除，保持时间轴。Chronos forward在no_grad下，但LLM forward必须允许对输入projector反传，不能把整段LLM包在no_grad中。

`qa.py:14–31,39–84,87–119`：严格相邻差分，epsilon=0；同号相邻区间合并，无平滑或噪声容差。非有限观测片段跳过。analysis给区间趋势和各趋势段数；summary给趋势类型数、变化次数、各类型段数、累计时长、总起终点方向。QA对归一化序列确定性计算；同一个RNG还负责模板变体。每通道从start=0推进start=stop，随机不重叠切分，不跨clip边界。50点时首末采样时间为4.9秒；50个0.1秒采样槽覆盖5秒，二者应区分。

`qa_sampling.py:76–119,123–156`：Algorithm-R reservoir的抽样单位为一个窗口，并保留analysis/summary两条。train_limit是QA数而非窗口数：200000 QA=100000窗口。生成RNG与reservoir RNG独立；seed42，VAL reservoir seed=42+1000003。缓存跨epochs复用，训练只重新打乱；不能写成每epoch新增20万独立QA。

`qa_sampling.py:159–216`加载时验证源signature、模板/qa源码hash、文件hash、split、通道、时间索引、观测有效性、唯一性和完整配对。signature包含数据内容及标签用于防错，不等于用TEST标签训练。

## 4. 输入、token预算、隐状态

`model.py:211–245`：stage1走Qwen原生chat template，`enable_thinking=False`；stage2为plain instruction+原单位每通道mean/std（6位有效数字）+情绪问题。分类prompt不等于生成描述文本。

`model.py:247–301`：答案加终止符；精确长度=文本token总数+C×(T+3)。每通道T个点+Chronos EOS+两个边界。对于61×50，sensor部分3233 tokens。不是将传感器数值逐字tokenize。超限直接报错，绝不静默截断/降采样。

`model.py:303–342`：右padding，读取每条输入最后一个真实token的hidden state。层探针索引从1开始，hidden_states[0]是embedding；提取同一分类prompt末真实token，不是全序列mean pooling。L36是最终层，L24/L27/L32为中间层。每clip只有一个全长输入，概率聚合代码即便仍存在，单元素mean是恒等操作。

`data.py:133–152`仍是通用切窗器；完整输入由显式window_points=50、stride=50保证。只提高max_length、仍沿用CLI默认32会再次切窗，复现必须同时写出三参数。

## 5. 冻结、参数与优化

`model.py:154–160,178–185`给出结构与开关。Projector 16,260,608参数；61×2×2560边界=312,320；7×2560 classifier=17,920。Stage1可训练16,572,928，Stage2可训练16,278,528。classifier在stage1不训练，其随机初始化后续载入stage2并开始训练。adapter.pt包括projector/boundaries/classifier，但adapter这个名字不表示LoRA。

`train.py:116–129`逐参数检查optimizer group完整且无重复；stage2默认projector与head同lr .002，可通过projector-lr分开；本次未分开。`train.py:209–215`关闭pretrained Dropout，并按配置启用nonreentrant gradient checkpointing。bf16是冻结主干权重类型，MLP/分类头默认fp32，输入到LLM前再转其embedding dtype（model.py:277–286）；不要称所有模块或optimizer均纯bf16。

`train.py:285–308`：AdamW，wd0，warmup ceil(总更新数×.03)，随后cosine，optimizer每累积组更新一次。最后不足32样本的累积组仍更新，因此所谓effective batch32是标称值。Stage1每轮ceil(200000/32)=6250步；8轮50000步。Stage2每轮ceil(3080/32)=97步；10轮970步。末组不补足样本。

`model.py:343–357`：Stage1只对答案和终止符计算完整词表shifted causal CE；prompt和传感器位置labels=-100，分128 supervised positions计算CE以减小B×T×V内存。训练microbatch loss按该microbatch答案token平均，再按实际microbatch数累积平均；不完全等同于整有效batch按token数全局加权。

Stage2 `train.py:306–308`训练集类别频率倒数权重，sum归一化；`train.py:399–405`加权CE、梯度范数裁剪1、非有限loss/grad报错。日志grad_norm是clip_grad_norm_返回的裁剪前范数，>1不代表裁剪失败。

## 6. 验证、选择与统计

`train.py:333–366`Stage1每个任务内部按答案token数加权CE，再对analysis、summary两项loss等权平均，选择task_macro_loss。不能把它与pooled token loss混为一谈。sensor_check每任务固定64条，仅用于clean/masked诊断，不参与选模，也不是自由生成文本的准确率评价。

`train.py:369–380`分类按clip聚合概率算macro-F1；本次一clip一输入，所以与逐输入计分一致。`train.py:436–447`严格改善才更新best，等值也算未改善；patience3，没有min_delta。每轮同时保留最佳adapter.pt和最后last.pt。`train.py:450–465`最终重载最佳adapter；selected_validation来自最佳保存时的history末项，不是最终训练轮；本次--defer-test使独立stage2 TEST为空。

融合头代码 `experiments/layerprobe4_20261130/head3.py:21–45,85–184`：每分支Linear→LayerNorm→GELU→Dropout(.5)映射128，三分支concat384→Linear256→LN→GELU→Dropout(.5)→Linear7；无class weighting；AdamW .001、wd .01、grad clip1、batch32、60epochs、bf16 autocast。骨架/CNN/Qwen是numpy缓存，没有上游可训练模型。

`tools/fourlayer_fullfit_pipeline.py:45–59`与`tools/berd_frozen_layer_probe.py:12–25`：Qwen每层TRAIN拟合StandardScaler，然后对标准化TRAIN再拟合第二个clip scaler；本次一clip一输入，两步几乎冗余但为保持旧协议保留，VAL/TEST不fit。骨架和CNN沿用frozen10每seed特征，CNN固定既往选择的w48do，不在本次重新搜索。每seed头配同seed骨架/CNN，Qwen上游只有一个seed42 checkpoint，因此10头seed不是10次独立LLM训练。

当前实际BERD runner `tools/berd_frozen_layer_probe.py:23,48–54`：3骨架×4层×10seed=120 fits；按seed42–44三个骨架共9项VAL-selected validation F1等权均值选层。不是原始layerprobe4/configs.py里的双数据集选择函数：当前实际wrapper覆盖了数据集/层号并直接调用head3。报告每骨架每层10个VAL选轮后的TEST mean、ddof=1 std和best（需由原始result计算）；best不是TEST-peak。head3每epoch亦计算TEST并保存test_peak作为诊断，因此不能宣称TEST直到最后才首次访问；实际主选择逻辑不使用TEST。

## 7. 必须交代的限制与复现陷阱

1. 本次stage1/2各只有一个seed42；融合头10seed的误差条不覆盖全部上游训练不确定性。数据划分固定，亦不等于跨被试划分的置信区间。
2. 原文使用HAR而非BERD情绪、LLaMA3而非Qwen、通道与采样率也不同。正文可介绍原文方法，但不得声称原文性能的严格复现。
3. 原论文stage1数据表给总QA量，未拆两任务。发布train.py:60默认ignore_qa_types=[trend]。本次显式两任务必须作为适配差异披露，不可推定原文两类各一半。
4. 论文8轮/micro4×accum8不等于本次相同数值配方：本次stage2最多10轮和early-stop3；stage1关闭checkpointing，stage2开启；分支融合60轮是后加实验。
5. 不要从STAGE1 token CE直接推断情绪识别性能或语义保真度；不应把masked CE差作为完整证明。
6. 核对point数量、input token数量和真实时间跨度；不能把8192上限当作每个输入都长8192。
7. 取消的完整联合训练1009273不是120个冻结头实验1009639，不可混算fit数、耗时或结果。相关失败job有时仅是后续sbatch失败，已有提取产物仍须按hash和复现检查判定。
8. 用于共享复现的结果checkpoint recipe含原HPC绝对路径，移动到5090必须明确重映射数据/model/chronos/alignment路径；源signature/模板hash仍应校验。绝不能用--overwrite覆盖归档输出。具体移植修复由主agent检查。
9. 不需要重新数据处理，复现应从正式bundle、固定QA cache、冻结branch features及完整模型权重开始；所有这些输入路径必须由主agent指向用户指定的共享根目录。
