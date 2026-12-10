## 方法来源：从SensorLLM到BERD情绪识别

SensorLLM的核心并非把长串传感器数值改写成文本，而是利用预训练时间序列编码器产生连续向量，再学习投影，将这些向量插入冻结语言模型的输入空间。原方法包括两个阶段：先用可程序化生成的趋势描述监督传感器—语言对齐，再增加分类头完成下游识别。论文针对可穿戴传感器的人类活动识别（HAR）；本报告将这条路线适配到BERD的七类身体情绪识别。因此，方法继承、实现选择与任务适配应分别说明，不能将BERD结果称为原论文数据集上的复现结果。

原文为[SensorLLM: Aligning Large Language Models with Motion Sensors for Human Activity Recognition，EMNLP 2025](https://aclanthology.org/2025.emnlp-main.19/)，[论文PDF](https://aclanthology.org/2025.emnlp-main.19.pdf)。对照发布代码归档commit为`ddd17fecb508fcfa5ae156dbd37902e3ddbf652a`；归档source内`reference_upstream/`仅作为方法证据，不是本次运行入口。论文方法部分给出Chronos、投影MLP、边界token及两阶段训练；实验部分给出阶段一8轮、学习率0.002、micro-batch 4、梯度累积8，常用上下文4096，CAPTURE-24阶段一使用8192；阶段二使用五次trial。论文还比较了投影MLP深度，不存在“只有一种MLP结构”的结论。

| 项目 | 原论文或发布实现 | 本报告Qwen3-4B实现 |
|---|---|---|
| 任务 | HAR活动分类 | BERD七类情绪分类 |
| 时间序列编码器 | 冻结Chronos-T5-large，1024维 | 沿用；每通道独立编码 |
| 语言模型 | 论文主干为LLaMA3-8B | 官方Qwen3-4B；36层、hidden size 2560 |
| 投影模块 | 论文比较不同深度；发布配置含两隐藏层版本 | 1024→2048→3072→2560，隐藏层后GELU，Linear均有bias |
| 对齐任务 | 趋势分析与总结的概念设计 | analysis、summary固定成对采样 |
| 输入片段 | 数据集相关的随机长度 | 单通道5–50点，用于stage1 |
| 下游分类 | 全通道、统计文本、末有效token线性分类 | 61通道整段50点；8192上下文；七类无bias分类头 |
| 额外融合 | 非SensorLLM论文模块 | 冻结骨架/CNN/Qwen特征上的融合MLP |

一个必须披露的实现差异是：上游发布训练参数默认`ignore_qa_types=["trend"]`，而本实验显式保留analysis与summary。它符合论文两类监督的概念，但不能据此推定原文训练表里的QA总数必然由两类各占一半。上游证据位于`reference_upstream/sensorllm/train/train.py:60`；本次任务过滤入口见`source/sensorllm_audit/tstm/train.py:151`。

## 输入表示与确定性QA监督

### 数据边界及统计量

本报告从已经准备好的正式bundle开始训练，不在复现流程中重新生成运动测量数据。BERD使用61个物理通道、10 Hz时间网格、七个类别，固定划分为TRAIN 3,080、VAL 280、TEST 1,960个动作片段。训练、验证和测试被试互不重叠。每段实际为50点。标签、subject、clip ID、有效性mask及时间索引均包含在正式bundle中，加载时验证通道数、重复ID、路径越界和网格一致性。

每个输入片段、每个通道单独计算观测值均值与population variance：

`z = (x − mean) / sqrt(variance + 1e−8)`。

均值和方差只来自该输入本身，不使用全库统计；缺失值不参与估计，仍保留NaN与mask，恒定通道归一化为零。分类提示中的mean/std则保留归一化前的原单位统计。归一化及校验分别见`source/sensorllm_audit/tstm/data.py:16`和`:101`。50点的采样槽覆盖5秒，但首末样本时间戳间隔为4.9秒；QA区间时长依照采样时间戳计算，不能混写这两个概念。

### QA生成和抽样

Stage1只读取训练被试生成的QA用于拟合。每个clip的各通道从起点开始，随机选择5–50点的合法长度，得到一段后以`start=stop`推进，不重叠、不跨clip或被试边界；观测不完整的片段跳过。默认差分阈值epsilon=0：相邻增量大于零为increasing，小于零为decreasing，等于零为stable，再合并相邻同方向区间。没有平滑，也没有额外噪声容差。相关实现见`source/sensorllm_audit/tstm/qa.py:14`、`:39`、`:87`。

每个合法窗口对应两条QA。analysis列举趋势区间及各方向的段数；summary描述趋势类型数、变化次数、各方向段数、累计持续时间以及首尾总体方向。答案中的数值和方向由程序计算，模板只改变措辞。对齐QA不是情绪标签问答，不能将其描述为直接使用情绪监督训练语言模型。

本实验固定抽取100,000个训练窗口，每窗保留两类QA，共200,000条；验证抽取3,000个独立验证窗口，共6,000条。窗口生成RNG与Algorithm-R reservoir采样RNG分开，训练seed为42，验证reservoir使用`42+1,000,003`。同一缓存跨epoch重复使用，每轮仅改变打乱顺序。因此“8轮”代表160万次QA呈现，而不是160万条独立QA。配对抽样、源signature、QA源码及模板hash、文件SHA256和唯一键检查见`source/sensorllm_audit/tstm/qa_sampling.py:76`、`:123`、`:159`。完整source signature可包含TEST数据元信息和标签用于防错，但TEST不进入QA拟合。

## Chronos、输入token与语言模型读出

Chronos把每条单通道序列编码成每时间点一个1024维向量，并保留EOS向量。这里直接将已经instance-normalize的值按固定Chronos分箱边界量化，避免stock tokenizer再次执行mean-absolute缩放。真实EOS放在真实序列末尾，缺失位置保持原位置，不能删去后压缩时间轴。见`source/sensorllm_audit/tstm/model.py:102`。

投影后的时间向量由该通道的start/end可学习边界包围，按通道顺序插入文本。61个通道共有122个边界向量，初始值为原词嵌入行均值。边界单独保存为bank，不允许weight decay或词表扩展更新原始输入词嵌入。输出词表新增行由冻结均值向量提供，仍参与完整词表CE的分母；这不是LoRA。见`source/sensorllm_audit/tstm/model.py:21`、`:154`、`:195`。

Stage1使用Qwen原生chat template且关闭thinking；stage2沿用普通instruction、逐通道原单位mean/std及情绪分类题面，统计数字以六位有效数字输出，不调用语言模型生成文字描述。单条精确长度为：

`N = 文本token总数 + C × (T + 3)`。

其中`T+3`来自T个时间点、一个Chronos EOS和两个通道边界。50点、61通道的传感器部分为3233个向量位置。计数与实际输入共享模板及tokenizer逻辑，超出上下文直接报错，不会静默截断、删通道或降采样。正式分类配置同时指定`window_points=50、stride=50、max_length=8192`；仅增大上下文而保留默认32点窗口仍会切窗。全量预检最长TRAIN/VAL/TEST输入分别为5094/5065/5101，均在预算内。见`source/sensorllm_audit/tstm/model.py:251`与`source/sensorllm_audit/tstm/data.py:133`。

模型使用右侧padding，分类读取每条序列最后一个真实token的隐状态，再接无bias的`Linear(2560,7)`。不是所有时间向量的平均。层探针使用相同分类prompt、相同末真实位置，读取L24、L27、L32、L36；层号从1开始，`hidden_states[0]`是embedding，不属于decoder层。见`source/sensorllm_audit/tstm/model.py:303`。每clip只输入一次，保留的按clip概率聚合代码对单元素求均值等于恒等操作，不再产生三窗平均。

## 两阶段优化及模型选择

| 模块 | Stage1 | Stage2 |
|---|---|---|
| Chronos、Qwen主干、语言输出头 | 冻结 | 冻结 |
| Projector | 训练 | 训练 |
| 通道边界bank | 训练 | 冻结 |
| 情绪分类头 | 冻结 | 训练 |

冻结开关见`source/sensorllm_audit/tstm/model.py:178`；optimizer group完整性和去重检查见`source/sensorllm_audit/tstm/train.py:116`。Projector含16,260,608参数，边界bank有312,320参数，分类头有17,920参数。因此stage1训练16,572,928参数，stage2训练16,278,528参数。冻结LLM参数不意味着把其forward包进`no_grad`：反向传播仍需穿过LLM把梯度送给projector；仅Chronos编码可直接禁用梯度。

两阶段均使用AdamW、峰值lr 0.002、weight decay 0、标称有效batch32（micro8×accum4）、3% warmup、cosine decay和梯度范数裁剪1。Stage1为8轮，关闭gradient checkpointing；stage2最多10轮，开启non-reentrant gradient checkpointing，并显式关闭预训练Dropout。bf16用于冻结主干权重与相应计算；新MLP/分类头保持默认fp32，在送入LLM前转为embedding dtype，不能笼统称“全部模块纯bf16”。末次累积组允许不足32样本，不补齐。stage1每轮6250次更新、总50000次；stage2每轮97次、最多970次。调度器见`source/sensorllm_audit/tstm/train.py:285`。

Stage1只监督答案token及终止符，prompt/传感器位置labels为−100；使用完整词表shifted causal CE。实现按128个受监督位置分块计算CE，避免保存完整B×T×V logits。每micro-batch先按答案token平均，再按实际micro-batch数累积平均；它不严格等于对整个有效batch作一次全局token加权。验证则先分别对每任务汇总答案token加权CE，再等权平均analysis/summary，按`task_macro_loss`选择最佳轮。见`source/sensorllm_audit/tstm/model.py:343`及`train.py:333`。

Stage2以训练输入标签频率倒数为类别权重，归一化后计算加权CE；按VAL clip macro-F1选轮，严格大于历史最佳才更新。等值亦计为未改善，连续3轮则早停，没有额外min_delta。`adapter.pt`保存最佳，`last.pt`保存最后一轮，最终重载最佳checkpoint；独立stage2 TEST评估因`--defer-test`未执行。见`source/sensorllm_audit/tstm/train.py:306`、`:436`、`:450`。日志的grad_norm是裁剪前值，大于1本身不表示裁剪失效。每任务固定64条clean/masked QA诊断不参与选模，也不等于自由生成准确率。

## 四层冻结融合头协议与统计口径

本实验新增的融合模块使用既有frozen10骨架与TSTM CNN表征；这些分支先独立训练并按VAL选择，再冻结，不属于本次重新端到端训练。CNN固定使用既往选出的w48do，本次不重新搜索CNN。每个头seed配对同seed骨架/CNN表征；Qwen上游只有一个seed42训练checkpoint，因此十融合头种子的标准差不包含重复LLM训练的不确定性。

Qwen特征按TRAIN拟合StandardScaler，再按TRAIN clip特征拟合第二个scaler。当前一clip一输入，两步基本冗余但为保持旧协议保留，VAL/TEST从不拟合scaler。数据缓存逐条检查clip ID、标签、顺序与被试划分。三分支特征分别经Linear→LayerNorm→GELU→Dropout(0.5)映射到128维，拼接384维后接256维隐藏MLP及七类输出。只训练三分支投影与融合MLP，骨架、CNN、Chronos、Qwen及上游projector均固定。具体结构与训练循环见`source/sensorllm_audit/experiments/layerprobe4_20261130/head3.py:21`、`:85`。

全部运行4层×3骨架×10种子42–51，共120 fits，每fit固定60轮，无early stopping。融合头使用batch32、AdamW lr0.001、weight decay0.01、梯度裁剪1、CUDA bf16 autocast，无类别加权CE。按每fit的VAL macro-F1选轮；选层只看42–44三种子、三骨架共9项VAL分数的等权均值，最终报告所有十种子。当前BERD专用wrapper实现于`source/berd_frozen_layer_probe.py:23`与`:48`，不是原始双数据集选择函数。

结果格中的“mean±std / best”是每个种子VAL选轮后TEST macro-F1的十种子均值、样本标准差（ddof=1）及其中最大值。best不是跨epoch的TEST峰值。代码会逐epoch计算TEST并另外存储`test_peak`作为探索诊断；主选轮、选层均不使用TEST，所以应写“TEST不用于主选择”，不能写“直到最终才首次访问TEST”。固定划分、单次上游训练及多次验证选择，是解释结果泛化范围时必须保留的限制。


### 表征含义及实验边界

本报告中的Qwen分支可称为“语言模型表征分支”，但不应把它等同于人工自然语言描述或已经生成的动作解说。它从数值传感器经Chronos和可训练投影得到连续输入，再读取分类提示末尾的语言模型隐状态。Stage1赋予这些连续输入与趋势语言相关的监督，stage2进一步用情绪标签调整projector；因此下游融合特征同时受两种训练目标影响。融合收益可能来自互补运动信息、统计量或监督适配，不能仅凭分类F1证明特征包含可解释的情绪语义。

同样，整段一次输入保证50点时间轴没有被切开，却不自动保证所有通道关系都被完整保留。通道被按固定顺序串联到因果语言模型中，序列更早位置无法关注后来的通道，末尾读出位置则能够访问前面全部有效输入。这个布局是方法选择，而非对传感器通道置换不变性的保证。Stage1按单通道训练，也没有直接监督跨关节协作或多通道情绪结构；跨通道信息的利用主要依靠冻结主干的计算及stage2对输入投影的调整。通道顺序、统计文本、边界token和读出位置应作为复现配置的一部分固定。

Macro-F1为七个类别各自F1的等权平均；缺少预测或缺少正确识别的类别不会因总体准确率较高而被忽略。正式VAL共有280个动作，任何验证选择都受到有限样本波动影响，因此报告同时保留accuracy、逐类F1、混淆矩阵和逐种子轨迹。单个最佳种子的TEST成绩只能作诊断，不能代替均值作为主要结论。层的选择规则必须在查看TEST表前固定；不应因为某层的TEST均值或best较高而事后更换已经按VAL选中的层。

复现还应区分“重新训练”和“结果重算”：前者会重新初始化适配器或融合头，并受到GPU核、bf16舍入和库版本影响；后者应加载归档最佳checkpoint，在固定输入上复核预测、指标及文件hash。固定seed有助于配对，却不构成跨机器逐bit一致的承诺。最强的产物完整性证据是输入/源码/权重的SHA256、clip身份对齐、末层缓存复现原头指标和保存重载一致性共同成立，而不是仅看到调度器的COMPLETED状态。
