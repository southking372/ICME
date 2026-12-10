"""Build the source-pinned Chinese technical report and printable HTML."""
from pathlib import Path
import json,csv,statistics,html,re
import markdown
R=Path(__file__).resolve().parents[1]
j=json.loads((R/'results_audit.json').read_text('utf-8'))
groups=list(csv.DictReader((R/'super_results_table.csv').open(encoding='utf-8-sig')))
fits=list(csv.DictReader((R/'all_120_fits.csv').open(encoding='utf-8-sig')))
parts=[]
def add(s):parts.append(s.strip()+'\n')
def table(headers,rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,row))+' |' for row in rows])
def fig(name,caption):return f'![{caption}](figures/{name}.png)\n\n*{caption}*'
add('''# BERD：Qwen3-4B 两阶段传感器对齐与冻结融合实验技术报告

归档版 v1.0 · 2026-12-06 · Asia/Shanghai

**报告范围。** 第1至第9章及其内嵌附表仅报告官方 Qwen3-4B 实验。第10章是唯一跨模型/窗口策略讨论章，单独讨论更新一代 Qwen3.5-4B、固定窗口切分及更小模型。SensorLLM论文的方法介绍不等于复现其原始HAR数据集成绩。本报告不包含原始数据处理步骤；所有复现均从已备好的共享输入开始。

## 1. 主要结论与证据边界

本次完成 Qwen3-4B 的两阶段训练、四层全量特征提取，以及3骨架×4层×10随机种子的120次冻结融合头拟合。Stage1固定使用100,000 analysis与100,000 summary QA，最佳第8轮验证二任务等权交叉熵0.1139443；Stage2整段50点一次输入，最佳第9轮验证macro-F1为0.4519375。Stage2独立分类头的TEST评估被显式延后，**没有可报告的独立Stage2 TEST分数**。

融合层依据预先定义的VAL规则选为 **L27**：3骨架、seed42–44，共9项VAL-selected F1均值0.6020694。L27的10种子TEST macro-F1为region-aware 0.4879±0.0100、stgcn-official 0.4925±0.0230、sstgcn-2s 0.4925±0.0120；三骨架均值0.4910。这里的标准差只反映固定划分和固定上游Qwen权重下的头部种子波动。

最重要的边界是：本次完成的是**冻结三个已提取分支、训练投影与融合头**，不是骨架/CNN/语言适配器联合更新。曾启动的915次完整联合训练按要求撤销，不能算成已完成结果。全量提取作业最终状态为FAILED，是后续提交服务超时；提取文件与VAL原头复现均通过，不能只按Slurm状态丢弃或误写计算失败。

|阶段|正式job|完成内容|选择与状态|历史耗时|
|---|---|---|---|---|
|Stage1 alignment|993686|8轮，50,000 optimizer updates|best=8；达到轮数上限，非早停|11h23m40s|
|Stage2 classification|1002732|10轮，970 updates|best=9；第10轮结束，非触发patience3|8h17m59s|
|四层提取|1008443|5320 clips×4层×2560维|产物有效；后续sbatch超时导致job FAILED|不将排队/失败尾部混计为提取速度|
|完整联合训练|1009273|原计划915 fits|用户撤销，不作为结果|32m44s后撤销|
|冻结四层探针|1009639|120/120 fits，每fit60轮|全部完整；L27由VAL选出|17m49s|

耗时来源分为trainer的runtime_seconds与Slurm作业elapsed；两者不能互相替代。表中两阶段使用结果JSON计时，四层头使用作业elapsed。工程日志口头估算可能略有出入，以原JSON/作业记录为准。
''')
add('''## 2. 固定输入、划分与模型身份

|项目|固定值|
|---|---|
|数据任务|BERD七类身体情绪；happiness、sadness、surprise、anger、disgust、fear、neutral，索引0–6|
|TRAIN / VAL / TEST|3,080 / 280 / 1,960 clips；被试22 / 2 / 14，三部分互斥|
|每类clip数|440 / 40 / 280；类别均衡|
|每clip输入|50时间点×61通道；10Hz；原始采样槽5s，首末时间差4.9s|
|Qwen身份|官方Qwen/Qwen3-4B；36 decoder层，hidden2560；无量化|
|固定revision|1cfa9a7208912126459214e8b04321603b3df60c|
|Chronos身份|chronos-t5-large-tstm；1024维输出；冻结|
|bundle内容签名|0e2c6158ac40334be68f2cd725e1449c94646c255e7afe21e90352eda985e8e0|
|共享输入根目录|5090×2服务器 `/data0/haoxiang/icme`|

模型身份由归档config、文件SHA和revision共同固定，不能只用目录名“4B”认定相同模型。官方架构说明参见[Qwen3-4B模型卡](https://huggingface.co/Qwen/Qwen3-4B)。共享bundle还可能包含其它数据集文件，复现命令始终显式 `--dataset berd`，本报告正文不报告其它数据集结果。

61个通道按保存recipe的顺序输入，不能重新按字母排序。完整通道名、类别、模板SHA、归一化规则、超参数及输入签名均原样收录于 `results_audit.json` 的stage1/stage2.recipe和共享archive对应results.json；这些机器可读记录是正文的完整补充。
''')
method=(R/'method_chapters.md').read_text('utf-8').replace('每类固定64条clean/masked QA','每任务固定64条clean/masked QA')
# Keep chapter hierarchy consistent while preserving original detailed subsections.
method=method.replace('## 方法来源：从SensorLLM到BERD情绪识别','## 3. SensorLLM解析、实现对应与完整技术细节',1)
method=method.replace('\n## ','\n### ')
method=method.replace('## 3. SensorLLM','## 3. SensorLLM',1)
add(method)
add('''### 原文数据预算的对应（仅方法配置，不引入其他模型性能）

SensorLLM正式论文附录Table7给出的Stage1 QA总数如下；原文未在该表中把analysis与summary拆开，因此不能据总数反推各一半。本实验固定20万训练QA处于原论文各数据集预算范围内，但通道数、序列长度、模板和数据领域不同，不能按QA数量比例直接推算收敛时间。

|原文数据集|Stage1 TRAIN QA|Stage1 TEST QA|Stage2 TRAIN条目|Stage2 TEST条目|
|---|---|---|---|---|
|USC-HAD|300744|58704|22790|4555|
|UCI-HAR|128292|25932|7352|2947|
|PAMAP2|738666|271674|14163|5210|
|MHealth|283020|60780|4771|2039|
|CAPTURE-24|72714|35688|61327|30138|

本实验则为TRAIN 100000 paired windows→200000 QA、VAL 3000 paired windows→6000 QA，不生成TEST QA。TRAIN候选池512416 paired windows（1024832 QA）中抽取100000窗，覆盖全部3080训练clips与61通道；VAL候选46573 paired windows中抽3000。缓存每轮复用、只重排，不是8轮产生160万独立QA。原文报告的是其固定TRAIN/TEST安排；本实验额外保留独立VAL用于选轮，数据划分用途不能照抄为同一协议。
''')
add('''### 初始化、optimizer默认值与数值实现补充

Projector各Linear及无bias classifier按PyTorch默认初始化；初始化受seed42控制。122个通道起止boundary向量初始都取冻结词嵌入矩阵的逐维均值，保存在独立可训练bank；tokenizer增添的边界ID映射到该bank，不改写原始词表embedding。Stage1分类头虽然随机初始化并随adapter保存，但不参与优化；Stage2载入它后才开始训练。Stage2从alignment adapter继承projector、boundary和该分类头初始化，但新建本阶段optimizer/scheduler，不延用Stage1动量或学习率进度。

AdamW未显式覆盖的参数采用torch2.9.1默认：betas=(0.9,0.999)、eps=1e−8、amsgrad=false。两阶段wd=0；融合头wd=0.01。LambdaLR从0开始线性warmup，随后按剩余预定总步数余弦衰减至0；早停若发生，不重设调度曲线。分类权重为inverse-count除以其总和，本数据均衡故各类1/7，在CE mean reduction下等价普通等权CE。

上游是单卡执行，无DDP或两卡模型并行；LLM forward显式use_cache=false。训练为SDPA，不要求额外FlashAttention包；没有量化和LoRA。梯度检查点采用nonreentrant路径；冻结预训练Dropout显式关闭，新增融合头Dropout仅训练时启用。所有完整浮点超参数、CLI默认项和运行signature均随原recipe归档，复现以内容锁定源码和recipe为准。
''')
add('''### 分支输入维度、CNN来源与提示的精确形式

三分支输入维度分别为region-aware骨架960、stgcn-official骨架256、sstgcn-2s骨架256；TSTM-CNN统一96；Qwen统一2560。因而region-aware融合头564,871参数，其余两种474,759参数。本文所谓text/Qwen分支输入的是连续传感embedding与统计提示，**不读取TSTM layer1/layer2的自然语言描述文件，也不先生成一段描述再分类**。

复用CNN为w48do：Conv1d(61→48,kernel5,padding2,dilation1,bias=False)，ReLU后乘时间步padding mask；masked mean与masked max拼接96维，dropout0.2，原训练头Linear(96,7)提特征时剥去。历史CNN以60epochs、batch32、AdamW lr0.003/wd0.01、bf16、clip1训练并按VAL选点；本次只消费其固定特征，不重训CNN。CNN使用的时间步padding mask不等同于Qwen的逐通道有效观测mask，缺失通道按TRAIN统计处理。CNN候选选择曾参考BERD与KDAE的VAL，属于继承的调参历史，而非本次仅BERD重新选择。

Stage2的文本结构如下，插入61条通道序列后接统计与候选类别；means/std来自当前输入的原单位观测值，按`.6g`格式。通道名与具体特殊token由归档源码/tokenizer固定：

```text
Analyze motion time series (50 points, sampled at 10 Hz). Answer the question using the supplied channel readings.
[channel-start, projected Chronos sequence including EOS, channel-end] × 61
Statistics before instance normalization:
pelvis_lateral: mean={value}, std={value}
... 全部61通道，顺序同recipe.channels ...
Classify the movement emotion: happiness, sadness, surprise, anger, disgust, fear, neutral.
Emotion:
```

以上方括号是连续embedding位置的说明，不是实际输入字符串。Stage1使用tokenizer原生chat template的system/user/assistant结构，sensor insertion marker只用于定位插入点，必须恰好出现一次；`enable_thinking=False`。完整system文字、QA问题/答案模板和answer终止符以归档 `source/sensorllm_audit/tstm/model.py`、`templates.json` 及模型tokenizer_config.json为准，保留这些原文件比手抄token ID更可靠。分类读末真实token，右侧padding绝不能被误取。
''')
add('''## 4. 两阶段训练、上下文与显存实验

下表为归档实际参数，而非当前CLI默认值。Stage1.recipe中的window_points=32是未被alignment路径使用的通用默认字段；Stage1实际片段由QA缓存的5–50点决定。Stage2必须同时指定window50、stride50、context8192。
''')
add(table(['参数','Stage1 alignment','Stage2 classification'],[
['输入','单通道固定QA；TRAIN200000、VAL6000','全61通道；TRAIN3080、VAL280'],
['任务','analysis100k+summary100k','7类加权CE（类别均衡时等权）'],
['最大epochs / patience','8 / 3','10 / 3'],['microbatch / accum','8 / 4','8 / 4'],
['AdamW lr / wd','0.002 / 0','0.002 / 0'],['warmup / scheduler','ceil(total_steps×0.03)=1500；cosine','ceil(970×0.03)=30；cosine'],
['clip_grad_norm / seed','1 / 42','1 / 42'],['LLM/Chronos dtype / attention','bf16 / SDPA','bf16 / SDPA'],
['可训练模块dtype','fp32','fp32'],['gradient checkpointing','关闭','开启，nonreentrant'],
['max context / actual max','4096 / TRAIN796、VAL581','8192 / TRAIN5094、VAL5065、TEST5101'],
['每轮updates / 总updates','6250 / 50000','97 / 970'],['shuffle buffer','200000','3080'],
['可训练参数','16,572,928','16,278,528'],['选模指标','VAL二任务tokenCE等权平均（越低越好）','VAL clip macro-F1（越高越好）'],
['最佳轮 / 最后轮','8 / 8','9 / 10'],['TEST','defer；无TEST QA','defer；独立分类TEST为空'],
['peak allocated GiB',f"{j['stage1']['peak_allocated_gib']:.4f}",f"{j['stage2']['peak_allocated_gib']:.4f}"],
['peak reserved GiB',f"{j['stage1']['peak_reserved_gib']:.4f}",f"{j['stage2']['peak_reserved_gib']:.4f}"]]))
add('''allocated表示活跃张量峰值，reserved表示PyTorch缓存分配器保留峰值，二者都不等于nvidia-smi瞬时占用。冻结LLM仍要把projector梯度传过LLM，故不能按“只有1600万可训练参数”估算显存为极低值。Stage1未启用checkpointing，峰值38.19GiB，因此单张32GB的5090不能承诺按原配方全量重训；第8章提供明确标识的显存兼容路线。

### 4.1 Stage2最大输入压力检查与batch决策

全量token预检确认TRAIN 4887–5094、VAL 4935–5065、TEST 4926–5101 tokens，每clip恰好一个输入。最长输入没有被裁切。H100 80GB上最长TRAIN输入的micro2压力测试完成前向、反向、optimizer更新、保存再加载，reload_exact=true，峰值allocated12.87GiB。随后保持标称有效batch32进行benchmark：

|microbatch×accum|是否通过|peak allocated GiB|peak reserved GiB|秒/update|samples/s|
|---|---|---|---|---|---|
|8×4|通过|25.2320|28.2637|30.5708|1.04675|
|16×2|通过|41.2872|48.2109|30.5835|1.04631|
|32×1|OOM|65.9060|—|—|—|

8与16的吞吐近乎相同，而16占用更多显存，因此正式选择8×4。这是H100上的小规模benchmark，不能外推为双5090正式训练时长。压力测试快速loss下降仅证明优化路径可用，不能当作泛化证据。完整依据见 `stress_report.json`、`batch_report.json` 与对应日志归档。
''')
add('## 5. 两阶段完整学习曲线与诊断')
add('### 5.1 Stage1：逐轮损失')
add(table(['epoch','updates','train CE','VAL analysis CE','VAL summary CE','VAL task-macro CE'],[[h['epoch'],h['step'],f"{h['train_loss']:.7f}",f"{h['validation']['by_task']['analysis']['loss']:.7f}",f"{h['validation']['by_task']['summary']['loss']:.7f}",f"{h['validation']['task_macro_loss']:.7f}"] for h in j['stage1']['history']]))
add(fig('main_01_stage1_learning','图1：Qwen3-4B alignment完整8轮曲线；训练与验证损失加权口径不同。'))
add('''analysis由0.19018降至0.11175，summary由0.16376降至0.11613，末轮仍取得最佳等权验证损失。它支持数值趋势对齐在当前QA分布上有效，但不能从tokenCE直接推断情绪分类准确率，也不能证明语言表征保留全部动作语义。8轮是本次设定上限，不应写成已被早停证实的最优预算。
''')
add(fig('main_02_sensor_masking','图2：每任务固定64条验证QA的clean/masked诊断；对数纵轴，子集不用于选模。'))
add('''第8轮analysis clean/masked CE为0.10745/2.47572，summary为0.11483/3.41507。遮蔽传感输入显著增加损失，表明该诊断集合上的答案依赖传感输入，而不只是模板。由于诊断是小型固定子集且没有独立语义评价，不能将其包装为充分的因果忠实性或跨任务泛化证明。

### 5.2 Stage2：逐轮分类结果
''')
add(table(['epoch','updates','train CE','VAL accuracy','VAL macro-F1','是否最终选中'],[[h['epoch'],h['step'],f"{h['train_loss']:.7f}",f"{h['validation']['accuracy']:.7f}",f"{h['validation']['macro_f1']:.7f}",'是' if h['epoch']==9 else ''] for h in j['stage2']['history']]))
add(fig('main_03_stage2_learning','图3：完整输入Stage2训练CE与VAL分类曲线；第9轮是VAL最优，第10轮不是正式输出模型。'))
add('''第9轮至第10轮，训练loss由0.40351进一步降至0.18590，而验证macro-F1由0.45194回落到0.42992。这与拟合训练集继续加强、泛化收益不足相符，但仅两点不能诊断灾难性训练故障。训练流程对非有限loss/梯度立即报错；正式训练完成，没有日志证据表明数值发散。应使用best adapter而不是last checkpoint继续提取。

按类别检查第9轮VAL，可以定位anger偏弱、neutral与happiness较强；每类只有40例，单例对指标影响不小。下表属于VAL诊断，不能称作TEST分类报告。
''')
classes=j['stage2']['recipe']['classes'];sv=j['stage2']['selected_validation']
add(table(['类别','VAL support','VAL F1'],[[c,40,f"{sv['per_class_f1'][c]:.7f}"] for c in classes]))
add('VAL混淆矩阵（行是真实类，列为预测类，类别顺序同上）：\n\n'+table(['真实/预测']+classes,[[c]+row for c,row in zip(classes,sv['confusion'])]))
add('''## 6. 四层冻结融合：主结果超大表、完整轨迹与逐次结果

### 6.1 选层规则与结果

每次fit先根据该fit完整VAL轨迹选择最早达到最高macro-F1的epoch，再读取同epoch TEST。选层只平均三个骨架×seed42、43、44的9个VAL指标；45–51不参与选层。十种子最终表包含42–44，因此选层与最终报告种子有重叠。TEST每轮实际都被计算并保存，只是程序的选轮/选层规则不使用TEST；不能声称“最后才首次看到TEST”。
''')
add(table(['层','选层VAL均值（9项）','决定'],[[l,f'{v:.8f}','选中' if l=='L27' else ''] for l,v in j['fusion']['layer_selection_VAL'].items()]))
add(fig('main_04_layer_selection','图4：仅VAL选层，L27最高；各点显示骨架/选择种子的离散程度。'))
add('''### 6.2 主结果超大表（12组，120次完整fit）

所有F1/accuracy按0–1给出；±为10个seed的样本标准差ddof=1。best是10个**VAL-selected** checkpoint里TEST最高的一个，用于描述种子离散性，不推荐作为主结论。VAL列是各组全部10种子的VAL选轮均值，与上方9项选层分数口径不同。
''')
add(table(['骨架','Qwen层','n','VAL F1均值','TEST F1均值±SD','TEST best','TEST acc均值','选中epoch均值[范围]','头参数量'],[[g['bone'],g['layer'],g['n'],f"{float(g['VAL_F1_mean']):.5f}",f"{float(g['TEST_F1_mean']):.5f} ± {float(g['TEST_F1_sd']):.5f}",f"{float(g['TEST_F1_best']):.5f}",f"{float(g['TEST_accuracy_mean']):.5f}",f"{float(g['selected_epoch_mean']):.1f} [{g['selected_epoch_min']},{g['selected_epoch_max']}]",g['head_parameters']] for g in groups]))
add(table(['层','三骨架TEST F1等权均值','定位'],[[l,f"{statistics.mean(float(g['TEST_F1_mean']) for g in groups if g['layer']==l):.7f}",'VAL选中主报告' if l=='L27' else '候选层描述性结果'] for l in ('L24','L27','L32','L36')]))
add(fig('main_06_final_test','图5：各fit先由VAL选轮后，TEST均值±样本标准差；紫色L27是VAL选中层。'))
add('''### 6.3 六十轮完整轨迹

图6保留每个骨架、每层、十种子的60轮轨迹；左列VAL，右列TEST诊断。曲线阴影是逐轮10种子SD。逐轮均值不能与“各种子分别在其VAL最佳轮读取TEST后再平均”的主表混用。完整轨迹见共享archive/layerprobe内各fit/trajectory.npz与result.json；图的精确生成输入哈希记录于figures/plot_manifest.json。
''')
add(fig('main_05_fusion_trajectories','图6：3骨架×4层完整60轮融合头曲线，TEST仅作历史诊断。建议放大SVG查看。'))
add('''### 6.4 120次fit逐行台账

本表与 `all_120_fits.csv` 一一对应；为控制宽度，完整job id、TEST accuracy、TEST-peak诊断及秒数保留在CSV。下表每行均为60轮完整fit，TEST分数均取该行VAL最佳轮。
''')
add(table(['骨架','层','seed','VAL选epoch','VAL F1','TEST F1'],[[r['bone'],r['layer'],r['seed'],r['selected_epoch'],f"{float(r['VAL_F1']):.6f}",f"{float(r['TEST_F1']):.6f}"] for r in fits]))
add('''## 7. 结果讨论、可支持的结论与限制

**中间层更有用，但没有统一最佳TEST层。** L24/L27总体优于最后层L36。L27按VAL最高，L24三骨架TEST均值0.4913263，与L27的0.4909750仅差0.0003513，即0.0351个百分点，远小于单组种子波动。不能把TEST上微小反转解读为VAL规则失效，也不能据此改选L24。L36可能更贴近最终分类/预训练输出方向，中间层可能更适合额外融合，但这只是与数据相容的机制解释，未由消融确认。

**VAL较高、TEST较低需要正视。** 分支融合的VAL常在0.59–0.61，TEST约0.46–0.50；固定两名验证被试和不同测试被试可能产生分布差异，反复选epoch也会使VAL偏乐观。误差条不能覆盖被试选择、上游训练随机性或调参历史的偏差。宜在后续工作使用更多独立被试划分或预先固定的外层验证；本归档不补造这类实验。

**低loss不等于语言支路一定提供独立增益。** alignment降低的是程序化趋势QA的答案CE，分类学习的是7类情绪，融合读取的是末token向量。三个目标相关但不相同。仅凭QA曲线无法断言更大底座保留更多语义，也无法断言最终层必然最佳。真正判断互补性需要同协议CNN对照、配对seed及受控消融；跨协议旧结果只在最后章讨论。

**120次fit足以描述当前冻结协议，不足以宣称完整联合优化已解决。** 三分支输入是冻结numpy特征；所有投影/融合参数均有正梯度的smoke证据，120结果的complete=true且trajectory=60。上游仅有一个seed42模型，不能把10头seed写成10次独立全流程训练。全joint取消状态、TEST逐轮诊断的存在、历史CNN配置的跨数据集选择都必须同时披露。

**是否继续训练的判断。** 当前checkpoint已经足以用于本次层探针和归档。Stage1末轮仍改善，但追加epochs是否提高最终情绪泛化没有实证；Stage2第10轮回落支持保留第9轮，而不是机械取末轮。任何继续训练应记录新run和新预算，不覆盖现有主结果。优先级应是相同预算下的受控对照和更多划分，而非仅以更低train CE作为完成标准。
''')
add('''## 8. 手把手复现（从已准备输入开始，不做数据处理）

### 8.1 共享目录与环境

下列所有模型、bundle、QA、冻结分支、上游checkpoint及代码输入必须来自5090×2服务器的 `/data0/haoxiang/icme`。该服务器仅充当共享仓库，**训练在复现者自己的GPU节点进行，不要求在5090上跑**。新输出写入训练节点上复现者自己的目录。共享根目录不向其它用户开放写权限，所有目录可遍历、文件可读；权限验收以随包 `environment/access_audit.json` 为准。

```text
/data0/haoxiang/icme/
  inputs/bundle/                 # 已准备的正式输入
  inputs/qa_cache_200k/           # qatrain/qaval与固定抽样manifest
  inputs/berd_joint.npz           # clip ID/label一致性基准
  inputs/frozen_features/         # 30份骨架+10份CNN固定seed缓存
  inputs/frozen_reference_manifest.json
  models/Qwen3-4B/                # 完整官方权重及tokenizer
  models/chronos-t5-large-tstm/    # 时间编码器权重
  archive/stage1/                 # 原始adapter/last/results
  archive/stage2/
  archive/layers.npz              # 原始四层5320clip特征
  archive/layerprobe/             # 120次fit、轨迹、checkpoint
  archive/logs/                  # 正式训练日志
  source/sensorllm_audit/          # 内容锁定的运行实现
  source/qwen4b_extract.py        # 参数化、带一致性检查的提取器
  reproduction/reproduce.py      # 本报告命令入口
  vendor/                       # Chronos及必要纯Python依赖
  runtime/venv/                 # 归档整理时的本机环境参考，不可直接搬到别机执行
  environment/                  # 原始/迁移环境、权限、检查记录
  report/                       # 报告、图表、CSV和审计
  package_manifest.json          # 文件SHA256与大小清单
```

原始训练为H100 80GB、Python3.12、torch2.9.1/CUDA12.8、transformers5.14.0、Chronos2.3.2、numpy2.5.5、scipy1.18.1、scikit-learn1.9.1、accelerate1.16.0、safetensors0.8.0、threadpoolctl3.8.0。5090共享venv为Python3.13，同主要包版本，pandas2.3.2使用cp313 wheel。HPC的cp312 pandas原件隔离保存在archive/hpc_vendor_py312，不让它遮蔽迁移环境的pandas。GPU型号、Python minor和kernel变化意味着重训不承诺逐位一致。

先在训练节点建立只读挂载。下面的账号需替换为复现者获准访问5090服务器的账号；挂载点父目录如需管理员创建，只需做一次。SSHFS/FUSE须由训练节点支持，或请管理员提供同路径NFS只读挂载。挂载后训练输入仍严格指向指定绝对目录，不能偷偷改为另一套副本：

```bash
# 在训练节点执行，管理员先允许当前用户管理此挂载点
sudo mkdir -p /data0/haoxiang/icme
sudo chown "$USER":"$(id -gn)" /data0/haoxiang/icme
sshfs YOUR_ACCOUNT@10.4.124.110:/data0/haoxiang/icme \\
  /data0/haoxiang/icme -o ro,reconnect,ServerAliveInterval=15
test -r /data0/haoxiang/icme/package_manifest.json
```

在已有正确挂载时跳过上述挂载命令。不要对共享服务器的源目录执行chown，以上仅针对训练节点的空挂载点。若集群不允许FUSE，管理员提供NFS/等效只读挂载是必要前提；本报告不声称已经替其他集群配置了挂载。

然后在训练节点创建独立环境（Linux bash）：

```bash
BASE=/data0/haoxiang/icme
RUN=$HOME/qwen3_4b_reproduction_$(date +%Y%m%d_%H%M%S)
python3.12 -m venv "$HOME/venvs/icme_qwen4b"
PY=$HOME/venvs/icme_qwen4b/bin/python
"$PY" -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
"$PY" -m pip install -r "$BASE/environment/requirements-verified.txt"
REPRO=$BASE/reproduction/reproduce.py
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$PY" "$REPRO" verify --root "$BASE" --workdir "$RUN"
```

verify必须完整通过；数据缺失或SHA不符就停止，不重新抽样或使用其他目录的类似文件。环境重建见 `environment/requirements-verified.txt` 和元数据；Chronos由vendor提供，PYTHONPATH由runner设置，无需联网下载模型。创建软件环境可能需软件源访问或本地wheel镜像，但所有训练数据与模型仍来自共享路径。不要将共享venv当作可跨机器搬运的环境；系统CUDA驱动仍是训练节点的硬件前提。

### 8.2 路线A：直接复现120次冻结融合头

这是最短的正式实验路线，读取归档的Qwen四层特征，不重新训练上游。

```bash
"$PY" "$REPRO" prepare-heads --root "$BASE" --workdir "$RUN" --route archive
"$PY" "$REPRO" smoke-heads --root "$BASE" --workdir "$RUN" --device cuda:0
"$PY" "$REPRO" heads --root "$BASE" --workdir "$RUN" --devices 0,1 --workers 12
"$PY" "$REPRO" report --root "$BASE" --workdir "$RUN"
cat "$RUN/summary.json"
```

prepare-heads严格比较split clip ID与label，核对40份冻结分支SHA，每层只以TRAIN拟合两次StandardScaler，然后声明120个不同job。smoke检查四层分支投影/融合头梯度。heads并发启动12个worker、两卡各6个，单fit的batch32、60epochs、optimizer保持原协议。检查head_exit_codes全0、120个complete=true、summary selected_layer=L27及各组mean/std。硬件改变可能出现小幅种子结果变化；任何与归档差异应保留新日志，不能手改summary。

### 8.3 路线B：归档Stage2重新提取，再训练融合头

```bash
"$PY" "$REPRO" relocate-checkpoints --root "$BASE" --workdir "$RUN"
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" extract --root "$BASE" --workdir "$RUN" --route archive --smoke
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" extract --root "$BASE" --workdir "$RUN" --route archive
"$PY" "$REPRO" prepare-heads --root "$BASE" --workdir "$RUN" --route retrain
"$PY" "$REPRO" smoke-heads --root "$BASE" --workdir "$RUN"
"$PY" "$REPRO" heads --root "$BASE" --workdir "$RUN" --devices 0,1 --workers 12
```

此处prepare-heads的route=retrain仅表示读取新生成的 `$RUN/extracted/layers.npz`，不表示上游一定重训。原checkpoint recipe含HPC绝对路径；relocate仅修改recipe中的data/llm/chronos/cache/alignment/output路径到共享输入或个人输出，并比较每个tensor迁移前后SHA完全一致。原archive权重不写回、不覆盖。

提取器要求正式classify checkpoint、36层/2560维、window50/stride50/context8192；batch2；四层均为每clip末有效token向量。验证L36接原classifier应复现该checkpoint自己的VAL F1/accuracy。归档目标为0.4519375086/0.4571428571，阈值1e−6；若跨硬件数值导致argmax改变，脚本显式失败，应记录差异并调查，不能静默放宽检查。smoke只取每split2例，不是全VAL一致性证明。

### 8.4 路线C：从头重训两阶段

**原样历史配方需要至少能容纳Stage1 38.19GiB活跃张量的GPU；推荐原H100 80GB。** 如果在HPC运行，需将5090共享根目录只读挂载到同一绝对路径后执行；本报告不把HPC旧路径当作新的训练输入。单张5090显存不足时，用明确标记的兼容模式，并在结果中披露checkpointing变化。

```bash
# 原样配置（足够显存、共享输入路径已挂载）
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" stage1 --root "$BASE" --workdir "$RUN" --smoke
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" stage1 --root "$BASE" --workdir "$RUN"
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" stage2 --root "$BASE" --workdir "$RUN" --route retrain --smoke
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" stage2 --root "$BASE" --workdir "$RUN" --route retrain
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" extract --root "$BASE" --workdir "$RUN" --route retrain --smoke
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" extract --root "$BASE" --workdir "$RUN" --route retrain
# 然后执行路线B后半段的prepare-heads、smoke-heads、heads
```

5090兼容Stage1（使用另一全新RUN，避免混淆原样配方；仍保持batch8×accum4，启用nonreentrant checkpointing）：

```bash
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" stage1 --root "$BASE" --workdir "$RUN" --memory-safe --smoke
CUDA_VISIBLE_DEVICES=0 "$PY" "$REPRO" stage1 --root "$BASE" --workdir "$RUN" --memory-safe
```

兼容模式不是已经完成的新正式实验，也不承诺在GPU被其他进程占用时可运行。两卡显存不会因CUDA_VISIBLE_DEVICES=0,1自动合并；本实现上游为单卡训练，双卡只用于并发融合头。不得把峰值显存简单除以二。Stage2可以单独以route=archive从归档Stage1开始审计；该初始化路线应在结果中说明。

训练smoke只使用极小clip子集并标记smoke，Stage1 smoke不使用固定200k QA缓存，它只验证执行路径；正式训练始终读共享固定QA。正式best/last、history、命令JSON与输入hash全部保留。重训不应硬编码“必须第8/9轮最佳”：提取必须与新run实际选中checkpoint的VAL对应。

### 8.5 验收标准和常见错误

1. 完整性：package_manifest每文件SHA匹配；模型权重非仅config；bundle签名及QA缓存模板/来源hash通过。
2. 身份与输入：36层、2560维、61通道、七类顺序固定；Stage2每split一clip一输入、max tokens≤8192，超长抛错。
3. 梯度：Stage1仅projector+boundary；Stage2仅projector+classifier；冻结LLM仍允许对输入反传；无LoRA。
4. 权重迁移：原archive不修改；relocation_manifest所有tensor_unchanged=true；新路径均指向共享输入。
5. 提取：每split行数3080/280/1960，四层有限float32，clip ID/label逐行一致，原VAL头检查通过。
6. 融合：120个不同job，全部60epochs；VAL规则选轮/选层，TEST-peak只作诊断；mean/std/best由原result重算。
7. 资源：检查空闲显存；Stage1原样配置不适合32GB卡；GPU占用不足不能误判为模型或代码错误。
8. 输出：个人RUN必须在共享root以外；勿使用--overwrite覆盖原归档，勿把smoke checkpoint当正式模型。

已经实际完成的迁移校验范围与未完成项见 `environment/validation.json`。按用户要求，不再为归档进行新的GPU验证；归档整理期间做过的小型smoke也不构成完整迁移重训。本报告的训练、最长输入和batch压力证据以既有正式实验及历史检查为准。文件完整性复核、已归档结果重算、重新提取、重新训练是不同强度的复现，报告不会把其中一项冒充另一项。
''')
add('''## 9. 归档交付、可审计性和后续工作

最终目录同时提供本报告Markdown/HTML/PDF、7组PNG/SVG图、12组主结果CSV、120次fit CSV、结果审计JSON、方法与复现审计、机器可读权限/环境/验证记录，以及可运行复现入口。正式输入全部位于共享root；完整训练日志、best/last checkpoint、层特征、120次fit轨迹与结果通过package_manifest固定。

正文数值由 `scripts/build_report.py` 从results_audit.json和CSV生成，图由 `scripts/build_figures.py` 从原始JSON重建。原始结果路径和SHA存在results_audit.sources，避免“手抄表格”造成选择偏差或小数不一致。后续版本应增量创建新run并更新报告版本、源hash与完成状态；不要用新实验覆盖本次结果。

本报告保留三个审计视角：方法实现对应、逐次结果重算、可执行复现与权限。尚缺的实证包括上游多seed、更多被试划分、完整联合训练、公平预算的窗口消融以及独立语言语义评价。这些是后续实验，而非本次结果已证明的内容。

外部方法依据：[SensorLLM正式论文](https://aclanthology.org/2025.emnlp-main.19/)、[Qwen3-4B官方模型卡](https://huggingface.co/Qwen/Qwen3-4B)。归档源码优先于滚动更新的外部默认参数。

## 10. 唯一跨方案讨论章：Qwen3.5-4B、固定窗口与更小模型

本章将历史结果与本次结果并置，属于探索性比较。主干代际、窗口策略、对齐任务/数量、训练轮数、optimizer更新预算、选层范围及调参历史同时变化，不能归因为某一个因素。所谓“更新一代”按模型代际理解；历史运行先后不等于模型发布时间顺序。[Qwen3.5-4B官方模型卡](https://huggingface.co/Qwen/Qwen3.5-4B)与[Qwen3-0.6B官方模型卡](https://huggingface.co/Qwen/Qwen3-0.6B)仅用于确认模型身份与架构，实验分数来自本地归档。

### 10.1 历史表格的原协议与跨方案结果

历史表是冻结分支协议，十种子42–51、60epochs、VAL选轮；不是全joint训练。旧Qwen3.5-4B有32层，L24为0.75相对深度；本次Qwen3-4B有36层，L27为0.75相对深度。因此相同层号并不代表相同深度。旧L24选层曾共同参考BERD与KDAE，当前仅用BERD；CNN=w48do也来自历史验证选择。下面mean±SD/best均为TEST macro-F1，best仅为种子描述。

|骨架|历史原方法|历史+CNN|旧Qwen3.5-4B L32|旧Qwen3.5-4B L24|本次Qwen3-4B L27|小模型Qwen3-0.6B L19|
|---|---|---|---|---|---|---|
|region-aware|0.3898±0.0122 /0.4146|0.4764±0.0127 /0.4974|0.4680±0.0089 /0.4883|0.4946±0.0122 /0.5118|0.4879±0.0100 /0.5026|0.4626±0.0142 /0.4832|
|stgcn-official|0.4329±0.0160 /0.4512|0.4866±0.0237 /0.5163|0.4852±0.0122 /0.5031|0.5028±0.0113 /0.5181|0.4925±0.0230 /0.5221|0.4761±0.0123 /0.4917|
|sstgcn-2s|0.4444±0.0161 /0.4631|0.4834±0.0122 /0.4962|0.4861±0.0116 /0.5044|0.4987±0.0097 /0.5160|0.4925±0.0120 /0.5175|0.4758±0.0082 /0.4895|
|三骨架均值|0.4224|0.4821|0.4798|0.4987|0.4910|0.4715|

新L27相较历史+CNN的三骨架平均约增加0.89个百分点；相较旧Qwen3.5 L24约降低0.77个百分点。它说明当前语言特征在该冻结协议下仍有平均互补性，但不能证明任何大模型代际的固有优势。将新结果填入旧表时应增加明确的“Qwen3-4B L27，全clip”新列，保留旧列模型名与窗口脚注，禁止直接替换成含糊“+Qwen”。
''')
add(fig('discussion_only_07_cross_model','图7（仅本章）：不同底座/窗口/预算方案的冻结头结果；比较有多项混杂因素。'))
add('''配对seed差异的探索性复核：新4B L27减旧3.5 L24，三骨架分别约−0.67、−1.03、−0.62个百分点；各骨架精确符号翻转p约0.125、0.0684、0.0742。先对每个seed平均三骨架再比较，均差−0.774个百分点，95%配对t区间约[−1.329,−0.218]个百分点、符号翻转p=0.01172。这个聚合检验只覆盖十个头seed的波动，且是选层后的探索性分析，不是十个独立数据集/LLM训练的证据，也没有消除选层和多重比较影响。不能仅凭误差条是否重叠判断显著性。

### 10.2 更新一代Qwen3.5-4B的潜在影响

旧3.5文本塔为32层/hidden2560，包含混合层结构；本次Qwen3为36层。相同宽度不等于相同语义空间或每层计算方式，直接沿用projector、层号、训练预算并不构成公平底座比较。旧方案更高的融合分数与“其特征更适合这个任务”相容，也与多窗带来的局部归纳偏置、不同对齐数据和更长分类更新预算相容；不能从当前结果断言新底座造成语义损失。

建议下一次只换主干，固定QA集合、50点全clip输入、optimizer更新数和总训练预算，按相对深度探针选层，并给每个主干至少多个上游seed。之后再单独比较窗口。旧模型权重应以其归档config与文件hash确认来源，不能因服务器上也存在GRPO/PPO目录就推定实际运行使用了这些变体；历史运行身份不应用新模型卡倒推。

### 10.3 固定窗口切分：为什么可能更好，是否“不正确”

旧设置window32、stride16、context4096。对50点clip采用起点0、16以及尾部18，产生三个重叠32点输入；分类按窗口概率平均到clip，特征按窗口向量均值聚合。并非把三段文本叠成一条8192上下文。只要窗口不跨split/subject/clip、标签合理继承、按clip评估且TRAIN拟合标准化，这是一种有效的多视角建模策略，不能仅因重复覆盖称为错误或泄漏。

旧Stage2每轮约289 optimizer updates，8轮约2312次；本次每轮97次，10轮970次。名义epoch数更多却实际更新更少，是重要混杂。多窗还缩短注意力序列、强化局部动作片段、提供平滑和训练增广；全clip避免边界裁断且一次看完动作，但感受野更长、有效样本数更少，未必总是更高分。重叠覆盖增加权重不均和窗口相关性，也可能稀释短时情绪线索，需受控消融判断。

推荐四格实验：同Qwen3-4B与同QA/上游seed，分别full50与32/16，先固定optimizer updates，再报告固定GPU时预算；两种都按clip作VAL选择及TEST评估。若测试重叠和非重叠窗口，还应同时固定或明确实际窗口数/更新数。任何策略都不应默默截断长输入或用TEST选窗口参数。

### 10.4 更小模型：速度确实改善，当前效果下降

Qwen3-0.6B共28层/hidden1024，revision c1899de289a04d12100db370d81485cdf75e47ca。不能沿用4B的L32/L36；本次按相对深度提取L19/L21/L25/L28，VAL选L19（0.5788723），而非机械固定0.75深度。

|项目|Qwen3-4B|Qwen3-0.6B|解释|
|---|---|---|---|
|Stage1预算/best|8轮/best8|12轮/best12|不同预算，不能直接比较总耗时|
|Stage1 VAL task-macro CE|0.1139443|0.1443350|4B在当前QA上更低|
|Stage1 trainer总耗时|11h23m40s|约8h17m30s|按轮约85.5min vs41.5min，小模型约2.1倍快|
|Stage2预算/实际/best|10/10/9|18/16/13，patience3|小模型提前停止|
|Stage2 VAL macro-F1|0.4519375|0.3877064|只比较VAL，均无独立分类TEST|
|Stage2 trainer总耗时|8h17m59s|约4h56m27s|按实际轮约49.8min vs18.5min，小模型约2.7倍快|
|Stage2 peak allocated GiB|25.23|9.35|更适合小显存，不能保证速度按参数量同比缩放|
|选层/融合三骨架TEST均值|L27 /0.490975|L19 /0.471482|小模型约低1.95个百分点|
|120头作业耗时|17m49s|16m52s|头结构类似，耗时变化很小|

小模型相对历史CNN对照0.4821还低约1.06个百分点，当前不宜作为精度主结果替代4B。它适合低成本试验输入模板、窗口和预算，或资源约束场景；是否通过蒸馏/任务专用QA恢复性能尚无结果。进一步缩小参数可能继续省显存，但时间编码、数据读取、长上下文和融合开销有固定成本，不能承诺按模型大小线性提速。

当前最值得保留的结论是：4B已形成完整可审计基线；中间层优于末层的趋势明确，单一最优层应由VAL确定。下一步优先公平地分离底座、窗口和训练预算三个因素，再判断是否值得换代或缩小。
''')
text='\n'.join(parts)
text=text.replace('遮蔽传感输入显著增加损失','遮蔽传感输入大幅增加损失')
text=text.replace('预先定义的VAL规则','代码固定的VAL规则')
text=text.replace('它说明当前语言特征在该冻结协议下仍有平均互补性，但不能证明任何大模型代际的固有优势。','相对历史参考分数可以观察到平均增益，但同协议、匹配容量的消融仍需验证，且不能证明任何大模型代际的固有优势。')
text=text.replace('### 分支输入维度、CNN来源与提示的精确形式','### 层读出的最终归一化差异\n\n归档使用transformers5.14.0的Qwen3Model：decoder结束后调用最终RMSNorm；capture_outputs默认以last_hidden_state覆盖hidden_states的末元素。因此L36已过最终RMSNorm，而L24/L27/L32为相应decoder层间状态。这不仅是深度差异，也涉及读出归一化差异；不能把末层较弱完全归因于语义信息损失。归档environment/library_source保留相关Qwen3与output_capturing源码作为证据。TRAIN StandardScaler保留原协议，并不构成对此因素的受控消融。\n\n### 分支输入维度、CNN来源与提示的精确形式')
text=text.replace('这里的标准差只反映固定划分和固定上游Qwen权重下的头部种子波动。','这里的标准差反映固定划分和单一Qwen checkpoint下，配对骨架/CNN特征缓存及融合头种子的波动。')
text=text.replace('约8h17m30s','约8h16m05s').replace('约4h56m27s','约4h54m18s')
text=text.replace('按轮约85.5min vs41.5min','按轮约85.5min vs41.3min').replace('按实际轮约49.8min vs18.5min','按实际轮约49.8min vs18.4min')
text=text.replace('中间层优于末层的趋势明确，单一最优层应由VAL确定。','在本次候选层和固定上游checkpoint下，中间层的VAL及描述性TEST均值高于末层，单一最优层仍应由VAL确定。')
(R/'BERD_Qwen3_4B_Technical_Report.md').write_text(text,'utf-8')
body=markdown.markdown(text,extensions=['tables','fenced_code','toc','md_in_html'])
body=re.sub(r'<table>.*?</table>',lambda m:m[0].replace('<table>','<table style="break-inside:avoid">',1) if m[0].count('<tr>')<22 else m[0],body,flags=re.S)
body=re.sub(r'<p>(<img\b[^>]*>)</p>\s*<p><em>(.*?)</em></p>',r'<figure>\1<figcaption>\2</figcaption></figure>',body,flags=re.S)
css='''@page{size:A4;margin:16mm 13mm 17mm}body{font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif;color:#172534;line-height:1.65;font-size:10pt;max-width:1250px;margin:36px auto;padding:0 25px}h1{font-size:25pt;line-height:1.35;color:#102f4f}h2{font-size:17pt;margin-top:28pt;border-bottom:2px solid #315c79;padding-bottom:7pt;break-after:avoid}h3{font-size:12.3pt;margin-top:20pt;break-after:avoid}p{orphans:3;widows:3}table{border-collapse:collapse;width:100%;font-size:8pt;margin:15px 0;line-height:1.4}th,td{border:1px solid #c8d1db;padding:5px 6px;text-align:left;overflow-wrap:anywhere}th{background:#eaf0f5;color:#123850}tr:nth-child(even){background:#f7f9fb}thead{display:table-header-group}tr{break-inside:avoid}img{max-width:100%;height:auto;display:block;margin:15px auto}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f0f3f6;padding:10px;border-left:3px solid #678ca9;font-size:7.6pt;line-height:1.5}code{font-family:Consolas,"Microsoft YaHei",monospace;font-size:.91em;overflow-wrap:anywhere}a{color:#245a82}em{color:#506275;font-size:9pt}strong{color:#143c5b}.wide-table table{font-size:7.2pt}@media print{body{margin:0;padding:0;max-width:none;font-size:9.2pt}h2{margin-top:20pt}img{max-height:220mm;object-fit:contain}pre{break-inside:auto}a{text-decoration:none}}'''
css+='pre,figure{break-inside:avoid}figure{margin:16px 0}figcaption{font-size:9pt;color:#506275;font-style:italic}body>table:first-of-type td:nth-child(2){white-space:nowrap}@page{@bottom-center{content:counter(page);font:8pt Arial;color:#637182}}'
(R/'BERD_Qwen3_4B_Technical_Report.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>BERD Qwen3-4B 技术报告</title><style>'+css+'</style><body>'+body+'</body></html>','utf-8')
print('REPORT_BUILT',len(text),len(fits))
