# TSTM 技术归档报告

归档日期：2026-12-06。

GitHub整理补注（2026-12-10）：正式 Base+CNN 使用 `code/sensorllm_audit/experiments/frozen10_noqwen_20261130/`。历史 peak 搜索不等于正式 staged-frozen 实验。正式特征输入尚未在服务器归档中核实；见 [协议澄清](docs/BASE_CNN.md)。本报告历史服务器代码链接中的 `/TSTM/code/time_series_tabular_motion/` 应读取为 `/TSTM/code/time_series_tabular_motion/`。范围：TSTM 来源、构造、自动程序、数据集适配与 Base+CNN；采用已有实验记录，无新增 GPU 验证。

服务器依赖根目录统一为 `/data0/haoxiang/icme/TSTM`。下文代码目录指该根目录下 `time_series_tabular_motion`；历史工作区输出只作为证据标识，复现时须使用归档清单中的根目录路径。逐步命令见 [REPRODUCE](REPRODUCE.md)，图件见 [figures](figures/)。原始测量、事件与字段定义一并完整保留，避免只给概念而遗漏实现门槛。

## 归档阅读与代码解析

`skeleton.py` 解析源文件并返回共享骨架；`convert.py` 的 `measure` 产生有序通道、`grid_edges` 建立时间边界、`align` 将源值落槽；分段和状态规则产出事件。`three_layer.py` 从同一事件表渲染两层文本和数值载荷。标签在 provenance 中保存，不参与规则构造。`export.py` 负责输入清单与被试隔离检查。`audit.py`、`rate_audit.py`、`pair_validation.py` 提供已有审计入口。`full_sequence_cnn.py` 是连续序列训练入口；正式 Base+CNN 的 w48do 配置与此早期单层实验应分别解释。

原文对应：下文“方法定义”的来源表给出论文和章节；SMD §3.1、附录 A 对应骨盆轨迹、分段趋势、角度保持和周期；PoseScript 对应有限几何谓词；MotionScript 对应区间关系和重叠合并；GAP 对应按部位组织。它们是设计借鉴，不意味着复制其全部算法或采用其训练权重。当前归档证据不能支持逐句声称与原论文实现完全相同。具体差异由共享18点、61通道、0.1秒槽、掩码和本地阈值定义。

## 方法定义与来源
# Time-Series Tabular Motion 方法定义

## 可直接使用的介绍

**Time-Series Tabular Motion（TSTM）** 将带时间信息的三维骨架转换为三种时间对齐的动作表示。连续骨架先经过共享关节映射、坐标变换和人体尺度归一化，形成每 0.1 秒更新的多通道运动学序列。确定性规则从序列中识别单部位变化、稳定姿势、重复运动和少量可观测部位关系。每个入选事件同时有定性描述和带数值的描述，并引用支持它的数值通道及时间区间。用 BERD Expertise 定义测量接口，KDAE 通过骨架适配器使用同一套字段和判定规则。该表示可以用来比较语言和精确数值对动作理解的贡献，也可以沿文字回查测量与源帧。

## 论文和代码来源

| 来源 | 在 TSTM 中的用途 |
| --- | --- |
| **Generative Action Description Prompts for Skeleton-based Action Recognition（GAP）** | 借鉴按身体部位组织描述、关注部位间交互的思路。GAP 从动作类别生成用于识别的部位提示。TSTM 的事件来自当前片段的骨架测量。 [ICCV 论文](https://openaccess.thecvf.com/content/ICCV2023/html/Xiang_Generative_Action_Description_Prompts_for_Skeleton-Based_Action_Recognition_ICCV_2023_paper.html) |
| **Encoder-Free Human Motion Understanding via Structured Motion Descriptions（SMD）** | 借鉴骨盆轨迹、逐通道分段、方向变化、角度保持和周期表达。带数值层保留 SMD 式的幅度与角度。定性层为肘、膝保持加入可数的弯曲等级。 [论文 §3.1 和附录 A](https://arxiv.org/html/2604.21668v2#S3.SS1) |
| **PoseScript** | 借鉴从骨架测量构建有限空间谓词和姿态规则。距离和方位按共享骨架和量纲重新定义。 [论文和官方代码](https://github.com/naver/posescript) · [规则源码](https://github.com/naver/posescript/blob/posescript/src/text2pose/posescript/captioning_data.py) |
| **MotionScript** | 借鉴按区间描述关系的变化、合并时间重叠的部位事件。TSTM 的具体部位组合及门槛见字段字典。 [论文](https://arxiv.org/html/2312.12634) · [项目页](https://pjyazdian.github.io/MotionScript/) |

此目录的运行依赖只有 NumPy。部位、规则和状态有限可枚举。位置、角度、时间、次数与缺失掩码均由输入和规则确定。描述词表使用英语，文档给出中文定义和示例。事件层只表达可测的运动事实。

## 从源数据到共享事件

1. **统一骨架。** BERD Expertise 使用原始 30 Hz、18 点三维 CSV，列为帧索引与编号 0 至 53 的坐标。KDAE 读取 BVH 层级、关节偏移、通道顺序和帧间隔，执行前向运动学并将厘米转换为米。读取器按 KDAE 约定反转 X 向，将命名关节映射到相同的 18 点顺序。两库都将首个有效骨盆位置设为原点。KDAE 使用文件声明的帧率，当前回放样本约 125 Hz。 [BERD 数据来源](https://zenodo.org/records/15232882) · [读取与适配](/data0/haoxiang/icme/TSTM/code/time_series_tabular_motion/skeleton.py)
2. **测量与时间对齐。** 全局平移用固定坐标。身体前后和左右关系使用随骨盆转动的坐标。肩宽、躯干长度取一段内有效尺度的中位数。骨架在源时间轴的连续有效区间做平滑，速度在源帧率估计，再对齐到半开的 0.1 秒时间槽，保留末尾不足 0.1 秒的槽。槽内缺帧或所需信号无效时标记缺失。
3. **确定性分段。** 对齐后用三槽窗口平滑，在各连续可用段上用最小变化幅度寻找转折。近距与前后保持使用进入和退出阈值。角度保持检查变化范围与时长。周期至少含三个一致的完整周期。每条事件保存判定区间及源帧读取范围。
4. **选择和组句。** 单部位事件独立保留。关系句按显著度、关系覆盖及片段时长筛选，可合并满足时间重叠的关系。当前默认有 22 条单部位通道和 6 条关系通道直接成句，另有 4 个双手组合状态。其余通道保留为数值、显示时的米制副本或待验证关系。两库采用同一阈值。 [转换器](/data0/haoxiang/icme/TSTM/code/time_series_tabular_motion/convert.py) · [字段目录](/data0/haoxiang/icme/TSTM/code/time_series_tabular_motion/FIELDS.md)

## 三层文件格式

一个片段先生成一次事件表，再从同一事件依次生成前两层。第 n 行在两层指向同一个事件。事件可以覆盖多个时间槽，也可以互相重叠。

| 层 | 文件与约定 | 双腕间距缩短的示意 |
| --- | --- | --- |
| **第一层 · 纯自然语言** | `layer1.txt`，每行一个动作事实。事件正文不含时间戳、数值或编号。相同起点按规则 ID 稳定排序。精确区间由 `events.json` 给出。 | 双腕间距缩短。 |
| **第二层 · 自然语言及数值** | `layer2.txt`，每行沿用第一层句子的动作判断，补充与判断直接相关的测量。 | 双腕间距缩短（从 0.45 米到 0.20 米）。 |
| **第三层 · 纯数值时序** | `layer3.json` 由三个数组组成，顺序为时间边界、时间槽 × 通道数值矩阵、同形状的有效性矩阵。文件载荷只有数字和数组。字典在 `catalog.json`。 | 双腕距离在对应各槽的连续测量值。 |

时间边界以秒计，长度是时间槽数加一。有效性矩阵用 1 和 0 表示有效和缺失。缺失单元的数值占位为 0，真实 0 由掩码区分。通道位置按 `catalog.json` 的 `channel_order` 解释。

`events.json` 中的 `line_index`、`slot_start` 和 `slot_end` 从零开始，槽区间右端排除。事件也记录 `rule_id`、`state_id`、`template_id`、精确起止时间、检测证据、原始帧范围及第二层所用的类型化数值。检测证据的读取范围可能比成句区间多包含相邻槽。数据集、文件路径、被试和可选标签见独立的 `provenance.json`。

## 第二层数值及定性姿势

- **单通道趋势**使用检测器的平滑起止值。腕头距离、双腕间距和横向站距可由对应米制通道显示，检测端点按同一片段的人体尺度换算。原有归一化通道仍用于判定。检测端点可沿证据范围复算，可能与第三层某个未经二次平滑的单点不同。
- **角度保持**使用该事件的代表角度。双侧肘和膝的定性保持使用三档弯曲词。当前先导分档以 15° 区分近似伸直，膝屈曲达到 60°、肘屈曲达到 90° 标为明显弯曲。其他保持句描述该量保持稳定，第二层给出代表角度。这些定性门槛需要独立标注验证。
- **周期事件**第一层写周期变化，第二层给出周期数。**近距、错位保持和组合关系**在第二层列出实际事件区间内支持通道的观测范围。组合事件取多个检测的时间交集，区间极值只表示范围。
- 骨架能支持“腕在头附近”等几何读法。动作名称、接触、意图和情绪需要额外证据或单独评估。报告情绪时应分开记录模型预测和数据集标签。

## 验证口径

验证按库和被试报告几何正确性、事件覆盖率和与已有句子的互补性。新增关系先在 BERD 核定解释，再在 KDAE 检查同一设置的几何和覆盖。文字两层可以在相同事件、任务提示与模型条件下直接对照。完整动作和情绪的得分应单独测试，不能从字段一致性推断。

此前六段文本盲读表明方向和先后大多可读，也出现了漏读起始低位屈膝的例子。定性肘膝保持分档直接针对这类缺口。当前输出始终保留第三层完整数值，便于复核阈值和测试其它描述方式。

三层格式在 BERD 84 段和 KDAE 42 段上通过批量验证，共 10,640 个事件在两份文本中逐行对齐。数值层的 61 列与字段文档及字典顺序一致。两库分别通过了单段和骨架提取入口检查。在此前漏读低姿势的片段中，第一层现在分别标出左右膝保持明显弯曲。

## 构造与 Base+CNN 实现细节（既有实验底稿）
## 1. TSTM：Time-Series Tabular Motion

### 1.1 一句话定义

TSTM 是一套**确定性的“骨架 → 测量表”编译器**，不是可训练网络：把一段三维骨架同时写成三种时间对齐的表示——纯文字事件句（`layer1.txt`）、同事件带数值句（`layer2.txt`）、61 通道 × 0.1 s 数值时序（`layer3.json`）。前两层第 n 行指向同一个事件，第三层提供可回查的数值证据；情绪标签全程不进入表示。

正式定义见 [METHOD.md](../time_series_tabular_motion/METHOD.md)，对外介绍见 [TSTM_INTRO.md](TSTM_INTRO.md)，61 列字典见 [FIELDS.md](../time_series_tabular_motion/FIELDS.md)。

### 1.2 构造四步

```
原始骨架 ──①统一骨架──> 18 点共享关节 · 单位/坐标 · 人体尺度中位数
        ──②测量+对齐──> 61 通道 × 0.1 s 半开槽 + 同形掩码
        ──③确定性分段──> 变化 / 保持 / 周期 / 近距·错位 / 关系合并
        ──④选择组句──> 22 单部位 + 6 关系 + 4 组合 → layer1/2/3
```

#### ① 统一骨架

| 项 | 做法 |
|---|---|
| BERD | 原始 30 Hz、18 点、55 列 CSV（帧号 + 编号 0–53 的坐标），读入即校验列数与帧号严格递增 |
| KDAE | 解析 BVH 层级/通道顺序/`Frame Time` → 前向运动学；厘米转米并反转 X（`* [-0.01, 0.01, 0.01]`）；帧率取文件声明值（≈125 Hz） |
| 共享关节 | 映射到同一套 18 关节（pelvis / spine / neck / head / … / ankle），版本 `berd-expertise-18-v1` |
| 原点 | 两库都把首个有效骨盆位置整体平移到原点 |
| 尺度 | `shoulder_width`（左右肩距）与 `torso_length`（pelvis→neck）取整段有效值**中位数**，只接受 > 0.05 m |
| 平滑 | 源帧 0.05 s 半径滑动平均，只在连续有效区间内做 |

#### ② 61 通道 + 0.1 s 半开时间槽

| 组 | 列 | 数量 | 代表字段 / 单位 |
|---|---|---:|---|
| 骨盆 | 0–4 | 5 | `pelvis_lateral/height/forward` (m)、`pelvis_yaw` (deg)、`pelvis_speed` (m/s) |
| 躯干·颈·头 | 5–11 | 7 | `trunk_lean`、`trunk_lateral_lean` (deg)、`head_torso_forward/lateral` (躯干长) |
| 左侧 | 12–32 | 21 | 上臂抬升/前倾/外展、`left_elbow_flex`/`left_knee_flex` (deg)、`*_hand_head_distance(_norm)`、`left_hand_midline` |
| 右侧同构 | 33–53 | 21 | 同上镜像 |
| 双侧关系 | 54–60 | 7 | `hand_gap(_m)`、`stance_width(_m)`、`ankle_fore_aft_order`、`elbow_gap`、`knee_gap` |

合计 5+7+21+21+7 = **61**。单位是混合的：米 / 度 / m/s / 躯干长 / 肩宽。

时间槽规则（写论文时要写清）：

- `STEP = 0.1`；边界 `edges[k] = 0.1k`，长度 = 槽数 + 1，**最后一条边界强制改写为真实时长** → 末尾残槽保留（可能 < 0.1 s）。
- **半开**：槽 k = 帧时间落在 `[edges[k], edges[k+1])` 的源帧。
- **缺失判定严格**：槽内帧数必须**恰好等于** `ceil` 差分，且该槽所有值有限，否则整槽记 `NaN` → 掩码 0。
- 掩码与占位分离：`layer3` 用 0 填缺失，`valid` 用 1/0 区分真实 0。

#### ③ 确定性分段（真实阈值）

| 事件类型 | 判据 |
|---|---|
| 变化 increase / decrease | 三槽平滑后做峰谷 + 最小幅度转折检测（逐通道 `change` 阈值） |
| 角度保持 hold | 5 槽滑窗 `ptp ≤ 0.65×change`，≥3 槽连续；成句要求区间 ≥0.6 s |
| 近距 near_hold / 中线跨越 | 进入/退出双阈值滞回；用未二次平滑的原始槽值否决跨槽持续，抑制抖动 |
| 前后错位 ahead/behind_hold | 滞回 −0.14 / −0.10 躯干长，≥0.3 s |
| 周期 repeat | **≥3 个完整周期**；半周期跨度 0.2–2.0 s、幅度 ±40%、跨度 ±30%、每周期回起点 ±35%；仅角度类，排除 `pelvis_yaw` |
| 关系合并 | 两个同状态事件时间重叠 ≥0.2 s（非 near_hold 时还要求 ≥0.8×较长者）→ 合成一句，区间取交集 |

每条事件保存：`rule_id / state_id / template_id / t_start_s / t_end_s / salience / evidence[signal, slot_start, slot_end, start_value, end_value, raw_frame_start, raw_frame_end]`；变化事件另存 `transition_core_s`，周期事件另存 `cycles`。最短事件 0.2 s。

#### ④ 选择与组句

- **28 列默认成句 = 22 单部位 + 6 关系**：
  - 关系 6 条：`left/right_hand_head_distance_norm`、`hand_gap`、`stance_width`、`ankle_fore_aft_order`、`elbow_gap`。
  - 单部位 22 条：骨盆 3 平移 + yaw、躯干/颈/头 4、左右上臂/大腿/膝/肘等。
- **4 个双手组合**：`both_hands_head.{increase,decrease,near_hold}` + `hands_together_head.near_hold`。
- 其余 33 列只保留数值（`numeric-only`）。
- 模板 102 条；事件预算 `max(6, ceil(3×时长))`，每个 family 保一个最强，同一 rule 最多补到 3 条。
- 生产档固定 `description_profile = "smd-body"`；换 profile 模板集会变，复现必须钉住。

### 1.3 三层格式

| 层 | 文件 | 内容 | 对齐 |
|---|---|---|---|
| L1 | `layer1.txt` | 每行一句纯文字事实，无数字/时间戳 | 第 n 行 = 事件 n |
| L2 | `layer2.txt` | 同一事件 + 类型化数值（检测端点 / 代表角度 / 周期数 / 观测范围） | 与 L1 逐行对齐 |
| L3 | `layer3.json` | `[edges(秒), matrix(槽×61), valid(同形 1/0)]` | 时间轴 |
| 元数据 | `events.json` / `catalog.json` / `provenance.json` | `line_index / slot_start / slot_end`、通道顺序、数据来源 | 回查链 |

“可回查”的实现：任一句子 → `line_index` → `slot` 区间（±1 槽）→ `raw_frame` 范围 → 源 BVH/CSV 的具体帧。

### 1.4 “+CNN”那一列：w48do

| 步骤 | 内容 | 形状 |
|---|---|---|
| 输入 | `raw` (B,T,61) float + `mask` (B,T) bool | B×T×61 |
| 转置 | `x.transpose(1,2)` | B×61×T |
| Conv1d | `Conv1d(61→48, k=5, padding=2, dilation=1, bias=False)` | B×48×T |
| 激活 + 掩码 | `relu()` 后逐时间步乘 mask | B×48×T |
| 池化 | masked mean ‖ masked max | **96** |
| Dropout | 0.2 | 96 |
| 训练头 | `Linear(96, 7)` | 7 |
| 冻结表征 | 剥掉 `output.weight/bias`，取 96 维池化向量 | 96 |

配置：`dict(name='w48do', width=48, kernel=5, dilation=(1,), thirds=False, lr=.003, dropout=.2)`。
训练：60 ep、bs 32、AdamW lr 3e-3、wd 0.01、bf16、梯度裁剪 1.0，VAL macro-F1 选点。
选择规则：4 个候选（w48do / w48 / k9 / w64）× 两库等权、seeds 42–44 平均 VAL → w48do 0.6438 胜出（预先声明，不看 TEST）。
单支成绩：BERD 46.37 / KDAE 58.81（已超过 region-aware 骨架 38.98 / 43.11）。

> 两个必须写清的细节：
> 1. 它读的不是 `layer3.json`，而是用同一套 `measure()+align()+grid_edges()` 重算的 `values/valid/edges` npz（同源同定义，产物不是三层文件）。
> 2. `mask` 是**时间步级 padding 掩码**，不是 `layer3` 的**通道级**缺失掩码；缺失通道按训练集均值填 0。写“缺失掩码参与训练”会被理解成后者能屏蔽缺失通道——实际不能。

### 1.5 核心 insight

**设计动机（仓库自述，不是实验结论）**

1. **“翻译器而非黑箱”**：三层全部由确定性规则产出，每句话可回查到槽区间与源帧；情绪标签不进入表示。
2. **有限、可枚举、跨库同一口径**：部位/规则/状态有限；位置、角度、时间、次数全由输入与规则决定；BERD 定接口、KDAE 走适配器进同一套字段。
3. **一份输入多方复用**：同一 61 列既能喂 1D CNN、也能压成 244 维统计喂 MLP、还能成句喂 LLM。
4. **两套受众的说明书**：26 个槽是“给目击者的转写”，129 个量是“给专家的测量记录”，区别在可验证性（旧 155 维文档里的说法，同源思路）。

**实验验证到的**

| 主张 | 数字 | 判定 |
|---|---|---|
| 纯数值通道本身携带情绪信息 | 岭分类整段统计 BERD 34.62 / KDAE 38.06；单支 61 通道 CNN 46.37 / 58.81 | 支持 |
| 时序**顺序**的增益不稳定 | KDAE 原序−打乱 +6.83 pp，BERD −0.86 pp，配对 95% 区间均含 0 | 只在 KDAE |
| 与骨架**互补** | +CNN 相对原方法 +3.9~+11.2 pp，6/6 为正 | 支持 |
| 互补主体是**幅度统计**而非细时序 | 244 维整段统计 test-peak 54.73/67.72 vs 原序 55.18/69.11；仅 mean/std 122 维 KDAE 69.92 | 支持（BERD 差 0.45、KDAE 差 1.39 pp） |
| 反例：关系通道的价值在时序动态里 | KDAE pair 通道：时序单支 55.15 vs 整段统计 47.61（−7.5 pp） | 修正“只要统计量”的强表述 |
| 更花哨的融合机制没有可复现收益 | FiLM 全量配对 KDAE +0.45（46/90，由单塔撑起）、BERD +0.12；late KDAE −1.42 | 支持 concat |

**目前不能写的一句话**：“语言层（句子）提供了测量视角”。

理由：最终表里的 Qwen 支路**没有读** `layer1/layer2`（见 §2.1）。“句子有用”目前只有间接证据（粗粒度不掉点 + pair 通道靠时序，两条还互相拉扯），仓库自己也承认“TSTM 汇总加岭分类的同规模结果尚无”。

正确的表述：**TSTM 的贡献是“可测量、可复现、可回查的数值测量表示”，以及与骨架分支的互补性；语言层是表示设计的动机，不是被消融验证过的卖点。**

### 1.6 主要参考哪篇文章

**主模板是 SMD**（*Encoder-Free Human Motion Understanding via Structured Motion Descriptions*, Zhang / Liu / Ploetz / Xiao, arXiv:2604.21668）。

证据（都可查）：

| 证据 | 位置 |
|---|---|
| 生产 profile 直接叫 `smd-body`，转换入口默认用它 | `convert.py` `PROFILES`；`three_layer.py` |
| `Field.source` 默认返回 `("SMD",)`；61 列里 **25 列**归它（骨盆 5、躯干/颈 4、腕速 2、上臂/大腿/肘膝 12） | `convert.py` 的 `source()` 与各 `add()` |
| 四类事件（increases / decreases / holds / repeats）、峰谷 + 最小幅度切分、yaw 15° 阈值、周期 ≥3 | `convert.py` 分段函数 |
| 旧设计文档把“骨盆轨迹与转向”“关节姿态”两整块只归给 SMD | [time-series-tabular-motion.md](time-series-tabular-motion.md) |

其余三篇各占一格：

| 文章 | 借了什么 | 是否主要 |
|---|---|---|
| **PoseScript**（Delmas et al., ECCV 2022；扩展版 TPAMI 47(7):5146–5159, 2025） | 从骨架测量构建有限空间谓词与姿态规则；距离/方位按共享骨架与量纲重定义 | 否（几何谓词这一格） |
| **MotionScript**（Yazdian et al., IROS 2025, arXiv:2312.12634） | 按区间描述关系变化、合并时间重叠的部位事件（`combine()` 后 source 追加 MotionScript） | 否（区间关系 + 合并这一格） |
| **GAP**（Xiang et al., ICCV 2023） | 只有动机：“按身体部位组织描述、关注部位间交互” | **否**：代码零痕迹，且 GAP 是“从动作类别名生成描述”，机制与 TSTM 相反 |

另外：**测量接口与数据口径来自 BERD 数据集论文**（Cho, Jung, Bae, Kim, *Optimizing Data Collection for Bodily Emotion Recognition: A Comparative Study*, IEEE Access 13:198762–198777, 2025）。

> ⚠️ SMD 的 arXiv 编号看起来像“未来”，但 `arxiv.org/abs/2604.21668` 实际返回 200：v1 2026-04-23、v2 2026-05-27，标题/作者吻合。**真实风险不是“假”，而是“目前只是预印本”**。建议把可同行评审的锚点放在 PoseScript / MotionScript 上，SMD 明确标 `arXiv:2604.21668v2` 并给项目页。
>
> 另一个坑：仓库 `METHOD.md` 列了四篇，但旧设计文档写“**三篇**方法”（不含 GAP）。论文里建议写“四篇相关工作，其中三篇提供规则来源，GAP 仅概念参照”。

---


## 全量字段字典与规则
# 数值字段与自然语言通道字典

两库使用同一份字典。行内列号从零开始，对应第三层矩阵的列。长度基准为整段有效两肩距离或骨盆到颈根距离的中位数。投影角指单位肢段向量在指定轴上的投影取反正弦，另有定义的角度见表。双肩中点是派生参考点，手部几何采用原生腕点。

本版共 61 列，28 列默认直接成句。第三层均保存这些字段。表中的“仅数值”表示仅进入第三层或供其它句调用。米制副本不独立增加事件。第一层句式为转换器的英语文本。第二层沿用同一个句子，按事件类型加入端点、代表角度、周期数或区间值。关系阈值及变量定义在运行时写入 `catalog.json`。

| 列 | 字段 ID | 定义 | 单位或归一化基准 | 默认自然语言通道 | 第二层证据或用途 |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | `pelvis_lateral` | 骨盆在固定坐标系中的左右位移，相对起始位置，向右为正 | 米 | Pelvis moves right.<br>Pelvis moves left. | 对应单通道的检测值，按事件状态显示。 |
| 1 | `pelvis_height` | 骨盆在固定坐标系中的垂直位移，相对起始位置，向上为正 | 米 | Pelvis rises.<br>Pelvis lowers. | 对应单通道的检测值，按事件状态显示。 |
| 2 | `pelvis_forward` | 骨盆在固定坐标系中的前后位移，相对起始位置，向前为正 | 米 | Pelvis moves forward.<br>Pelvis moves backward. | 对应单通道的检测值，按事件状态显示。 |
| 3 | `pelvis_yaw` | 由水平髋轴确定前向，相对首次有效朝向计算连续偏航角 | 度 | Body turns right.<br>Body turns left.<br>Body maintains its facing direction. | 对应单通道的检测值，按事件状态显示。 |
| 4 | `pelvis_speed` | 骨盆在固定坐标系中的平移速度大小，在源帧率上估计 | 米/秒 | 仅数值 | 保留时序。 |
| 5 | `trunk_lean` | 骨盆到颈根的向量相对竖直方向的有符号前后倾角 | 度 | Torso forward lean increases.<br>Torso forward lean decreases.<br>Torso forward lean stays steady.<br>Torso forward lean varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 6 | `trunk_inclination` | 骨盆到颈根的向量与重力反向之间的三维夹角 | 度 | 仅数值 | 保留时序。 |
| 7 | `trunk_lateral_lean` | 骨盆到颈根的单位向量在身体右轴上的投影角，向右为正 | 度 | Torso lateral lean (right positive) increases.<br>Torso lateral lean (right positive) decreases.<br>Torso lateral lean (right positive) stays steady.<br>Torso lateral lean (right positive) varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 8 | `neck_forward_inclination` | 颈根到头的单位向量在躯干前轴上的投影角 | 度 | Neck forward inclination increases.<br>Neck forward inclination decreases.<br>Neck forward inclination stays steady.<br>Neck forward inclination varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 9 | `neck_lateral_inclination` | 颈根到头的单位向量在躯干右轴上的投影角 | 度 | Neck lateral inclination (right positive) increases.<br>Neck lateral inclination (right positive) decreases.<br>Neck lateral inclination (right positive) stays steady.<br>Neck lateral inclination (right positive) varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 10 | `head_torso_forward` | 颈根到头的偏移量投影到躯干前轴，以躯干长度归一化 | 躯干长度 | 仅数值 | 保留时序。 |
| 11 | `head_torso_lateral` | 颈根到头的偏移量投影到躯干右轴，以躯干长度归一化 | 躯干长度 | 仅数值 | 保留时序。 |
| 12 | `left_ankle_height` | 左踝相对首次有效踝高度的垂直位移 | 米 | 仅数值 | 保留时序。 |
| 13 | `left_ankle_pelvis_forward` | 骨盆到左踝的偏移量投影到身体前轴，以躯干长度归一化 | 躯干长度 | 仅数值 | 保留时序。 |
| 14 | `left_hand_speed` | 左腕相对骨盆、在随身体转动的坐标系中的速度大小 | 米/秒 | 仅数值 | 保留时序。 |
| 15 | `left_upper_arm_elevation` | 左肩至左肘向量相对重力方向的三维夹角 | 度 | Left upper-arm elevation increases.<br>Left upper-arm elevation decreases.<br>Left upper-arm elevation stays steady.<br>Left upper-arm elevation varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 16 | `left_arm_forward_inclination` | 左肩至左肘单位向量在躯干前轴上的投影角 | 度 | Left upper-arm forward inclination increases.<br>Left upper-arm forward inclination decreases.<br>Left upper-arm forward inclination stays steady.<br>Left upper-arm forward inclination varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 17 | `left_arm_outward_inclination` | 左肩至左肘单位向量在躯干同侧外向轴上的投影角 | 度 | Left upper-arm outward inclination increases.<br>Left upper-arm outward inclination decreases.<br>Left upper-arm outward inclination stays steady.<br>Left upper-arm outward inclination varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 18 | `left_thigh_forward_inclination` | 左髋至左膝单位向量在身体前轴上的投影角 | 度 | Left thigh forward inclination increases.<br>Left thigh forward inclination decreases.<br>Left thigh forward inclination stays steady.<br>Left thigh forward inclination varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 19 | `left_thigh_outward_inclination` | 左髋至左膝单位向量在身体同侧外向轴上的投影角 | 度 | Left thigh outward inclination increases.<br>Left thigh outward inclination decreases.<br>Left thigh outward inclination stays steady.<br>Left thigh outward inclination varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 20 | `left_elbow_flex` | 左肘屈曲角，180° 减去肩–肘–腕内角 | 度 | Left elbow flexion increases.<br>Left elbow flexion decreases.<br>Left elbow stays nearly straight. / Left elbow stays bent. / Left elbow stays deeply bent.<br>Left elbow flexion varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 21 | `left_knee_flex` | 左膝屈曲角，180° 减去髋–膝–踝内角 | 度 | Left knee flexion increases.<br>Left knee flexion decreases.<br>Left knee stays nearly straight. / Left knee stays bent. / Left knee stays deeply bent.<br>Left knee flexion varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 22 | `left_hand_head_distance` | 左腕到头的三维米制距离 | 米 | 仅数值 | 供 `left_hand_head_distance_norm` 的第二层显示米值。 |
| 23 | `left_hand_head_distance_norm` | 左腕到头的三维距离，以躯干长度归一化 | 躯干长度 | Left hand moves away from the head.<br>Left hand moves closer to the head.<br>Left hand stays near the head. | 趋势用米制端点，见 `left_hand_head_distance`。近距给米制范围（如有近距状态）。 |
| 24 | `left_hand_head_forward` | 头到左腕的偏移量投影到身体前轴，以躯干长度归一化 | 躯干长度 | 仅数值 | 保留时序。 |
| 25 | `left_hand_head_height` | 左腕相对头的有符号高度差，以躯干长度归一化 | 躯干长度 | 仅数值 | 保留时序。 |
| 26 | `left_hand_chest_distance` | 左腕到双肩中点的三维米制距离 | 米 | 仅数值 | 派生点测量，仅保留时序。 |
| 27 | `left_hand_chest_distance_norm` | 左腕到双肩中点的三维距离，以躯干长度归一化 | 躯干长度 | 仅数值 | 派生点测量，仅保留时序。 |
| 28 | `left_hand_chest_forward` | 双肩中点到左腕的偏移量投影到身体前轴，以躯干长度归一化 | 躯干长度 | 仅数值 | 派生点测量，仅保留时序。 |
| 29 | `left_hand_chest_height` | 左腕相对双肩中点的有符号高度差，以躯干长度归一化 | 躯干长度 | 仅数值 | 派生点测量，仅保留时序。 |
| 30 | `left_hand_midline` | 左腕到骨盆矢状面的有符号侧向距离，以肩宽归一化，向同侧外为正 | 肩宽 | 仅数值 | 保留时序。 |
| 31 | `left_wrist_opposite_elbow` | 左腕到对侧肘的三维距离，以躯干长度归一化 | 躯干长度 | 仅数值 | 专项验证候选，可用持续近距规则。 |
| 32 | `left_wrist_same_knee` | 左腕到同侧膝的三维距离，以躯干长度归一化 | 躯干长度 | 仅数值 | 专项验证候选，可用持续近距规则。 |
| 33 | `right_ankle_height` | 右踝相对首次有效踝高度的垂直位移 | 米 | 仅数值 | 保留时序。 |
| 34 | `right_ankle_pelvis_forward` | 骨盆到右踝的偏移量投影到身体前轴，以躯干长度归一化 | 躯干长度 | 仅数值 | 保留时序。 |
| 35 | `right_hand_speed` | 右腕相对骨盆、在随身体转动的坐标系中的速度大小 | 米/秒 | 仅数值 | 保留时序。 |
| 36 | `right_upper_arm_elevation` | 右肩至右肘向量相对重力方向的三维夹角 | 度 | Right upper-arm elevation increases.<br>Right upper-arm elevation decreases.<br>Right upper-arm elevation stays steady.<br>Right upper-arm elevation varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 37 | `right_arm_forward_inclination` | 右肩至右肘单位向量在躯干前轴上的投影角 | 度 | Right upper-arm forward inclination increases.<br>Right upper-arm forward inclination decreases.<br>Right upper-arm forward inclination stays steady.<br>Right upper-arm forward inclination varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 38 | `right_arm_outward_inclination` | 右肩至右肘单位向量在躯干同侧外向轴上的投影角 | 度 | Right upper-arm outward inclination increases.<br>Right upper-arm outward inclination decreases.<br>Right upper-arm outward inclination stays steady.<br>Right upper-arm outward inclination varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 39 | `right_thigh_forward_inclination` | 右髋至右膝单位向量在身体前轴上的投影角 | 度 | Right thigh forward inclination increases.<br>Right thigh forward inclination decreases.<br>Right thigh forward inclination stays steady.<br>Right thigh forward inclination varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 40 | `right_thigh_outward_inclination` | 右髋至右膝单位向量在身体同侧外向轴上的投影角 | 度 | Right thigh outward inclination increases.<br>Right thigh outward inclination decreases.<br>Right thigh outward inclination stays steady.<br>Right thigh outward inclination varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 41 | `right_elbow_flex` | 右肘屈曲角，180° 减去肩–肘–腕内角 | 度 | Right elbow flexion increases.<br>Right elbow flexion decreases.<br>Right elbow stays nearly straight. / Right elbow stays bent. / Right elbow stays deeply bent.<br>Right elbow flexion varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 42 | `right_knee_flex` | 右膝屈曲角，180° 减去髋–膝–踝内角 | 度 | Right knee flexion increases.<br>Right knee flexion decreases.<br>Right knee stays nearly straight. / Right knee stays bent. / Right knee stays deeply bent.<br>Right knee flexion varies cyclically. | 对应单通道的检测值，按事件状态显示。 |
| 43 | `right_hand_head_distance` | 右腕到头的三维米制距离 | 米 | 仅数值 | 供 `right_hand_head_distance_norm` 的第二层显示米值。 |
| 44 | `right_hand_head_distance_norm` | 右腕到头的三维距离，以躯干长度归一化 | 躯干长度 | Right hand moves away from the head.<br>Right hand moves closer to the head.<br>Right hand stays near the head. | 趋势用米制端点，见 `right_hand_head_distance`。近距给米制范围（如有近距状态）。 |
| 45 | `right_hand_head_forward` | 头到右腕的偏移量投影到身体前轴，以躯干长度归一化 | 躯干长度 | 仅数值 | 保留时序。 |
| 46 | `right_hand_head_height` | 右腕相对头的有符号高度差，以躯干长度归一化 | 躯干长度 | 仅数值 | 保留时序。 |
| 47 | `right_hand_chest_distance` | 右腕到双肩中点的三维米制距离 | 米 | 仅数值 | 派生点测量，仅保留时序。 |
| 48 | `right_hand_chest_distance_norm` | 右腕到双肩中点的三维距离，以躯干长度归一化 | 躯干长度 | 仅数值 | 派生点测量，仅保留时序。 |
| 49 | `right_hand_chest_forward` | 双肩中点到右腕的偏移量投影到身体前轴，以躯干长度归一化 | 躯干长度 | 仅数值 | 派生点测量，仅保留时序。 |
| 50 | `right_hand_chest_height` | 右腕相对双肩中点的有符号高度差，以躯干长度归一化 | 躯干长度 | 仅数值 | 派生点测量，仅保留时序。 |
| 51 | `right_hand_midline` | 右腕到骨盆矢状面的有符号侧向距离，以肩宽归一化，向同侧外为正 | 肩宽 | 仅数值 | 保留时序。 |
| 52 | `right_wrist_opposite_elbow` | 右腕到对侧肘的三维距离，以躯干长度归一化 | 躯干长度 | 仅数值 | 专项验证候选，可用持续近距规则。 |
| 53 | `right_wrist_same_knee` | 右腕到同侧膝的三维距离，以躯干长度归一化 | 躯干长度 | 仅数值 | 专项验证候选，可用持续近距规则。 |
| 54 | `hand_gap_m` | 左右腕之间的三维米制距离 | 米 | 仅数值 | 供 `hand_gap` 的第二层显示米值。 |
| 55 | `hand_gap` | 左右腕之间的三维距离，以肩宽归一化 | 肩宽 | Distance between the wrists increases.<br>Distance between the wrists decreases.<br>Hands stay close together. | 趋势用米制端点，见 `hand_gap_m`。近距给米制范围（如有近距状态）。 |
| 56 | `stance_width_m` | 双踝位移差在身体左右轴上的绝对投影，单位为米 | 米 | 仅数值 | 供 `stance_width` 的第二层显示米值。 |
| 57 | `stance_width` | 双踝位移差在身体左右轴上的绝对投影，以肩宽归一化 | 肩宽 | Stance widens.<br>Stance narrows. | 趋势用米制端点，见 `stance_width_m`。近距给米制范围（如有近距状态）。 |
| 58 | `ankle_fore_aft_order` | 左踝减右踝在身体前轴上的有符号投影，以躯干长度归一化 | 躯干长度 | Left ankle moves forward relative to the right ankle.<br>Left ankle moves backward relative to the right ankle.<br>Left ankle stays ahead of the right ankle.<br>Left ankle stays behind the right ankle. | 对应单通道的检测值，按事件状态显示。 |
| 59 | `elbow_gap` | 左右肘之间的三维距离，以肩宽归一化 | 肩宽 | Elbows move farther apart.<br>Elbows move closer together. | 对应单通道的检测值，按事件状态显示。 |
| 60 | `knee_gap` | 左右膝之间的三维距离，以肩宽归一化 | 肩宽 | 仅数值 | 与站距联用可检验独立贡献。 |

## 组合自然语言通道

组合规则复用现有列，每条组合句的区间是各支撑事件相交的部分。第二层分别列出相关距离在交集区间内的观测范围。

| 状态 ID | 第一层句式 | 依赖 |
| --- | --- | --- |
| `both_hands_head.increase` | Both hands move away from the head. | 左腕头距、右腕头距 |
| `both_hands_head.decrease` | Both hands move closer to the head. | 左腕头距、右腕头距 |
| `both_hands_head.near_hold` | Both hands stay near the head. | 左腕头距、右腕头距 |
| `hands_together_head.near_hold` | Both hands stay close together near the head. | 左腕头距、右腕头距、双腕间距 |

## 默认关系规则门槛

| 关系 | 变化门槛 | 保持状态 |
| --- | --- | --- |
| 腕到头 | 0.12 倍躯干长度 | 距离 ≤ 0.50 倍躯干长度进入，≤ 0.60 倍维持 |
| 双腕间距 | 0.22 倍肩宽 | 距离 ≤ 0.55 倍肩宽进入，≤ 0.70 倍维持 |
| 双踝横向站距 | 0.20 倍肩宽 | 默认只表达变宽和变窄 |
| 双踝前后错位 | 0.20 倍躯干长度 | 绝对前后差 ≥ 0.14 倍躯干长度进入，≥ 0.10 倍维持，至少 0.3 秒 |
| 双肘间距 | 0.24 倍肩宽 | 默认只表达相互靠近和分开 |

肘、膝角度保持采用三档文字。两者小于 15° 为近似伸直。膝达到 60°、肘达到 90° 为明显弯曲。中间档为弯曲。第二层记录代表角度。其他单部位保持可在第二层读取对应角度。动作标签和情绪标签由数据来源提供，与三层输入分开。

## 仅数值字段的可选语言表达

以下覆盖默认不独立成句的 33 列。候选词句用于说明可读语义。加入默认语言层之前，仍需核对触发条件与跨库分布。米制副本直接服务于已有句式。

| 关系或量 | 列数 | 可用句式或显示方式 |
| --- | ---: | --- |
| 骨盆速度、左右腕速度 | 3 | “骨盆移动加快”“右腕相对身体的移动减慢” |
| 左右踝高度 | 2 | “左踝相对起始高度升高” |
| 躯干整体倾斜 | 1 | “躯干保持接近水平” |
| 头相对躯干的前后和侧向偏移 | 2 | “头相对躯干向前偏移”“头相对躯干向右偏移” |
| 左右踝相对骨盆的前后偏移 | 2 | “左踝相对骨盆后移” |
| 左右腕相对头的前后和高低 | 4 | “右腕相对头部前移”“左腕相对头部升高” |
| 左右腕相对双肩中点的米制和归一化距离、前后与高低 | 8 | “右腕靠近双肩中点”“右腕相对双肩中点前移或升高”。两种距离单位可用于同一句 |
| 左右腕相对身体中线 | 2 | “左腕越过身体中线” |
| 左右腕到对侧肘或同侧膝 | 4 | “左腕保持在右肘附近”“右腕保持在右膝附近” |
| 双膝间距 | 1 | “双膝间距缩短” |
| 左右腕到头、双腕间距、横向站距的米制副本 | 4 | 第二层用米显示相应事件的幅度 |


## 正式 Base+CNN：十种子 staged-frozen 结果

数值按既有方法报告记录为 macro-F1 的均值 ± 标准差 / 最佳值。Base+CNN 为冻结分支的特征拼接，不是概率后融合。

| 数据集 | 骨架 | Base | Base+CNN |
|---|---|---|---|
| BERD | region-aware | 0.3898 ± 0.0122 / 0.4146 | 0.4764 ± 0.0127 / 0.4974 |
| BERD | stgcn-official | 0.4329 ± 0.0160 / 0.4512 | 0.4866 ± 0.0237 / 0.5163 |
| BERD | sstgcn-2s | 0.4444 ± 0.0161 / 0.4631 | 0.4834 ± 0.0122 / 0.4962 |
| KDAE | region-aware | 0.4311 ± 0.0227 / 0.4623 | 0.5435 ± 0.0223 / 0.5758 |
| KDAE | stgcn-official | 0.4141 ± 0.0498 / 0.5032 | 0.5072 ± 0.0374 / 0.5758 |
| KDAE | sstgcn-2s | 0.4809 ± 0.0311 / 0.5336 | 0.5436 ± 0.0177 / 0.5766 |

## 补充：片段概率后融合历史实验

以下为另一个已有协议，不与上述十种子特征拼接表合并计算。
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
python -m time_series_tabular_motion.baseline_clip_fusion compare /data0/haoxiang/icme/TSTM/evidence/baseline_fusion_predictions --out /data0/haoxiang/icme/TSTM/evidence/recomputed_fusion.json
```

[实验代码](code/time_series_tabular_motion/baseline_clip_fusion.py) · [复算指标](evidence/recomputed_fusion.json) · [两库逐段预测](evidence/baseline_fusion_predictions)

## 路径解释约定

本文中保留的 Windows 工作区或 out 相对标识是历史证据名称，不能作为外部运行依赖；复现文件必须从 /data0/haoxiang/icme/TSTM 下归档同名文件读取。不存在的历史产物不得默认为已迁移，须以 REPRODUCE 和归档清单核验。论文 URL 为来源引用，不是运行时数据依赖。
