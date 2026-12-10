# TSTM 来源核对（2026-12-06）

本次仅核对文献和本地静态源码，未运行 GPU。

| 来源 | 一手证据 | 对应与边界 |
|---|---|---|
| SMD | [arXiv:2604.21668v2](https://arxiv.org/abs/2604.21668v2)，2026-05-27 修订；标题及 Zhang/Liu/Ploetz/Xiao 作者信息已在线核对 | 规则式骨架到关节角、部位运动与全局轨迹文字。TSTM 的逐通道变化、保持、周期及数值描述属于借鉴与重新实现，不能声称原论文定义了本项目全部阈值、61 通道或三层格式。当前证据支持称预印本。 |
| PoseScript | [官方仓库](https://github.com/naver/posescript)，页面确认 ECCV 2022；[几何规则源码](https://github.com/naver/posescript/blob/posescript/src/text2pose/posescript/captioning_data.py) | 静态姿态测量及有限谓词；TSTM 的共享18关节、人体尺度、距离门槛属于适配，不能把静态方法称为时序分段来源。 |
| MotionScript | [arXiv:2312.12634v5](https://arxiv.org/abs/2312.12634v5)，2025-10-16 修订；标题作者已在线核对 | 无需训练数据的细粒度结构化动作描述是相关依据。时间区间、关系合并的具体对应应结合论文正文与本地 `combine()` 解释，不把项目自身组合阈值说成逐字复刻。仅凭摘要不能验证每条规则。 |
| GAP | [CVF ICCV 2023 论文入口](https://openaccess.thecvf.com/content/ICCV2023/html/Xiang_Generative_Action_Description_Prompts_for_Skeleton-Based_Action_Recognition_ICCV_2023_paper.html) | 本地 METHOD.md 将其列作按部位组织描述的动机；本次网页工具打开失败。源码来源标记未见 GAP，不应称直接采用其生成程序。 |

## 本地事实核对与报告风险

- `time_series_tabular_motion/convert.py:36` 的 `Field.source` 按 geometric 条件返回 PoseScript/MotionScript，否则返回 SMD。这是项目维护的归因元数据，不是证明每个公式与原文相同的独立证据。
- `convert.py:550` 的组合事件将 MotionScript 加入来源集合；报告应说明这是思想对应，不代表运行了官方 MotionScript 库。
- `docs/TSTM_INTRO.md` 中“同一人的片段绝不跨集合”及“完整实验覆盖 BERD/KDAE”必须由实际 split 清单、subject 交集和结果文件支撑，不能仅凭介绍文案。
- 当前 METHOD.md 的“运行依赖只有 NumPy”只适用于该转换目录；Base+CNN 训练、绘图及归档程序应独立列出依赖。
- 三层格式通过 84/42 段、10640 事件的既有验证属于历史记录；没有对应日志和清单时应标记历史文档记载，而非此次重新验证。
- 核心区分：SMD 是主要设计启发；PoseScript/MotionScript 提供几何谓词和时序关系思路；GAP 是概念参照。未核对官方代码 commit 和许可证前，不写“直接复用全部开源代码”或给出许可证结论。

## 引文写作建议

引用固定版本，保留在线访问日期。以“借鉴、适配、项目新增”三列说明原文与实现对应。0.1秒槽、61通道、共享18关节、三档肘膝弯曲、双手组合状态及三层输出均需指向本项目源码，不应由外部论文背书。正式报告仍应增加原文节号与本地函数逐行表；本附件不宣称已逐公式检查论文全文。
