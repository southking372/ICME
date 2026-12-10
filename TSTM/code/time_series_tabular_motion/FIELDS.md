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
