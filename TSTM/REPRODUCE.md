# TSTM 手把手复现

所有输入与输出都位于 `/data0/haoxiang/icme/TSTM`。本次只归档并CPU复算历史概率后融合，未训练、未运行GPU验证。

## 1. 环境
转换：Python>=3.10、numpy>=1.24。CNN/融合还需PyTorch。归档CPU复算实际环境为Python3.13.5、numpy2.5.5、torch2.9.1+cu128；不等同历史训练锁定环境。另机创建环境后安装numpy与适配该机器的PyTorch。
```bash
export TSTM_ROOT=/data0/haoxiang/icme/TSTM
cd "$TSTM_ROOT/code"
python -m pip install -r time_series_tabular_motion/requirements.txt
```
## 2. 输入核验
原始数据在data/Dataset，源自服务器原始Dataset。部分原始文件采用同文件系统硬链接，应只读使用，修改时先复制；processed在data/processed。data_inventory.json包含路径、大小、计数及full_cnn_manifest全部路径核验；数据未完成全量SHA256扫描。data/base含历史search_manifest、search/cache与baseline_fusion；evidence/peak_fusion含历史搜索结果与snapshots。输入清单path相对data/Dataset，不需要修改清单路径。

## 3. 自动转换
已核实three_layer batch实际参数：input、--data-root、--out。out须是新目录。
```bash
python -m time_series_tabular_motion.three_layer batch "$TSTM_ROOT/evidence/full_cnn_manifest.json" --data-root "$TSTM_ROOT/data/Dataset" --out "$TSTM_ROOT/generated/three_layer"
```
输出每段layer1.txt、layer2.txt、layer3.json、events.json及总catalog/provenance。来源映射及解析细节见TECHNICAL_REPORT、代码METHOD/FIELDS。

## 4. 单独CNN训练（异机命令，本次未执行）
```bash
python -m time_series_tabular_motion.full_sequence_cnn "$TSTM_ROOT/evidence/full_cnn_manifest.json" --data-root "$TSTM_ROOT/data/Dataset" --out "$TSTM_ROOT/generated/full_sequence_cnn.json" --device cuda:0 --epochs 35 --batch-size 64
```
## 5. 历史概率融合搜索入口（异机命令，本次未执行）
code/port包含peak_fusion_search及其本地import依赖。正式 staged-frozen Base+CNN 的正确实现与输入要求见 [BASE_CNN](docs/BASE_CNN.md)。下面 peak 命令属于另一条历史概率融合搜索线，不能复现正式冻结特征头，也不能拿 test-peak 当 clean 结果。
```bash
python "$TSTM_ROOT/code/port/peak_fusion_search.py" --dataset berd --representation raw --base-dir "$TSTM_ROOT/data/base" --out-dir "$TSTM_ROOT/generated/peak_fusion" --device cuda:0 --epochs 60 --configs w48do --seeds 42
python "$TSTM_ROOT/code/port/peak_fusion_search.py" --dataset kdae --representation raw --base-dir "$TSTM_ROOT/data/base" --out-dir "$TSTM_ROOT/generated/peak_fusion" --device cuda:0 --epochs 60 --configs w48do --seeds 42
```
原始全搜索用--configs all --seeds all。representation支持raw/ordinal/win05/win10/stats/meanstd。以上从已归档数值cache重训CNN并与历史骨架预测对齐；不是从零重训骨架模型。

## 6. 历史概率后融合CPU复算
此为另一组历史实验，不能替代正式staged-frozen结果。
```bash
CUDA_VISIBLE_DEVICES= python -m time_series_tabular_motion.baseline_clip_fusion compare "$TSTM_ROOT/evidence/baseline_fusion_predictions" --out "$TSTM_ROOT/evidence/recomputed_fusion.json"
```
本次已成功执行。温度与混合权重仅在验证集选择；结果保存在evidence/recomputed_fusion.json和figures/base_cnn_fusion.svg。骨架从零训练额外依赖官方基线实现、processed及训练设置；相关实现和preprocess/models归档在data/baseline_project。
