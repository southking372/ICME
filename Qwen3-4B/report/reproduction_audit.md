> 状态说明：这是部署前的复现审计准备记录，保留了当时待办。最终可执行说明以本报告第8章和 reproduction/README.md 为准，实际部署/权限/完整性验收见共享 environment/。用户最终明确不需要新的GPU验证；此记录中关于新增GPU验证的待办已撤销。5090仅用作共享仓库，训练在其他节点执行。

> 最终范围更新（用户后续明确）：5090仅作共享仓库；不要求也不执行新GPU验证。以下原始审计中的“需要5090 GPU smoke”等建议已被此范围取代。最终交付按历史H100证据、静态检查与文件/路径迁移检查说明边界。复现者在自己的GPU节点以sshfs/NFS只读挂载共享输入到`/data0/haoxiang/icme`，自行创建Python3.12环境；共享服务器的Python3.13 venv不作为可移植环境。详细最终操作见`reproduction/README.md`。

# Qwen3-4B 复现与可移植性审计

范围：只读检查本地代码、脚本和归档记录；未连接服务器，未查看凭据。以下是需要主代理落实和验证的复现契约，不是共享目录已经配置成功的声明。

## 共享目录输入清单

所有输入应从 `BASE=/data0/haoxiang/icme` 读取。建议使用以下布局；输出写各复现者自己的可写目录（例如 `$HOME/qwen3_4b_reproduction`），避免相互覆盖共享输入。

| 共享目录相对路径 | 内容 / 来源 | 用途 |
|---|---|---|
| `data/berd_bundle/metadata.json`、`clips.json`、`clips/*.npz` | HPC `tstm_formal_20261128/bundle`，保持原件全部记录与顺序；BERD由运行时按dataset过滤 | stage1/2原始已处理61通道10Hz输入、被试划分、数据签名；不需要再次处理原始数据 |
| `data/qa_cache_200k/{manifest.json,qatrain.jsonl,qaval.jsonl,audit.json,samples.json}` | HPC `berd_qwen3_4b_stage1_mixed300k_20261204/qa_cache_200k` | 固定100k analysis+100k summary训练，验证各3000；不重新生成或采样QA |
| `models/Qwen3-4B/` | 官方revision `1cfa9a7208912126459214e8b04321603b3df60c`；保留全部权重分片、index、config、tokenizer、generation config及download/verification manifest | 新stage1/2与提取 |
| `models/chronos-t5-large-tstm/` | 定制兼容目录；应保留原config及模型，不以stock Chronos的另一tokenizer替换 | 冻结时序编码器 |
| `checkpoints/stage1/original/` | job993686 `adapter.pt,last.pt,recipe.json,results.json`，epoch8 | 快速复现stage2 /审计 |
| `checkpoints/stage2/original/` | job1002732 `adapter.pt,last.pt,recipe.json,results.json`，最佳epoch9、最终epoch10 | 快速复现特征 |
| `features/frozen_branches/berd_native_bone_{region-aware,stgcn-official,sstgcn-2s}_s{42..51}.npz` | 旧frozen10实验的30个骨架冻结特征；每个种子独立分支在VAL选轮后提取 | 融合头输入，不重新训练骨架 |
| `features/frozen_branches/berd_cnn_w48do_s{42..51}.npz` | 旧frozen10的10个CNN胜者冻结特征 | 融合头输入；CNN选择原本用双库VAL，不得声称是本次BERD-only选择 |
| `data/fusion_identity/berd.npz` | `frozen10_20261130/experiment_lp.json`里的BERD cache条目；含严格顺序、labels、clip_ids等 | 对齐骨架、CNN和新Qwen，不允许仅按行数拼接 |
| `manifests/frozen_branch_manifest.json` | 旧experiment_lp中40个BERD feature entries及BERD cache entry，保留原hash和重定位映射 | 逐文件固定输入、选择配置w48do |
| `features/qwen4b/layers.npz`、`layers.json` | 全量提取作业1008443的产物；四层24/27/32/36 | 仅融合头复现的最快入口 |
| `features/qwen4b/L{24,27,32,36}_cache.npz` | 四层对应TRAIN拟合标准化后的clip特征 | 直接运行120 fits；可以仅保留qwen_mean、labels、clip_ids，避免重复存储完整骨架张量 |
| `source/` | 正式job源码快照优先：stage1、stage2、四层extract工具、冻结融合头工具和`experiments/layerprobe4_20261130/{head3.py,configs.py}` | 锁定实现；不能仅提供当前工作区不固定版本 |
| `environment/` | 实测环境freeze、Python/torch/CUDA/GPU信息、requirements.lock、安装包缓存或安装指引 | 重建训练环境 |
| `results/reference/` | stage1/2结果、120个融合fit result/trajectory、summary、原始日志与hash清单 | 验收，不用于参数选择 |

Chronos参考下载记录：revision `0e46c9c7e2e9f74b53db0617fdfcfe42a413e54a`，权重SHA256 `dad1e592a5ba771788d47fd3868f174eeb07e7ca0c4d6dc5ab77674952f452e1`，2,835,915,592 bytes。以实际迁移后的文件校验为准，不能仅复制这一字符串作为验证证明。

## 已确认的软件信息与缺口

本地`HPC_TEST.md`记载Python环境为PyTorch 2.9.1+cu128、Transformers 5.14.0，附加chronos-forecasting 2.3.2、pandas 2.3.2。运行trace显示Python3.12。它是历史环境证据，不足以证明最终两个job时所有依赖从未改变，主代理需从实际HPC/5090环境获取`pip freeze`及`importlib.metadata.version`并记录。

`requirements.txt`仅给宽范围，不能作为精确lock：numpy>=1.24,<3，torch>=2.4,<3，transformers>=4.45.1,<6，chronos-forecasting>=2,<3，accelerate>=1.1,<2，safetensors>=0.4，sentencepiece>=0.2。融合/标准化另需scikit-learn、scipy、threadpoolctl；Chronos/相关模块可能还依赖einops、huggingface-hub、tokenizers等，均应以实际freeze为准。

HPC的`module load anaconda3 cuda/12.8`不能照搬到5090。5090必须使用支持Blackwell sm_120的PyTorch/CUDA构建；可用既有5090已验证环境作为基准，但报告必须记录实际torch/CUDA/driver版本及GPU smoke。无需LoRA、PEFT、bitsandbytes。训练使用bf16、SDPA。

## 必须修复的可移植性问题

1. `tools/fourlayer_fullfit_pipeline.py`硬编码HPC BASE、stage2路径、旧joint cache路径。复制到新服务器不能直接运行。
2. `tools/berd_frozen_layer_probe.py`硬编码HPC BASE和旧experiment_lp路径；需要CLI配置共享root、冻结分支manifest、四层cache路径；不能以全局文本替换冒充可复现版本。
3. stage2的`train.py:235–243`会严格比较alignment checkpoint recipe中的`llm`、`chronos`等字符串。旧checkpoint包含HPC绝对路径，直接在5090给新路径会报mismatch。`extract`又直接读取checkpoint内`recipe['data']`。应提供显式重定位工具：保留原始.pt和SHA；验证新旧资源内容hash一致后，只改recipe的data/llm/chronos/alignment/output/cache位置字段，写入单独relocated副本；适配器张量必须逐项相等、保存mapping及原SHA。新副本SHA需重新记录，不能继续声称与原.pt字节相等。
4. QA manifest的source_hashes/数据签名不能为迁移而重写；这些是内容验证，不应因路径变化而改变。
5. `extract_stage2_features.py` stock入口同时要求原VAL与TEST指标，最终stage2使用`--defer-test`使`expected['test']`为None，此入口会在测试复现检查处错误。正确基线是自定义四层提取器：全VAL重现gate、各split第一batch直接forward与最终层线性头一致性；TEST可提特征但不能用缺失指标当原结果。
6. 只要没有必要，不运行`fourlayer_fullfit_pipeline.py derive`的旧915-fit联合训练分支；本次最终协议只训练120个融合头。需提供专用干净extract+derive+probe入口，防止误提交昂贵联合训练。
7. head3只检查冻结特征行数，本次新Qwen与cache ID/label对齐在prepare阶段完成；应把该对齐审计和源hash保留在最终manifest，避免用户跳过prepare直接用错缓存。
8. CPU affinity、Linux taskset在Windows不可用；复现目标是5090 Linux。HPC sbatch账号、分区及GPU/CPU限制不属于5090运行方式。

## 精确训练命令契约（不含数据处理）

以下默认源码重定位工具已提供且输入清单已校验。所有数据/模型读取共享目录，输出为个人目录；每一步先运行不计为正式结果的smoke。

```bash
export BASE=/data0/haoxiang/icme
export RUN=$HOME/qwen3_4b_reproduction
export PYTHONPATH=$BASE/source
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p "$RUN"
```

Stage1：正式训练必须完整复用固定cache，不带limit-clips/max-steps。两个任务等权的验证token CE选轮。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m sensorllm_audit.tstm.train \
 --mode align --dataset berd --data "$BASE/inputs/bundle" \
 --llm "$BASE/models/Qwen3-4B" --llm-kind auto \
 --chronos "$BASE/models/chronos-t5-large-tstm" \
 --alignment-qa-cache "$BASE/data/qa_cache_200k" --qa-types both \
 --align-val-metric task_macro_loss --align-sensor-check 64 \
 --epochs 8 --early-stop-patience 3 --batch-size 8 --grad-accum 4 \
 --no-checkpointing --lr .002 --weight-decay 0 --warmup-ratio .03 \
 --max-grad-norm 1 --max-length 4096 --shuffle-buffer 200000 --seed 42 \
 --defer-test --output "$RUN/stage1"
```

Stage2：50点×61通道整段，一段一个输入。Qwen、Chronos、边界冻结；projector与分类头训练。

```bash
CUDA_VISIBLE_DEVICES=0 python -u -m sensorllm_audit.tstm.train \
 --mode classify --dataset berd --data "$BASE/inputs/bundle" \
 --alignment "$RUN/stage1/adapter.pt" \
 --llm "$BASE/models/Qwen3-4B" --llm-kind auto \
 --chronos "$BASE/models/chronos-t5-large-tstm" \
 --window-points 50 --stride 50 --max-length 8192 \
 --batch-size 8 --grad-accum 4 --checkpointing \
 --epochs 10 --early-stop-patience 3 --shuffle-buffer 3080 \
 --lr .002 --weight-decay 0 --warmup-ratio .03 --max-grad-norm 1 \
 --seed 42 --defer-test --output "$RUN/stage2"
```

提取：加载stage2最佳`adapter.pt`；decoder hidden_states[24,27,32,36]，排除embedding索引0；保存最后有效token的2560维float32向量。全量5320 clips每clip仅一行；提取batch2是实际4B记录，报告其他batch为迁移后实测，不得混同历史耗时。每层按TRAIN拟合window StandardScaler后（此处一窗一clip）再按TRAIN拟合clip StandardScaler，与旧协议一致。全VAL最终层线性头应重现0.45193750859866716 macro-F1与0.45714285714285713 accuracy；跨设备bf16可能有微小数值差异，若差异改变argmax，记录而非静默改阈值。

融合：复用40份冻结骨架/CNN特征；每层3骨架×10种子42–51，合计120 fits；60 epochs，batch32，AdamW lr .001/wd .01，grad clip1，bf16。projection128、fusion hidden256、LN/GELU/dropout .5；只训练投影与头。每fit按VAL选epoch。选层仅用42–44三个种子、三骨架等权VAL均值；测试表使用每组10种子的VAL-selected TEST mean/std（ddof=1）/max。不是TEST-peak选择。

最终复现脚本必须支持以上路径变量和双GPU可选worker分配。历史采用单H100+12workers；双5090采用每卡6workers能保持每fit配方，但改变硬件/执行顺序，不承诺浮点逐位复现。先实测显存；不得自动降低batch而不记录。

## 访问权限验收（主代理应执行）

共享输入目录应可读、目录可遍历，但不应开放所有用户写入。可用`chmod -R a+rX /data0/haoxiang/icme`；父目录`/data0`与`/data0/haoxiang`需允许traverse。对父目录优先只增加`o+x`而非公开列目录；必要时使用ACL。不要把凭据、SSH私钥、环境token或含密码的旧操作脚本放入共享目录。

验收应包括`namei -l /data0/haoxiang/icme/...`、`getfacl`（如使用ACL）、共享目录权限清单，以及普通其他用户身份实际读某个model/config、QA、特征文件的测试；若没有另一个账号，明确只能验证mode/ACL，不能声称完成跨账号实测。复现者应能自行创建venv并读取wheelhouse，而不是被迫使用只有haoxiang能读取的私有env。

## 报告中不能声称已复现的内容

本次只检查本地材料。尚未证明5090共享目录数据完整、权限可跨用户读取、重定位脚本已实施、准确环境lock已导出、5090真实GPU流程已通过、第三方从零复现已完成。这些要主代理以服务器证据补齐。
