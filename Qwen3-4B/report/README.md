# Qwen3-4B BERD 最终技术归档

主报告：[HTML](BERD_Qwen3_4B_Technical_Report.html) · [PDF](BERD_Qwen3_4B_Technical_Report.pdf) · [Markdown](BERD_Qwen3_4B_Technical_Report.md)。

正文仅报告Qwen3-4B，其他模型与窗口比较仅在最后一章。

- `super_results_table.csv`：12组主结果；`all_120_fits.csv`：全部120次完整融合头拟合。
- `figures/`：6组正文训练/验证/融合图，以及1组仅最后章使用的跨方案图，均PNG+SVG。
- `evidence/`：绘图需要的原始JSON，附源路径与SHA，脚本可独立重建。
- `scripts/build_report.py`、`scripts/build_figures.py`：重建正文与图表。
- `reproduction/`：训练者在自己的GPU节点执行的完整复现入口与说明。
- 三份审计覆盖方法对应、逐次结果和复现路径；最终环境、权限及完整性记录见共享仓库environment。

共享仓库在5090×2服务器 **`/data0/haoxiang/icme`**。该服务器用于存放完整数据输入、模型、源码、checkpoint、特征和结果，不要求在那里训练。训练节点只读挂载同一路径，创建独立环境，输出写入自己的目录。报告第8章有逐步操作；不包括原始数据处理。

正式结果边界：两阶段各一次上游seed42；120次融合头为3骨架×4层×10配对种子、每次60轮；独立Stage2 TEST未评估，撤销的915次全joint计划不是完成结果。主层由VAL选为L27。

## 本地重建报告

```bash
python -m pip install -r report_requirements.txt
python scripts/build_figures.py
python scripts/build_report.py
```

HTML可在支持中文字体的浏览器中打印为PDF。`pdf_qa.json`固定已检查的PDF版本及SHA；生成新的PDF后需重新检查。训练环境与报告绘图环境分开记录。
