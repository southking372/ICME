# Qwen3-4B / BERD experiment archive

[Technical report](report/BERD_Qwen3_4B_Technical_Report.md) · [PDF](report/BERD_Qwen3_4B_Technical_Report.pdf) · [Reproduction](reproduction/README.md) · [Server artifact locations](SERVER_DATA.md)

This archive contains two-stage sensor-language alignment/task adaptation, four-layer extraction and120 frozen three-branch fusion fits. Stage1/2 freeze Chronos and Qwen; no LoRA. Fusion updates projections and MLP only. VAL selects L27. Standalone stage2 TEST was deferred; the cancelled915-fit joint plan is not a completed experiment. The final report chapter alone discusses other models/window protocols.

## Layout

- source/: pinned training/extraction implementation from the shared archive.
- reproduction/: portable launcher; prepared data only, no raw preprocessing.
- environment/: version references and deployment audit; not a claim of new full GPU validation.
- report/:23-page report,12-group/120-fit CSVs, curves, source evidence and plotting scripts.
- paper_figures/: editable teaser and architecture figures.

## Running

Follow reproduction/README.md and report chapter8. Install your own Python3.12/CUDA environment on a training node; mount `/data0/haoxiang/icme` read-only. The canonical launcher is `$BASE/reproduction/reproduce.py`, with matching source/vendor under that shared root. The Git copy is an inspectable source archive; do not point this runner at the Git checkout as if it contained the omitted datasets/models. All training inputs are catalogued in SERVER_DATA.md.
