# TSTM · Time-Series Tabular Motion

Deterministic, traceable motion descriptions from 3D skeleton sequences, with three aligned representations: qualitative text, text with measurements, and 61-channel numerical time series on a 0.1-second grid.

![TSTM overview](figures/TSTM_teaser.png)

## Start here

| Resource | Contents |
| --- | --- |
| [Technical report](TECHNICAL_REPORT.md) | Origins, construction rules, adapters, code interpretation, and Base+CNN results |
| [Reproduction guide](REPRODUCE.md) | Conversion, standalone CNN, and historical probability fusion |
| [Formal Base+CNN protocol](docs/BASE_CNN.md) | Correct staged-frozen entry point and input requirements |
| [Source audit](SOURCE_AUDIT.md) | Paper/code attribution and evidence limits |
| [File checksums](MANIFEST.json) | SHA256 of the curated source and documentation snapshot |

## Repository layout

```text
code/time_series_tabular_motion/  # skeleton adapters, measurements, event rules, export, CNN
code/sensorllm_audit/             # formal frozen-feature Base+CNN implementation + dependencies
code/port/                       # historical probability-fusion search and reporting
docs/                            # protocol clarifications
evidence/                        # aggregate historical probability-fusion metrics
figures/                         # vector figures, teaser PDF/PNG, figure source
```

Install `requirements.txt` for conversion, or `requirements-experiments.txt` for CNN experiments. Run modules from `code/`. The optional figure generator requires Matplotlib. Python 3.10+ is required. Historical training versions are not fully locked; the report distinguishes recorded results from reproducibility checks.

All external inputs remain under **`/data0/haoxiang/icme/TSTM`**. This Git repository intentionally excludes datasets, participant-level manifests, predictions, checkpoints, frozen features, and caches. It is a source/documentation distribution, not a self-contained data release. Deploy its `code/` into the server archive without replacing existing `data/` or `evidence/`.

## Experiment boundaries

- **Formal Base+CNN:** freeze native skeleton and CNN features, train the two-branch head, select on validation, evaluate held-out test. See [protocol](docs/BASE_CNN.md).
- **Historical probability fusion:** calibrate and mix branch predictions. `baseline_clip_fusion compare` reproduces this separate experiment.
- **Peak search:** `code/port/peak_fusion_search.py` includes test-selected oracle diagnostics. Those diagnostics are not validation-selected headline results.

No new GPU training or validation was performed during repository preparation. The historical probability-fusion metrics were recomputed on CPU during archiving. Teaser poses and curves are schematic.

Original TSTM sources retain their existing attribution. Referenced upstream projects and datasets retain their own licenses; this snapshot does not grant new redistribution rights to them. No new project-wide license is asserted here.
