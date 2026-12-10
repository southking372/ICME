"""Compare solo-channel (34 single-body-part) time-series runs vs the full baseline.

Reads results_<ds>_raw-solo.jsonl against results_<ds>_raw.jsonl and prints per-model
clean / epoch-peek / test-peak plus single-branch statistics.
"""
import json
from pathlib import Path

import numpy as np

from peak_fusion_report import LABELS, MODELS, load_runs, summarize_unit

RESULTS = Path(__file__).resolve().parents[1] / "out/port/peak_fusion"


def single_stats(rows):
    return {
        "clean": max(r["single"]["val_best_f1"] for r in rows),
        "clean_test": max(r["single"]["test_at_val_best"] for r in rows
                           if r["single"]["val_best_f1"] == max(
                               x["single"]["val_best_f1"] for x in rows)),
        "peak": max(r["single"]["test_peak_f1"] for r in rows),
        "mean": float(np.mean([r["single"]["test_at_val_best"] for r in rows])),
        "sd": float(np.std([r["single"]["test_at_val_best"] for r in rows], ddof=1)),
    }


for ds in ("berd", "kdae"):
    solo = load_runs(RESULTS / f"results_{ds}_raw-solo.jsonl")
    full = load_runs(RESULTS / f"results_{ds}_raw.jsonl")
    if not solo:
        print(f"{ds}: no solo results yet")
        continue
    print(f"\n== {ds.upper()}  solo(34 单部位通道, 时序CNN) vs 全 61 通道 (raw, 16 seeds) ==")
    print("单分支 test 宏F1: solo clean {:.2f} / 均值 {:.2f}±{:.2f} / peak {:.2f}   "
          "full clean {:.2f} / 均值 {:.2f}±{:.2f} / peak {:.2f}".format(
              100 * single_stats(solo)["clean_test"], 100 * single_stats(solo)["mean"],
              100 * single_stats(solo)["sd"], 100 * single_stats(solo)["peak"],
              100 * single_stats(full)["clean_test"], 100 * single_stats(full)["mean"],
              100 * single_stats(full)["sd"], 100 * single_stats(full)["peak"]))
    print("| 骨架 | solo clean | full clean | solo epoch-peek | full epoch-peek | solo test-peak | full test-peak | solo 极端 | full 极端 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for model in MODELS:
        s, f = summarize_unit(solo, model), summarize_unit(full, model)
        print(f"| {LABELS[model]} | {100*s['clean']:.2f} | {100*f['clean']:.2f} | "
              f"{100*s['clean_test_peak']:.2f} | {100*f['clean_test_peak']:.2f} | "
              f"**{100*s['peak']:.2f}** | {100*f['peak']:.2f} | "
              f"{100*s['peak_extreme']:.2f} | {100*f['peak_extreme']:.2f} |")
    info = solo[0]
    print(f"solo runs: {len(solo)} (configs "
          f"{sorted({r['config'] for r in solo})}, epochs {info['epochs']}, "
          f"input_dim {info.get('input_dim')})")
