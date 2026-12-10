"""Fair (equal-budget) 2x3 channel-decomposition matrix.

Rows: solo(34) / pair(27) / full(61) channels. Columns: raw time-series CNN and
meanstd MLP. Every cell uses the same budget: two configs x 16 seeds x 60 epochs;
the full-channel baselines are filtered to the same two configs from the larger
searches. Prints clean / epoch-peek / test-peak / extreme per skeleton model.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from peak_fusion_report import LABELS, MODELS, load_runs, summarize_unit

RESULTS = Path(__file__).resolve().parents[1] / "out/port/peak_fusion"
RAW_CONFIGS = ("w48", "w48do")
MEANSTD_CONFIGS = ("mlp_128_64_do03", "mlp_64_32")


def cell(rows):
    if not rows:
        return None
    out = {m: summarize_unit(rows, m) for m in MODELS}
    best_val = max(r["single"]["val_best_f1"] for r in rows)
    out["single"] = {
        "clean": max(r["single"]["test_at_val_best"] for r in rows
                     if r["single"]["val_best_f1"] == best_val),
        "peak": max(r["single"]["test_peak_f1"] for r in rows),
        "mean": float(np.mean([r["single"]["test_at_val_best"] for r in rows])),
        "sd": float(np.std([r["single"]["test_at_val_best"] for r in rows], ddof=1)),
        "n": len(rows),
    }
    return out


def load(ds, rep, tag, configs):
    rows = load_runs(RESULTS / f"results_{ds}_{rep}-{tag}.jsonl") if tag else \
        load_runs(RESULTS / f"results_{ds}_{rep}.jsonl")
    if tag is None:
        rows = [r for r in rows if r["config"] in configs]
    else:
        rows = [r for r in rows if r["config"] in configs]
    return rows


for ds in ("berd", "kdae"):
    print(f"\n===== {ds.upper()} 公平通道分解（每格 = 同 2 配置 × 16 seed × 60 epoch）=====")
    for rep, configs in (("raw", RAW_CONFIGS), ("meanstd", MEANSTD_CONFIGS)):
        cells = {
            "solo(34)": cell(load(ds, rep, "solo", configs)),
            "pair(27)": cell(load(ds, rep, "pair", configs)),
            "full(61)": cell(load(ds, rep, None, configs)),
        }
        print(f"\n--- 表示: {rep} ---")
        print("单分支 test 宏F1: " + "  ".join(
            f"{k} clean {100*v['single']['clean']:.2f}/mean {100*v['single']['mean']:.2f}"
            f"±{100*v['single']['sd']:.2f}/peak {100*v['single']['peak']:.2f} (n={v['single']['n']})"
            for k, v in cells.items() if v))
        print("| 骨架 | solo clean | pair clean | full clean | solo test-peak | pair test-peak | full test-peak | solo 极端 | pair 极端 | full 极端 |")
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in MODELS:
            row = [LABELS[m]]
            for key in ("clean",):
                row += [f"{100*cells[k][m][key]:.2f}" if cells[k] else "—"
                        for k in ("solo(34)", "pair(27)", "full(61)")]
            for key in ("peak", "peak_extreme"):
                row += [f"**{100*cells[k][m][key]:.2f}**" if key == "peak" and cells[k]
                        else (f"{100*cells[k][m][key]:.2f}" if cells[k] else "—")
                        for k in ("solo(34)", "pair(27)", "full(61)")]
            print("| " + " | ".join(row) + " |")
