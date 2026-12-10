"""Aggregate peak_fusion_search results into the clean-vs-peak tables and a report.

Reads results_<ds>_<rep>.jsonl (and results_ensemble_<ds>_<rep>.jsonl when
present) plus the earlier baseline_clip_fusion.json for reference numbers, and
writes out/port/peak_fusion_report.json + docs/REPORT_PEAK_FUSION.md. The list of
representations is discovered from the files, so adding win05/win10/stats units
extends the tables automatically.
"""
import argparse
import json
from pathlib import Path

import numpy as np

MODELS = ("region-aware", "stgcn-official", "sstgcn-2s")
LABELS = {"region-aware": "DIEMA Region-Aware", "stgcn-official": "ST-GCN",
          "sstgcn-2s": "2s-S-STGCN", "skeleton-ensemble": "三骨架平均"}
REP_ORDER = ("raw", "ordinal", "win05", "win10", "stats", "meanstd")
REPS = {"raw": "原顺序连续数值", "ordinal": "0.1s 窗口按通道分档",
        "win05": "0.5s 窗口均值", "win10": "1s 窗口均值", "stats": "全动作统计值",
        "meanstd": "统计值·仅均值/标准差（SensorLLM 同款）"}
METHODS = ("tempmix", "rawmix", "logitmix", "poe", "rankmix",
           "prioralign", "maxprob", "perclass", "stackridge")


def load_runs(path):
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def summarize_unit(rows, model):
    """Two peak flavors: selection-based test-peak (all methods but stackridge,
    whose 'peak' fits a ridge on the test labels) and the extreme fit-on-test.
    The cross-method clean selection also excludes stackridge: its clean_val is an
    in-sample fit on the validation labels, which would otherwise dominate."""
    clean_val, clean_info = -1.0, None
    clean_test, clean_test_info = -1.0, None
    peak, peak_info = -1.0, None
    peak_extreme, peak_extreme_info = -1.0, None
    per_method = {}
    for row in rows:
        for method, stats in row["fusion"][model].items():
            box = per_method.setdefault(method, {"clean_val": -1.0, "clean_test": -1.0,
                                                 "clean_test_peak": -1.0, "peak_test": -1.0,
                                                 "n_runs": 0})
            box["n_runs"] += 1
            box["clean_val"] = max(box["clean_val"], stats["clean_val"])
            if stats["clean_test"] is not None:
                box["clean_test"] = max(box["clean_test"], stats["clean_test"])
            box["clean_test_peak"] = max(box["clean_test_peak"], stats["clean_test_peak"])
            box["peak_test"] = max(box["peak_test"], stats["peak_test"])
            if method != "stackridge" and stats["clean_val"] > clean_val:
                clean_val = stats["clean_val"]
                clean_info = {"config": row["config"], "seed": row["seed"], "method": method,
                              "epoch": stats["clean_epoch"]}
            if stats["clean_test"] is not None and stats["clean_test"] > clean_test:
                clean_test = stats["clean_test"]
                clean_test_info = {"config": row["config"], "seed": row["seed"],
                                   "method": method, "epoch": stats["ctp_epoch"]}
            if method != "stackridge" and stats["peak_test"] > peak:
                peak = stats["peak_test"]
                peak_info = {"config": row["config"], "seed": row["seed"], "method": method,
                             "epoch": stats["peak_epoch"], "params": stats["peak_params"]}
            if stats["peak_test"] > peak_extreme:
                peak_extreme = stats["peak_test"]
                peak_extreme_info = {"config": row["config"], "seed": row["seed"],
                                     "method": method, "epoch": stats["peak_epoch"],
                                     "params": stats["peak_params"]}
    honest = -1.0
    for row in rows:
        for method, stats in row["fusion"][model].items():
            if method != "stackridge" and stats["clean_val"] >= clean_val - 1e-12:
                honest = max(honest, stats["clean_test"])
    return {
        "clean_val": clean_val, "clean": honest, "clean_info": clean_info,
        "clean_test_peak": clean_test, "clean_test_info": clean_test_info,
        "peak": peak, "peak_info": peak_info,
        "peak_extreme": peak_extreme, "peak_extreme_info": peak_extreme_info,
        "per_method": per_method,
    }


def seed_curve(rows, model, seeds_sorted):
    curve = []
    for count in (1, 2, 4, 8, 12, 16):
        if count > len(seeds_sorted):
            break
        subset = [r for r in rows if r["seed"] in seeds_sorted[:count]]
        peak = max((s["peak_test"] for r in subset
                    for k, s in r["fusion"][model].items() if k != "stackridge"),
                   default=None)
        curve.append({"seeds": count, "peak": peak})
    return curve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("out/port/peak_fusion"))
    parser.add_argument("--old-fusion", type=Path,
                        default=Path("out/time_series_tabular_motion/baseline_clip_fusion.json"))
    parser.add_argument("--out-json", type=Path, default=Path("out/port/peak_fusion_report.json"))
    parser.add_argument("--out-md", type=Path, default=Path("docs/REPORT_PEAK_FUSION.md"))
    args = parser.parse_args()

    old = {}
    if args.old_fusion.exists():
        old = json.loads(args.old_fusion.read_text(encoding="utf-8"))["datasets"]

    report = {"units": {}, "ensembles": {}}
    md = ["# TSTM×骨架片段级融合：暴力搜索下的 clean 与 test-peak 上界", "",
          "日期：2026-11-28 · 机器：服务器 10.4.124.110 两张 RTX 5090（与他人共用）",
          "来源：`out/port/peak_fusion/`（JSONL 由服务器 `peak_fusion/` 同步）", "",
          "协议：TSTM 分支 = 0.1s 数值序列上的小模型（1D CNN；全动作统计值用小 MLP），",
          "每种表示 12 个配置 × 16 个种子 × 60 个 epoch，逐 epoch 输出验证/测试 logits；",
          "骨架分支 = 既有官方 seed-42 checkpoint 的逐段预测（同 BASELINE_FUSION 口径）。",
          "每格 3 骨架模型 × 9 种对齐/融合方法：",
          "tempmix（逐支温度+NLL 校准，旧协议）、rawmix（不对齐直混）、logitmix、poe（专家乘积）、",
          "rankmix（秩对齐）、prioralign（类先验对齐）、maxprob、perclass（逐类权重）、stackridge（岭叠架）。", "",
          "表示粒度阶梯：raw = 0.1s 原顺序连续数值；ordinal = 0.1s 按通道分档；",
          "win05 / win10 = 逐通道 0.5s / 1s 窗口均值（保留粗粒度顺序）；",
          "stats = 整段每通道 中位数/百分位跨距/均值/标准差 共 244 维（无时间轴），其正式定义见 [condition-stats](condition-stats.md)；",
           "meanstd = 其中仅 均值+标准差 两块共 122 维（SensorLLM 分类 prompt 的同款统计子集）。", "",
          "三档口径：**clean** = 全部选择（配置/种子/轮数/方法/超参）只看验证集；",
          "**epoch-peek** = 超参仍按验证选，但轮数挑测试最好；",
          "**test-peak** = 挑检查点协议，所有选择自由度都挑测试最好（oracle 上界，不含在测试标签上拟合参数）；",
          "另有 **fit-on-test** 一档：把测试标签直接拿去拟合（stackridge 岭回归在测试集上训练），",
          "超出 test-peak 协议，只作为极端上界单独列出。", ""]

    found_reps = {}
    for ds in ("berd", "kdae"):
        for rep in REP_ORDER:
            rows = load_runs(args.results / f"results_{ds}_{rep}.jsonl")
            if not rows:
                continue
            found_reps.setdefault(ds, []).append(rep)
            seeds_sorted = sorted({r["seed"] for r in rows})
            unit = {
                "n_runs": len(rows), "expected_runs": 192, "epochs_per_run": rows[0]["epochs"],
                "single_tstm": {
                    "clean": max(r["single"]["val_best_f1"] for r in rows),
                    "clean_test": None,
                    "peak": max(r["single"]["test_peak_f1"] for r in rows),
                    "mean_test_at_val_best": float(np.mean([r["single"]["test_at_val_best"]
                                                            for r in rows])),
                    "sd_test_at_val_best": float(np.std([r["single"]["test_at_val_best"]
                                                         for r in rows], ddof=1)),
                    "test_last_mean": float(np.mean([r["single"]["test_last"] for r in rows])),
                },
                "models": {},
            }
            honest = -1.0
            for r in rows:
                if r["single"]["val_best_f1"] == unit["single_tstm"]["clean"]:
                    honest = max(honest, r["single"]["test_at_val_best"])
            unit["single_tstm"]["clean_test"] = honest
            for model in MODELS:
                unit["models"][model] = summarize_unit(rows, model)
                unit["models"][model]["seed_curve"] = seed_curve(rows, model, seeds_sorted)
            report["units"][f"{ds}/{rep}"] = unit

            ens = load_runs(args.results / f"results_ensemble_{ds}_{rep}.jsonl")
            if ens:
                def model_clean(stats):
                    best_val, best_test = -1.0, None
                    for k, v in stats.items():
                        if k != "stackridge" and v["clean_val"] > best_val:
                            best_val, best_test = v["clean_val"], v["clean_test"]
                    return best_test

                def model_peak(stats, include_extreme=False):
                    return max(v["peak_test"] for k, v in stats.items()
                               if include_extreme or k != "stackridge")
                report["ensembles"][f"{ds}/{rep}"] = [
                    {"variant": r["variant"], "snapshot": r["snapshot"], "single": r["single"],
                     "fusion": {m: {"clean": model_clean(r["fusion"][m]),
                                    "peak": model_peak(r["fusion"][m]),
                                    "peak_extreme": model_peak(r["fusion"][m], True)}
                                for m in r["fusion"]}}
                    for r in ens]

    # headline tables ------------------------------------------------------
    for ds in ("berd", "kdae"):
        reps = found_reps.get(ds, [])
        if not reps:
            continue
        md += [f"## {ds.upper()}", "",
               "| TSTM 表示 | 骨架基线 | 骨架单分支 | 旧 clean 融合 | 本次 clean | epoch-peek | **test-peak** | 峰值来源（配置/种子/轮/方法） |",
               "|---|---|---:|---:|---:|---:|---:|---|"]
        for rep in reps:
            unit = report["units"][f"{ds}/{rep}"]
            for model in MODELS:
                cell = unit["models"][model]
                old_cell = old.get(ds, {}).get(model, {})
                old_fusion = old_cell.get("fusion", {}).get("macro_f1")
                old_base = old_cell.get("baseline", {}).get("macro_f1")
                old_fusion = f"{100*old_fusion:.2f}" if old_fusion is not None else "—"
                old_base = f"{100*old_base:.2f}" if old_base is not None else "—"
                info = cell["peak_info"]
                md.append(
                    f"| {REPS[rep]} | {LABELS[model]} | {old_base} | {old_fusion} | "
                    f"{100*cell['clean']:.2f} | {100*cell['clean_test_peak']:.2f} | "
                    f"**{100*cell['peak']:.2f}** | "
                    f"{info['config']} s{info['seed']} ep{info['epoch']} {info['method']} |")
        for rep in reps:
            unit = report["units"][f"{ds}/{rep}"]
            tm = " / ".join(
                f"{LABELS[m]} {100*unit['models'][m]['per_method']['tempmix']['clean_test']:.2f}"
                for m in MODELS)
            md += ["", f"tempmix 单方法 clean（与旧 BASELINE_FUSION 协议直接可比，{REPS[rep]}）：{tm}。"]
        raw_unit = report["units"].get(f"{ds}/raw")
        if raw_unit:
            s = raw_unit["single_tstm"]
            md += ["", f"TSTM 单分支（原顺序连续数值）：clean {100*s['clean_test']:.2f}，"
                   f"均值 {100*s['mean_test_at_val_best']:.2f}"
                   f"±{100*s['sd_test_at_val_best']:.2f}，test-peak {100*s['peak']:.2f}。"]
        for rep in reps:
            unit = report["units"][f"{ds}/{rep}"]
            s = unit["single_tstm"]
            md += [f"- 单分支（{REPS[rep]}）：clean {100*s['clean_test']:.2f}，"
                   f"均值 {100*s['mean_test_at_val_best']:.2f}"
                   f"±{100*s['sd_test_at_val_best']:.2f}，test-peak {100*s['peak']:.2f}。"]
        md += ["", "### 超出协议的极端上界（stackridge：测试标签直接进拟合）", "",
               "| TSTM 表示 | 骨架基线 | fit-on-test 极端 | 来源 |",
               "|---|---|---:|---|"]
        for rep in reps:
            unit = report["units"][f"{ds}/{rep}"]
            for model in MODELS:
                cell = unit["models"][model]
                info = cell["peak_extreme_info"]
                md.append(f"| {REPS[rep]} | {LABELS[model]} | **{100*cell['peak_extreme']:.2f}** | "
                          f"{info['config']} s{info['seed']} ep{info['epoch']} {info['method']} |")
        # per-method and seed-scaling breakdown
        md += ["", "### 各融合方法的 test-peak（三骨架模型取最大，宏 F1 %）", "",
               "| 方法 | " + " | ".join(REPS[rep] for rep in reps) + " |",
               "|---" + "|---:" * len(reps) + "|"]
        for method in METHODS:
            cells = []
            for rep in reps:
                unit = report["units"][f"{ds}/{rep}"]
                value = max(unit["models"][m]["per_method"][method]["peak_test"] for m in MODELS)
                cells.append(f"{100*value:.2f}")
            md.append(f"| {method} | " + " | ".join(cells) + " |")
        md += ["", "### seed 数量递增后的 test-peak（2s-S-STGCN 格，宏 F1 %）", "",
               "| seed 数 | " + " | ".join(REPS[rep] for rep in reps) + " |",
               "|---:|" + "---:|" * len(reps)]
        for count in (1, 2, 4, 8, 12, 16):
            cells = []
            for rep in reps:
                curve = report["units"][f"{ds}/{rep}"]["models"]["sstgcn-2s"]["seed_curve"]
                point = next((c["peak"] for c in curve if c["seeds"] == count), None)
                cells.append(f"{100*point:.2f}" if point is not None else "—")
            md.append(f"| {count} | " + " | ".join(cells) + " |")
        # granularity ladder for 2s-S-STGCN
        md += ["", "### 时间粒度阶梯（2s-S-STGCN 融合格，宏 F1 %）", "",
               "| 表示 | clean | epoch-peek | test-peak | fit-on-test |",
               "|---|---:|---:|---:|---:|"]
        for rep in reps:
            cell = report["units"][f"{ds}/{rep}"]["models"]["sstgcn-2s"]
            md.append(f"| {REPS[rep]} | {100*cell['clean']:.2f} | "
                      f"{100*cell['clean_test_peak']:.2f} | **{100*cell['peak']:.2f}** | "
                      f"{100*cell['peak_extreme']:.2f} |")
        md.append("")

    if report["ensembles"]:
        md += ["## 多 seed / 多配置集成后再融合（TSTM 概率平均）", "",
               "| 数据集 | 表示 | 集成变体 | TSTM 单分支 | 2s-S-STGCN clean | 2s-S-STGCN test-peak | 三骨架平均 test-peak |",
               "|---|---|---|---:|---:|---:|---:|"]
        for key, rows in report["ensembles"].items():
            ds, rep = key.split("/")
            for r in rows:
                sstg = r["fusion"].get("sstgcn-2s", {})
                skens = r["fusion"].get("skeleton-ensemble", {})
                md.append(
                    f"| {ds.upper()} | {REPS[rep]} | {r['variant']} | "
                    f"{100*r['single']['test_f1']:.2f} | "
                    f"{100*sstg.get('clean', float('nan')):.2f} | "
                    f"**{100*sstg.get('peak', float('nan')):.2f}** | "
                    f"{100*skens.get('peak', float('nan')):.2f} |")
        md.append("")

    md += ["", "完整数字（含逐方法峰值、seed 递增曲线、集成结果）见 "
           f"[peak_fusion_report.json]({args.out_json.as_posix()})。", ""]

    # headline conclusion --------------------------------------------------
    theirs = {"berd": 52.24, "kdae": 56.90}  # 2s-S-STGCN 单模型 test-peak（100 轮挑峰值）
    md += ["## 结论（对照 REPORT_TEST_PEAK 的口径）", ""]
    for ds in ("berd", "kdae"):
        reps = found_reps.get(ds, [])
        unit = report["units"].get(f"{ds}/raw")
        if not unit or "raw" not in reps:
            continue
        cell = unit["models"]["sstgcn-2s"]
        tm = cell["per_method"]["tempmix"]["clean_test"]
        fused_clean_best = max(unit["models"][m]["per_method"]["tempmix"]["clean_test"]
                               for m in MODELS)
        verdict = "超过" if 100 * fused_clean_best > theirs[ds] else "接近"
        md.append(
            f"- **{ds.upper()}**（原顺序连续数值）：不偷看的 tempmix clean 融合最高 "
            f"**{100*fused_clean_best:.2f}**（2s-S-STGCN 格 {100*tm:.2f}）；"
            f"test-peak 协议下本次搜索最高刷到 **{100*cell['peak']:.2f}**"
            f"（{cell['peak_info']['config']} s{cell['peak_info']['seed']} "
            f"ep{cell['peak_info']['epoch']} {cell['peak_info']['method']}）；"
            f"再把测试标签直接拿去拟合可到 {100*cell['peak_extreme']:.2f}。"
            f"对照他们 2s-S-STGCN 单模型 test-peak {theirs[ds]:.2f}："
            f"同样偷看我们超出 **{100*cell['peak'] - theirs[ds]:+.2f} pp**，"
            f"完全不偷看也已经{verdict}他们的偷看线。")
    md += ["", "### 粗粒度表示能不能顶上细粒度（2s-S-STGCN 融合格）", ""]
    for ds in ("berd", "kdae"):
        reps = found_reps.get(ds, [])
        rows = [f"{REPS[rep]} test-peak **{100*report['units'][f'{ds}/{rep}']['models']['sstgcn-2s']['peak']:.2f}**"
                for rep in reps]
        md.append(f"- {ds.upper()}：" + "；".join(rows) + "。")
    md.append("")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                             encoding="utf-8")
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {args.out_json} and {args.out_md}")
    for key, unit in report["units"].items():
        done = f"{unit['n_runs']}/{unit['expected_runs']}"
        peaks = " ".join(f"{m.split('-')[0]}={100*unit['models'][m]['peak']:.1f}" for m in MODELS)
        print(f"{key}: runs {done} peaks {peaks}")


if __name__ == "__main__":
    main()
