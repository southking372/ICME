"""Stage 2: seed- and config-ensemble TSTM branches fused with the skeleton branches.

Reads the per-run snapshot npz files written by peak_fusion_search.py, builds
probability-averaged TSTM branches, and evaluates the same fusion method grid
against every skeleton model plus the mean three-skeleton ensemble. One JSON line
per (dataset, representation, variant, model) is appended to
results_ensemble_<ds>_<rep>.jsonl. Only numpy + torch are required.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from peak_fusion_search import (MODELS, N_CLASSES, REPRESENTATIONS,
                                 BranchFusion, macro_f1_rows, softmax_t)


def logit_from_probs(probs):
    return torch.log(probs.clamp_min(1e-12))


def mean_prob_logits(stack):
    """stack: list of (n, 7) torch logits -> log of the mean softmax."""
    probs = torch.stack([F.softmax(z, dim=1) for z in stack]).mean(dim=0)
    return logit_from_probs(probs), probs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("berd", "kdae"), required=True)
    parser.add_argument("--representation", choices=REPRESENTATIONS, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path.home() / "tstm-full-cnn-paIkJq")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    device = torch.device(args.device)
    base, out_dir = args.base_dir, (args.out_dir or (args.base_dir / "peak_fusion"))
    snapshots = out_dir / "snapshots"
    alignment = np.load(out_dir / f"alignment_{args.dataset}.npz", allow_pickle=False)
    yv = torch.from_numpy(alignment["labels_val"].astype(np.int64)).to(device)
    yt = torch.from_numpy(alignment["labels_test"].astype(np.int64)).to(device)
    val_onehot = F.one_hot(yv, N_CLASSES).bool()
    test_onehot = F.one_hot(yt, N_CLASSES).bool()

    skeleton_logits = {}
    for model in MODELS:
        with np.load(base / "baseline_fusion" / f"{args.dataset}-{model}.npz",
                     allow_pickle=False) as branch:
            skeleton_logits[model] = (torch.from_numpy(branch["logits_val"].astype(np.float32)).to(device),
                                      torch.from_numpy(branch["logits_test"].astype(np.float32)).to(device))
    ens_v, _ = mean_prob_logits([v for v, _ in skeleton_logits.values()])
    ens_t, _ = mean_prob_logits([t for _, t in skeleton_logits.values()])
    skeleton_logits["skeleton-ensemble"] = (ens_v, ens_t)
    targets = dict(MODELS=MODELS, ALL=MODELS + ("skeleton-ensemble",))

    # Gather available snapshots per config (glob, so any config naming works).
    prefix = f"{args.dataset}_{args.representation}_"
    per_config = {}
    for path in sorted(snapshots.glob(f"{prefix}*.npz")):
        stem = path.stem
        try:
            body, seed_text = stem.rsplit("_s", 1)
            seed = int(seed_text)
        except ValueError:
            continue
        cfg_name = body[len(prefix):]
        with np.load(path, allow_pickle=False) as snap:
            per_config.setdefault(cfg_name, []).append((seed, {
                k: torch.from_numpy(snap[k]).to(device)
                for k in ("logits_val_valbest", "logits_test_valbest",
                          "logits_val_testpeak", "logits_test_testpeak")}))
    if not per_config:
        raise SystemExit("no snapshots found")
    for name in per_config:
        per_config[name].sort(key=lambda item: item[0])

    # Config ranking by the mean single-branch validation F1 of its seeds.
    ranking = []
    for name, rows in per_config.items():
        vals = []
        for seed, snap in rows:
            f1 = float(macro_f1_rows(snap["logits_val_valbest"].argmax(-1)[None],
                                     val_onehot, device)[0])
            vals.append(f1)
        ranking.append((float(np.mean(vals)), name))
    ranking.sort(reverse=True)
    order = [name for _, name in ranking]
    print(f"[{args.dataset}/{args.representation}] config ranking by val F1: " +
          ", ".join(f"{n}={v:.3f}" for v, n in ranking), flush=True)

    def build_variant(select_configs, snapshot_key):
        lv_stack, lt_stack = [], []
        for name in select_configs:
            for seed, snap in per_config[name]:
                lv_stack.append(snap[f"logits_val_{snapshot_key}"])
                lt_stack.append(snap[f"logits_test_{snapshot_key}"])
        lv, pv = mean_prob_logits(lv_stack)
        lt, pt = mean_prob_logits(lt_stack)
        return lv, lt, pv, pt

    variants = {}
    for name in order:
        variants[f"cfg:{name}:valbest"] = (name, "valbest")
    variants["top3-configs:valbest"] = (order[:3], "valbest")
    variants["all-configs:valbest"] = (order, "valbest")
    for name in order:
        variants[f"cfg:{name}:testpeak"] = (name, "testpeak")
    variants["top3-configs:testpeak"] = (order[:3], "testpeak")
    variants["all-configs:testpeak"] = (order, "testpeak")

    jsonl = out_dir / f"results_ensemble_{args.dataset}_{args.representation}.jsonl"
    done = set()
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            try:
                done.add(json.loads(line)["variant"])
            except json.JSONDecodeError:
                continue

    for variant, (select, snapshot_key) in variants.items():
        if variant in done:
            continue
        configs = [select] if isinstance(select, str) else select
        lv, lt, pv, pt = build_variant(configs, snapshot_key)
        single = {
            "val_f1": float(macro_f1_rows(pv.argmax(-1)[None], val_onehot, device)[0]),
            "test_f1": float(macro_f1_rows(pt.argmax(-1)[None], test_onehot, device)[0]),
        }
        Cv = torch.stack([softmax_t(lv, t) for t in
                          (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)])
        Ct = torch.stack([softmax_t(lt, t) for t in
                          (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)])
        fusion = {}
        for model in targets["ALL"]:
            sv, st = skeleton_logits[model]
            branch = BranchFusion(sv, st, yv, yt, device)
            fusion[model] = branch.evaluate(lv, lt, Cv, Ct)
        row = {"dataset": args.dataset, "representation": args.representation,
               "variant": variant, "snapshot": snapshot_key,
               "n_runs": sum(len(per_config[n]) for n in configs), "single": single,
               "fusion": fusion}
        with jsonl.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        peaks = {m: max(v["peak_test"] for v in fusion[m].values()) for m in targets["ALL"]}
        print(f"[{args.dataset}/{args.representation}] {variant} single "
              f"{single['val_f1']:.3f}v/{single['test_f1']:.3f}p peaks " +
              " ".join(f"{m.split('-')[0]}={peaks[m]:.3f}" for m in targets["ALL"]), flush=True)


if __name__ == "__main__":
    main()
