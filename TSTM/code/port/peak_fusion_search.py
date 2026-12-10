"""Brute-force TSTM-branch training + skeleton late fusion under the test-peak protocol.

For one (dataset, representation) unit this script trains a small 1D CNN over the
0.1 s numeric channels (raw continuous values or per-channel quantized bands),
scanning CNN configurations x seeds, and at EVERY epoch evaluates late fusion of
the current CNN logits against the fixed skeleton-baseline logits
(region-aware / stgcn-official / sstgcn-2s) with several alignment and fusion
methods. Two tracks are recorded per (model, method):

  clean : fusion hyper-parameters chosen on the validation split only
  peak  : fusion hyper-parameters chosen directly on the test split (oracle)

One JSON line per finished run is appended to results_<ds>_<rep>.jsonl so the
search resumes after interruption, and one snapshot npz per run keeps the CNN
logits at the validation-best and single-branch test-peak epochs for later seed
ensembling. Only numpy + torch are required.
"""
import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

N_CLASSES = 7
N_BANDS = 6
BATCH = 64
KDAE_VAL_SUBJECTS = ("F10", "F11", "M02")
GRID_T = (0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)
GRID_W_N = 21
GRID_SCALE = (0.5, 1.0, 2.0)
GRID_LAMBDA = (0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
PERCLASS_LEVELS = (0.0, 0.5, 1.0)
METHODS = ("tempmix", "rawmix", "logitmix", "poe", "rankmix",
           "prioralign", "maxprob", "perclass", "stackridge")
MODELS = ("region-aware", "stgcn-official", "sstgcn-2s")
REPRESENTATIONS = ("raw", "ordinal", "win05", "win10", "stats", "meanstd")
WINDOW_SIZES = {"win05": 5, "win10": 10}

CONFIGS = [
    dict(name="orig", width=16, kernel=5, dilation=(1,), thirds=False, lr=0.003, dropout=0.0),
    dict(name="w32", width=32, kernel=5, dilation=(1,), thirds=False, lr=0.003, dropout=0.0),
    dict(name="w48", width=48, kernel=5, dilation=(1,), thirds=False, lr=0.003, dropout=0.0),
    dict(name="w64", width=64, kernel=5, dilation=(1,), thirds=False, lr=0.003, dropout=0.0),
    dict(name="k9", width=16, kernel=9, dilation=(1,), thirds=False, lr=0.003, dropout=0.0),
    dict(name="k3w32", width=32, kernel=3, dilation=(1,), thirds=False, lr=0.003, dropout=0.0),
    dict(name="dil124", width=32, kernel=3, dilation=(1, 2, 4), thirds=False, lr=0.003, dropout=0.0),
    dict(name="dil124t", width=32, kernel=3, dilation=(1, 2, 4), thirds=True, lr=0.003, dropout=0.15),
    dict(name="thirds", width=16, kernel=5, dilation=(1,), thirds=True, lr=0.003, dropout=0.0),
    dict(name="lr1", width=16, kernel=5, dilation=(1,), thirds=False, lr=0.001, dropout=0.0),
    dict(name="lr6", width=16, kernel=5, dilation=(1,), thirds=False, lr=0.006, dropout=0.0),
    dict(name="w48do", width=48, kernel=5, dilation=(1,), thirds=False, lr=0.003, dropout=0.2),
]
SEEDS = [42 + i for i in range(16)]

# Single-body-part channels: per-part kinematics only. The 27 excluded channels are
# all cross-part relations and pair quantities (hand-head, hand-chest, wrist to
# opposite elbow / same knee, wrist/elbow/knee gaps, stance width, ankle order).
SOLO_FIELDS = (
    "pelvis_lateral", "pelvis_height", "pelvis_forward", "pelvis_yaw", "pelvis_speed",
    "trunk_lean", "trunk_inclination", "trunk_lateral_lean",
    "neck_forward_inclination", "neck_lateral_inclination",
    "head_torso_forward", "head_torso_lateral",
    "left_ankle_height", "left_ankle_pelvis_forward", "left_hand_speed",
    "left_upper_arm_elevation", "left_arm_forward_inclination",
    "left_arm_outward_inclination", "left_thigh_forward_inclination",
    "left_thigh_outward_inclination", "left_elbow_flex", "left_knee_flex",
    "left_hand_midline",
    "right_ankle_height", "right_ankle_pelvis_forward", "right_hand_speed",
    "right_upper_arm_elevation", "right_arm_forward_inclination",
    "right_arm_outward_inclination", "right_thigh_forward_inclination",
    "right_thigh_outward_inclination", "right_elbow_flex", "right_knee_flex",
    "right_hand_midline",
)

# Pair / relation channels: the 27-channel complement of SOLO_FIELDS. Cross-part
# distances (hand-head, hand-chest, wrist to opposite elbow / same knee) plus the
# bilateral pair quantities (wrist, elbow, knee gaps, stance width, ankle order).
PAIR_FIELDS = (
    "left_hand_head_distance", "left_hand_head_distance_norm",
    "left_hand_head_forward", "left_hand_head_height",
    "left_hand_chest_distance", "left_hand_chest_distance_norm",
    "left_hand_chest_forward", "left_hand_chest_height",
    "left_wrist_opposite_elbow", "left_wrist_same_knee",
    "right_hand_head_distance", "right_hand_head_distance_norm",
    "right_hand_head_forward", "right_hand_head_height",
    "right_hand_chest_distance", "right_hand_chest_distance_norm",
    "right_hand_chest_forward", "right_hand_chest_height",
    "right_wrist_opposite_elbow", "right_wrist_same_knee",
    "hand_gap_m", "hand_gap", "stance_width_m", "stance_width",
    "ankle_fore_aft_order", "elbow_gap", "knee_gap",
)

# Whole-clip statistics: no time axis at all, one vector per action.
STATS_FUNCS = ("median", "span", "mean", "std")

MLP_CONFIGS = [
    dict(name="mlp_256_128", hidden=(256, 128), lr=0.003, dropout=0.1),
    dict(name="mlp_256_128_do03", hidden=(256, 128), lr=0.003, dropout=0.3),
    dict(name="mlp_128_64", hidden=(128, 64), lr=0.003, dropout=0.1),
    dict(name="mlp_128_64_do03", hidden=(128, 64), lr=0.003, dropout=0.3),
    dict(name="mlp_512_256", hidden=(512, 256), lr=0.003, dropout=0.1),
    dict(name="mlp_512_256_do03", hidden=(512, 256), lr=0.003, dropout=0.3),
    dict(name="mlp_64_32", hidden=(64, 32), lr=0.003, dropout=0.1),
    dict(name="mlp_256_128_lr1", hidden=(256, 128), lr=0.001, dropout=0.1),
    dict(name="mlp_256_128_lr6", hidden=(256, 128), lr=0.006, dropout=0.1),
    dict(name="mlp_64_32_do03", hidden=(64, 32), lr=0.003, dropout=0.3),
    dict(name="mlp_512_256_lr1", hidden=(512, 256), lr=0.001, dropout=0.1),
    dict(name="mlp_128_64_lr1", hidden=(128, 64), lr=0.001, dropout=0.1),
]


class Classifier(nn.Module):
    """Same architecture as time_series_tabular_motion.sequence_cnn_search.Classifier."""

    def __init__(self, channels, config):
        super().__init__()
        self.config = config
        self.layers = nn.ModuleList([
            nn.Conv1d(channels if i == 0 else config["width"], config["width"],
                      config["kernel"], padding=dilation * (config["kernel"] // 2),
                      dilation=dilation, bias=False)
            for i, dilation in enumerate(config["dilation"])
        ])
        self.dropout = nn.Dropout(config["dropout"])
        self.output = nn.Linear(config["width"] * (8 if config["thirds"] else 2), N_CLASSES)

    def forward(self, values, mask):
        valid = mask[:, None, :]
        for layer in self.layers:
            values = layer(values).relu() * valid

        def pool(section):
            count = section.sum(dim=-1)
            mean = (values * section).sum(dim=-1) / count.clamp_min(1)
            peak = values.masked_fill(~section, 0).amax(dim=-1)
            return mean, peak

        vectors = list(pool(valid))
        if self.config["thirds"]:
            slots = torch.arange(mask.shape[1], device=mask.device)[None, None, :]
            section = (3 * slots) // valid.sum(dim=2, keepdim=True).clamp_min(1)
            for i in range(3):
                vectors.extend(pool(valid & (section == i)))
        return self.output(self.dropout(torch.cat(vectors, dim=1)))


def clip_id(dataset, path):
    path = Path(path)
    return f"{path.parent.name}:{path.stem}" if dataset == "berd" else path.stem


class Mlp(nn.Module):
    """Whole-clip statistics classifier: a small MLP over per-channel summary values."""

    def __init__(self, features, config):
        super().__init__()
        sizes = (features,) + tuple(config["hidden"]) + (N_CLASSES,)
        layers = []
        for a, b in zip(sizes, sizes[1:-1]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(config["dropout"])]
        layers.append(nn.Linear(sizes[-2], sizes[-1]))
        self.net = nn.Sequential(*layers)

    def forward(self, values):
        return self.net(values)


def pool_windows(values, raw_len, size):
    """Non-overlapping mean pooling of 0.1 s slots into `size`-slot windows.

    values: (n, T, C) float32 with NaN padding; raw_len: (n,) valid slot counts.
    Returns pooled (n, W, C) with NaN where every slot of a window was invalid,
    and per-clip window counts (n,).
    """
    n, total, channels = values.shape
    windows = (total + size - 1) // size
    pooled = np.full((n, windows, channels), np.nan, np.float32)
    for w in range(windows):
        block = values[:, w * size:(w + 1) * size, :]
        finite = np.isfinite(block)
        count = finite.sum(axis=1)
        totals = np.where(finite, block, 0).astype(np.float64).sum(axis=1)
        pooled[:, w, :] = np.where(count > 0, totals / count.clip(min=1), np.nan)
    return pooled, np.ceil(raw_len / size).astype(np.int64)


def clip_statistics(values, raw_len):
    """Per-channel whole-clip statistics: median, p90-p10, mean, std -> (n, 4C)."""
    n, _, channels = values.shape
    features = np.full((n, 4 * channels), np.nan, np.float32)
    for i in range(n):
        block = values[i, :raw_len[i]]
        with np.errstate(invalid="ignore"):
            points = np.nanpercentile(block, (10, 50, 90), axis=0)
            median, span = points[1], points[2] - points[0]
            mean = np.nanmean(block, axis=0)
            std = np.nanstd(block, axis=0)
        row = np.concatenate([median, span, mean, std])
        features[i] = row.astype(np.float32)
    return features


def softmax_t(z, temperature):
    z = z / temperature
    z = z - z.max(dim=1, keepdim=True).values
    e = z.exp()
    return e / e.sum(dim=1, keepdim=True)


def channel_standardization(all_slots):
    valid = np.isfinite(all_slots)
    count = valid.sum(axis=0).clip(min=1)
    center = np.nansum(all_slots, axis=0) / count
    scale = np.sqrt(np.nansum((all_slots - center) ** 2, axis=0) / count)
    scale[scale < 1e-8] = 1
    return center, scale


def ordinal_codes(matrix, fit_rows):
    encoded = np.full(matrix.shape, 5, np.uint8)
    for i in range(matrix.shape[2]):
        train_values = matrix[fit_rows, :, i]
        train_values = train_values[np.isfinite(train_values)]
        if not len(train_values):
            continue
        edges = np.quantile(train_values, [0.2, 0.4, 0.6, 0.8])
        column = matrix[:, :, i]
        valid = np.isfinite(column)
        level = (np.searchsorted(edges, column[valid], "left") +
                 np.searchsorted(edges, column[valid], "right")) // 2
        encoded[:, :, i][valid] = level
    return encoded


def load_alignment(base, dataset):
    rows = [r for r in json.loads((base / "search_manifest.json").read_text())
            if r["dataset"] == dataset]
    with np.load(base / "search" / "cache" / f"{dataset}.npz", allow_pickle=False) as archive:
        data = {key: archive[key] for key in
                ("raw", "raw_len", "roles", "labels", "subjects", "fields")}
    if (len(rows) != len(data["labels"]) or
            not all(np.array_equal(data[key], [row[col] for row in rows])
                    for key, col in (("roles", "split"), ("labels", "label"),
                                     ("subjects", "subject")))):
        raise ValueError("cache is not in manifest order")
    ids = np.array([clip_id(dataset, row["path"]) for row in rows])
    if len(set(ids.tolist())) != len(rows):
        raise ValueError("duplicate clip id")
    roles, subjects = data["roles"], data["subjects"]
    train = np.flatnonzero(roles == "train")
    test = np.flatnonzero(roles == "test")
    valid = np.flatnonzero(roles == "val")
    if dataset == "kdae":
        valid = train[np.isin(subjects[train], KDAE_VAL_SUBJECTS)]
        train = train[~np.isin(subjects[train], KDAE_VAL_SUBJECTS)]
    if (np.intersect1d(subjects[train], subjects[valid]).size or
            np.intersect1d(subjects[valid], subjects[test]).size or
            np.intersect1d(subjects[train], subjects[test]).size):
        raise ValueError("subject leakage between splits")
    lookup = {identity: i for i, identity in enumerate(ids)}
    skeleton = {}
    for model in MODELS:
        with np.load(base / "baseline_fusion" / f"{dataset}-{model}.npz",
                     allow_pickle=False) as branch:
            index = {}
            for role in ("val", "test"):
                positions = np.array([lookup[x] for x in branch[f"ids_{role}"]])
                if not np.array_equal(data["labels"][positions], branch[f"labels_{role}"]):
                    raise ValueError(f"label mismatch for {model} {role}")
                index[role] = positions
            skeleton[model] = {
                "logits_val": branch["logits_val"].astype(np.float32),
                "logits_test": branch["logits_test"].astype(np.float32),
                "index": index,
            }
    alignment = {
        "ids_val": ids[valid], "ids_test": ids[test],
        "labels_val": data["labels"][valid], "labels_test": data["labels"][test],
        "subjects_val": subjects[valid], "subjects_test": subjects[test],
    }
    return data, ids, dict(fitting=train, val=valid, test=test), skeleton, alignment


def build_representation(data, splits, representation, device):
    selected = np.r_[splits["fitting"], splits["val"], splits["test"]]
    n_fit = len(splits["fitting"])
    raw = data["raw"][selected]
    lengths = data["raw_len"][selected]
    labels = torch.from_numpy(data["labels"][selected].astype(np.int64)).to(device)
    if representation in WINDOW_SIZES:
        numeric, lengths = pool_windows(raw, lengths, WINDOW_SIZES[representation])
        center, scale = channel_standardization(numeric[:n_fit].reshape(-1, numeric.shape[-1]))
        numeric = np.nan_to_num((numeric - center) / scale, nan=0).astype(np.float32)
        channels = numeric.shape[2]
    elif representation in ("stats", "meanstd"):
        numeric = clip_statistics(raw, lengths)
        if representation == "meanstd":
            # SensorLLM-style subset: only the mean and std blocks of the 4 stats.
            numeric = numeric[:, 2 * raw.shape[2]:]
        center, scale = channel_standardization(numeric[:n_fit])
        numeric = np.nan_to_num((numeric - center) / scale, nan=0).astype(np.float32)
        channels = numeric.shape[1]
    elif representation == "ordinal":
        numeric = ordinal_codes(raw, slice(0, n_fit))
        channels = numeric.shape[2] * N_BANDS
    else:
        center, scale = channel_standardization(raw[:n_fit].reshape(-1, raw.shape[-1]))
        numeric = np.nan_to_num((raw - center) / scale, nan=0).astype(np.float32)
        channels = raw.shape[2]
    if representation in ("stats", "meanstd"):
        return (torch.from_numpy(np.ascontiguousarray(numeric)).to(device), None, labels, channels)
    slots = np.arange(numeric.shape[1])[None, :] < lengths[:, None]
    return (torch.from_numpy(np.ascontiguousarray(numeric)).to(device),
            torch.from_numpy(slots).to(device),
            labels, channels)


def macro_f1_rows(pred, y_onehot, device):
    """pred: (m, n) int64; y_onehot: (n, 7) bool -> (m,) float32 macro F1 (zero_division=0)."""
    classes = torch.arange(N_CLASSES, device=device)[None, None, :]
    eqp = pred[:, :, None] == classes
    tp = (eqp & y_onehot[None]).sum(dim=1).float()
    pred_count = eqp.sum(dim=1).float()
    y_count = y_onehot.sum(dim=0).float()[None, :]
    denom = pred_count + y_count
    f1 = torch.where(denom > 0, 2 * tp / denom.clamp(min=1e-9), torch.zeros_like(tp))
    return f1.mean(dim=1)


class BranchFusion:
    """Late-fusion search of one fixed skeleton branch against the TSTM branch."""

    def __init__(self, sv, st, yv, yt, device):
        self.sv, self.st = sv, st
        self.yv, self.yt = yv, yt
        self.yv_oh = F.one_hot(yv, N_CLASSES).bool()
        self.yt_oh = F.one_hot(yt, N_CLASSES).bool()
        self.arange_v = torch.arange(len(yv), device=device)
        self.device = device
        self.Sv = torch.stack([softmax_t(sv, t) for t in GRID_T])
        self.St = torch.stack([softmax_t(st, t) for t in GRID_T])
        self.W = torch.linspace(0, 1, GRID_W_N, device=device)
        pairs = torch.cartesian_prod(torch.arange(len(GRID_T), device=device),
                                     torch.arange(len(GRID_T), device=device))
        self.pair_i, self.pair_j = pairs[:, 0], pairs[:, 1]
        self.combos = torch.tensor(list(itertools.product(range(len(PERCLASS_LEVELS)),
                                                          repeat=N_CLASSES)), device=device)

    def _mix_f1(self, base, other, weight, y_oh):
        mix = (1 - weight)[:, None, None] * base[None] + weight[:, None, None] * other[None]
        return macro_f1_rows(mix.argmax(dim=-1), y_oh, self.device)

    def _nll(self, probs, y, arange):
        return torch.stack([-(torch.log(probs[t][arange, y].clamp_min(1e-12)).mean())
                            for t in range(len(GRID_T))])

    def _perclass_best(self, p_base, p_tstm, y_oh):
        stack = torch.stack([p_base, p_base + 0.5 * p_tstm, p_base + p_tstm])  # (3, n, 7)
        best_f1, best_idx = -1.0, 0
        for start in range(0, len(self.combos), 512):
            levels = self.combos[start:start + 512].t()                  # (7, c)
            mats = stack[levels, :, torch.arange(N_CLASSES, device=self.device)[:, None]]
            assembled = mats.permute(1, 2, 0)                           # (c, n, 7)
            f1 = macro_f1_rows(assembled.argmax(-1), y_oh, self.device)
            top = int(f1.argmax())
            if float(f1[top]) > best_f1:
                best_f1 = float(f1[top])
                best_idx = start + top
        return best_f1, best_idx

    def _perclass_apply(self, p_base, p_tstm, levels):
        stack = torch.stack([p_base, p_base + 0.5 * p_tstm, p_base + p_tstm])
        columns = [stack[int(levels[k])][:, k] for k in range(N_CLASSES)]
        assembled = torch.stack(columns, dim=1)                          # (n, 7)
        return float(macro_f1_rows(assembled.argmax(-1)[None], self.yt_oh, self.device)[0])

    def _stackridge(self, fit_x, fit_y_oh, apply_x, apply_y_oh):
        mu = fit_x.mean(dim=0, keepdim=True)
        sd = fit_x.std(dim=0, keepdim=True).clamp(min=1e-6)
        z_fit = (fit_x - mu) / sd
        z_app = (apply_x - mu) / sd
        eye = torch.eye(z_fit.shape[1], device=self.device)
        gram = z_fit.t() @ z_fit
        target = z_fit.t() @ fit_y_oh.float()
        fit_f1, beta_star, lam_star = -1.0, None, None
        for lam in GRID_LAMBDA:
            beta = torch.linalg.solve(gram + lam * eye, target)
            f1 = float(macro_f1_rows((z_fit @ beta).argmax(-1)[None], fit_y_oh, self.device)[0])
            if f1 > fit_f1:
                fit_f1, beta_star, lam_star = f1, beta, lam
        final = float(macro_f1_rows((z_app @ beta_star).argmax(-1)[None],
                                    apply_y_oh, self.device)[0])
        return fit_f1, final, lam_star

    def evaluate(self, cv, ct, Cv, Ct):
        """cv/ct: this epoch's CNN logits; Cv/Ct: stacked temperature softmaxes."""
        out = {}

        # 1. tempmix: per-branch NLL temperature on val, weight grid; peak over (tA, tB, w).
        ta = int(self._nll(self.Sv, self.yv, self.arange_v).argmin())
        tb = int(self._nll(Cv, self.yv, self.arange_v).argmin())
        w_val = self._mix_f1(self.Sv[ta], Cv[tb], self.W, self.yv_oh)
        w_star = int(w_val.argmax())
        clean_test = float(self._mix_f1(self.St[ta], Ct[tb],
                                       self.W[w_star:w_star + 1], self.yt_oh)[0])
        mixed = ((1 - self.W)[None, :, None, None] * self.St[self.pair_j][:, None] +
                 self.W[None, :, None, None] * Ct[self.pair_i][:, None])
        peak_grid = macro_f1_rows(mixed.argmax(dim=-1).flatten(0, 1), self.yt_oh, self.device)
        flat = int(peak_grid.argmax())
        pair_flat = flat // GRID_W_N
        out["tempmix"] = {
            "clean_val": float(w_val[w_star]), "clean_test": clean_test,
            "peak_test": float(peak_grid[flat]),
            "peak_params": {"tA": GRID_T[int(self.pair_i[pair_flat])],
                            "tB": GRID_T[int(self.pair_j[pair_flat])],
                            "w": float(self.W[flat % GRID_W_N])},
        }

        # 2. rawmix: no alignment (t = 1 both branches), weight grid only.
        pv, ptv = softmax_t(self.sv, 1.0), softmax_t(self.st, 1.0)
        pcv, pct = softmax_t(cv, 1.0), softmax_t(ct, 1.0)
        w_val = self._mix_f1(pv, pcv, self.W, self.yv_oh)
        w_star = int(w_val.argmax())
        w_test = self._mix_f1(ptv, pct, self.W, self.yt_oh)
        out["rawmix"] = {
            "clean_val": float(w_val[w_star]), "clean_test": float(w_test[w_star]),
            "peak_test": float(w_test.max()),
            "peak_params": {"w": float(self.W[int(w_test.argmax())])},
        }

        # 3. logitmix: weighted logit average; peak adds per-branch logit scales.
        def logits_mix(base, other, w):
            return (1 - w)[:, None, None] * base[None] + w[:, None, None] * other[None]
        w_val = macro_f1_rows(logits_mix(self.sv, cv, self.W).argmax(-1), self.yv_oh, self.device)
        w_star = int(w_val.argmax())
        clean_test = float(macro_f1_rows(logits_mix(self.st, ct,
                                                    self.W[w_star:w_star + 1]).argmax(-1),
                                         self.yt_oh, self.device)[0])
        peak_f1, peak_params = -1.0, None
        for a in GRID_SCALE:
            for b in GRID_SCALE:
                f1 = macro_f1_rows(logits_mix(a * self.st, b * ct, self.W).argmax(-1),
                                   self.yt_oh, self.device)
                best = int(f1.argmax())
                if float(f1[best]) > peak_f1:
                    peak_f1 = float(f1[best])
                    peak_params = {"a": a, "b": b, "w": float(self.W[best])}
        out["logitmix"] = {
            "clean_val": float(w_val[w_star]), "clean_test": clean_test,
            "peak_test": peak_f1, "peak_params": peak_params,
        }

        # 4. poe: product of temperature-softmax experts.
        joint_v = torch.log(self.Sv[self.pair_i]).clamp_min(-30) + \
            torch.log(Cv[self.pair_j]).clamp_min(-30)          # (49, nv, 7)
        joint_t = torch.log(self.St[self.pair_i]).clamp_min(-30) + \
            torch.log(Ct[self.pair_j]).clamp_min(-30)          # (49, nt, 7)
        nll_pairs = -joint_v[:, self.arange_v, self.yv].mean(dim=1)
        best_pair = int(nll_pairs.argmin())
        clean_val = float(macro_f1_rows(joint_v[best_pair][None].argmax(-1),
                                        self.yv_oh, self.device)[0])
        clean_test = float(macro_f1_rows(joint_t[best_pair][None].argmax(-1),
                                         self.yt_oh, self.device)[0])
        peak_rows = macro_f1_rows(joint_t.argmax(-1), self.yt_oh, self.device)
        flat = int(peak_rows.argmax())
        out["poe"] = {
            "clean_val": clean_val, "clean_test": clean_test,
            "peak_test": float(peak_rows[flat]),
            "peak_params": {"tA": GRID_T[int(self.pair_i[flat])],
                            "tB": GRID_T[int(self.pair_j[flat])]},
        }

        # 5. rankmix: per-split class ranks, weight grid.
        def ranks(z):
            order = z.argsort(dim=1)
            return order.argsort(dim=1).float() / (z.shape[1] - 1)
        rv, rc = ranks(self.sv), ranks(cv)
        w_val = self._mix_f1(rv, rc, self.W, self.yv_oh)
        w_star = int(w_val.argmax())
        w_test = self._mix_f1(ranks(self.st), ranks(ct), self.W, self.yt_oh)
        out["rankmix"] = {
            "clean_val": float(w_val[w_star]), "clean_test": float(w_test[w_star]),
            "peak_test": float(w_test.max()),
            "peak_params": {"w": float(self.W[int(w_test.argmax())])},
        }

        # 6. prioralign: inverse-marginal class alignment then weight grid.
        def prior_align(p, marginal):
            aligned = p * (1.0 / N_CLASSES / marginal.clamp(min=1e-9))[None]
            return aligned / aligned.sum(dim=1, keepdim=True)
        msv, mcv = pv.mean(dim=0), pcv.mean(dim=0)
        w_val = self._mix_f1(prior_align(pv, msv), prior_align(pcv, mcv), self.W, self.yv_oh)
        w_star = int(w_val.argmax())
        clean_test = float(self._mix_f1(prior_align(ptv, msv), prior_align(pct, mcv),
                                       self.W[w_star:w_star + 1], self.yt_oh)[0])
        w_test = self._mix_f1(prior_align(ptv, ptv.mean(dim=0)),
                              prior_align(pct, pct.mean(dim=0)), self.W, self.yt_oh)
        out["prioralign"] = {
            "clean_val": float(w_val[w_star]), "clean_test": clean_test,
            "peak_test": float(w_test.max()),
            "peak_params": {"w": float(self.W[int(w_test.argmax())])},
        }

        # 7. maxprob: elementwise maximum of probabilities.
        f1_v = float(macro_f1_rows(torch.maximum(pv, pcv).argmax(dim=1)[None],
                                    self.yv_oh, self.device)[0])
        f1_t = float(macro_f1_rows(torch.maximum(ptv, pct).argmax(dim=1)[None],
                                    self.yt_oh, self.device)[0])
        out["maxprob"] = {"clean_val": f1_v, "clean_test": f1_t,
                          "peak_test": f1_t, "peak_params": {}}

        # 8. perclass: per-class additive weights for the TSTM branch.
        f1_v, idx_v = self._perclass_best(pv, pcv, self.yv_oh)
        clean_test = self._perclass_apply(ptv, pct, self.combos[idx_v])
        f1_t, idx_t = self._perclass_best(ptv, pct, self.yt_oh)
        out["perclass"] = {
            "clean_val": f1_v, "clean_test": clean_test,
            "peak_test": f1_t,
            "peak_params": {"levels": [PERCLASS_LEVELS[x] for x in self.combos[idx_t].tolist()]},
        }

        # 9. stackridge: ridge one-hot stacking on [skeleton, tstm] logits.
        xv = torch.cat([self.sv, cv], dim=1)
        xt = torch.cat([self.st, ct], dim=1)
        clean_val, clean_test, _ = self._stackridge(xv, self.yv_oh, xt, self.yt_oh)
        _, peak_f1, lam = self._stackridge(xt, self.yt_oh, xt, self.yt_oh)
        out["stackridge"] = {
            "clean_val": clean_val, "clean_test": clean_test,
            "peak_test": peak_f1, "peak_params": {"lambda": lam},
        }
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("berd", "kdae"), required=True)
    parser.add_argument("--representation", choices=REPRESENTATIONS, required=True)
    parser.add_argument("--base-dir", type=Path, default=Path.home() / "tstm-full-cnn-paIkJq")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--configs", default="all")
    parser.add_argument("--seeds", default="all")
    parser.add_argument("--channels", default="all", choices=("all", "solo", "pair"),
                        help="all = 61 channels; solo = 34 single-body-part channels; "
                             "pair = 27 relation/bilateral channels")
    parser.add_argument("--tag", default="",
                        help="suffix for result/snapshot file names (e.g. 'solo')")
    args = parser.parse_args()

    torch.set_num_threads(4)
    device = torch.device(args.device)
    base = args.base_dir
    out_dir = args.out_dir or (base / "peak_fusion")
    (out_dir / "snapshots").mkdir(parents=True, exist_ok=True)
    data, ids, splits, skeleton, alignment = load_alignment(base, args.dataset)
    if args.channels in ("solo", "pair"):
        subset = SOLO_FIELDS if args.channels == "solo" else PAIR_FIELDS
        names = [str(x) for x in data["fields"]]
        index = []
        for name in subset:
            if name not in names:
                raise ValueError(f"{args.channels} channel missing from cache: {name}")
            index.append(names.index(name))
        data = dict(data, raw=data["raw"][:, :, index])
        print(f"[{args.dataset}] {args.channels} subset: {len(index)}/{len(names)} channels",
              flush=True)
    rep_id = args.representation if not args.tag else f"{args.representation}-{args.tag}"
    n_fit = len(splits["fitting"])
    n_val, n_test = len(splits["val"]), len(splits["test"])
    values, masks, labels, channels = build_representation(
        data, splits, args.representation, device)

    all_configs = MLP_CONFIGS if args.representation in ("stats", "meanstd") else CONFIGS
    configs = all_configs if args.configs == "all" else [
        c for c in all_configs if c["name"] in args.configs.split(",")]
    seeds = SEEDS if args.seeds == "all" else [int(s) for s in args.seeds.split(",")]

    jsonl = out_dir / f"results_{args.dataset}_{rep_id}.jsonl"
    done = set()
    if jsonl.exists():
        for line in jsonl.read_text().splitlines():
            try:
                row = json.loads(line)
                done.add((row["config"], row["seed"]))
            except json.JSONDecodeError:
                continue
    alignment_file = out_dir / f"alignment_{args.dataset}.npz"
    if not alignment_file.exists():
        np.savez_compressed(alignment_file, **alignment)

    y_val, y_test = labels[n_fit:n_fit + n_val], labels[n_fit + n_val:]
    val_onehot = F.one_hot(y_val, N_CLASSES).bool()
    test_onehot = F.one_hot(y_test, N_CLASSES).bool()

    fusions = {}
    for model in MODELS:
        sv = torch.from_numpy(skeleton[model]["logits_val"]).to(device)
        st = torch.from_numpy(skeleton[model]["logits_test"]).to(device)
        fusions[model] = BranchFusion(sv, st, y_val, y_test, device)
        base_f1 = float(macro_f1_rows(st.argmax(-1)[None], test_onehot, device)[0])
        val_f1 = float(macro_f1_rows(sv.argmax(-1)[None], val_onehot, device)[0])
        print(f"[{args.dataset}/{args.representation}] skeleton {model} "
              f"val {val_f1:.4f} test {base_f1:.4f}", flush=True)

    grid = [(cfg, seed) for cfg in configs for seed in seeds]
    remaining = [(cfg, seed) for cfg, seed in grid if (cfg["name"], seed) not in done]
    print(f"[{args.dataset}/{rep_id}] {len(grid)} runs, "
          f"{len(grid) - len(remaining)} done, channels {channels}, fit {n_fit}, "
          f"val {n_val}, test {n_test}", flush=True)

    for number, (cfg, seed) in enumerate(remaining, 1):
        started = time.monotonic()
        aggregates = {model: {method: {"clean_val": -1.0, "clean_test": None, "clean_epoch": -1,
                                       "clean_test_peak": -1.0, "ctp_epoch": -1,
                                       "peak_test": -1.0, "peak_epoch": -1, "peak_params": None}
                              for method in METHODS}
                      for model in MODELS}
        torch.manual_seed(seed)
        if args.representation in ("stats", "meanstd"):
            model = Mlp(channels, cfg).to(device)
        else:
            model = Classifier(channels, cfg).to(device)
        parameters = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)

        def forward(index):
            if args.representation in ("stats", "meanstd"):
                return model(values[index])
            x = values[index]
            if args.representation == "ordinal":
                x = F.one_hot(x.long(), num_classes=N_BANDS).flatten(2)
            return model(x.transpose(1, 2).float(), masks[index])

        single = {"val_curve": [], "test_curve": []}
        best_val, snap_val = -1.0, None
        best_test, snap_test = -1.0, None
        eval_rows = torch.arange(n_fit, len(labels), device=device)
        for epoch in range(1, args.epochs + 1):
            model.train()
            for indices in torch.randperm(n_fit, device=device).split(BATCH):
                optimizer.zero_grad()
                F.cross_entropy(forward(indices), labels[indices]).backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                logits = torch.cat([forward(i) for i in eval_rows.split(256)])
            lv, lt = logits[:n_val], logits[n_val:]
            f1_val = float(macro_f1_rows(lv.argmax(-1)[None], val_onehot, device)[0])
            f1_test = float(macro_f1_rows(lt.argmax(-1)[None], test_onehot, device)[0])
            single["val_curve"].append(round(f1_val, 4))
            single["test_curve"].append(round(f1_test, 4))
            if f1_val > best_val:
                best_val, snap_val = f1_val, (epoch, logits.clone())
            if f1_test > best_test:
                best_test, snap_test = f1_test, (epoch, logits.clone())
            Cv = torch.stack([softmax_t(lv, t) for t in GRID_T])
            Ct = torch.stack([softmax_t(lt, t) for t in GRID_T])
            for model_name in MODELS:
                result = fusions[model_name].evaluate(lv, lt, Cv, Ct)
                for method, stats in result.items():
                    box = aggregates[model_name][method]
                    if stats["clean_val"] > box["clean_val"]:
                        box["clean_val"] = stats["clean_val"]
                        box["clean_test"] = stats["clean_test"]
                        box["clean_epoch"] = epoch
                    if stats["clean_test"] > box["clean_test_peak"]:
                        box["clean_test_peak"] = stats["clean_test"]
                        box["ctp_epoch"] = epoch
                    if stats["peak_test"] > box["peak_test"]:
                        box["peak_test"] = stats["peak_test"]
                        box["peak_epoch"] = epoch
                        box["peak_params"] = stats["peak_params"]
        vb_epoch, vb_logits = snap_val
        tp_epoch, tp_logits = snap_test
        row = {
            "dataset": args.dataset, "representation": args.representation,
            "tag": args.tag, "channel_subset": args.channels,
            "input_dim": channels,
            "config": cfg["name"], "config_params": cfg, "seed": seed,
            "epochs": args.epochs, "parameters": parameters,
            "runtime_s": round(time.monotonic() - started, 1),
            "single": {
                "val_curve": single["val_curve"], "test_curve": single["test_curve"],
                "val_best_epoch": vb_epoch, "val_best_f1": best_val,
                "test_at_val_best": single["test_curve"][vb_epoch - 1],
                "test_peak_epoch": tp_epoch, "test_peak_f1": best_test,
                "test_last": single["test_curve"][-1],
            },
            "fusion": aggregates,
        }
        with jsonl.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        snap_path = out_dir / "snapshots" / (
            f"{args.dataset}_{rep_id}_{cfg['name']}_s{seed}.npz")
        np.savez_compressed(
            snap_path,
            logits_val_valbest=vb_logits[:n_val].cpu().numpy(),
            logits_test_valbest=vb_logits[n_val:].cpu().numpy(),
            logits_val_testpeak=tp_logits[:n_val].cpu().numpy(),
            logits_test_testpeak=tp_logits[n_val:].cpu().numpy(),
            valbest_epoch=vb_epoch, testpeak_epoch=tp_epoch,
        )
        peaks = {m: max(v["peak_test"] for v in aggregates[m].values()) for m in MODELS}
        print(f"[{args.dataset}/{rep_id}] {number}/{len(remaining)} "
              f"{cfg['name']} s{seed} {row['runtime_s']}s single {best_val:.3f}v/"
              f"{best_test:.3f}p peaks " +
              " ".join(f"{m.split('-')[0]}={peaks[m]:.3f}" for m in MODELS), flush=True)


if __name__ == "__main__":
    main()
