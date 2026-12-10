"""Tune short 1D CNNs on numeric, ordinal and rule-event sequences."""

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .audit import EMOTIONS
from .full_sequence_cnn import scores
from .sequence_emotion import CNN_SEEDS, channel_standardization


BANDS = ("very low", "low", "medium", "high", "very high", "missing")
CHECKPOINT_EPOCHS = (15, 35, 55)
SELECTION_SEED = 13
BATCH_SIZE = 64


@dataclass(frozen=True)
class Configuration:
    name: str
    width: int = 16
    kernel: int = 5
    dilation: tuple = (1,)
    thirds: bool = False
    lr: float = 0.003
    dropout: float = 0.0


CONFIGS = (
    Configuration("original"),
    Configuration("wider", width=48),
    Configuration("kernel_9", kernel=9),
    Configuration("ordered_thirds", thirds=True),
    Configuration("dilated", width=32, kernel=3, dilation=(1, 2, 4)),
    Configuration("dilated_thirds", width=32, kernel=3, dilation=(1, 2, 4), thirds=True, dropout=0.15),
    Configuration("slower_lr", lr=0.001),
    Configuration("faster_lr", lr=0.006),
)


class Classifier(nn.Module):
    def __init__(self, channels, configuration):
        super().__init__()
        self.config = configuration
        self.layers = nn.ModuleList([
            nn.Conv1d(channels if i == 0 else configuration.width, configuration.width,
                      configuration.kernel, padding=dilation * (configuration.kernel // 2),
                      dilation=dilation, bias=False)
            for i, dilation in enumerate(configuration.dilation)
        ])
        self.dropout = nn.Dropout(configuration.dropout)
        self.output = nn.Linear(configuration.width * (8 if configuration.thirds else 2), len(EMOTIONS))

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
        if self.config.thirds:
            slots = torch.arange(mask.shape[1], device=mask.device)[None, None, :]
            section = (3 * slots) // valid.sum(dim=2, keepdim=True).clamp_min(1)
            for i in range(3):
                vectors.extend(pool(valid & (section == i)))
        return self.output(self.dropout(torch.cat(vectors, dim=1)))


def ordinal_codes(matrix, fit_rows):
    encoded = np.full(matrix.shape, 5, np.uint8)
    thresholds = []
    for i in range(matrix.shape[2]):
        train_values = matrix[fit_rows, :, i]
        train_values = train_values[np.isfinite(train_values)]
        if not len(train_values):
            thresholds.append(None)
            continue
        edges = np.quantile(train_values, [0.2, 0.4, 0.6, 0.8])
        thresholds.append(edges.tolist())
        column = matrix[:, :, i]
        valid = np.isfinite(column)
        level = (np.searchsorted(edges, column[valid], "left") +
                 np.searchsorted(edges, column[valid], "right")) // 2
        encoded[:, :, i][valid] = level
    return encoded, thresholds


def prepare_tensors(data, fitting, target, representation, device):
    selected = np.r_[fitting, target]
    n = len(fitting)
    info = {}
    if representation == "events":
        numeric = data["events"][selected].copy()
        states = len(data["tokens"])
        known = numeric[:n, :, :states].any(axis=(0, 1))
        numeric[:, :, states] |= numeric[:, :, :states][:, :, ~known].any(axis=-1)
        numeric[:, :, :states][:, :, ~known] = 0
        lengths = data["event_len"][selected]
        info["known_rule_states"] = int(known.sum())
    else:
        numeric = data["raw"][selected]
        lengths = data["raw_len"][selected]
        if representation == "ordinal":
            numeric, thresholds = ordinal_codes(numeric, slice(0, n))
            info["quintile_thresholds"] = dict(zip(data["fields"].tolist(), thresholds))
        else:
            center, scale = channel_standardization(numeric[:n].reshape(-1, numeric.shape[-1]))
            numeric = np.nan_to_num((numeric - center) / scale, nan=0).astype(np.float32)
    channels = numeric.shape[2] * (len(BANDS) if representation == "ordinal" else 1)
    slots = np.arange(numeric.shape[1])[None, :] < lengths[:, None]
    return (
        torch.from_numpy(numeric).to(device), torch.from_numpy(slots).to(device),
        torch.from_numpy(data["labels"][selected]).to(device), channels, info,
    )


def fit(tensors, n_fit, representation, config, seed, checkpoints):
    values, masks, labels, channels, _ = tensors
    device = labels.device
    torch.manual_seed(seed)
    model = Classifier(channels, config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.01)
    def forward(index):
        x = values[index]
        if representation == "ordinal":
            x = F.one_hot(x.long(), num_classes=len(BANDS)).flatten(2)
        return model(x.transpose(1, 2).float(), masks[index])
    metrics = {}
    eval_indices = torch.arange(n_fit, len(labels), device=device)
    actual = labels[n_fit:].cpu().numpy()
    for epoch in range(1, max(checkpoints) + 1):
        model.train()
        for indices in torch.randperm(n_fit, device=device).split(BATCH_SIZE):
            optimizer.zero_grad()
            F.cross_entropy(forward(indices), labels[indices]).backward()
            optimizer.step()
        if epoch in checkpoints:
            model.eval()
            with torch.no_grad():
                estimate = torch.cat([forward(i).argmax(dim=1) for i in eval_indices.split(BATCH_SIZE)])
            metrics[epoch] = scores(actual, estimate.cpu().numpy())
    return metrics, sum(parameter.numel() for parameter in model.parameters())


def split_indices(data):
    roles, subjects = data["roles"], data["subjects"]
    train, test = (np.flatnonzero(roles == role) for role in ("train", "test"))
    valid = np.flatnonzero(roles == "val")
    if len(valid):
        fitting = train
    else:
        people = np.unique(subjects[train])
        held_out = np.random.default_rng(271128).choice(people, size=4, replace=False)
        select = np.isin(subjects[train], held_out)
        fitting, valid = train[~select], train[select]
    if np.intersect1d(subjects[fitting], subjects[valid]).size:
        raise ValueError("validation subjects overlap the fitting split")
    if np.intersect1d(subjects[train], subjects[test]).size:
        raise ValueError("test subjects overlap final training")
    if any(len(np.unique(data["labels"][take])) != len(EMOTIONS) for take in (fitting, valid, test)):
        raise ValueError("all evaluation splits must include every emotion")
    return fitting, valid, train, test


def run(cache, representation, device, prior=None):
    with np.load(cache, allow_pickle=False) as packed:
        data = dict(packed)
    fitting, valid, train, test = split_indices(data)
    sweep_tensors = prepare_tensors(data, fitting, valid, representation, device)
    if prior is None:
        trials, configs, checkpoints = [], CONFIGS, CHECKPOINT_EPOCHS
    else:
        if prior["representation"] != representation:
            raise ValueError("prior result uses a different representation")
        trials = prior["trials"]
        for trial in trials:
            trial["validation"] = {int(k): v for k, v in trial["validation"].items()}
        best_two = sorted(trials, key=lambda trial: max(
            value["macro_f1"] for value in trial["validation"].values()), reverse=True)[:2]
        configs = [Configuration(**trial["configuration"]) for trial in best_two]
        configs.extend((Configuration("width_32", width=32), Configuration("width_64", width=64)))
        checkpoints = (5, 10, 20, 25)
    by_name = {trial["configuration"]["name"]: trial for trial in trials}
    corp = cache.stem
    for config in configs:
        started = time.monotonic()
        ready, parameters = fit(sweep_tensors, len(fitting), representation, config,
                                SELECTION_SEED, checkpoints)
        if config.name not in by_name:
            trial = {"configuration": asdict(config), "parameters": parameters, "validation": {}}
            trials.append(trial)
            by_name[config.name] = trial
        by_name[config.name]["validation"].update({
            epoch: {"macro_f1": m["macro_f1"], "accuracy": m["accuracy"]} for epoch, m in ready.items()
        })
        print(f"{corp} {representation} {config.name}: "
              f"{[(i, round(m['macro_f1'],4)) for i,m in ready.items()]} "
              f"({time.monotonic()-started:.1f}s)", flush=True)
    options = [(m["macro_f1"], -epoch, -index)
               for index, t in enumerate(trials) for epoch, m in t["validation"].items()]
    validation_f1, negative_epoch, negative_index = max(options)
    chosen, epoch = Configuration(**trials[-negative_index]["configuration"]), -negative_epoch
    del sweep_tensors
    final = prepare_tensors(data, train, test, representation, device)
    runs = []
    for seed in CNN_SEEDS:
        estimates, parameters = fit(final, len(train), representation, chosen, seed, (epoch,))
        runs.append({"seed": seed, **estimates[epoch]})
        print(f"{corp} {representation} test seed {seed}: {estimates[epoch]['macro_f1']:.4f}", flush=True)
    return {
        "representation": representation,
        "clips": {"search_train": len(fitting), "validation": len(valid),
                  "final_train": len(train), "test": len(test)},
        "subjects": {"search_train": len(np.unique(data["subjects"][fitting])),
                     "validation": len(np.unique(data["subjects"][valid])),
                     "final_train": len(np.unique(data["subjects"][train])),
                     "test": len(np.unique(data["subjects"][test]))},
        "input_time_length_quantiles": np.quantile(
            data["event_len" if representation == "events" else "raw_len"][train], [0, 0.5, 1]
        ).tolist(),
        "channels": final[3], "trials": trials, "parameters": parameters,
        "early_checkpoint_refinement": prior is not None,
        "selected": {"configuration": asdict(chosen), "epoch": epoch, "validation_macro_f1": validation_f1},
        "final_fit_representation": final[4],
        "single_model_test_runs": runs,
        "mean_single_model_macro_f1": float(np.mean([r["macro_f1"] for r in runs])),
        "mean_single_model_accuracy": float(np.mean([r["accuracy"] for r in runs])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--representation", required=True, choices=("raw", "ordinal", "events"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--prior", type=Path, help="add earlier checkpoints to a completed search")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.08, device=device)
    prior = json.loads(args.prior.read_text(encoding="utf-8")) if args.prior else None
    metric = run(args.cache, args.representation, device, prior)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metric, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
