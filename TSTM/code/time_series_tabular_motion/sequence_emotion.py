"""Compare linear and temporal classifiers using only the 0.1-second numeric channels."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .audit import EMOTIONS, KDAE_LABELS
from .confirm import fit_predict, macro_f1, paired_interval
from .convert import VERSION, convert
from .export import LOADERS, validate_manifest
from .three_layer import PROFILE


SEED = 271128
RIDGE_PENALTIES = (10, 100, 1000, 10000)
CNN_SEEDS = (13, 29, 47)
POSITIONS = 32


def load_numeric(manifest, root):
    records = {}
    channel_order = None
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    for row, path in validate_manifest(rows, root):
        corpus = row["dataset"]
        result = convert(LOADERS[corpus](path), profile=PROFILE)
        fields = list(result["values"])
        if channel_order is None:
            channel_order = fields
        if channel_order != fields:
            raise ValueError(f"inconsistent numeric channels in {path}")
        label = EMOTIONS[int(row["label"]) - 1] if corpus == "berd" else KDAE_LABELS[row["label"]]
        values = np.array(list(result["values"].values()), dtype=float).T
        records.setdefault(corpus, []).append((row["subject"], EMOTIONS.index(label), values))
    return records, channel_order


def summarize(sequence):
    features = []
    for signal in sequence.T:
        valid = signal[np.isfinite(signal)]
        if len(valid):
            p10, median, p90 = np.percentile(valid, (10, 50, 90))
            features.extend((median, p90 - p10))
        else:
            features.extend((np.nan, np.nan))
    return features


def fixed_positions(sequence):
    """Sample the relative phase of the clip without supplying clip duration."""
    input_positions = np.linspace(0, 1, len(sequence))
    output_positions = np.linspace(0, 1, POSITIONS)
    return np.stack([
        np.interp(output_positions, input_positions, signal) for signal in sequence.T
    ], axis=1).ravel()


def select_ridge(train, labels, subjects):
    choices = {}
    for penalty in RIDGE_PENALTIES:
        prediction = np.empty(len(labels), dtype=int)
        for subject in sorted(set(subjects)):
            test = subjects == subject
            prediction[test] = fit_predict(train[~test], labels[~test], train[test], penalty)
        choices[penalty] = macro_f1(labels, prediction)
    return max(choices, key=choices.get)


def shuffled(sequences, rng):
    """Permutation shared by all channels at a time slot, keeping cross-channel poses intact."""
    return [sequence[rng.permutation(len(sequence))] for sequence in sequences]


def padded_tensor(sequences, center, scale, torch):
    max_slots = max(map(len, sequences))
    array = np.zeros((len(sequences), len(center), max_slots), dtype=np.float32)
    real = np.zeros((len(sequences), max_slots), dtype=bool)
    for i, sequence in enumerate(sequences):
        z = (sequence - center) / scale
        array[i, :, :len(sequence)] = np.nan_to_num(z, nan=0).T
        real[i, :len(sequence)] = True
    # Lists also work with CPU Torch builds that predate the NumPy 2 tensor bridge.
    return torch.tensor(array.tolist(), dtype=torch.float32), torch.tensor(real.tolist())


def temporal_cnn(channels):
    import torch
    from torch import nn

    class TemporalCNN(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.conv = nn.Conv1d(channels, 16, kernel_size=5, padding=2, bias=False)
            self.classifier = nn.Linear(32, len(EMOTIONS))

        def forward(self, values, real):
            hidden = torch.relu(self.conv(values))
            mask = real[:, None, :]
            mean = (hidden * mask).sum(dim=2) / mask.sum(dim=2)
            peak = hidden.masked_fill(~mask, -torch.inf).amax(dim=2)
            return self.classifier(torch.cat((mean, peak), dim=1))

    return TemporalCNN(channels)


def channel_standardization(all_slots):
    valid = np.isfinite(all_slots)
    count = valid.sum(axis=0).clip(min=1)
    center = np.nansum(all_slots, axis=0) / count
    scale = np.sqrt(np.nansum((all_slots - center) ** 2, axis=0) / count)
    scale[scale < 1e-8] = 1
    return center, scale


def cnn_predictions(train, labels, evaluation):
    import torch
    from torch import nn

    center, scale = channel_standardization(np.concatenate(train))
    samples, train_mask = padded_tensor(train, center, scale, torch)
    test, test_mask = padded_tensor(evaluation, center, scale, torch)
    targets = torch.tensor(labels.tolist(), dtype=torch.long)
    predictions = []
    for seed in CNN_SEEDS:
        torch.manual_seed(seed)
        model = temporal_cnn(len(center))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        for _ in range(80):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(samples, train_mask), targets)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            predictions.append(model(test, test_mask).softmax(dim=1).tolist())
    probabilities = np.array(predictions)
    return probabilities.mean(axis=0).argmax(axis=1), probabilities.argmax(axis=2)


def compare(train, evaluation):
    fit_subjects, fit_labels, fit_series = zip(*train)
    new_subjects, new_labels, new_series = zip(*evaluation)
    if set(fit_subjects) & set(new_subjects):
        raise ValueError("evaluation subjects must be disjoint from fitting subjects")
    fit_subjects, fit_labels, new_subjects, actual = map(
        np.array, (fit_subjects, fit_labels, new_subjects, new_labels)
    )
    rng = np.random.default_rng(SEED)
    fit_shuffled, new_shuffled = shuffled(fit_series, rng), shuffled(new_series, rng)
    predictions = {}
    penalty_by_model = {}
    for name, encoder, training, testing in (
        ("ridge_summary", summarize, fit_series, new_series),
        ("ridge_ordered", fixed_positions, fit_series, new_series),
        ("ridge_shuffled", fixed_positions, fit_shuffled, new_shuffled),
    ):
        fit = np.array([encoder(x) for x in training])
        test = np.array([encoder(x) for x in testing])
        penalty = (penalty_by_model["ridge_ordered"] if name == "ridge_shuffled"
                   else select_ridge(fit, fit_labels, fit_subjects))
        penalty_by_model[name] = penalty
        predictions[name] = fit_predict(fit, fit_labels, test, penalty)

    seed_predictions = {}
    for name, training, testing in (
        ("cnn_ordered", fit_series, new_series),
        ("cnn_shuffled", fit_shuffled, new_shuffled),
    ):
        predictions[name], seed_predictions[name] = cnn_predictions(training, fit_labels, testing)
    models = {}
    for name, estimate in predictions.items():
        models[name] = {
            "macro_f1": round(macro_f1(actual, estimate), 4),
            "accuracy": round(float(np.mean(actual == estimate)), 4),
            "confusion": [
                np.bincount(estimate[actual == label], minlength=len(EMOTIONS)).tolist()
                for label in range(len(EMOTIONS))
            ],
        }
        if name in penalty_by_model:
            models[name]["ridge_penalty"] = penalty_by_model[name]
        if name in seed_predictions:
            models[name]["seed_macro_f1"] = [round(macro_f1(actual, p), 4) for p in seed_predictions[name]]
    differences = {}
    for reference, model in (
        ("ridge_summary", "ridge_ordered"), ("ridge_shuffled", "ridge_ordered"),
        ("ridge_summary", "cnn_ordered"), ("cnn_shuffled", "cnn_ordered"),
    ):
        old, new = predictions[reference], predictions[model]
        differences[f"{model}_minus_{reference}"] = {
            "macro_f1_difference": round(macro_f1(actual, new) - macro_f1(actual, old), 4),
            "paired_subject_bootstrap_95": paired_interval(actual, old, new, new_subjects, SEED),
        }
    return {
        "fit_clips": len(fit_labels), "fit_subjects": len(set(fit_subjects)),
        "evaluation_clips": len(actual), "evaluation_subjects": len(set(new_subjects)),
        "evaluation_class_counts": {EMOTIONS[i]: n for i, n in sorted(Counter(actual.tolist()).items())},
        "models": models, "differences": differences,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(1)
    pilot, fields = load_numeric(args.pilot, args.data_root)
    confirmation, evaluation_fields = load_numeric(args.confirmation, args.data_root)
    if fields != evaluation_fields or set(pilot) != set(confirmation):
        raise ValueError("pilot and confirmation must share corpora and numeric channels")
    report = {
        "ruleset_version": VERSION, "profile": PROFILE,
        "channels": fields, "classes": EMOTIONS, "permutation_seed": SEED,
        "cnn_seeds": CNN_SEEDS, "ridge_time_positions": POSITIONS,
        "datasets": {ds: compare(pilot[ds], confirmation[ds]) for ds in sorted(confirmation)},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for ds, item in report["datasets"].items():
        print(ds, {k: v["macro_f1"] for k, v in item["models"].items()})


if __name__ == "__main__":
    main()
