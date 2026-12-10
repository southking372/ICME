"""Select field groups on BERD pilot subjects and evaluate on new subjects in both corpora."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import zlib

import numpy as np

from .audit import EMOTIONS, GEOMETRY_GROUPS, KDAE_LABELS, inspect_result
from .convert import convert
from .skeleton import load_berd, load_kdae


PILOT_GEOMETRY = ("head_distance", "chest_distance", "midline", "hand_gap", "stance")
ALPHAS = (1.0, 10.0, 100.0)


def field_group(name, metadata):
    if tuple(metadata["source"]) == ("SMD",):
        return "base"
    return next((group for group, endings in GEOMETRY_GROUPS.items() if name.endswith(endings)), None)


def feature_blocks(result, key):
    order = np.random.default_rng(zlib.crc32(key.encode())).permutation(3)
    features = {mode: {} for mode in ("whole", "ordered", "shuffled")}
    for name, entries in result["values"].items():
        group = field_group(name, result["fields"][name])
        if group is None:
            continue
        values = np.asarray(entries, float)

        def stats(chunk):
            valid = chunk[np.isfinite(chunk)]
            if not len(valid):
                return [np.nan, np.nan]
            return [float(np.median(valid)), float(np.ptp(np.percentile(valid, [10, 90])))]

        pieces = [stats(part) for part in np.array_split(values, 3)]
        for mode, numbers in (
            ("whole", stats(values)),
            ("ordered", [v for part in pieces for v in part]),
            ("shuffled", [v for i in order for v in pieces[i]]),
        ):
            features[mode].setdefault(group, []).extend(numbers)
    return features


def load_records(manifest, root):
    rows = json.loads(manifest.read_text(encoding="utf-8-sig"))
    records = {}
    for row in rows:
        dataset = row["dataset"]
        path = root / row["path"]
        skeleton = {"berd": load_berd, "kdae": load_kdae}[dataset](path)
        result = convert(skeleton)
        refs = inspect_result(result)
        name = EMOTIONS[int(row["label"]) - 1] if dataset == "berd" else KDAE_LABELS[row["label"]]
        key = dataset + ":" + row["path"]
        records.setdefault(dataset, []).append({
            **row, "emotion": EMOTIONS.index(name), "features": feature_blocks(result, key),
            "refs": refs, "events": len(result["events"]),
        })
    return records


def matrix(rows, groups, mode):
    return np.array([
        [value for group in ("base", *groups) for value in row["features"][mode][group]]
        for row in rows
    ])


def fit_predict(train, train_labels, evaluation, alpha):
    usable = np.isfinite(train).any(axis=0)
    train, evaluation = train[:, usable], evaluation[:, usable]
    center = np.nanmedian(train, axis=0)
    train = np.where(np.isfinite(train), train, center)
    evaluation = np.where(np.isfinite(evaluation), evaluation, center)
    offset = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-8] = 1
    train = np.column_stack(((train - offset) / scale, np.ones(len(train))))
    evaluation = np.column_stack(((evaluation - offset) / scale, np.ones(len(evaluation))))
    kernel = train @ train.T + alpha * np.eye(len(train))
    weights = np.linalg.solve(kernel, np.eye(len(EMOTIONS))[train_labels])
    return (evaluation @ train.T @ weights).argmax(axis=1)


def macro_f1(actual, prediction):
    return float(np.mean([
        2 * np.count_nonzero((actual == label) & (prediction == label))
        / max(1, np.count_nonzero(actual == label) + np.count_nonzero(prediction == label))
        for label in range(len(EMOTIONS))
    ]))


def select_on_berd(pilot):
    subjects = np.array([row["subject"] for row in pilot])
    labels = np.array([row["emotion"] for row in pilot])
    folds = [subjects == subject for subject in sorted(set(subjects))]
    candidates = [combination for size in range(len(PILOT_GEOMETRY) + 1)
                  for combination in combinations(PILOT_GEOMETRY, size)]
    rankings = []
    for groups in candidates:
        features = matrix(pilot, groups, "ordered")
        for alpha in ALPHAS:
            predicted = np.empty(len(pilot), int)
            for fold in folds:
                predicted[fold] = fit_predict(features[~fold], labels[~fold], features[fold], alpha)
            rankings.append((macro_f1(labels, predicted), groups, alpha))
    return sorted(rankings, key=lambda r: (-r[0], len(r[1]), r[1], r[2]))


def paired_interval(actual, old, new, subjects, seed):
    rng = np.random.default_rng(seed)
    indices = [np.flatnonzero(subjects == subject) for subject in sorted(set(subjects))]
    estimates = []
    for _ in range(2000):
        sample = np.concatenate([indices[i] for i in rng.integers(0, len(indices), size=len(indices))])
        estimates.append(macro_f1(actual[sample], new[sample]) - macro_f1(actual[sample], old[sample]))
    return [round(float(x), 4) for x in np.percentile(estimates, [2.5, 97.5])]


def compare(pilot, confirmation, selected, baseline_alpha, selected_alpha):
    old_people = {row["subject"] for row in pilot}
    people = np.array([row["subject"] for row in confirmation])
    if old_people & set(people):
        raise ValueError("pilot and confirmation subjects must be disjoint")
    train_labels = np.array([row["emotion"] for row in pilot])
    actual = np.array([row["emotion"] for row in confirmation])
    conditions = (
        ("base_whole", (), "whole", baseline_alpha),
        ("base_ordered", (), "ordered", baseline_alpha),
        ("base_shuffled", (), "shuffled", baseline_alpha),
        ("selected_whole", selected, "whole", selected_alpha),
        ("selected_ordered", selected, "ordered", selected_alpha),
        ("selected_shuffled", selected, "shuffled", selected_alpha),
        ("all_geometry_ordered", (*PILOT_GEOMETRY, "axis_offsets"), "ordered", selected_alpha),
    )
    predictions = {
        name: fit_predict(matrix(pilot, groups, mode), train_labels, matrix(confirmation, groups, mode), alpha)
        for name, groups, mode, alpha in conditions
    }
    paired = {}
    for reference, candidate in (
        ("base_whole", "base_ordered"),
        ("base_shuffled", "base_ordered"),
        ("base_ordered", "selected_ordered"),
        ("selected_shuffled", "selected_ordered"),
        ("all_geometry_ordered", "selected_ordered"),
    ):
        old, new = predictions[reference], predictions[candidate]
        paired[f"{candidate}_minus_{reference}"] = {
            "delta_macro_f1": round(macro_f1(actual, new) - macro_f1(actual, old), 4),
            "subject_bootstrap_95": paired_interval(actual, old, new, people, 20261128),
        }
    return {
        "pilot_subjects": len(old_people), "new_subjects": len(set(people)),
        "new_clips": len(actual), "event_evidence_refs": sum(row["refs"] for row in confirmation),
        "median_events": float(np.median([row["events"] for row in confirmation])),
        "macro_f1": {key: round(macro_f1(actual, value), 4) for key, value in predictions.items()},
        "paired_comparisons": paired,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path)
    cli.add_argument("confirmation", type=Path)
    cli.add_argument("--data-root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    pilot = load_records(args.pilot, args.data_root)
    ranking = select_on_berd(pilot["berd"])
    score, fields, alpha = ranking[0]
    base_score, _, base_alpha = next(row for row in ranking if not row[1])
    print(f"BERD-only pilot selection: {fields}, ridge {alpha:g}, macro-F1 {score:.3f}", flush=True)
    confirmation = load_records(args.confirmation, args.data_root)
    report = {
        "selection": {"source": "BERD pilot LOSO", "groups": fields, "ridge_alpha": alpha,
                      "pilot_macro_f1": round(score, 4), "base_ridge_alpha": base_alpha,
                      "base_pilot_macro_f1": round(base_score, 4), "candidate_count": len(ranking)},
        "datasets": {ds: compare(pilot[ds], confirmation[ds], fields, base_alpha, alpha) for ds in ("berd", "kdae")},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
