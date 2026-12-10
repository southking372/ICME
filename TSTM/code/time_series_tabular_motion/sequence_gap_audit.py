"""Compare clip features from the two representations under matched evaluation."""

import argparse
from pathlib import Path
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .confirm import fit_predict, macro_f1, paired_interval
from .sequence_emotion import RIDGE_PENALTIES, SEED, load_numeric, summarize


LOGISTIC_PENALTIES = (0.003, 0.01, 0.03, 0.3)


def normalized(train, test):
    usable = np.isfinite(train).any(axis=0)
    train, test = train[:, usable], test[:, usable]
    median = np.nanmedian(train, axis=0)
    train = np.where(np.isfinite(train), train, median)
    test = np.where(np.isfinite(test), test, median)
    center = train.mean(axis=0)
    scale = train.std(axis=0)
    scale[scale < 1e-8] = 1
    return (train - center) / scale, (test - center) / scale


def logistic(train, labels, test, strength):
    train, test = normalized(train, test)
    return LogisticRegression(C=strength, max_iter=3000).fit(train, labels).predict(test)


def scaled_ridge(train, labels, test, penalty):
    train, test = normalized(train, test)
    train = np.column_stack((train, np.ones(len(train))))
    test = np.column_stack((test, np.ones(len(test))))
    weights = np.linalg.solve(train.T @ train + penalty * np.eye(train.shape[1]), train.T @ np.eye(7)[labels])
    return (test @ weights).argmax(axis=1)


def extended_summary(sequence, fields):
    """Summarize magnitude, short-timescale change and a few joint relations."""
    distribution, dynamics = [], []
    for signal in sequence.T:
        finite = signal[np.isfinite(signal)]
        if len(finite):
            distribution.extend((finite.mean(), *np.percentile(finite, [2, 10, 50, 90, 98])))
        else:
            distribution.extend([np.nan] * 6)
        velocity = np.diff(signal) / 0.1
        velocity = np.abs(velocity[np.isfinite(velocity)])
        dynamics.extend((velocity.mean(), np.percentile(velocity, 95)) if len(velocity) else (np.nan, np.nan))
    by_field = dict(zip(fields, sequence.T))
    for side in ("left", "right"):
        for suffix, direction in (("hand_head_height", 1), ("hand_midline", -1)):
            values = by_field[f"{side}_{suffix}"]
            values = values[np.isfinite(values)]
            dynamics.append(float(np.mean(direction * values > 0)) if len(values) else np.nan)
    for suffix in ("elbow_flex", "knee_flex", "upper_arm_elevation"):
        difference = np.abs(by_field[f"left_{suffix}"] - by_field[f"right_{suffix}"])
        difference = difference[np.isfinite(difference)]
        dynamics.append(float(difference.mean()) if len(difference) else np.nan)
    return distribution, distribution + dynamics


def encode_ordinal(train, test, ordinal_indices):
    reference = np.sort(train[:, ordinal_indices], axis=0)
    def encode(values):
        ranks = [
            np.minimum(4, 5 * np.searchsorted(column, y, side="left") // len(column))
            for column, y in zip(reference.T, values[:, ordinal_indices].T)
        ]
        return np.column_stack((values[:, :129], *ranks))
    return encode(train), encode(test)


def fit_matched(train, labels, test, subjects, *, classifier, ordinal_indices=None, grouped_folds=None):
    predict, penalties = (fit_predict, RIDGE_PENALTIES) if classifier == "ridge" else (logistic, LOGISTIC_PENALTIES)
    if grouped_folds is None:
        folds = [(subjects != value, subjects == value) for value in sorted(set(subjects))]
    else:
        folds = list(GroupKFold(n_splits=grouped_folds).split(train, labels, groups=subjects))
        if classifier == "ridge":
            predict = scaled_ridge
    def features(left, right):
        return (left, right) if ordinal_indices is None else encode_ordinal(left, right, ordinal_indices)
    scores = {}
    for strength in penalties:
        oof = np.empty(len(labels), dtype=int)
        for fitting, held_out in folds:
            fit, heldout = features(train[fitting], train[held_out])
            oof[held_out] = predict(fit, labels[fitting], heldout, strength)
        scores[strength] = macro_f1(labels, oof)
    best = max(scores, key=scores.get)
    fitted, evaluation = features(train, test)
    return predict(fitted, labels, evaluation, best), best


def subject_of(corpus, clip):
    return clip.split("_")[0] if corpus == "berd" else clip[:3]


def old_inputs(corpus, rows, root, cache):
    from port.preprocess_tabular_motion import DISPLAY, extract

    with np.load(cache / f"tabular_motion_{corpus}.npz", allow_pickle=False) as data:
        keys = data["keys"][:129].tolist()
        clips = data["clip_ids"].tolist()
        labels = np.r_[data["ytr"], data["yte"]]
        numeric = data["preprocessed"][:, :129].copy()
    index = {clip: i for i, clip in enumerate(clips)}
    fresh = []
    for row in rows:
        clip = Path(row["path"]).stem
        if corpus == "berd":
            clip = row["group"] + ":" + clip
        _, quantities, _ = extract((corpus, root / row["path"], 30, keys))
        i = index[clip]
        if not np.allclose(quantities[:129], numeric[i], atol=1e-5, rtol=1e-4):
            raise ValueError(f"{clip}: extraction differs from stored continuous features")
        fresh.append((i, quantities))
    selected, raw = zip(*fresh)
    ordinal = [keys.index(name) for name in DISPLAY] + list(range(129, 137))
    return numeric, labels, np.array([subject_of(corpus, clip) for clip in clips]), np.array(selected), np.array(raw), ordinal


def compare(corpus, rows, train, test, fields, root, cache):
    numeric, labels, cache_subjects, indices, raw, ordinal = old_inputs(corpus, rows, root, cache)
    fit_subjects, targets, train_series = zip(*train)
    eval_subjects, actual, test_series = zip(*test)
    fit_subjects, targets, eval_subjects, actual = map(np.array, (fit_subjects, targets, eval_subjects, actual))
    if set(fit_subjects) & set(eval_subjects) or not np.array_equal(labels[indices], np.r_[targets, actual]):
        raise ValueError(f"{corpus}: unmatched labels or subject overlap")
    n = len(targets)
    series = [*train_series, *test_series]
    distribution, motion = map(np.array, zip(*(extended_summary(x, fields) for x in series)))
    inputs = {
        "tstm_median_span": np.array([summarize(x) for x in series]),
        "tstm_distribution": distribution,
        "tstm_distribution_and_motion": motion,
        "old_continuous_129": numeric[indices],
        "old_full_155_refit": raw,
    }
    scores, predictions = {}, {}
    def record(name, model, estimate, alpha, count, people):
        predictions[name, model] = estimate
        model_scores = scores.setdefault(name, {})
        model_scores[model] = {
            "macro_f1": round(macro_f1(actual, estimate), 4),
            "accuracy": round(float(np.mean(actual == estimate)), 4),
            "regularization": alpha, "train_clips": count, "train_subjects": people,
        }
    for name, data in inputs.items():
        for classifier in ("ridge", "logistic"):
            estimate, strength = fit_matched(
                data[:n], targets, data[n:], fit_subjects, classifier=classifier,
                ordinal_indices=ordinal if name == "old_full_155_refit" else None,
            )
            record(name, classifier, estimate, strength, n, len(set(fit_subjects)))

    held_out = set(eval_subjects)
    for name, mask in (
        ("old_continuous_more_clips_same_subjects", np.isin(cache_subjects, fit_subjects)),
        ("old_continuous_all_other_subjects", ~np.isin(cache_subjects, list(held_out))),
    ):
        if held_out & set(cache_subjects[mask]):
            raise ValueError("expanded training overlaps evaluation subjects")
        strength = scores["old_continuous_129"]["ridge"]["regularization"] * mask.sum() / n
        estimate = scaled_ridge(numeric[mask], labels[mask], numeric[indices[n:]], strength)
        record(name, "ridge_fixed_penalty_per_sample", estimate,
               float(strength), int(mask.sum()), len(set(cache_subjects[mask])))
        for classifier in ("ridge", "logistic"):
            estimate, strength = fit_matched(
                numeric[mask], labels[mask], numeric[indices[n:]], cache_subjects[mask],
                classifier=classifier, grouped_folds=5,
            )
            record(name, classifier, estimate, strength, int(mask.sum()), len(set(cache_subjects[mask])))

    contrasts = {}
    for base, alternative in (
        ("tstm_median_span", "old_continuous_129"),
        ("tstm_median_span", "old_full_155_refit"),
        ("tstm_median_span", "tstm_distribution"),
        ("tstm_median_span", "tstm_distribution_and_motion"),
        ("tstm_distribution", "tstm_distribution_and_motion"),
        ("old_continuous_129", "old_continuous_more_clips_same_subjects"),
        ("old_continuous_129", "old_continuous_all_other_subjects"),
    ):
        old, new = predictions[base, "ridge"], predictions[alternative, "ridge"]
        contrasts[f"{alternative}_minus_{base}"] = {
            "macro_f1_difference": round(macro_f1(actual, new) - macro_f1(actual, old), 4),
            "paired_subject_bootstrap_95": paired_interval(actual, old, new, eval_subjects, SEED),
        }
    return {"evaluation_clips": len(actual), "evaluation_subjects": len(held_out),
            "models": scores, "ridge_contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("confirmation", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--old-cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pilot, fields = load_numeric(args.pilot, args.data_root)
    confirmation, evaluation_fields = load_numeric(args.confirmation, args.data_root)
    if fields != evaluation_fields:
        raise ValueError("numeric channel mismatch")
    rows = [row for path in (args.pilot, args.confirmation)
            for row in json.loads(path.read_text(encoding="utf-8-sig"))]
    report = {}
    for corpus in sorted(pilot):
        report[corpus] = compare(
            corpus, [row for row in rows if row["dataset"] == corpus],
            pilot[corpus], confirmation[corpus], fields, args.data_root, args.old_cache,
        )
        print(corpus, report[corpus]["models"], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
