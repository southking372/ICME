"""Check candidate statements against raw coordinates and run fixed-model ablations."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .audit import EMOTIONS, KDAE_LABELS, inspect_result
from .confirm import feature_blocks, fit_predict, macro_f1, paired_interval
from .convert import convert, VERSION
from .rate_audit import read_raw_transition
from .skeleton import load_berd, load_kdae


GROUPS = {
    "ankle_order": ("ankle_fore_aft_order",),
    "elbow_gap": ("elbow_gap",),
    "wrist_opposite_elbow": ("left_wrist_opposite_elbow", "right_wrist_opposite_elbow"),
    "wrist_same_knee": ("left_wrist_same_knee", "right_wrist_same_knee"),
    "knee_gap": ("knee_gap",),
}


def source_series(skeleton):
    joint = skeleton.joint
    distance = lambda a, b: np.linalg.norm(joint(a) - joint(b), axis=1)
    hip_axis = (joint("right_hip") - joint("left_hip"))[:, [0, 2]]
    norm = np.linalg.norm(hip_axis, axis=1)
    right = np.divide(hip_axis, norm[:, None], out=np.full_like(hip_axis, np.nan), where=norm[:, None] > 1e-8)
    ankle = (joint("left_ankle") - joint("right_ankle"))[:, [0, 2]]
    front = np.stack((-right[:, 1], right[:, 0]), axis=1)
    values = {
        "ankle_fore_aft_order": (ankle * front).sum(axis=1),
        "elbow_gap": distance("left_elbow", "right_elbow"),
        "knee_gap": distance("left_knee", "right_knee"),
    }
    for side, other in (("left", "right"), ("right", "left")):
        values[f"{side}_wrist_opposite_elbow"] = distance(f"{side}_wrist", f"{other}_elbow")
        values[f"{side}_wrist_same_knee"] = distance(f"{side}_wrist", f"{side}_knee")
    return values


def agreement(event, signal, time, scale):
    state = event["state_id"]
    a, b = event["t_start_s"], event["t_end_s"]
    if state in {"increase", "decrease"}:
        reading = read_raw_transition(signal, time, a, b, 0.02)
        return "agrees" if reading == state else reading if reading in {"unverifiable", "too_small"} else "opposite"
    run = signal[(time >= a) & (time < b)]
    if not len(run) or scale is None:
        return "unverifiable"
    if state == "near_hold":
        correct = run <= 0.50 * scale
    elif state == "ahead_hold":
        correct = run >= 0.10 * scale
    else:
        correct = run <= -0.10 * scale
    return "agrees" if correct.mean() >= 0.8 else "weak_raw_support"


def features(result, key):
    blocks = feature_blocks(result, key)["whole"]
    base = [value for group in ("base", "hand_gap", "stance") for value in blocks[group]]
    derived = {}
    for group, signals in GROUPS.items():
        summary = []
        for name in signals:
            values = np.array([x for x in result["values"][name] if x is not None])
            if not len(values):
                summary.extend([np.nan] * 3)
                continue
            p10, p90 = np.percentile(values, [10, 90])
            if group.startswith("wrist_"):
                summary.extend([p10, float(np.mean(values <= 0.43)), float(np.mean(values <= 0.50))])
            else:
                summary.extend([float(np.median(values)), p10, p90])
        derived[group] = summary
    return base, derived


def run(pilot, confirmation, root, rules):
    clips = defaultdict(lambda: defaultdict(list))
    checks = defaultdict(lambda: defaultdict(Counter))
    support = defaultdict(lambda: defaultdict(lambda: {"clips": set(), "subjects": set()}))
    per_rule = defaultdict(lambda: defaultdict(Counter))
    text_effect = defaultdict(lambda: defaultdict(Counter))
    knee_stationary_stance = Counter()
    names = {name: group for group, fields in GROUPS.items() for name in fields}
    for split, manifest in (("fit", pilot), ("new", confirmation)):
        for row in manifest:
            ds = row["dataset"]
            sk = {"berd": load_berd, "kdae": load_kdae}[ds](root / row["path"])
            result = convert(sk, rules, profile="smd-body")
            inspect_result(result)
            label = EMOTIONS[int(row["label"]) - 1] if ds == "berd" else KDAE_LABELS[row["label"]]
            base, groups = features(result, row["path"])
            clips[ds][split].append((row["subject"], EMOTIONS.index(label), base, groups))
            if split != "new":
                continue
            raw = source_series(sk)
            present = set()
            for event in result["events"]:
                name = event["rule_id"]
                if name not in names:
                    continue
                group = names[name]
                scale = result["scale_m"].get(result["fields"][name]["unit"])
                status = agreement(event, raw[name], sk.time, scale)
                checks[ds][group][status] += 1
                per_rule[ds][name][status] += 1
                support[ds][group]["clips"].add(row["path"])
                support[ds][group]["subjects"].add(row["subject"])
                present.add(group)
                if name == "knee_gap" and status == "agrees":
                    a, b = event["t_start_s"], event["t_end_s"]
                    stance = [
                        value for t, value in zip(result["grid_edges_s"], result["values"]["stance_width"])
                        if a <= t < b and value is not None
                    ]
                    if len(stance) >= 2 and max(stance) - min(stance) < 0.20:
                        knee_stationary_stance[ds] += 1
            full = {(e["rule_id"], e["state_id"], e["t_start_s"], e["t_end_s"]) for e in result["events"]}
            for group in present:
                other_rules = {**rules, **{name: {"enabled": False} for name in GROUPS[group]}}
                without = convert(sk, other_rules, profile="smd-body")
                reduced = {
                    (e["rule_id"], e["state_id"], e["t_start_s"], e["t_end_s"]) for e in without["events"]
                }
                text_effect[ds][group]["candidate_lines_added"] += sum(
                    e[0] in GROUPS[group] for e in full - reduced
                )
                text_effect[ds][group]["other_lines_displaced"] += len(reduced - full)
    result = {}
    for ds, data in clips.items():
        train, test = data["fit"], data["new"]
        subjects = np.array([r[0] for r in test])
        if set(subjects) & {r[0] for r in train}:
            raise ValueError(f"{ds}: subjects overlap")
        actual = np.array([r[1] for r in test])
        train_y = np.array([r[1] for r in train])
        predict = lambda group: fit_predict(
            np.array([r[2] + r[3].get(group, []) for r in train]), train_y,
            np.array([r[2] + r[3].get(group, []) for r in test]), 100,
        )
        control = predict("base")
        result[ds] = {
            "clips": len(test), "subjects": len(set(subjects)),
            "base_macro_f1": round(macro_f1(actual, control), 4),
            "knee_changes_with_stance_range_below_threshold": knee_stationary_stance[ds],
            "raw_checks_by_rule": {name: dict(counts) for name, counts in per_rule[ds].items()},
            "groups": {},
        }
        for group in GROUPS:
            prediction = predict(group)
            result[ds]["groups"][group] = {
                "clips_with_candidate": len(support[ds][group]["clips"]),
                "subjects_with_candidate": len(support[ds][group]["subjects"]),
                "raw_checks": dict(checks[ds][group]),
                "text_effect": dict(text_effect[ds][group]),
                "macro_f1": round(macro_f1(actual, prediction), 4),
                "delta_macro_f1": round(macro_f1(actual, prediction) - macro_f1(actual, control), 4),
                "subject_bootstrap_95": paired_interval(actual, control, prediction, subjects, 20261128),
            }
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pilot", type=Path)
    cli.add_argument("confirmation", type=Path)
    cli.add_argument("--data-root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    rules = json.loads(Path(__file__).with_name("pair_review_focus.json").read_text(encoding="utf-8"))
    rules["knee_gap"] = {"enabled": True}
    load = lambda path: json.loads(path.read_text(encoding="utf-8-sig"))
    result = {"version": VERSION, "datasets": run(load(args.pilot), load(args.confirmation), args.data_root, rules)}
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
