"""Audit the two-corpus conversion on a subject-disjoint development manifest."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .convert import convert
from .skeleton import load_berd, load_kdae


EMOTIONS = ("happiness", "sadness", "surprise", "anger", "disgust", "fear", "neutral")
KDAE_LABELS = dict(zip(("H", "SA", "SU", "A", "D", "F", "N"), EMOTIONS))


def inspect_result(result):
    times = np.array(result["grid_edges_s"])
    support = np.array(result["frame_support"])
    assert len(times) == len(support) + 1 and times[0] == 0
    assert np.all(np.diff(times) > 0) and np.max(np.diff(times)) <= 0.100001
    assert all(len(values) == len(support) for values in result["values"].values())
    frames = result["frame_numbers"]
    checked_refs = 0
    for event in result["events"]:
        assert 0 <= event["t_start_s"] < event["t_end_s"] <= times[-1]
        if "transition_core_s" in event:
            a, b = event["transition_core_s"]
            assert event["t_start_s"] <= a < b <= event["t_end_s"]
        template = result["templates"][event["template_id"]]
        if event["state_id"] == "repeat":
            assert isinstance(event["cycles"], int) and event["cycles"] >= 3
        if "{cycles}" in template:
            assert event["text"] == template.format(cycles=event["cycles"])
        elif "{angle}" not in template:
            assert event["text"] == template
            assert not any(char.isdecimal() for char in event["text"])
            if event["state_id"] == "hold":
                assert isinstance(event["hold_angle_deg"], int)
        for entry in event["evidence"]:
            a, b = entry["slot_start"], entry["slot_end"]
            read_a, read_b = entry["read_slot_start"], entry["read_slot_end"]
            assert 0 <= read_a <= a < b <= read_b <= len(support)
            assert times[a] <= event["t_start_s"] and event["t_end_s"] <= times[b]
            assert entry["raw_frame_start"] == support[read_a, 0]
            assert entry["raw_frame_end"] == support[read_b - 1, 1] <= len(frames)
            assert None not in result["values"][entry["signal"]][read_a:read_b]
            checked_refs += 1
    return checked_refs


def direct_geometry(skeleton, events):
    """Compare emitted hand separation and yaw trends against unfiltered coordinates."""
    hands = np.linalg.norm(skeleton.joint("left_wrist") - skeleton.joint("right_wrist"), axis=1)
    hips = skeleton.joint("right_hip") - skeleton.joint("left_hip")
    yaw = np.degrees(np.arctan2(-hips[:, 2], hips[:, 0]))
    scores = defaultdict(Counter)
    for event in events:
        kind, state = event["rule_id"], event["state_id"]
        if kind not in {"hand_gap", "pelvis_yaw"} or state not in {"increase", "decrease"}:
            continue
        a, b = event["t_start_s"], event["t_end_s"]
        span = min(0.15, (b - a) / 3)
        interval = (skeleton.time >= a) & (skeleton.time < b)
        time = skeleton.time[interval]
        values = (hands if kind == "hand_gap" else yaw)[interval]
        if kind == "pelvis_yaw":
            values = np.degrees(np.unwrap(np.deg2rad(values)))
        first = values[time < a + span]
        last = values[time >= b - span]
        if not len(first) or not len(last):
            scores[kind]["unverifiable"] += 1
            continue
        delta = float(np.median(last) - np.median(first))
        if not np.isfinite(delta):
            scores[kind]["unverifiable"] += 1
        elif (state == "increase" and delta > 0) or (state == "decrease" and delta < 0):
            scores[kind]["agrees"] += 1
        else:
            scores[kind]["disagrees"] += 1
    return scores


GEOMETRY_GROUPS = {
    "head_distance": ("_hand_head_distance_norm",),
    "chest_distance": ("_hand_chest_distance_norm",),
    "axis_offsets": ("_head_forward", "_head_height", "_chest_forward", "_chest_height"),
    "midline": ("_hand_midline",),
    "hand_gap": ("hand_gap",),
    "stance": ("stance_width",),
}


def features(result, family, temporal):
    output = []
    for name, raw in result["values"].items():
        pose = result["fields"][name]["source"] == ("SMD",)
        comparison_groups = GEOMETRY_GROUPS.values() if family == "all" else (GEOMETRY_GROUPS.get(family, ()),)
        if not pose and not any(name.endswith(suffix) for group in comparison_groups for suffix in group):
            continue
        values = np.asarray(raw, dtype=float)
        segments = np.array_split(values, 3) if temporal else [values]
        for series in segments:
            valid = series[np.isfinite(series)]
            if len(valid):
                output.extend((np.median(valid), np.percentile(valid, 90) - np.percentile(valid, 10)))
            else:
                output.extend((np.nan, np.nan))
    return output


def predict_centroid(train, dev, family, temporal):
    """Simple fixed probe for exploratory comparison, with train-only preprocessing."""
    x = np.array([features(r["result"], family, temporal) for r in train])
    y = [r["emotion"] for r in train]
    z = np.array([features(r["result"], family, temporal) for r in dev])
    usable = np.isfinite(x).any(0)
    x, z = x[:, usable], z[:, usable]
    center = np.nanmedian(x, axis=0)
    x = np.where(np.isnan(x), center, x)
    z = np.where(np.isnan(z), center, z)
    scale = x.std(0)
    scale[scale < 1e-8] = 1
    distances = np.column_stack([
        np.square((z - x[np.array(y) == label].mean(0)) / scale).mean(1)
        for label in EMOTIONS
    ])
    predicted = np.array(EMOTIONS)[distances.argmin(1)]
    actual = np.array([r["emotion"] for r in dev])
    scores = []
    for label in EMOTIONS:
        positive, retrieved = actual == label, predicted == label
        scores.append(2 * (positive & retrieved).sum() / max(1, positive.sum() + retrieved.sum()))
    return {"macro_f1": round(float(np.mean(scores)), 4), "accuracy": round(float(np.mean(actual == predicted)), 4)}


def summarize(records):
    jurisdictions = ("train", "dev")
    people = {split: {r["subject"] for r in records if r["split"] == split} for split in jurisdictions}
    if people["train"] & people["dev"]:
        raise ValueError("train and dev subjects overlap")
    train, dev = ([r for r in records if r["split"] == split] for split in jurisdictions)
    fields = defaultdict(lambda: {"valid": 0, "variable": 0, "event": 0, "people": set(), "states": Counter()})
    for row in dev:
        result = row["result"]
        seen = {e["rule_id"] for e in result["events"]}
        for name, values in result["values"].items():
            valid = np.array([v for v in values if v is not None])
            item = fields[name]
            item["valid"] += bool(len(valid))
            minimum = result["fields"][name]["change"]
            item["variable"] += bool(len(valid) > 1 and np.percentile(valid, 95) - np.percentile(valid, 5) >= minimum)
        for name in seen:
            fields[name]["event"] += 1
            fields[name]["people"].add(row["subject"])
        for event in result["events"]:
            fields[event["rule_id"]]["states"][event["state_id"]] += 1
    for item in fields.values():
        item["people"] = len(item["people"])
    ablation = {}
    subset_ablation = {}
    if train and dev and all({r["emotion"] for r in split} == set(EMOTIONS) for split in (train, dev)):
        for family, temporal in (("pose", False), ("pose", True), ("all", False), ("all", True)):
            name = f"{family}_{'ordered_thirds' if temporal else 'whole_clip'}"
            ablation[name] = predict_centroid(train, dev, family, temporal)
        subset_ablation = {group: predict_centroid(train, dev, group, True) for group in GEOMETRY_GROUPS}
    event_counts = [len(row["result"]["events"]) for row in dev]
    checks = defaultdict(Counter)
    for row in dev:
        for key, value in row["direct_geometry"].items():
            checks[key].update(value)
    return {
        "clips": {split: sum(r["split"] == split for r in records) for split in jurisdictions},
        "subjects": {split: len(group) for split, group in people.items()},
        "development_median_events": float(np.median(event_counts)) if event_counts else None,
        "development_templates": len(dev[0]["result"]["templates"]) if dev else 0,
        "development_raw_direction_checks": dict(checks),
        "development_fields": dict(fields),
        "exploratory_centroid_ablation": ablation,
        "exploratory_add_one_geometry_group_ordered_thirds": subset_ablation,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--clips-out", type=Path)
    parser.add_argument("--data-root", type=Path, help="Resolve manifest paths from this directory")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    rules = json.loads(args.rules.read_text(encoding="utf-8")) if args.rules else None
    datasets = defaultdict(list)
    refs = 0
    for row in manifest:
        dataset = row["dataset"]
        filename = (args.data_root or args.manifest.parent) / row["path"]
        loader = {"berd": load_berd, "kdae": load_kdae}[dataset]
        skeleton = loader(filename)
        result = convert(skeleton, rules)
        refs += inspect_result(result)
        raw_label = row["label"]
        emotion = EMOTIONS[int(raw_label) - 1] if dataset == "berd" else KDAE_LABELS[raw_label]
        datasets[dataset].append(dict(row, result=result, emotion=emotion,
                                      direct_geometry=direct_geometry(skeleton, result["events"])))
        if args.clips_out:
            path = args.clips_out / dataset / row["group"] / f"{filename.stem}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {"checked_evidence_refs": refs, "datasets": {key: summarize(rows) for key, rows in sorted(datasets.items())}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for dataset, result in summary["datasets"].items():
        print(dataset, result["clips"], result["subjects"], f"median dev events={result['development_median_events']}")
        print(result["exploratory_centroid_ablation"])
    print(f"Checked {refs} event evidence references")


if __name__ == "__main__":
    main()
