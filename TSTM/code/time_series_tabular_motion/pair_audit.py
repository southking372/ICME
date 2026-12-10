"""Screen every BERD-layout landmark pair for repeatable, interpretable geometry."""

import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from .convert import dot, magnitude, runs, unit
from .skeleton import JOINTS, load_berd, load_kdae


ADJACENT = {
    frozenset((a, b))
    for a, b in (
        ("pelvis", "spine"), ("spine", "neck"), ("neck", "head"),
        *[pair for side in ("left", "right") for pair in (
            ("neck", f"{side}_collar"), (f"{side}_collar", f"{side}_shoulder"),
            (f"{side}_shoulder", f"{side}_elbow"), (f"{side}_elbow", f"{side}_wrist"),
            ("pelvis", f"{side}_hip"), (f"{side}_hip", f"{side}_knee"),
            (f"{side}_knee", f"{side}_ankle"),
        )],
    )
}


def sustained(values, fps, condition):
    return any((b-a) / fps >= 0.25 for a,b in runs(np.isfinite(values) & condition(values)))


def audit(rows, root):
    datasets = defaultdict(dict)
    for row in rows:
        ds = row["dataset"]
        person = row["subject"]
        skeleton = {"berd": load_berd, "kdae": load_kdae}[ds](root / row["path"])
        points = skeleton.positions
        hip = skeleton.joint("right_hip") - skeleton.joint("left_hip")
        hip[:, 1] = 0
        right = unit(hip)
        forward = np.stack((-right[:, 2], np.zeros(len(right)), right[:, 0]), axis=1)
        torso = magnitude(skeleton.joint("neck") - skeleton.joint("pelvis"))
        torso = torso[np.isfinite(torso) & (torso > 0.05)]
        if not len(torso):
            continue
        scale = np.median(torso)
        for i, j in combinations(range(len(JOINTS)), 2):
            left, other = JOINTS[i], JOINTS[j]
            key = f"{left}|{other}"
            metrics = datasets[ds].setdefault(key, {
                "adjacent": frozenset((left, other)) in ADJACENT, "valid_clips": 0,
                "distance_changes": 0, "near_clips": 0, "near_subjects": set(),
                "forward_switches": 0, "lateral_switches": 0, "height_switches": 0,
            })
            displacement = (points[:, i] - points[:, j]) / scale
            values = magnitude(displacement)
            valid = values[np.isfinite(values)]
            if len(valid) < 5:
                continue
            metrics["valid_clips"] += 1
            metrics["distance_changes"] += bool(np.ptp(np.percentile(valid, [5, 95])) >= 0.20)
            near = sustained(values, skeleton.fps, lambda x: x <= 0.43)
            if near:
                metrics["near_clips"] += 1
                metrics["near_subjects"].add(person)
            for name, projection in (("forward", dot(displacement, forward)),
                                     ("lateral", dot(displacement, right)), ("height", displacement[:, 1])):
                switch = sustained(projection, skeleton.fps, lambda x: x >= 0.12) and sustained(
                    projection, skeleton.fps, lambda x: x <= -0.12
                )
                metrics[f"{name}_switches"] += switch
    return {ds: {pair: {**metrics, "near_subjects": len(metrics["near_subjects"])}
                 for pair, metrics in data.items()} for ds, data in datasets.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    result = audit(rows, args.data_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({dataset: len(pairs) for dataset, pairs in result.items()})


if __name__ == "__main__":
    main()
