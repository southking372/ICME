"""Build matched-budget, label-blind questions and raw-geometry answer keys."""

import argparse
import json
from pathlib import Path

import numpy as np

from .confirm import field_group
from .convert import convert
from .skeleton import load_berd, load_kdae


QUESTIONS = {
    "wrists": ("How does the distance between the wrists change?", "increases", "decreases", 0.12),
    "head": ("How does the left wrist's distance to the head change?", "moves farther", "moves closer", 0.12),
    "stance": ("How does the side-to-side ankle separation change?", "widens", "narrows", 0.10),
    "yaw": ("Which way does the body turn?", "turns right", "turns left", 25.0),
}


def raw_geometry(skeleton):
    left, right = skeleton.joint("left_wrist"), skeleton.joint("right_wrist")
    hips = (skeleton.joint("right_hip") - skeleton.joint("left_hip"))[:, [0, 2]]
    length = np.linalg.norm(hips, axis=1)
    axes = np.divide(hips, length[:, None], out=np.full_like(hips, np.nan), where=length[:, None] > 1e-8)
    feet = (skeleton.joint("right_ankle") - skeleton.joint("left_ankle"))[:, [0, 2]]
    return {
        "wrists": np.linalg.norm(left - right, axis=1),
        "head": np.linalg.norm(left - skeleton.joint("head"), axis=1),
        "stance": np.abs((feet * axes).sum(axis=1)),
        "yaw": np.degrees(np.unwrap(np.arctan2(-hips[:, 1], hips[:, 0]))),
    }


def candidates(skeleton):
    time = skeleton.time
    items = {}
    for kind, values in raw_geometry(skeleton).items():
        threshold = QUESTIONS[kind][-1]
        for a in np.arange(0.1, skeleton.duration - 1.2, 0.4):
            b = a + 1.2
            edges = np.linspace(a, b, 5)
            parts = [values[(time >= start) & (time < end)] for start, end in zip(edges[:-1], edges[1:])]
            if any(len(part) < 2 or not np.isfinite(part).all() for part in parts):
                continue
            samples = [float(np.median(part)) for part in parts]
            delta = samples[-1] - samples[0]
            if abs(delta) < threshold or (np.diff(samples) * np.sign(delta) < -threshold * 0.20).any():
                continue
            key = kind, delta > 0
            if key not in items or abs(delta) > abs(items[key]["delta"]):
                items[key] = {"a": round(float(a), 2), "b": round(float(b), 2), "delta": round(delta, 4)}
    return items


def description(result, a, b, word_budget=80, timing="envelope"):
    entries = [event for event in result["events"] if event["t_end_s"] > a - 0.15 and event["t_start_s"] < b + 0.15]
    chosen = []
    for event in sorted(entries, key=lambda e: (-e["salience"], e["t_start_s"], e["rule_id"])):
        extent = event["t_start_s"], event["t_end_s"]
        if timing == "core":
            extent = event.get("transition_core_s", extent)
        line = f"{extent[0]:.2f}–{extent[1]:.2f}s {event['text']}"
        cost = len(line.split())
        if cost <= word_budget:
            chosen.append((extent[0], line))
            word_budget -= cost
    return [line for _, line in sorted(chosen)]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--data-root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=6128)
    cli.add_argument("--exclude-key", type=Path, help="Exclude raw clips used in an earlier question key")
    cli.add_argument("--timing-comparison", action="store_true",
                     help="Compare envelope versus core times for the same BERD-first event selection")
    args = cli.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    if args.exclude_key:
        excluded = {row["raw_clip"] for row in json.loads(args.exclude_key.read_text(encoding="utf-8"))}
        rows = [row for row in rows if row["path"] not in excluded]
    rng = np.random.default_rng(args.seed)
    packets = {"envelope": [], "core": []} if args.timing_comparison else {"angles": [], "enriched": []}
    keys = []
    for dataset, loader in (("berd", load_berd), ("kdae", load_kdae)):
        discovered = []
        group = [row for row in rows if row["dataset"] == dataset]
        for index in rng.permutation(len(group)):
            row = group[index]
            source = loader(args.data_root / row["path"])
            discovered.append((row["path"], source, candidates(source)))
        used = set()
        for kind, (question, positive, negative, _) in QUESTIONS.items():
            for answer in rng.permutation([True, False]):
                available = [row for row in discovered if row[0] not in used and (kind, answer) in row[2]]
                if not available:
                    raise ValueError(f"no unused clip supports {dataset}/{kind}/{answer}")
                name, source, proposals = available[0]
                used.add(name)
                truth = proposals[kind, answer]
                item = f"{dataset}-{sum(key['id'].startswith(dataset) for key in keys) + 1:02d}"
                flipped = bool(rng.integers(2))
                choices = [positive, negative]
                if flipped:
                    choices.reverse()
                a, b = truth["a"], truth["b"]
                keys.append({"id": item, "kind": kind, "raw_clip": name, **truth,
                             "answer": "A" if bool(answer) != flipped else "B"})
                common = {"id": item, "question": question, "time_s": [a, b],
                          "answers": dict(zip(("A", "B", "U"), [*choices, "insufficient evidence"]))}
                if args.timing_comparison:
                    result = convert(source, profile="berd-first")
                    for tag in packets:
                        packets[tag].append({**common, "description": description(result, a, b, timing=tag)})
                else:
                    enriched = convert(source)
                    overrides = {
                        field: {"enabled": False}
                        for field, spec in enriched["fields"].items()
                        if field_group(field, spec) != "base" and spec["enabled"]
                    }
                    angles = convert(source, overrides)
                    for tag, result in (("angles", angles), ("enriched", enriched)):
                        packets[tag].append({**common, "description": description(result, a, b)})
    args.out.mkdir(parents=True, exist_ok=True)
    for name, records in (*packets.items(), ("answer_key", keys)):
        (args.out / f"{name}.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
