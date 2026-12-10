"""Prepare aligned numeric channels and deterministic variable-length event segments."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .convert import convert
from .export import LOADERS, validate_manifest
from .three_layer import FLEXION_BANDS, PROFILE


def state_key(event):
    key = event["template_id"]
    if event["state_id"] == "hold":
        for joint, (lower, upper) in FLEXION_BANDS.items():
            if event["rule_id"].endswith(f"_{joint}_flex"):
                angle = event["hold_angle_deg"]
                band = "nearly_straight" if angle < lower else "bent" if angle < upper else "deeply_bent"
                return key + "." + band
    return key


def event_segments(result):
    """Create a span at each change in the set of active rule states."""
    edges = result["grid_edges_s"]
    edits = defaultdict(Counter)
    for event in result["events"]:
        edits[event["t_start_s"]][state_key(event)] += 1
        edits[event["t_end_s"]][state_key(event)] -= 1
    active = Counter()
    boundaries = sorted(set(edits) | {edges[0], edges[-1]})
    spans = []
    for a, b in zip(boundaries, boundaries[1:]):
        active.update(edits[a])
        states = tuple(sorted(key for key, count in active.items() if count > 0))
        if spans and spans[-1][2] == states:
            spans[-1] = (spans[-1][0], b, states)
        else:
            spans.append((a, b, states))
    return spans


def read_clip(item):
    row, path = item
    result = convert(LOADERS[row["dataset"]](path), profile=PROFILE)
    fields = list(result["values"])
    values = np.array(list(result["values"].values()), dtype=np.float32).T
    return fields, values, event_segments(result)


def prepare(root, rows, destination, workers):
    inputs = validate_manifest(rows, root)
    destination.mkdir(parents=True, exist_ok=True)
    for corpus in sorted({row["dataset"] for row in rows}):
        items = [item for item in inputs if item[0]["dataset"] == corpus]
        prepared, fields = [], None
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            for index, (names, values, spans) in enumerate(pool.map(read_clip, items, chunksize=6), 1):
                if fields is None:
                    fields = names
                elif fields != names:
                    raise ValueError("inconsistent numeric columns")
                prepared.append((values, spans))
                if index % 500 == 0 or index == len(items):
                    print(f"{corpus} prepare {index}/{len(items)}", flush=True)
        # IDs are fitted from non-test observations only.
        tokens = sorted({key for (row, _), (_, seq) in zip(items, prepared)
                         if row["split"] == "train" for _, _, keys in seq for key in keys})
        lookup = {key: i for i, key in enumerate(tokens)}
        raw_len = np.array([len(x) for x, _ in prepared])
        event_len = np.array([len(y) for _, y in prepared])
        raw = np.full((len(items), max(raw_len), len(fields)), np.nan, np.float32)
        # Extra channels are unknown state and short / medium / long duration.
        events = np.zeros((len(items), max(event_len), len(tokens) + 4), np.uint8)
        for i, (values, seq) in enumerate(prepared):
            raw[i, :len(values)] = values
            for j, (a, b, keys) in enumerate(seq):
                for key in keys:
                    events[i, j, lookup.get(key, len(tokens))] = 1
                length = round(b - a, 6)
                events[i, j, len(tokens) + 1 + (0 if length <= 0.3 else 1 if length <= 1.0 else 2)] = 1
        temporary = destination / f"{corpus}.partial.npz"
        np.savez_compressed(
            temporary, raw=raw, raw_len=raw_len, events=events, event_len=event_len,
            labels=[row["label"] for row, _ in items], roles=[row["split"] for row, _ in items],
            subjects=[row["subject"] for row, _ in items], fields=fields, tokens=tokens,
        )
        example = next(i for i, (row, _) in enumerate(items) if row["split"] == "train")
        (destination / f"{corpus}.example.json").write_text(json.dumps({
            "states": tokens, "spans": [{"start_s": a, "end_s": b, "states": states}
                                     for a, b, states in prepared[example][1]],
        }, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination / f"{corpus}.npz")
        print(f"{corpus} cache ready", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    prepare(args.data_root, rows, args.out, args.workers)


if __name__ == "__main__":
    main()
