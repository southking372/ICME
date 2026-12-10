"""Train a one-layer CNN on the original 0.1 s sequence and official splits."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from .audit import EMOTIONS
from .confirm import macro_f1
from .convert import VERSION, align, grid_edges, measure
from .export import LOADERS, validate_manifest
from .sequence_emotion import CNN_SEEDS, channel_standardization, temporal_cnn


def read_clip(item):
    row, path = item
    skeleton = LOADERS[row["dataset"]](path)
    edges = grid_edges(skeleton)
    channels, _ = measure(skeleton)
    values = np.stack([align(source, skeleton, edges)[0] for _, source in channels.values()], axis=1)
    return list(channels), np.round(values, 6)


def load_sequences(items, workers):
    records = []
    fields = None
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        for i, ((row, _), (channels, series)) in enumerate(zip(items, pool.map(read_clip, items, chunksize=8)), 1):
            if fields is None:
                fields = channels
            elif fields != channels:
                raise ValueError("inconsistent channel order")
            records.append((row, series))
            if i % 500 == 0 or i == len(items):
                print(f"{row['dataset']} extraction {i}/{len(items)}", flush=True)
    return fields, records


def tensor_inputs(series, center, scale, device):
    import torch

    longest = max(map(len, series))
    values = np.zeros((len(series), len(center), longest), np.float32)
    mask = np.zeros((len(series), longest), bool)
    for i, frames in enumerate(series):
        length = len(frames)
        values[i, :, :length] = np.nan_to_num((frames - center) / scale, nan=0).T
        mask[i, :length] = True
    return torch.from_numpy(values).to(device), torch.from_numpy(mask).to(device)


def scores(actual, predicted):
    return {
        "accuracy": float(np.mean(actual == predicted)),
        "macro_f1": macro_f1(actual, predicted),
        "confusion": [np.bincount(predicted[actual == y], minlength=len(EMOTIONS)).tolist()
                      for y in range(len(EMOTIONS))],
    }


def train_models(corpus, records, device, epochs, batch_size):
    import torch
    from torch import nn

    train, test = ([record for record in records if record[0]["split"] == split] for split in ("train", "test"))
    if not train or not test or len(train) + len(test) != len(records):
        raise ValueError("expected nonempty train and test splits")
    train_rows, train_series = zip(*train)
    test_rows, test_series = zip(*test)
    center, scale = channel_standardization(np.concatenate(train_series))
    x, x_mask = tensor_inputs(train_series, center, scale, device)
    z, z_mask = tensor_inputs(test_series, center, scale, device)
    y = torch.tensor([row["label"] for row in train_rows], device=device)
    actual = np.array([row["label"] for row in test_rows])
    runs, seed_probs = [], []
    for seed in CNN_SEEDS:
        torch.manual_seed(seed)
        model = temporal_cnn(len(center)).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        for epoch in range(1, epochs + 1):
            for batch in torch.randperm(len(train), device=device).split(batch_size):
                opt.zero_grad()
                loss = nn.functional.cross_entropy(model(x[batch], x_mask[batch]), y[batch])
                loss.backward()
                opt.step()
            if epoch in {1, epochs} or epoch % 10 == 0:
                print(f"{corpus} seed {seed} epoch {epoch}/{epochs}", flush=True)
        with torch.no_grad():
            probabilities = np.concatenate([
                model(values, mask).softmax(dim=1).cpu().numpy()
                for values, mask in zip(z.split(batch_size), z_mask.split(batch_size))
            ])
        seed_probs.append(probabilities)
        run = scores(actual, probabilities.argmax(axis=1))
        runs.append({"seed": seed, **run})
        print(f"{corpus} seed {seed} macro F1 {run['macro_f1']:.4f}", flush=True)
    return {
        "train_clips": len(train), "test_clips": len(test),
        "train_subjects": len({row["subject"] for row in train_rows}),
        "test_subjects": len({row["subject"] for row in test_rows}),
        "train_class_counts": dict(Counter(row["label"] for row in train_rows)),
        "test_class_counts": dict(Counter(row["label"] for row in test_rows)),
        "n_train_slots": [min(map(len, train_series)), max(map(len, train_series))],
        "n_test_slots": [min(map(len, test_series)), max(map(len, test_series))],
        "runs": runs,
        "mean_single_model_macro_f1": float(np.mean([r["macro_f1"] for r in runs])),
        "mean_single_model_accuracy": float(np.mean([r["accuracy"] for r in runs])),
        "ensemble": scores(actual, np.mean(seed_probs, axis=0).argmax(axis=1)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    import torch

    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == "cuda":
        gpu = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_per_process_memory_fraction(0.12, device=gpu)

    rows = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    inputs = validate_manifest(rows, args.data_root)
    report = {
        "ruleset_version": VERSION, "classes": EMOTIONS, "sequence_order": "chronological",
        "epochs": args.epochs, "batch_size": args.batch_size, "device": args.device, "datasets": {},
    }
    for corpus in sorted({row["dataset"] for row in rows}):
        fields, records = load_sequences([x for x in inputs if x[0]["dataset"] == corpus], args.workers)
        if "channels" in report and report["channels"] != fields:
            raise ValueError("channel order differs between datasets")
        report["channels"] = fields
        report["datasets"][corpus] = train_models(corpus, records, device, args.epochs, args.batch_size)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
