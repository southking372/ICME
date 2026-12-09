"""Train and evaluate SLiM on the KDAE actor split."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from models import EmotionModel, load_encoder
from preprocess import CLASSES

LABELS = list(range(len(CLASSES)))


class Skeletons(Dataset):
    def __init__(self, data, split, smoke=False):
        filename = "test.npy" if split == "test" else "TRAIN.NPY"
        self.records = np.load(data / filename, mmap_mode="r", allow_pickle=False)
        if split == "test":
            indices = np.arange(len(self.records))
        else:
            indices = np.flatnonzero(self.records["is_val"] == (split == "val"))
        self.indices = (
            np.concatenate([indices[self.records["y"][indices] == label][:2] for label in LABELS])
            if smoke else indices
        )
        if not len(self.indices):
            raise ValueError(f"Empty {split} split. Prepare the actor splits with preprocess.py.")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.records[self.indices[i]]
        return torch.from_numpy(row["x"].copy()), int(row["y"])


def encoder_stage(mode, epoch, smoke):
    if mode == "probe":
        return "head_only", 0
    if mode == "partial":
        return "partial", 2
    if mode == "progressive":
        head_epochs, full_epoch = (1, 3) if smoke else (5, 21)
        if epoch <= head_epochs:
            return "head_only", 0
        if epoch < full_epoch:
            return "partial", 2
    return "full", None


@torch.no_grad()
def predict(model, data, device, amp):
    model.eval()
    labels, predictions = [], []
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
        for x, y in data:
            scores = model(x.to(device))
            labels.extend(y.tolist())
            predictions.extend(scores.argmax(1).tolist())
    return labels, predictions


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def train(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    epochs = 3 if args.smoke and args.mode == "progressive" else 1 if args.smoke else args.epochs
    encoder = load_encoder(args.slim, args.weights, pretrained=args.mode != "scratch")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(args.seed)
        model = EmotionModel(encoder).to(device)
    groups = [{"params": model.head.parameters(), "lr": args.head_lr}]
    if args.mode != "probe":
        lr = args.head_lr if args.mode == "scratch" else args.encoder_lr
        groups.insert(0, {"params": model.encoder.parameters(), "lr": lr})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)

    def loader(split):
        return DataLoader(
            Skeletons(args.data, split, args.smoke), batch_size=args.batch_size,
            shuffle=split == "train", generator=torch.Generator().manual_seed(args.seed),
            pin_memory=device.type == "cuda",
        )

    training, validation = loader("train"), loader("val")
    args.output.mkdir(parents=True, exist_ok=False)
    save_json(args.output / "config.json", {**vars(args), "epochs": epochs, "bf16": amp}
              | {key: str(value) for key, value in vars(args).items() if isinstance(value, Path)})
    history = []
    best_score = -1.0
    best_file = args.output / "best.pt"
    for epoch in range(1, epochs + 1):
        stage, last_blocks = encoder_stage(args.mode, epoch, args.smoke)
        model.set_encoder_stage(last_blocks)
        model.train()
        loss_total = 0.0
        for x, y in training:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss = F.cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(y)

        y, predictions = predict(model, validation, device, amp)
        score = f1_score(y, predictions, labels=LABELS, average="macro", zero_division=0)
        row = dict(epoch=epoch, stage=stage, train_loss=loss_total / len(training.dataset),
                   val_macro_f1=score)
        history.append(row)
        if score > best_score and (args.mode != "progressive" or stage != "head_only"):
            best_score = score
            torch.save({"model": model.state_dict(), **row}, best_file)
        save_json(args.output / "history.json", history)
        print(json.dumps(row), flush=True)

    selected = torch.load(best_file, map_location=device, weights_only=True)
    model.load_state_dict(selected["model"])
    split = "val" if args.smoke else "test"
    y, predictions = predict(model, validation if args.smoke else loader("test"), device, amp)
    report = classification_report(y, predictions, labels=LABELS, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    metrics = dict(split=split, samples=len(y), epoch=selected["epoch"],
                   accuracy=accuracy_score(y, predictions), macro_f1=report["macro avg"]["f1-score"],
                   weighted_f1=report["weighted avg"]["f1-score"], per_class=report,
                   confusion_matrix=confusion_matrix(y, predictions, labels=LABELS).tolist())
    save_json(args.output / "metrics.json", metrics)
    print(f"{split}: accuracy={metrics['accuracy']:.2%}, macro-F1={metrics['macro_f1']:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slim", type=Path, required=True, help="Path to the official SLiM checkout")
    parser.add_argument("--data", type=Path, default=Path("processed/KDAE"))
    parser.add_argument("--weights", type=Path, help="Local NTU-60 XSub checkpoint directory")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("scratch", "probe", "full", "partial", "progressive"),
                        default="progressive")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--encoder-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.mode == "progressive" and args.epochs < 6 and not args.smoke:
        parser.error("Progressive runs need at least six epochs")
    train(args)
