"""Align skeleton and TSTM probabilities by clip ID, then validate late fusion."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

from .confirm import macro_f1, paired_interval
from .full_sequence_cnn import scores
from .sequence_cnn_search import BATCH_SIZE, Configuration, Classifier, prepare_tensors


MODELS = {
    "region-aware": "DIEMA",
    "stgcn-official": "ST-GCN",
    "sstgcn-2s": "SST-GCN",
}
KDAE_VALIDATION = {"F10", "F11", "M02"}
TSTM_OPTIONS = {"berd": (48, (5, 10, 15, 20, 25)), "kdae": (64, (5, 10, 15, 20, 25))}
SEED = 42


def clip_id(dataset, path):
    path = Path(path)
    return f"{path.parent.name}:{path.stem}" if dataset == "berd" else path.stem


def align(root, manifest, cache, dataset):
    sys.path.insert(0, str(root))
    from preprocess import packed_records

    rows = [r for r in json.loads(manifest.read_text(encoding="utf-8")) if r["dataset"] == dataset]
    with np.load(cache, allow_pickle=False) as archive:
        data = {key: archive[key] for key in ("raw", "raw_len", "roles", "labels", "subjects")}
    if (len(rows) != len(data["labels"]) or
            not all(np.array_equal(data[key], [row[col] for row in rows])
                    for key, col in (("roles", "split"), ("labels", "label"), ("subjects", "subject")))):
        raise ValueError("TSTM cache is not in manifest order")
    ids = np.array([clip_id(dataset, row["path"]) for row in rows])
    lookup = {identity: i for i, identity in enumerate(ids)}
    if len(lookup) != len(rows):
        raise ValueError("duplicate TSTM clip ID")
    packed = packed_records(dataset.upper())
    x = {}
    datasets = {kind: [] for kind in ("train", "val", "test")}
    for filename in ("TRAIN.NPY", "test.npy"):
        array = np.load(root / "processed" / dataset.upper() / filename, allow_pickle=False, mmap_mode="r")
        source = packed[filename]
        if len(array) != len(source):
            raise ValueError("packed skeleton row count mismatch")
        for i, (path, label, role) in enumerate(source):
            identity = clip_id(dataset, path)
            row_index = lookup[identity]
            row = rows[row_index]
            if (int(array["y"][i]) != label or row["label"] != label or row["split"] != role
                    or Path(row["path"]).parts != path.relative_to(root / "Dataset").parts):
                raise ValueError(f"source mismatch for {identity}")
            if bool(array["is_val"][i]) != (role == "val"):
                raise ValueError(f"packed validation role mismatch for {identity}")
            if dataset == "kdae" and role == "train" and row["subject"] in KDAE_VALIDATION:
                role = "val"
            datasets[role].append((filename, i, row_index))
        x[filename] = array
    indices = {role: np.array([i for _, _, i in entries]) for role, entries in datasets.items()}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        if np.intersect1d(data["subjects"][indices[left]], data["subjects"][indices[right]]).size:
            raise ValueError(f"{left} and {right} overlap by subject")
    if sum(map(len, indices.values())) != len(rows):
        raise ValueError("packed files do not cover all TSTM clips")
    return data, ids, indices, x, datasets


def output_scores(output):
    if isinstance(output, dict):
        logits = output["logits"].float()
        return logits.clamp_min(1e-10).log() if "stream_logits" in output else logits
    return (output[0] if isinstance(output, (tuple, list)) else output).float()


def skeleton_tensors(aligned, device):
    data, _, indices, arrays, role_indices = aligned
    result = {}
    for role, positions in role_indices.items():
        indices_by_file = {}
        for filename, i, _ in positions:
            indices_by_file.setdefault(filename, []).append(i)
        poses = np.concatenate([arrays[filename]["x"][points] for filename, points in indices_by_file.items()])
        x = torch.from_numpy(poses).to(device)
        n, c, t, v = x.shape
        if t != 64:
            x = F.interpolate(x.permute(0, 1, 3, 2).reshape(n, c * v, t),
                              size=64, mode="linear", align_corners=True).reshape(n, c, v, 64).transpose(-1, -2)
        result[role] = (x.contiguous(), torch.from_numpy(data["labels"][indices[role]]).to(device))
    return result


def baseline(root, dataset, name, aligned, device, epochs):
    from models import build_model

    data, _, indices, _, _ = aligned
    inputs = skeleton_tensors(aligned, device)
    model = build_model(name, {"num_nodes": inputs["train"][0].shape[-1], "frames": 64, "dataset": dataset}).to(device)
    source = None
    if dataset == "kdae":
        source = root / "experiments" / "slim_kdae_finetune" / f"{MODELS[name]}_42"
    elif name == "stgcn-official":
        source = root / "experiments" / "slim_berd" / "E0_42"
    amp = device.type == "cuda"
    if source is not None:
        configuration = json.loads((source / "config.json").read_text(encoding="utf-8"))
        if (configuration["baseline"] != name or "fixed validation Macro-F1" not in configuration["checkpoint_selection"]
                or configuration["smoke"] or (dataset == "kdae" and set(configuration["val_actors"]) != KDAE_VALIDATION)):
            raise ValueError(f"unmatched checkpoint protocol: {source}")
        amp = amp and configuration["bf16"]

    def evaluate(role):
        model.eval()
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            return torch.cat([output_scores(model(x)) for x in inputs[role][0].split(32)]).cpu().numpy()

    if source is not None:
        saved = torch.load(source / "best.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        epoch = saved["epoch"]
        reference = float(saved["val_macro_f1"])
        meta = {"checkpoint": str(source.relative_to(root) / "best.pt"), "epoch": epoch, "saved_val_macro_f1": reference}
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
        best, x, y = None, *inputs["train"]
        for epoch in range(1, epochs + 1):
            model.train()
            for batch in torch.randperm(len(x), device=device).split(32):
                opt.zero_grad()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    outcome = model(x[batch])
                    stream = outcome.get("stream_logits") if isinstance(outcome, dict) else None
                    loss = (sum(F.cross_entropy(v, y[batch]) for v in stream)
                            if stream is not None else F.cross_entropy(output_scores(outcome), y[batch]))
                loss.backward()
                opt.step()
            if epoch in {1, epochs} or epoch % 5 == 0:
                val = macro_f1(data["labels"][indices["val"]], evaluate("val").argmax(axis=1))
                if best is None or val > best[0]:
                    best = (val, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
                print(f"{dataset} {name} epoch {epoch}/{epochs} val {val:.4f}", flush=True)
        model.load_state_dict(best[2])
        meta = {"checkpoint": "trained_for_this_comparison", "epoch": best[1], "epochs_budget": epochs,
                "saved_val_macro_f1": best[0]}
    return evaluate("val"), evaluate("test"), meta


def tstm(dataset, aligned, device):
    data, _, indices, _, _ = aligned
    width, milestones = TSTM_OPTIONS[dataset]
    fitting = indices["train"]
    target = np.r_[indices["val"], indices["test"]]
    x, mask, y, channels, _ = prepare_tensors(data, fitting, target, "raw", device)
    model = Classifier(channels, Configuration("raw", width=width)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    va = torch.arange(len(fitting), len(fitting) + len(indices["val"]), device=device)
    te = torch.arange(len(fitting) + len(indices["val"]), len(y), device=device)

    def evaluate(take):
        model.eval()
        with torch.no_grad():
            return torch.cat([model(x[i].transpose(1, 2), mask[i]) for i in take.split(BATCH_SIZE)]).cpu().numpy()

    best, curve = None, {}
    for epoch in range(1, max(milestones) + 1):
        model.train()
        for i in torch.randperm(len(fitting), device=device).split(BATCH_SIZE):
            opt.zero_grad()
            F.cross_entropy(model(x[i].transpose(1, 2), mask[i]), y[i]).backward()
            opt.step()
        if epoch in milestones:
            score = macro_f1(data["labels"][indices["val"]], evaluate(va).argmax(axis=1))
            curve[epoch] = score
            if best is None or score > best[0]:
                best = (score, epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    return evaluate(va), evaluate(te), {"width": width, "epoch": best[1], "validation_curve": curve}


def softmax(logits, temperature):
    logits = logits / temperature
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


def fuse(baseline_path, tstm_path):
    with np.load(baseline_path, allow_pickle=False) as b, np.load(tstm_path, allow_pickle=False) as t:
        for field in ("ids_val", "ids_test", "labels_val", "labels_test", "subjects_val", "subjects_test"):
            if not np.array_equal(b[field], t[field]):
                raise ValueError(f"unaligned branch file: {field}")
        v, y, people = b["labels_val"], b["labels_test"], b["subjects_test"]
        def calibration(branch):
            grid = (0.5, 0.75, 1., 1.5, 2., 3., 4.)
            temp = min(grid, key=lambda x: -np.log(softmax(branch["logits_val"], x)[np.arange(len(v)), v].clip(1e-10)).mean())
            return temp, softmax(branch["logits_val"], temp), softmax(branch["logits_test"], temp)
        bt, bv, bp = calibration(b)
        tt, tv, tp = calibration(t)
        choices = [(w, macro_f1(v, ((1 - w) * bv + w * tv).argmax(axis=1))) for w in np.linspace(0, 1, 11)]
        w, _ = max(choices, key=lambda item: item[1])
        base, standalone = bp.argmax(axis=1), tp.argmax(axis=1)
        result = ((1 - w) * bp + w * tp).argmax(axis=1)
        return {
            "baseline_metadata": json.loads(b["metadata"].item()), "tstm_metadata": json.loads(t["metadata"].item()),
            "validation_n": len(v), "test_n": len(y), "test_subjects": len(set(people)),
            "baseline_temperature": bt, "tstm_temperature": tt, "tstm_weight": float(w),
            "validation_curve": [[float(weight), score] for weight, score in choices],
            "baseline": scores(y, base), "tstm": scores(y, standalone), "fusion": scores(y, result),
            "delta_macro_f1": macro_f1(y, result) - macro_f1(y, base),
            "paired_subject_bootstrap_95": paired_interval(y, base, result, people, 271128),
        }


def summarize(directory, output):
    report = {
        "tstm_representation": "61 channels, original 0.1 s order",
        "fusion": "convex average of temperature-scaled clip probabilities",
        "datasets": {},
    }
    for dataset in ("berd", "kdae"):
        motion = directory / f"{dataset}-tstm.npz"
        report["datasets"][dataset] = {
            model: fuse(directory / f"{dataset}-{model}.npz", motion) for model in MODELS
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def main():
    if sys.argv[1:2] == ["compare"]:
        parser = argparse.ArgumentParser(description="Compare branches using validation-only weights.")
        parser.add_argument("compare", choices=("compare",))
        parser.add_argument("directory", type=Path)
        parser.add_argument("--out", type=Path, required=True)
        options = parser.parse_args()
        summarize(options.directory, options.out)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--dataset", choices=("berd", "kdae"), required=True)
    parser.add_argument("--branch", choices=(*MODELS, "tstm"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.16, device=device)
    aligned = align(args.root, args.manifest, args.cache, args.dataset)
    data, ids, indices, _, _ = aligned
    if args.branch == "tstm":
        val, test, metadata = tstm(args.dataset, aligned, device)
    else:
        val, test, metadata = baseline(args.root, args.dataset, args.branch, aligned, device, args.epochs)
    if not np.isfinite(val).all() or not np.isfinite(test).all():
        raise ValueError("non-finite output scores")
    arrays = {"logits_val": val, "logits_test": test, "metadata": json.dumps(metadata)}
    for role in ("val", "test"):
        i = indices[role]
        arrays.update({f"ids_{role}": ids[i], f"labels_{role}": data["labels"][i], f"subjects_{role}": data["subjects"][i]})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    print(args.dataset, args.branch, metadata, "validation",
          macro_f1(arrays["labels_val"], val.argmax(axis=1)), flush=True)


if __name__ == "__main__":
    main()
