"""Hard time-aligned fusion of TSTM 0.1 s measurements with skeleton frames.

Motivation
----------
TSTM layer-3 numeric channels are a uniform 10 Hz series over a clip (slot k
covers [0.1k, 0.1(k+1)) s); the skeleton tensors are 64 uniformly resampled
frames over the same clip.  Both are therefore on a known timeline from the
clip start, so the motion channels can be linearly resampled onto the 64
skeleton frames (normalised time, mask-aware).  This module fuses the two
streams *at each time step* before pooling, instead of concatenating two
already-pooled clip vectors.

Arms
----
temporal : skeleton sequence tapped before the backbone's global pooling
           + aligned 61-channel motion, per-frame fusion, small temporal
           conv stack, masked mean, concatenated with the native clip
           feature before the classifier.
clip     : the existing JointClassifier('skeleton_cnn') with the fixed
           historically best `w48do` motion CNN; this is the clip-level
           concatenate baseline under the exact same splits and seeds.

Protocol
--------
Training from scratch, 60 epochs, AdamW, batch 32, BF16 autocast, identical
to the joint-concatenate search.  Both the clean VAL-selected test score and
the oracle TEST-peak are recorded; only VAL-selected is a reportable number.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .bone_peak_fusion import scores
from .classical_readouts import atomic_json, sha256
from .joint_models import build_joint, load_bone_source
from .strong_readout_search import CONFIGS


ARMS = ("temporal", "clip")
TAP = {"sstgcn-2s": 3, "stgcn-official": 3}
# Channel width of each block output, used when a later tap is requested.
SSTGCN_WIDTHS = (32, 32, 32, 32, 64, 64, 64, 128, 128, 128)
STGCN_WIDTHS = (64, 64, 64, 64, 128, 128, 128, 256, 256, 256)


def sequence_width(name: str, tap: int) -> int:
    if name == "sstgcn-2s":
        return 2 * SSTGCN_WIDTHS[tap]
    if name == "stgcn-official":
        return STGCN_WIDTHS[tap]
    raise ValueError(name)


# --------------------------------------------------------------------------- data
def load_cache(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as a:
        cache = {}
        for split in ("train", "val", "test"):
            cache[split] = {k: np.array(a[f"{split}_{k}"]) for k in
                            ("skeleton", "raw", "mask", "qwen_mean", "labels",
                             "clip_ids", "subjects")}
    for split, row in cache.items():
        n = len(row["labels"])
        if any(len(v) != n for v in row.values()) or not n:
            raise ValueError(f"{split}: row count mismatch")
        if len(set(row["clip_ids"])) != n:
            raise ValueError(f"{split}: duplicate clip ids")
    return cache


def align_motion(raw: np.ndarray, mask: np.ndarray, frames: int = 64) -> np.ndarray:
    """Linearly resample each clip's valid 10 Hz slots onto `frames` points.

    Source slots are treated as uniformly spaced over [0, 0.1*S); target
    frames are uniformly spaced over the same span.  `align_corners=False`
    maps target cell edges to source cell edges, i.e. frame j sits at
    (j+0.5)/frames of the clip, matching the skeleton resampling convention.
    Invalid padded slots (mask=0) never enter the interpolation.
    """
    out = np.zeros((len(raw), frames, raw.shape[2]), np.float32)
    for i in range(len(raw)):
        valid = int(mask[i].sum())
        if valid <= 0:
            continue
        series = torch.from_numpy(raw[i, :valid]).T.unsqueeze(0)  # (1, C, S)
        series = F.interpolate(series, size=frames, mode="linear", align_corners=False)
        out[i] = series[0].T.numpy()
    return out


def prepare(path: Path, device: torch.device, frames: int = 64,
            shuffle_motion: bool = False) -> dict:
    cache = load_cache(path)
    for split, row in cache.items():
        row["motion64"] = align_motion(row["raw"], row["mask"], frames)
        if shuffle_motion:
            rng = np.random.default_rng(20261130)
            for i in range(len(row["motion64"])):
                row["motion64"][i] = row["motion64"][i][rng.permutation(frames)]
        row["tensors"] = {
            "skeleton": torch.from_numpy(row["skeleton"]).float().to(device),
            "motion64": torch.from_numpy(row["motion64"]).float().to(device),
            "raw": torch.from_numpy(row["raw"]).float().to(device),
            "mask": torch.from_numpy(row["mask"]).bool().to(device),
            "qwen_mean": torch.from_numpy(row["qwen_mean"]).float().to(device),
            "labels": torch.from_numpy(row["labels"]).long().to(device),
        }
    return cache


# -------------------------------------------------------------------------- model
class ResConv(nn.Module):
    def __init__(self, channels: int, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=dilation,
                              dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, x):
        return x + F.gelu(self.bn(self.conv(x)))


class SkeletonSequence(nn.Module):
    """Native backbone with its classifier removed, returning clip + sequence."""

    def __init__(self, name: str, num_nodes: int, dataset: str, bone_root: str,
                 tap: int | None = None):
        super().__init__()
        self.name = name
        self.tap = TAP[name] if tap is None else tap
        self.net = load_bone_source(bone_root).build_model(
            name, dict(num_nodes=num_nodes, frames=64, dataset=dataset))
        self._captured: dict[str, torch.Tensor] = {}
        self._handles = []

        if name == "region-aware":
            self.clip_dim = self.net.fc.in_features          # 6 parts x 160
            self.net.fc = nn.Identity()
            self.parts = list(self.net.part_names)
            for i, part in enumerate(self.parts):
                self._handles.append(self.net.branches[part].register_forward_hook(
                    self._hook(f"p{i}")))
            self.seq_dim = self.clip_dim
        elif name == "stgcn-official":
            self.clip_dim = self.net.network.fcn.in_channels  # 256
            self.net.network.fcn = nn.Identity()
            block = self.net.network.st_gcn_networks[self.tap]
            self._handles.append(block.register_forward_hook(self._hook("s")))
            self.seq_dim = sequence_width(name, self.tap)
        elif name == "sstgcn-2s":
            self.clip_dim = (self.net.joint_stream.fcn.in_features
                             + self.net.bone_stream.fcn.in_features)   # 256
            self.net.joint_stream.fcn = nn.Identity()
            self.net.bone_stream.fcn = nn.Identity()
            for key, stream in (("j", self.net.joint_stream), ("b", self.net.bone_stream)):
                self._handles.append(stream.blocks[self.tap].register_forward_hook(
                    self._hook(key)))
            self.seq_dim = sequence_width(name, self.tap)
        else:
            raise ValueError(name)

    def _hook(self, key):
        def fn(_module, _inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            self._captured[key] = output
        return fn

    def _clip(self, x):
        if self.name == "region-aware":
            return self.net(x)["features"]
        if self.name == "stgcn-official":
            return self.net(x).flatten(1)
        joint = self.net.joint_stream(x)[1]
        bone = self.net.bone_stream(x - x.index_select(-1, self.net.parents))[1]
        return torch.cat((joint, bone), 1)

    def forward(self, x):
        self._captured = {}
        clip = self._clip(x)
        if self.name == "region-aware":
            seq = torch.cat([self._captured[f"p{i}"] for i in range(len(self.parts))], 1)
        elif self.name == "stgcn-official":
            seq = self._captured["s"].mean(-1)
        else:
            seq = torch.cat([self._captured["j"].mean(-1),
                             self._captured["b"].mean(-1)], 1)
        return clip, seq


class TemporalFusion(nn.Module):
    def __init__(self, name, num_nodes, dataset, bone_root, dim=128,
                 motion_channels=61, dropout=0.3, tap=None):
        super().__init__()
        self.skel = SkeletonSequence(name, num_nodes, dataset, bone_root, tap=tap)
        self.clip_proj = nn.Sequential(
            nn.Linear(self.skel.clip_dim, dim), nn.LayerNorm(dim),
            nn.GELU(), nn.Dropout(dropout))
        self.seq_proj = nn.Sequential(
            nn.Conv1d(self.skel.seq_dim, dim, 1, bias=False),
            nn.BatchNorm1d(dim), nn.GELU())
        self.motion_proj = nn.Sequential(
            nn.Conv1d(motion_channels, dim, 1, bias=False),
            nn.BatchNorm1d(dim), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Conv1d(2 * dim, dim, 1, bias=False),
            nn.BatchNorm1d(dim), nn.GELU(),
            ResConv(dim, 1), ResConv(dim, 2))
        self.head = nn.Sequential(
            nn.Linear(2 * dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, 7))

    def forward(self, skeleton, motion64):
        clip, seq = self.skel(skeleton)
        motion = motion64.transpose(1, 2)
        if motion.size(-1) != seq.size(-1):
            motion = F.adaptive_avg_pool1d(motion, seq.size(-1))
        h = torch.cat([self.seq_proj(seq), self.motion_proj(motion)], 1)
        h = self.fuse(h).mean(-1)
        return self.head(torch.cat([self.clip_proj(clip), h], 1))

    def parameter_groups(self, lr=1e-3, fusion_lr=None):
        skeleton_ids = {id(p) for p in self.skel.parameters()}
        rest = [p for p in self.parameters() if id(p) not in skeleton_ids]
        return [dict(params=list(self.skel.parameters()), lr=lr, name="skeleton"),
                dict(params=rest, lr=lr if fusion_lr is None else fusion_lr, name="fusion")]

    def gradient_sums(self):
        return {
            "skeleton": sum(float(p.grad.detach().float().abs().sum())
                            for p in self.skel.parameters() if p.grad is not None),
            "fusion": sum(float(p.grad.detach().float().abs().sum())
                          for p in self.parameters()
                          if id(p) not in {id(q) for q in self.skel.parameters()}
                          and p.grad is not None),
        }


# ----------------------------------------------------------------------- training
def evaluate(model, row, arm, device, batch_size):
    model.eval()
    out = []
    t = row["tensors"]
    batch_size = max(batch_size, 128)
    with torch.inference_mode():
        for start in range(0, len(row["labels"]), batch_size):
            sl = slice(start, start + batch_size)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if arm == "temporal":
                    logits = model(t["skeleton"][sl], t["motion64"][sl])
                else:
                    logits = model(t["skeleton"][sl], t["raw"][sl],
                                   t["mask"][sl], t["qwen_mean"][sl])
            out.append(logits.float().softmax(1).cpu().numpy())
    prob = np.concatenate(out)
    f1, acc = scores(prob.argmax(1), row["labels"])
    return prob, dict(macro_f1=float(f1), accuracy=float(acc))


def train_job(job, caches, bone_root, device, epochs, batch_size, limit_batches):
    import torch as T

    seed = job["seed"]
    random.seed(seed)
    np.random.seed(seed)
    T.manual_seed(seed)
    if device.type == "cuda":
        T.cuda.manual_seed_all(seed)

    cache = caches[job["dataset"]]
    num_nodes = cache["train"]["skeleton"].shape[-1]
    if job["arm"] == "temporal":
        model = TemporalFusion(job["bone"], num_nodes, job["dataset"], bone_root,
                               tap=job.get("tap")).to(device)
        groups = model.parameter_groups(1e-3, job.get("fusion_lr", 1e-3))
    else:
        config = next(c for c in CONFIGS if c["name"] == "w48do")
        model = build_joint(job["bone"], "skeleton_cnn", config, num_nodes,
                            job["dataset"], bone_root).to(device)
        groups = model.parameter_groups(backbone_lr=1e-3, cnn_lr=config["lr"], head_lr=1e-3)

    opt = T.optim.AdamW(groups, weight_decay=0.01)
    row = dict(job=job, parameters=sum(p.numel() for p in model.parameters()),
               parameter_groups=[dict(name=g.get("name"), lr=g["lr"],
                                      parameters=sum(p.numel() for p in g["params"]))
                                 for g in groups],
               curve=[], complete=False)
    val_best, test_best = -1.0, -1.0
    val_probs, test_probs = [], []
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        order = T.randperm(len(cache["train"]["labels"]), device=device,
                           generator=T.Generator(device=device).manual_seed(seed + epoch))
        total, seen = 0.0, 0
        for step, ix in enumerate(order.split(batch_size)):
            t = cache["train"]["tensors"]
            y = t["labels"][ix]
            opt.zero_grad(set_to_none=True)
            with T.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if job["arm"] == "temporal":
                    logits = model(t["skeleton"][ix], t["motion64"][ix])
                else:
                    logits = model(t["skeleton"][ix], t["raw"][ix],
                                   t["mask"][ix], t["qwen_mean"][ix])
                loss = F.cross_entropy(logits, y)
            if not T.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            if "gradient_proof" not in row:
                if job["arm"] == "temporal":
                    proof = model.gradient_sums()
                else:
                    proof = {k: sum(float(p.grad.detach().float().abs().sum())
                                    for p in ps if p.grad is not None)
                             for k, ps in model.gradient_groups().items()}
                if not all(np.isfinite(v) and v > 0 for v in proof.values()):
                    raise AssertionError(f"missing branch gradient {proof}")
                row["gradient_proof"] = proof
            T.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(ix)
            seen += len(ix)
            if limit_batches and step + 1 >= limit_batches:
                break

        vp, vm = evaluate(model, cache["val"], job["arm"], device, batch_size)
        tp, tm = evaluate(model, cache["test"], job["arm"], device, batch_size)
        val_probs.append(vp)
        test_probs.append(tp)
        row["curve"].append(dict(epoch=epoch, train_loss=total / max(seen, 1),
                                 validation=vm, test=tm))
        if vm["macro_f1"] > val_best:
            val_best = vm["macro_f1"]
            row.update(val_selected_epoch=epoch, val_selected_validation=vm,
                       val_selected_test=tm)
        if tm["macro_f1"] > test_best:
            test_best = tm["macro_f1"]
            row.update(test_peak_epoch=epoch, test_peak=tm)
        row.update(final_epoch_test=tm, seconds=time.perf_counter() - started)
        if device.type == "cuda":
            row["peak_reserved_mib"] = T.cuda.max_memory_reserved(device) / 1024 ** 2
        print(json.dumps(dict(job=job["id"], epoch=epoch, val=vm, test=tm,
                              seconds=round(row["seconds"], 1))), flush=True)

    row.update(vals=val_probs, tests=test_probs)
    return row


def job_id(job):
    return f"{job['dataset']}_{job['bone']}_{job['arm']}_w48do_s{job['seed']}"


def save_job(row, folder: Path):
    np.savez_compressed(
        folder / "trajectory.npz",
        val_probabilities=np.stack(row.pop("vals")),
        test_probabilities=np.stack(row.pop("tests")))
    atomic_json(folder / "result.json", row)


def summarize(output: Path):
    rows = []
    for path in output.glob("*/result.json"):
        try:
            r = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if r.get("complete"):
            rows.append(r)
    groups = {}
    for r in rows:
        key = f"{r['job']['dataset']}/{r['job']['bone']}/{r['job']['arm']}"
        groups.setdefault(key, []).append(r)
    report = dict(completed=len(rows), groups={}, paired={})
    for key, rr in groups.items():
        entry = dict(n=len(rr), seeds=[r["job"]["seed"] for r in rr])
        for metric in ("val_selected_test", "test_peak", "final_epoch_test"):
            v = [r[metric]["macro_f1"] for r in rr]
            entry[metric] = dict(
                mean=float(np.mean(v)),
                std=float(np.std(v, ddof=1)) if len(v) > 1 else None,
                values=v)
        report["groups"][key] = entry
    for key in list(groups):
        if not key.endswith("/temporal"):
            continue
        base = key[:-len("temporal")] + "clip"
        if base not in groups:
            continue
        t = {r["job"]["seed"]: r for r in groups[key]}
        c = {r["job"]["seed"]: r for r in groups[base]}
        seeds = sorted(set(t) & set(c))
        deltas = [t[s]["val_selected_test"]["macro_f1"] - c[s]["val_selected_test"]["macro_f1"]
                  for s in seeds]
        report["paired"][key] = dict(seeds=seeds, delta=deltas,
                                     mean=float(np.mean(deltas)) if deltas else None)
    atomic_json(output / "summary.json", report)
    lines = ["# Hard-aligned temporal fusion — summary", ""]
    for key, entry in report["groups"].items():
        a = entry["val_selected_test"]
        b = entry["test_peak"]
        lines.append(f"- `{key}` n={entry['n']}  "
                     f"VAL-selected test {a['mean']*100:.2f}"
                     f"{'±%.2f' % (a['std']*100) if a['std'] is not None else ''}  "
                     f"TEST-peak {b['mean']*100:.2f}")
    if report["paired"]:
        lines += ["", "## Paired temporal − clip (VAL-selected, same seeds)", ""]
        for key, p in report["paired"].items():
            lines.append(f"- `{key}`: mean Δ {p['mean']*100:+.2f} pp over {len(p['seeds'])} seeds "
                         f"({', '.join('%+.2f' % (d*100) for d in p['delta'])})")
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def check_alignment(cache_path: Path, frames: int = 64, limit: int = 64):
    """Verify the time axis without using global translation.

    Skeleton tensors are pelvis-centred (joint 0 is identically zero), so
    global pelvis speed cannot be recomputed from them.  Instead compare a
    pose-shape channel that is a pure function of joint positions:
    `hand_gap` (wrist-to-wrist distance) against the wrist distance in the
    skeleton tensor.  Pearson r is unaffected by the per-clip scaling.
    """
    cache = load_cache(cache_path)
    row = cache["train"]
    names = json.loads(cache_path.with_suffix(".json").read_text()).get("channels", [])
    if "hand_gap" not in names:
        raise SystemExit("hand_gap channel missing")
    motion = align_motion(row["raw"], row["mask"], frames)
    nodes = row["skeleton"].shape[-1]
    pair = {18: (7, 11), 19: (8, 12)}.get(nodes)
    if pair is None:
        raise SystemExit(f"no wrist pair for {nodes} joints; pass a known layout")
    a, b = pair
    gap = np.linalg.norm(row["skeleton"][:limit, :, :, a]
                         - row["skeleton"][:limit, :, :, b], axis=1)   # (n, 64)
    k = names.index("hand_gap")
    r = np.array([np.corrcoef(motion[i, :, k], gap[i])[0, 1] for i in range(limit)])
    print(json.dumps(dict(
        channel="hand_gap", index=k, joints=pair, frames=frames,
        mean_pearson=float(np.nanmean(r)),
        p10=float(np.nanpercentile(r, 10)),
        p90=float(np.nanpercentile(r, 90)),
        n=int(np.sum(np.isfinite(r)))), indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--bone-root", type=Path, required=True)
    p.add_argument("--dataset", default="berd")
    p.add_argument("--bones", nargs="+", default=["sstgcn-2s"])
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--output", type=Path)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min-free-mib", type=int, default=3000)
    p.add_argument("--limit-batches", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--report", action="store_true")
    p.add_argument("--check-align", action="store_true")
    p.add_argument("--shuffle-motion", action="store_true",
                   help="time-shuffle each clip's aligned motion (alignment control)")
    p.add_argument("--tap", type=int, default=None,
                   help="backbone block index to tap; default 3 (T=64). tap 9 gives T=16")
    p.add_argument("--fusion-lr", type=float, default=1e-3)
    args = p.parse_args()

    if args.check_align:
        check_alignment(args.cache)
        return
    if args.report:
        summarize(args.output)
        return
    if args.output is None:
        raise SystemExit("--output is required unless --check-align")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.set_num_threads(2)
        free, _ = torch.cuda.mem_get_info(device)
        while free < args.min_free_mib * 1024 ** 2:
            print(json.dumps(dict(state="WAITING_FOR_GPU_MEMORY",
                                  free_mib=free // 1024 ** 2,
                                  required_mib=args.min_free_mib)), flush=True)
            time.sleep(30)
            free, _ = torch.cuda.mem_get_info(device)

    args.output.mkdir(parents=True, exist_ok=True)
    suffix = ""
    if args.tap is not None:
        suffix += f"_t{args.tap}"
    if args.fusion_lr != 1e-3:
        suffix += f"_lr{args.fusion_lr:g}"
    jobs = [dict(id=f"{args.dataset}_{bone}_{arm}_w48do{suffix}_s{seed}",
                 dataset=args.dataset, bone=bone, arm=arm, seed=seed,
                 tap=args.tap, fusion_lr=args.fusion_lr)
            for bone in args.bones for arm in args.arms for seed in args.seeds]
    if args.smoke:
        jobs = jobs[:1]

    cache = prepare(args.cache, device, shuffle_motion=args.shuffle_motion)
    experiment = dict(
        dataset=args.dataset, bones=args.bones, arms=args.arms, seeds=args.seeds,
        epochs=args.epochs, batch_size=args.batch_size, smoke=args.smoke,
        shuffle_motion=args.shuffle_motion, tap=args.tap,
        fusion_lr=args.fusion_lr,
        cache=str(args.cache), cache_sha256=sha256(args.cache),
        bone_root=str(args.bone_root),
        external_models_sha256=sha256(args.bone_root / "models.py"),
        source_sha256=sha256(Path(__file__)),
        alignment="normalised-time linear interpolation of valid 10 Hz slots onto 64 skeleton frames")
    atomic_json(args.output / "experiment.json", experiment)

    caches = {args.dataset: cache}
    done = 0
    for job in jobs:
        folder = args.output / job["id"]
        if (folder / "result.json").exists():
            prior = json.loads((folder / "result.json").read_text())
            if prior.get("complete"):
                print(json.dumps(dict(skip=job["id"])), flush=True)
                continue
        folder.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        row = train_job(job, caches, str(args.bone_root), device,
                        args.epochs, args.batch_size, args.limit_batches)
        row.update(complete=not args.smoke, smoke=args.smoke,
                   seconds=time.perf_counter() - started)
        if args.smoke:
            row.pop("vals", None)
            row.pop("tests", None)
            atomic_json(folder / "result.json", row)
        else:
            save_job(row, folder)
        print(json.dumps(dict(finished=job["id"], seconds=round(row["seconds"], 1),
                              val_selected=row.get("val_selected_test"),
                              test_peak=row.get("test_peak"))), flush=True)
        done += 1
    if not args.smoke:
        summarize(args.output)


if __name__ == "__main__":
    main()
