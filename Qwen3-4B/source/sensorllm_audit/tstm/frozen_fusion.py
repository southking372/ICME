"""Frozen two-tower fusion: FiLM, aligned-embedding concat, late fusion.

Both towers are pretrained separately and then frozen:

  * skeleton tower : native 2s-S-STGCN (or ST-GCN) with its classifier removed;
  * motion tower   : the historical w48do 1D CNN over the 61 TSTM channels.

Per-step features are cached once per dataset, so all fusion heads train on
fixed features and the front parameters never update.

Schemes (all share the same frozen clip-level base = [skeleton clip, motion
pooled] -> MLP):

  clip   : base only (frozen concat baseline)
  film   : TSTM slot -> (gamma, beta) modulates the aligned skeleton step
  concat : aligned skeleton + aligned TSTM embeddings, 1x1 mix, mean pool
  late   : skeleton deep features (T=16) + TSTM pooled to 16, 1x1 mix,
           two residual temporal convs, mean pool

The TSTM series is aligned to the skeleton timeline by linear interpolation of
the valid 10 Hz slots (same convention as the earlier hard-alignment run).
"""
from __future__ import annotations

import argparse
import copy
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
from .joint_models import load_bone_source
from .strong_readout_search import CONFIGS
from .temporal_hard import load_cache


SCHEMES = ("clip", "film", "concat", "late")
TAPS = {"sstgcn-2s": {"early": 3, "late": 9}, "stgcn-official": {"early": 3, "late": 9}}


# --------------------------------------------------------------------- towers
class SkeletonTower(nn.Module):
    def __init__(self, name: str, num_nodes: int, dataset: str, bone_root: str):
        super().__init__()
        if name not in TAPS:
            raise ValueError(f"skeleton tower supports {sorted(TAPS)}")
        self.name = name
        self.net = load_bone_source(bone_root).build_model(
            name, dict(num_nodes=num_nodes, frames=64, dataset=dataset))
        self._cap: dict[str, torch.Tensor] = {}
        self._handles = []
        early, late = TAPS[name]["early"], TAPS[name]["late"]
        if name == "sstgcn-2s":
            self.clip_dim = (self.net.joint_stream.fcn.in_features
                             + self.net.bone_stream.fcn.in_features)
            self.net.joint_stream.fcn = nn.Identity()
            self.net.bone_stream.fcn = nn.Identity()
            for tag, stream in (("j", self.net.joint_stream), ("b", self.net.bone_stream)):
                for name_tag, index in (("4", early), ("16", late)):
                    self._handles.append(stream.blocks[index].register_forward_hook(
                        self._hook(f"{tag}{name_tag}")))
            self.seq4_dim, self.seq16_dim = 64, 256
        elif name == "stgcn-official":
            self.clip_dim = self.net.network.fcn.in_channels
            self.net.network.fcn = nn.Identity()
            for tag, index in (("4", early), ("16", late)):
                self._handles.append(self.net.network.st_gcn_networks[index]
                                     .register_forward_hook(self._hook(tag)))
            self.seq4_dim, self.seq16_dim = 64, 256
        else:
            raise ValueError(name)

    def _hook(self, key):
        def fn(_module, _inputs, output):
            if isinstance(output, tuple):
                output = output[0]
            self._cap[key] = output
        return fn

    def _clip(self, x):
        if self.name == "sstgcn-2s":
            joint = self.net.joint_stream(x)[1]
            bone = self.net.bone_stream(x - x.index_select(-1, self.net.parents))[1]
            return torch.cat((joint, bone), 1)
        return self.net(x).flatten(1)

    def forward(self, x):
        self._cap = {}
        clip = self._clip(x)
        if self.name == "sstgcn-2s":
            s4 = torch.cat([self._cap["j4"].mean(-1), self._cap["b4"].mean(-1)], 1)
            s16 = torch.cat([self._cap["j16"].mean(-1), self._cap["b16"].mean(-1)], 1)
        else:
            s4 = self._cap["4"].mean(-1)
            s16 = self._cap["16"].mean(-1)
        return clip, s4, s16


class MotionTower(nn.Module):
    """Historical w48do CNN, returning both the per-step sequence and the pool."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        width, kernel = config["width"], config["kernel"]
        self.layers = nn.ModuleList([
            nn.Conv1d(61 if i == 0 else width, width, kernel,
                      padding=d * (kernel // 2), dilation=d, bias=False)
            for i, d in enumerate(config["dilation"])])
        self.dropout = nn.Dropout(config["dropout"])
        self.dim = width * (8 if config["thirds"] else 2)

    def forward(self, x, mask):
        h = x.transpose(1, 2)
        valid = mask[:, None, :]
        for layer in self.layers:
            h = layer(h).relu() * valid

        def pool(section):
            return [(h * section).sum(2) / section.sum(2).clamp_min(1),
                    h.masked_fill(~section, 0).amax(2)]

        vectors = pool(valid)
        if self.config["thirds"]:
            slots = (3 * torch.arange(mask.shape[1], device=x.device)[None, None, :]
                     // valid.sum(2, keepdim=True).clamp_min(1))
            for i in range(3):
                vectors += pool(valid & (slots == i))
        return h, self.dropout(torch.cat(vectors, 1))


# ------------------------------------------------------------------ alignment
def align_series(seq: torch.Tensor, mask: torch.Tensor, length: int) -> torch.Tensor:
    """Mask-aware linear resampling of (B, C, S) onto (B, C, length)."""
    out = torch.zeros(seq.shape[0], seq.shape[1], length, device=seq.device,
                      dtype=seq.dtype)
    for i in range(seq.shape[0]):
        valid = int(mask[i].sum())
        if valid <= 0:
            continue
        out[i] = F.interpolate(seq[i, :, :valid].unsqueeze(0), size=length,
                               mode="linear", align_corners=False)[0]
    return out


# ------------------------------------------------------------------- training
def evaluate_skeleton(tower, head, row, device, batch=128):
    tower.eval(); head.eval()
    probs = []
    t = row["tensors"]
    with torch.inference_mode():
        for start in range(0, len(row["labels"]), batch):
            sl = slice(start, start + batch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                clip, _, _ = tower(t["skeleton"][sl])
                logits = head(clip.float())
            probs.append(logits.float().softmax(1).cpu().numpy())
    prob = np.concatenate(probs)
    f1, acc = scores(prob.argmax(1), row["labels"])
    return dict(macro_f1=float(f1), accuracy=float(acc))


def evaluate_motion(tower, head, row, device, batch=128):
    tower.eval(); head.eval()
    probs = []
    t = row["tensors"]
    with torch.inference_mode():
        for start in range(0, len(row["labels"]), batch):
            sl = slice(start, start + batch)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, pooled = tower(t["raw"][sl], t["mask"][sl])
                logits = head(pooled.float())
            probs.append(logits.float().softmax(1).cpu().numpy())
    prob = np.concatenate(probs)
    f1, acc = scores(prob.argmax(1), row["labels"])
    return dict(macro_f1=float(f1), accuracy=float(acc))


def pretrain_skeleton(cache, bone, dataset, bone_root, device, epochs, batch, seed,
                      limit_batches=0):
    num_nodes = cache["train"]["skeleton"].shape[-1]
    tower = SkeletonTower(bone, num_nodes, dataset, bone_root).to(device)
    head = nn.Linear(tower.clip_dim, 7).to(device)
    opt = torch.optim.AdamW(list(tower.parameters()) + list(head.parameters()),
                            lr=1e-3, weight_decay=0.01)
    best, best_state, curve = -1.0, None, []
    for epoch in range(1, epochs + 1):
        tower.train(); head.train()
        order = torch.randperm(len(cache["train"]["labels"]), device=device,
                               generator=torch.Generator(device=device).manual_seed(seed + epoch))
        total, seen = 0.0, 0
        for step, ix in enumerate(order.split(batch)):
            t = cache["train"]["tensors"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                clip, _, _ = tower(t["skeleton"][ix])
                loss = F.cross_entropy(head(clip.float()), t["labels"][ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(tower.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            total += float(loss.detach()) * len(ix); seen += len(ix)
            if limit_batches and step + 1 >= limit_batches:
                break
        vm = evaluate_skeleton(tower, head, cache["val"], device)
        curve.append(dict(epoch=epoch, loss=total / max(seen, 1), val=vm))
        print(json.dumps(dict(tower="skeleton", epoch=epoch, val=vm)), flush=True)
        if vm["macro_f1"] > best:
            best = vm["macro_f1"]
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in tower.state_dict().items()})
            best_epoch = epoch
    return tower, best_state, best_epoch, best, curve


def pretrain_motion(cache, config, device, epochs, batch, seed, limit_batches=0):
    tower = MotionTower(config).to(device)
    head = nn.Linear(tower.dim, 7).to(device)
    opt = torch.optim.AdamW(list(tower.parameters()) + list(head.parameters()),
                            lr=config["lr"], weight_decay=0.01)
    best, best_state, curve = -1.0, None, []
    for epoch in range(1, epochs + 1):
        tower.train(); head.train()
        order = torch.randperm(len(cache["train"]["labels"]), device=device,
                               generator=torch.Generator(device=device).manual_seed(seed + epoch))
        total, seen = 0.0, 0
        for step, ix in enumerate(order.split(batch)):
            t = cache["train"]["tensors"]
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                _, pooled = tower(t["raw"][ix], t["mask"][ix])
                loss = F.cross_entropy(head(pooled.float()), t["labels"][ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(tower.parameters()) + list(head.parameters()), 1.0)
            opt.step()
            total += float(loss.detach()) * len(ix); seen += len(ix)
            if limit_batches and step + 1 >= limit_batches:
                break
        vm = evaluate_motion(tower, head, cache["val"], device)
        curve.append(dict(epoch=epoch, loss=total / max(seen, 1), val=vm))
        print(json.dumps(dict(tower="motion", epoch=epoch, val=vm)), flush=True)
        if vm["macro_f1"] > best:
            best = vm["macro_f1"]
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in tower.state_dict().items()})
            best_epoch = epoch
    return tower, best_state, best_epoch, best, curve


@torch.inference_mode()
def extract_features(skeleton_tower, motion_tower, cache, device, batch=64):
    out = {}
    for split, row in cache.items():
        sk = row["tensors"]["skeleton"]
        raw = row["tensors"]["raw"]
        mask = row["tensors"]["mask"]
        feats = {k: [] for k in ("s4", "s16", "sclip", "mseq", "mpool")}
        for start in range(0, len(row["labels"]), batch):
            sl = slice(start, start + batch)
            clip, s4, s16 = skeleton_tower(sk[sl])
            seq, pooled = motion_tower(raw[sl], mask[sl])
            feats["s4"].append(s4.float().cpu()); feats["s16"].append(s16.float().cpu())
            feats["sclip"].append(clip.float().cpu())
            feats["mseq"].append(seq.float().cpu()); feats["mpool"].append(pooled.float().cpu())
        for key in feats:
            feats[key] = torch.cat(feats[key]).numpy()
        out[split] = dict(labels=row["labels"], clip_ids=row["clip_ids"],
                          mask=row["mask"], **feats)
        print(json.dumps(dict(extract=split, n=len(row["labels"]),
                              mseq=feats["mseq"].shape)), flush=True)
    return out


# ---------------------------------------------------------------------- heads
class ResConv(nn.Module):
    def __init__(self, channels, dilation=1):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, padding=dilation,
                              dilation=dilation, bias=False)
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, x):
        return x + F.gelu(self.bn(self.conv(x)))


class FusionHead(nn.Module):
    def __init__(self, scheme, s4_dim=64, s16_dim=256, m_seq_dim=48, m_pool_dim=96,
                 clip_dim=256, d=128, dropout=0.3):
        super().__init__()
        self.scheme = scheme.replace("_pure", "")
        self.pure = scheme.endswith("_pure")
        self.clip_proj = nn.Linear(clip_dim, d)
        self.mpool_proj = nn.Linear(m_pool_dim, d)
        if self.scheme in ("film", "concat"):
            self.s_proj = nn.Conv1d(s4_dim, d, 1, bias=False)
            self.m_proj = nn.Conv1d(m_seq_dim, d, 1, bias=False)
        if self.scheme == "film":
            self.film = nn.Conv1d(m_seq_dim, 2 * d, 1)
        if self.scheme == "concat":
            self.mix = nn.Conv1d(2 * d, d, 1, bias=False)
        if self.scheme == "late":
            self.s_proj = nn.Conv1d(s16_dim, d, 1, bias=False)
            self.m_proj = nn.Conv1d(m_seq_dim, d, 1, bias=False)
            self.mix = nn.Conv1d(2 * d, d, 1, bias=False)
            self.temporal = nn.Sequential(ResConv(d, 1), ResConv(d, 2))
        in_dim = d if self.pure else (2 * d if self.scheme == "clip" else 3 * d)
        self.head = nn.Sequential(
            nn.Linear(in_dim, 256), nn.LayerNorm(256), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(256, 7))

    def forward(self, f):
        base = None
        if not self.pure:
            base = torch.cat([self.clip_proj(f["sclip"]), self.mpool_proj(f["mpool"])], 1)
        if self.scheme == "clip":
            return self.head(base)
        if self.scheme == "film":
            s = self.s_proj(f["s4"])
            gamma, beta = self.film(f["m64"]).chunk(2, 1)
            pooled = (s * (1 + gamma) + beta).mean(-1)
        elif self.scheme == "concat":
            h = self.mix(torch.cat([self.s_proj(f["s4"]), self.m_proj(f["m64"])], 1))
            pooled = h.mean(-1)
        else:
            h = torch.cat([self.s_proj(f["s16"]), self.m_proj(f["m16"])], 1)
            pooled = self.temporal(self.mix(h)).mean(-1)
        return self.head(pooled if self.pure else torch.cat([base, pooled], 1))


def head_inputs(feats, split, device):
    row = feats[split]
    out = {k: torch.from_numpy(row[k]).float().to(device)
           for k in ("s4", "s16", "sclip", "mpool")}
    mseq = torch.from_numpy(row["mseq"]).float().to(device)
    mask = torch.from_numpy(row["mask"]).bool().to(device)
    out["m64"] = align_series(mseq, mask, 64)
    out["m16"] = align_series(mseq, mask, 16)
    out["labels"] = torch.from_numpy(row["labels"]).long().to(device)
    return out


def evaluate_head(model, data, batch=128):
    model.eval()
    probs = []
    with torch.inference_mode():
        for start in range(0, len(data["labels"]), batch):
            sl = {k: v[start:start + batch] for k, v in data.items() if k != "labels"}
            logits = model(sl)
            probs.append(logits.float().softmax(1).cpu().numpy())
    prob = np.concatenate(probs)
    f1, acc = scores(prob.argmax(1), data["labels"].cpu().numpy())
    return dict(macro_f1=float(f1), accuracy=float(acc))


def train_head(scheme, feats, device, epochs, batch, seed, dropout=0.3,
               limit_batches=0, test_every=1):
    train = head_inputs(feats, "train", device)
    val = head_inputs(feats, "val", device)
    test = head_inputs(feats, "test", device)
    model = FusionHead(scheme, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    best, best_epoch, best_state, best_val = -1.0, 0, None, None
    test_best, test_peak, test_epoch = -1.0, None, 0
    curve = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(train["labels"]), device=device,
                               generator=torch.Generator(device=device).manual_seed(seed + epoch))
        total, seen = 0.0, 0
        for step, ix in enumerate(order.split(batch)):
            batch_data = {k: v[ix] for k, v in train.items() if k != "labels"}
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss = F.cross_entropy(model(batch_data), train["labels"][ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(ix); seen += len(ix)
            if limit_batches and step + 1 >= limit_batches:
                break
        vm = evaluate_head(model, val)
        tm = (evaluate_head(model, test)
              if (epoch % test_every == 0 or epoch == epochs) else None)
        curve.append(dict(epoch=epoch, loss=total / max(seen, 1), val=vm, test=tm))
        if vm["macro_f1"] > best:
            best, best_epoch, best_val = vm["macro_f1"], epoch, vm
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if tm is not None and tm["macro_f1"] > test_best:
            test_best, test_peak, test_epoch = tm["macro_f1"], tm, epoch
        if epoch % 10 == 0 or epoch == epochs:
            print(json.dumps(dict(scheme=scheme, seed=seed, epoch=epoch, val=vm, test=tm)), flush=True)
    model.load_state_dict(best_state)
    return dict(scheme=scheme, seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                val_selected_epoch=best_epoch, val_selected_validation=best_val,
                val_selected_test=evaluate_head(model, test),
                test_peak_epoch=test_epoch, test_peak=test_peak,
                final_epoch_test=curve[-1]["test"] or evaluate_head(model, test),
                curve=curve)


# ------------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--bone-root", type=Path, required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--bone", default="sstgcn-2s")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min-free-mib", type=int, default=1500)
    p.add_argument("--pretrain-epochs", type=int, default=60)
    p.add_argument("--skeleton-batch", type=int, default=16)
    p.add_argument("--motion-batch", type=int, default=64)
    p.add_argument("--extract-batch", type=int, default=32)
    p.add_argument("--head-epochs", type=int, default=60)
    p.add_argument("--head-batch", type=int, default=32)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    p.add_argument("--tower-seed", type=int, default=None,
                   help="pretraining seed for both towers; defaults to seeds[0]")
    p.add_argument("--test-every", type=int, default=1,
                   help="evaluate TEST every N epochs (VAL is always evaluated)")
    p.add_argument("--schemes", nargs="+", default=list(SCHEMES))
    p.add_argument("--stage", choices=["all", "prepare", "pretrain", "extract", "heads"],
                   default="all")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--limit-batches", type=int, default=0)
    args = p.parse_args()

    device = torch.device(args.device)
    torch.set_num_threads(2)
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        while free < args.min_free_mib * 1024 ** 2:
            print(json.dumps(dict(state="WAITING_FOR_GPU_MEMORY",
                                  free_mib=free // 1024 ** 2,
                                  required_mib=args.min_free_mib)), flush=True)
            time.sleep(30)
            free, _ = torch.cuda.mem_get_info(device)

    args.out.mkdir(parents=True, exist_ok=True)
    cache = load_cache(args.cache)
    for split, row in cache.items():
        row["dataset"] = args.dataset
        row["bone_root"] = str(args.bone_root)
        row["tensors"] = {
            "skeleton": torch.from_numpy(row["skeleton"]).float().to(device),
            "raw": torch.from_numpy(row["raw"]).float().to(device),
            "mask": torch.from_numpy(row["mask"]).bool().to(device),
            "labels": torch.from_numpy(row["labels"]).long().to(device),
        }
    num_nodes = cache["train"]["skeleton"].shape[-1]
    config = next(c for c in CONFIGS if c["name"] == "w48do")
    tower_seed = args.tower_seed if args.tower_seed is not None else args.seeds[0]
    atomic_json(args.out / f"experiment_{args.stage}.json", dict(
        dataset=args.dataset, bone=args.bone, cache=str(args.cache),
        cache_sha256=sha256(args.cache), bone_root=str(args.bone_root),
        seeds=args.seeds, tower_seed=tower_seed, test_every=args.test_every,
        schemes=args.schemes, pretrain_epochs=args.pretrain_epochs,
        head_epochs=args.head_epochs, source_sha256=sha256(Path(__file__)),
        protocol="towers pretrained on train only, val-selected, then frozen; "
                 "heads train on cached per-step features; only VAL-selected test is reportable"))

    towers_dir = args.out / "towers"
    towers_dir.mkdir(exist_ok=True)
    sk_path, mo_path = towers_dir / "skeleton.pt", towers_dir / "motion.pt"

    if args.stage in ("all", "prepare", "pretrain"):
        seed = tower_seed
        if not sk_path.exists():
            tower, state, epoch, best, curve = pretrain_skeleton(
                cache, args.bone, args.dataset, str(args.bone_root), device,
                args.pretrain_epochs, args.skeleton_batch, seed, args.limit_batches)
            torch.save(dict(state=state, epoch=epoch, val=best, curve=curve), sk_path)
            print(json.dumps(dict(saved=str(sk_path), epoch=epoch, val=best)), flush=True)
        if not mo_path.exists():
            tower, state, epoch, best, curve = pretrain_motion(
                cache, config, device, args.pretrain_epochs, args.motion_batch,
                seed, args.limit_batches)
            torch.save(dict(state=state, epoch=epoch, val=best, curve=curve), mo_path)
            print(json.dumps(dict(saved=str(mo_path), epoch=epoch, val=best)), flush=True)

    feats_path = args.out / "features.npz"
    if args.stage in ("all", "prepare", "extract", "heads"):
        if not feats_path.exists():
            skeleton = SkeletonTower(args.bone, num_nodes, args.dataset,
                                     str(args.bone_root)).to(device)
            skeleton.load_state_dict(torch.load(sk_path, map_location="cpu",
                                                weights_only=False)["state"])
            motion = MotionTower(config).to(device)
            motion.load_state_dict(torch.load(mo_path, map_location="cpu",
                                              weights_only=False)["state"])
            skeleton.eval(); motion.eval()
            for param in list(skeleton.parameters()) + list(motion.parameters()):
                param.requires_grad_(False)
            feats = extract_features(skeleton, motion, cache, device,
                                     batch=args.extract_batch)
            np.savez_compressed(feats_path, **{
                f"{split}_{key}": value for split, row in feats.items()
                for key, value in row.items()})
            print(json.dumps(dict(saved=str(feats_path))), flush=True)

    if args.stage in ("all", "heads"):
        with np.load(feats_path, allow_pickle=False) as a:
            feats = {split: {k: np.array(a[f"{split}_{k}"])
                             for k in ("s4", "s16", "sclip", "mseq", "mpool",
                                       "mask", "labels", "clip_ids")}
                     for split in ("train", "val", "test")}
        for scheme in args.schemes:
            folder = args.out / "heads"
            folder.mkdir(exist_ok=True)
            for seed in args.seeds:
                target = folder / f"{scheme}_s{seed}.json"
                if target.exists():
                    continue
                row = train_head(scheme, feats, device, args.head_epochs,
                                 args.head_batch, seed, limit_batches=args.limit_batches,
                                 test_every=args.test_every)
                atomic_json(target, row)
                print(json.dumps(dict(finished=f"{scheme}_s{seed}",
                                      val=row["val_selected_test"],
                                      epoch=row["val_selected_epoch"])), flush=True)


if __name__ == "__main__":
    main()
