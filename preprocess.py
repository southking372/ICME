"""Convert KDAE BVH clips to normalized 3D skeletons on actor-disjoint splits."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CLASSES = ("happy", "sad", "surprised", "angry", "disgusted", "fearful", "neutral")
LABELS = dict(zip(("Happy", "Sad", "Surprise", "Angry", "Disgust", "Fearful", "Neutral"), range(7)))
JOINTS = (
    "Hips", "Spine", "Spine1", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "RightUpLeg", "RightLeg", "RightFoot", "LeftUpLeg", "LeftLeg", "LeftFoot",
)
SHAPE = (3, 64, len(JOINTS))
RECORD = np.dtype([("x", "<f4", SHAPE), ("y", "u1"), ("is_val", "?")])


def read_bvh(path):
    header, motion = path.read_text(encoding="ascii").split("MOTION", 1)
    joints, stack = {}, []
    channels = 0
    pending = None
    for line in header.splitlines():
        words = line.split()
        if not words:
            continue
        token = words[0]
        if token in ("ROOT", "JOINT"):
            pending = words[1]
            joints[pending] = {"parent": stack[-1] if stack else None}
        elif token == "End":
            pending = None
        elif token == "{":
            stack.append(pending)
            pending = None
        elif token == "}":
            stack.pop()
        elif token == "OFFSET" and stack[-1] is not None:
            joints[stack[-1]]["offset"] = np.array(words[1:], dtype=float)
        elif token == "CHANNELS":
            joint = joints[stack[-1]]
            joint["channels"] = list(zip(words[2:], range(channels, channels + int(words[1]))))
            channels += int(words[1])

    lines = motion.strip().splitlines()
    frames = int(lines[0].split(":")[1])
    target = np.linspace(0, frames - 1, SHAPE[1])
    lo, hi = np.floor(target).astype(int), np.ceil(target).astype(int)
    indices = np.unique(np.r_[lo, hi])
    values = np.stack([np.fromstring(lines[i + 2], sep=" ") for i in indices])

    needed = set(JOINTS)
    for name in JOINTS:
        parent = joints[name]["parent"]
        while parent is not None:
            needed.add(parent)
            parent = joints[parent]["parent"]
    world = {}
    for name, joint in joints.items():
        if name not in needed:
            continue
        translation = np.broadcast_to(joint["offset"], (len(indices), 3)).copy()
        rotation_order, rotation_idx = [], []
        for channel, col in joint["channels"]:
            axis = channel[0]
            if channel.endswith("position"):
                # KDAE's position channels store full local translations.
                translation[:, "XYZ".index(axis)] = values[:, col]
            else:
                rotation_order.append(axis)
                rotation_idx.append(col)
        rotation = Rotation.from_euler("".join(rotation_order), values[:, rotation_idx], degrees=True).as_matrix()
        parent = joint["parent"]
        if parent is not None:
            parent_pos, parent_rot = world[parent]
            translation = parent_pos + np.einsum("tij,tj->ti", parent_rot, translation)
            rotation = parent_rot @ rotation
        world[name] = translation, rotation

    xyz = np.stack([world[name][0] for name in JOINTS], axis=1)
    fraction = (target - lo)[:, None, None]
    xyz = xyz[np.searchsorted(indices, lo)] * (1 - fraction) + xyz[np.searchsorted(indices, hi)] * fraction
    xyz -= xyz[:, :1].copy()
    scale = np.median(np.linalg.norm(xyz[:, 1:], axis=-1))
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError(f"Degenerate skeleton in {path}")
    return (xyz / scale).astype(np.float32).transpose(2, 0, 1)


def prepare(raw, output, split_seed, workers):
    with (raw / "file-info.csv").open(encoding="utf-8-sig", newline="") as stream:
        metadata = {row["filename"]: row for row in csv.DictReader(stream)}
    files = sorted((raw / "BVH").glob("*/*.bvh"), key=lambda p: p.stem)
    actors = sorted({metadata[path.stem]["actor_ID"] for path in files})
    if len(actors) < 5:
        raise ValueError("KDAE needs at least five actors for three splits")
    np.random.default_rng(split_seed).shuffle(actors)
    test_count = max(1, round(len(actors) * 0.2))
    test_actors = set(actors[:test_count])
    pool = sorted(set(actors) - test_actors)
    val_count = max(1, round(len(pool) * 0.2))
    val_actors = set(np.random.default_rng(split_seed).permutation(pool)[:val_count])

    train, test = [], []
    for path in files:
        row = metadata[path.stem]
        actor = row["actor_ID"]
        if actor != path.parent.name:
            raise ValueError(f"Actor mismatch in {path}")
        destination = test if actor in test_actors else train
        destination.append((path, LABELS[row["emotion"]], actor in val_actors))
    rng = np.random.default_rng(split_seed)
    rng.shuffle(train)
    rng.shuffle(test)

    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("TRAIN.NPY", train), ("test.npy", test)):
        records = np.lib.format.open_memmap(output / name, mode="w+", dtype=RECORD, shape=(len(rows),))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            clips = executor.map(read_bvh, (path for path, _, _ in rows))
            for i, ((_, label, is_val), clip) in enumerate(zip(rows, clips)):
                records[i] = clip, label, is_val
        records.flush()
    val_size = sum(row[2] for row in train)
    print(f"Train {len(train) - val_size}, validation {val_size}, test {len(test)} clips")
    print(f"Train {len(pool) - len(val_actors)}, validation {len(val_actors)}, test {len(test_actors)} actors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, help="KDAE directory containing BVH/ and file-info.csv")
    parser.add_argument("--output", type=Path, default=Path("processed/KDAE"))
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    prepare(args.raw, args.output, args.split_seed, args.workers)
