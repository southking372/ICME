"""Independent BERD and KDAE readers for the BERD-based anatomical interface."""

import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np


JOINTS = (
    "pelvis", "spine", "neck", "head",
    "left_collar", "left_shoulder", "left_elbow", "left_wrist",
    "right_collar", "right_shoulder", "right_elbow", "right_wrist",
    "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle",
)
KDAE_JOINTS = (
    "Hips", "Spine", "Neck", "Head",
    "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
    "RightShoulder", "RightArm", "RightForeArm", "RightHand",
    "LeftUpLeg", "LeftLeg", "LeftFoot", "RightUpLeg", "RightLeg", "RightFoot",
)
JOINT_ID = {name: index for index, name in enumerate(JOINTS)}
MAPPING_VERSION = "berd-expertise-18-v1"


@dataclass(frozen=True)
class Skeleton:
    dataset: str
    path: Path
    fps: float
    positions: np.ndarray
    frame_numbers: np.ndarray
    source_joints: tuple[str, ...]

    @property
    def time(self):
        return (self.frame_numbers - self.frame_numbers[0]) / self.fps

    @property
    def duration(self):
        return (self.frame_numbers[-1] - self.frame_numbers[0] + 1) / self.fps

    def joint(self, name):
        return self.positions[:, JOINT_ID[name]]


def load_berd(path):
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        records = csv.reader(stream)
        header = next(records, [])
        if len(header) != 55 or header[1:] != [str(i) for i in range(54)]:
            raise ValueError(f"{path}: expected BERD Expertise index and columns 0–53")
        rows = []
        for line, row in enumerate(records, 2):
            if len(row) != 55:
                raise ValueError(f"{path}:{line}: expected 55 columns")
            rows.append([float(value) if value.strip() else np.nan for value in row])
    matrix = np.asarray(rows)
    if matrix.ndim != 2 or len(matrix) < 2:
        raise ValueError(f"{path}: expected at least two frames")
    frames = matrix[:, 0]
    if not np.all(np.isfinite(frames)) or not np.all(frames == np.floor(frames)):
        raise ValueError(f"{path}: frame numbers must be integers")
    if not np.all(np.diff(frames) > 0):
        raise ValueError(f"{path}: frame numbers must strictly increase")
    positions = matrix[:, 1:].reshape(-1, 18, 3)
    return prepare("berd", path, 30.0, positions, frames.astype(int), tuple(str(i) for i in range(18)))


def parse_hierarchy(text):
    tokens = re.findall(r"[^\s{}]+|[{}]", text)
    if not tokens or tokens[0] != "HIERARCHY":
        raise ValueError("BVH must start with HIERARCHY")
    joints = []
    stack = []
    pending = None
    index = 1
    while index < len(tokens):
        token = tokens[index]
        if token in ("ROOT", "JOINT", "End"):
            name = tokens[index + 1]
            if token == "End":
                name = joints[stack[-1]][0] + "_end"
            pending = len(joints)
            joints.append([name, stack[-1] if stack else -1, None, []])
            index += 1
        elif token == "{":
            stack.append(pending)
            pending = None
        elif token == "}":
            stack.pop()
        elif token == "OFFSET":
            joints[stack[-1]][2] = np.array(tokens[index + 1:index + 4], float)
            index += 3
        elif token == "CHANNELS":
            size = int(tokens[index + 1])
            joints[stack[-1]][3] = tokens[index + 2:index + 2 + size]
            index += 1 + size
        else:
            raise ValueError(f"unsupported BVH token {token!r}")
        index += 1
    if stack or pending is not None or any(joint[2] is None for joint in joints):
        raise ValueError("incomplete BVH hierarchy")
    return joints


def rotation(axis, degrees):
    a, b = ((1, 2), (2, 0), (0, 1))[axis]
    values = np.deg2rad(degrees)
    sine, cosine = np.sin(values), np.cos(values)
    matrix = np.zeros((len(degrees), 3, 3))
    matrix[:, axis, axis] = 1
    matrix[:, a, a] = matrix[:, b, b] = cosine
    matrix[:, a, b], matrix[:, b, a] = -sine, sine
    return matrix


def forward_kinematics(joints, values):
    world = []
    frames = len(values)
    col = 0
    for _, parent, offset, channels in joints:
        translation = np.broadcast_to(offset, (frames, 3)).copy()
        orientation = np.broadcast_to(np.eye(3), (frames, 3, 3))
        for channel in channels:
            axis = "XYZ".index(channel[0])
            if channel[1:] == "position":
                # This KDAE export stores absolute local translations.
                translation[:, axis] = values[:, col]
            elif channel[1:] == "rotation":
                orientation = orientation @ rotation(axis, values[:, col])
            else:
                raise ValueError(f"unsupported BVH channel {channel!r}")
            col += 1
        if parent >= 0:
            parent_rotation, parent_position = world[parent]
            translation = parent_position + (parent_rotation @ translation[..., None])[..., 0]
            orientation = parent_rotation @ orientation
        world.append((orientation, translation))
    return {joint[0]: result[1] for joint, result in zip(joints, world)}


def load_kdae(path):
    path = Path(path)
    hierarchy, motion = path.read_text(encoding="utf-8-sig").split("MOTION", 1)
    joints = parse_hierarchy(hierarchy)
    headers = motion.strip().splitlines()
    if not headers[0].startswith("Frames:") or not headers[1].startswith("Frame Time:"):
        raise ValueError(f"{path}: missing BVH frame metadata")
    frames = int(headers[0].split(":")[1])
    frame_time = float(headers[1].split(":")[1])
    channels = sum(len(j[3]) for j in joints)
    values = np.loadtxt(headers[2:], ndmin=2)
    if frames < 2 or not np.isfinite(frame_time) or frame_time <= 0 or values.shape != (frames, channels):
        raise ValueError(f"{path}: invalid BVH duration or channel matrix")
    world = forward_kinematics(joints, values)
    missing = set(KDAE_JOINTS) - world.keys()
    if missing:
        raise ValueError(f"{path}: missing KDAE joints {sorted(missing)}")
    # Native KDAE: -X right, +Y up, +Z forward, centimetres.
    positions = np.stack([world[name] for name in KDAE_JOINTS], axis=1) * [-0.01, 0.01, 0.01]
    return prepare("kdae", path, 1 / frame_time, positions, np.arange(frames), KDAE_JOINTS)


def prepare(dataset, path, fps, positions, frames, source_joints):
    positions = np.where(np.isfinite(positions).all(axis=2, keepdims=True), positions, np.nan)
    usable = np.flatnonzero(np.isfinite(positions[:, 0]).all(axis=1))
    if not usable.size:
        raise ValueError(f"{path}: missing pelvis in every frame")
    positions = positions - positions[usable[0], 0].copy()
    return Skeleton(dataset, path, fps, positions, frames, source_joints)
