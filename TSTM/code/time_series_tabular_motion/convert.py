"""Convert raw BERD CSV or KDAE BVH into traceable numeric and motion-event tables."""

import argparse
from collections import Counter
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .skeleton import JOINTS, MAPPING_VERSION, load_berd, load_kdae


STEP = 0.1
VERSION = "0.11-pilot"
PROFILES = ("exploratory", "berd-first", "smd-body")
PRIORITY_RELATIONS = frozenset({"left_hand_head_distance_norm", "right_hand_head_distance_norm", "hand_gap", "stance_width"})
VALIDATED_PAIR_RELATIONS = frozenset({"ankle_fore_aft_order", "elbow_gap"})


@dataclass(frozen=True)
class Field:
    id: str
    part: str
    unit: str
    definition: str
    change: float
    verbs: tuple[str, str]
    near: float | None = None
    far: float | None = None
    state: str | None = None
    enabled: bool = True
    report_trend: bool = True

    @property
    def source(self):
        geometric = ("distance" in self.id or self.state not in {None, "smd_body"}
                     or self.id in {"stance_width_m", "hand_gap_m"})
        return ("PoseScript", "MotionScript") if geometric else ("SMD",)


def unit(vector):
    length = np.linalg.norm(vector, axis=1)
    return np.divide(vector, length[:, None], out=np.full_like(vector, np.nan), where=length[:, None] > 1e-8)


def magnitude(vector):
    return np.linalg.norm(vector, axis=1)


def dot(left, right):
    return np.sum(left * right, axis=1)


def runs(mask, frames=None):
    indices = np.flatnonzero(mask)
    if not indices.size:
        return
    breaks = np.diff(indices) != 1
    if frames is not None:
        breaks |= np.diff(frames[indices]) != 1
    for chunk in np.split(indices, np.flatnonzero(breaks) + 1):
        yield int(chunk[0]), int(chunk[-1]) + 1


def smooth(values, frames, radius):
    if not radius:
        return values.copy()
    output = values.copy()
    for a, b in runs(np.isfinite(values), frames):
        source = np.pad(values[a:b], radius, mode="edge")
        output[a:b] = np.lib.stride_tricks.sliding_window_view(source, 2 * radius + 1).mean(axis=1)
    return output


def interior_angle(first, middle, last):
    cosine = dot(unit(first - middle), unit(last - middle))
    return 180 - np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def upper_arm_elevation(vector):
    """Three-dimensional elevation relative to downward gravity, bounded 0–180°."""
    return np.degrees(np.arccos(np.clip(-unit(vector)[:, 1], -1, 1)))


def angles_from_vertical(vector, axis, vertical):
    horizontal = dot(vector, axis)
    vertical_component = vector[:, 1] * vertical
    angle = np.degrees(np.arctan2(horizontal, vertical_component))
    return np.where(np.hypot(horizontal, vertical_component) > 1e-8, angle, np.nan)


def unwrap(values, frames):
    output = values.copy()
    for a, b in runs(np.isfinite(values), frames):
        output[a:b] = np.degrees(np.unwrap(np.deg2rad(values[a:b])))
    return output


def speed(points, frames, fps):
    values = np.full(len(points), np.nan)
    for a, b in runs(np.isfinite(points).all(axis=1), frames):
        if b - a >= 2:
            velocity = np.gradient(points[a:b], 1 / fps, axis=0)
            values[a:b] = magnitude(velocity)
    return values


def measure(skeleton):
    points = skeleton.positions.copy()
    for joint in range(points.shape[1]):
        for axis in range(3):
            points[:, joint, axis] = smooth(
                points[:, joint, axis], skeleton.frame_numbers, round(0.05 * skeleton.fps)
            )
    p = dict(zip(JOINTS, points.transpose(1, 0, 2)))
    pelvis, neck = p["pelvis"], p["neck"]
    chest = (p["left_shoulder"] + p["right_shoulder"]) / 2
    horizontal_hip = p["right_hip"] - p["left_hip"]
    horizontal_hip[:, 1] = 0
    right = unit(horizontal_hip)
    forward = np.stack([-right[:, 2], np.zeros(len(right)), right[:, 0]], axis=1)
    forward[~np.isfinite(right).all(axis=1)] = np.nan
    shoulder = magnitude(p["right_shoulder"] - p["left_shoulder"])
    torso = magnitude(neck - pelvis)
    scale = {}
    for key, values in (("shoulder_width", shoulder), ("torso_length", torso)):
        valid = values[np.isfinite(values) & (values > 0.05)]
        scale[key] = float(np.median(valid)) if len(valid) else None
    width = scale["shoulder_width"] or np.nan
    length = scale["torso_length"] or np.nan

    measurements = {}

    def add(field, values):
        measurements[field.id] = field, np.asarray(values, dtype=float)

    for i, name, verbs in (
        (0, "lateral", ("moves right", "moves left")),
        (1, "height", ("rises", "lowers")),
        (2, "forward", ("moves forward", "moves backward")),
    ):
        add(Field(f"pelvis_{name}", "Pelvis", "m", f"Fixed-coordinate pelvis {name}, relative to initial pelvis", 0.04, verbs), pelvis[:, i])
    yaw = unwrap(np.degrees(np.arctan2(forward[:, 0], forward[:, 2])), skeleton.frame_numbers)
    valid_yaw = yaw[np.isfinite(yaw)]
    if len(valid_yaw):
        yaw -= valid_yaw[0]
    add(Field("pelvis_yaw", "Body", "deg", "Unwrapped heading relative to first valid heading", 15, ("turns right", "turns left")), yaw)
    add(Field("pelvis_speed", "Pelvis", "m/s", "Fixed-coordinate speed, estimated at the source frame rate", 0.12,
              ("speeds up", "slows down"), enabled=False), speed(pelvis, skeleton.frame_numbers, skeleton.fps))
    add(Field("trunk_lean", "Torso forward lean", "deg", "Signed pelvis-to-neck angle from vertical", 7, ("increases", "decreases")),
        unwrap(angles_from_vertical(neck - pelvis, forward, 1), skeleton.frame_numbers))
    add(Field("trunk_inclination", "Torso inclination", "deg", "Three-dimensional angle of pelvis-to-neck from upward gravity",
              12, ("increases", "decreases"), state="horizontal", enabled=False),
        np.degrees(np.arccos(np.clip(unit(neck - pelvis)[:, 1], -1, 1))))
    torso_up = unit(neck - pelvis)
    torso_right = unit(right - dot(right, torso_up)[:, None] * torso_up)
    torso_forward = np.cross(torso_right, torso_up)
    head_offset = p["head"] - neck

    def inclination(key, title, vector, axis, change=8):
        component = np.degrees(np.arcsin(np.clip(dot(unit(vector), axis), -1, 1)))
        add(Field(key, title, "deg", "Signed three-dimensional orientation component along the named anatomical axis",
                  change, ("increases", "decreases"), state="smd_body", enabled=False), component)

    inclination("trunk_lateral_lean", "Torso lateral lean (right positive)", neck - pelvis, right)
    inclination("neck_forward_inclination", "Neck forward inclination", head_offset, torso_forward, 6)
    inclination("neck_lateral_inclination", "Neck lateral inclination (right positive)", head_offset, torso_right, 6)
    add(Field("head_torso_forward", "Head", "torso_length",
              "Neck-to-head offset along the torso's forward axis, divided by torso length",
              0.06, ("moves forward relative to the torso", "moves backward relative to the torso"),
              state="head_torso", enabled=False), dot(head_offset, torso_forward) / length)
    add(Field("head_torso_lateral", "Head", "torso_length",
              "Neck-to-head offset along the torso's right axis, divided by torso length",
              0.06, ("moves right relative to the torso", "moves left relative to the torso"),
              state="head_torso", enabled=False), dot(head_offset, torso_right) / length)

    for side, sign in (("left", -1), ("right", 1)):
        title = side.title()
        wrist = p[f"{side}_wrist"]
        ankle_height = p[f"{side}_ankle"][:, 1].copy()
        valid_ankle = ankle_height[np.isfinite(ankle_height)]
        if len(valid_ankle):
            ankle_height -= valid_ankle[0]
        add(Field(f"{side}_ankle_height", f"{title} ankle", "m", "Ankle height relative to its first valid height",
                  0.07, ("rises", "lowers"), state="ankle", enabled=False), ankle_height)
        add(Field(f"{side}_ankle_pelvis_forward", f"{title} ankle", "torso_length",
                  "Pelvis-to-ankle offset projected on the body forward axis, divided by torso length",
                  0.18, ("moves forward relative to the pelvis", "moves backward relative to the pelvis"),
                  state="ankle_pelvis", enabled=False), dot(p[f"{side}_ankle"] - pelvis, forward) / length)
        body_wrist = np.stack((dot(wrist - pelvis, right), wrist[:, 1] - pelvis[:, 1],
                               dot(wrist - pelvis, forward)), axis=1)
        add(Field(f"{side}_hand_speed", f"{title} hand", "m/s", "Wrist speed in root-relative, body-facing coordinates", 0.20,
                  ("speeds up", "slows down"), enabled=False), speed(body_wrist, skeleton.frame_numbers, skeleton.fps))
        upper_arm = p[f"{side}_elbow"] - p[f"{side}_shoulder"]
        add(Field(f"{side}_upper_arm_elevation", f"{title} upper-arm elevation", "deg",
                  "Three-dimensional shoulder-to-elbow angle from downward gravity (0–180 degrees)",
                  10, ("increases", "decreases")), upper_arm_elevation(upper_arm))
        inclination(f"{side}_arm_forward_inclination", f"{title} upper-arm forward inclination",
                    upper_arm, torso_forward)
        inclination(f"{side}_arm_outward_inclination", f"{title} upper-arm outward inclination",
                    upper_arm, sign * torso_right)
        thigh = p[f"{side}_knee"] - p[f"{side}_hip"]
        inclination(f"{side}_thigh_forward_inclination", f"{title} thigh forward inclination", thigh, forward)
        inclination(f"{side}_thigh_outward_inclination", f"{title} thigh outward inclination", thigh, sign * right)
        for joint, first, middle, last in (
            ("elbow", "shoulder", "elbow", "wrist"),
            ("knee", "hip", "knee", "ankle"),
        ):
            add(Field(f"{side}_{joint}_flex", f"{title} {joint} flexion", "deg", "180° minus the interior joint angle", 8, ("increases", "decreases")),
                interior_angle(p[f"{side}_{first}"], p[f"{side}_{middle}"], p[f"{side}_{last}"]))

        for target, point in (("head", p["head"]), ("chest", chest)):
            delta = wrist - point
            description = f"{title} wrist relative to {target}; chest is shoulder midpoint"
            add(Field(f"{side}_hand_{target}_distance", f"{title} hand–{target} distance", "m", description, 0.06,
                      ("increases", "decreases"), enabled=False), magnitude(delta))
            add(Field(f"{side}_hand_{target}_distance_norm", f"{title} hand", "torso_length", description, 0.12,
                      ("moves away from", "moves closer to"), 0.50, 0.60, target), magnitude(delta) / length)
            add(Field(f"{side}_hand_{target}_forward", f"{title} hand", "torso_length",
                      description + ", projected onto body forward axis", 0.18,
                      ("moves forward relative to", "moves backward relative to"),
                      state="forward:" + target, enabled=False), dot(delta, forward) / length)
            add(Field(f"{side}_hand_{target}_height", f"{title} hand", "torso_length",
                      description + ", projected onto vertical axis", 0.18,
                      ("moves upward relative to", "moves downward relative to"),
                      state="height:" + target, enabled=False), delta[:, 1] / length)
        add(Field(f"{side}_hand_midline", f"{title} hand", "shoulder_width",
                  "Signed outward wrist distance from pelvis sagittal plane", 0.18,
                  ("moves outward", "moves inward"), state="midline"), sign * dot(wrist - pelvis, right) / width)
        opposite = "right" if side == "left" else "left"
        for suffix, target_key, target_title in (
            ("opposite_elbow", f"{opposite}_elbow", f"{opposite} elbow"),
            ("same_knee", f"{side}_knee", f"{side} knee"),
        ):
            distance = magnitude(wrist - p[target_key]) / length
            add(Field(f"{side}_wrist_{suffix}", f"{title} wrist and {target_title}", "torso_length",
                      "Euclidean separation divided by torso length", 0.20, ("move farther apart", "move closer together"),
                      0.43, 0.50, "pair_proximity", False), distance)

    hand_gap = magnitude(p["left_wrist"] - p["right_wrist"])
    add(Field("hand_gap_m", "Hands", "m", "Three-dimensional wrist separation", 0.05,
              ("move apart", "move closer"), enabled=False), hand_gap)
    add(Field("hand_gap", "Distance between the wrists", "shoulder_width", "Three-dimensional wrist separation", 0.22,
              ("increases", "decreases"), 0.55, 0.70, "together"), hand_gap / width)
    stance = np.abs(dot(p["right_ankle"] - p["left_ankle"], right))
    add(Field("stance_width_m", "Stance", "m", "Ankle separation along body lateral axis", 0.05,
              ("widens", "narrows"), enabled=False), stance)
    add(Field("stance_width", "Stance", "shoulder_width", "Ankle separation along body lateral axis", 0.20,
              ("widens", "narrows"), state="stance"), stance / width)
    ankle_offset = p["left_ankle"] - p["right_ankle"]
    add(Field("ankle_fore_aft_order", "Left ankle", "torso_length",
              "Left minus right ankle position along body forward axis, divided by torso length",
              0.20, ("moves forward relative to the right ankle", "moves backward relative to the right ankle"),
              state="ankle_order", enabled=False), dot(ankle_offset, forward) / length)
    for part in ("elbow", "knee"):
        gap = magnitude(p[f"left_{part}"] - p[f"right_{part}"]) / width
        add(Field(f"{part}_gap", f"{part.title()}s", "shoulder_width",
                  "Bilateral joint distance divided by shoulder width", 0.24,
                  ("move farther apart", "move closer together"), state="pair_width", enabled=False), gap)
    return measurements, scale


def align(values, skeleton, edges):
    starts = np.searchsorted(skeleton.time, edges[:-1] - 1e-9)
    ends = np.searchsorted(skeleton.time, edges[1:] - 1e-9)
    averaged = np.full(len(starts), np.nan)
    expected_indices = np.ceil(edges * skeleton.fps - 1e-9).astype(int)
    for index, (a, b) in enumerate(zip(starts, ends)):
        segment = values[a:b]
        expected = expected_indices[index + 1] - expected_indices[index]
        if len(segment) and len(segment) == expected and np.isfinite(segment).all():
            averaged[index] = segment.mean()
    return averaged, np.column_stack((starts, ends))


def direction_intervals(values, minimum):
    """Directional change intervals on each valid run using amplitude reversals."""
    for a, b in runs(np.isfinite(values)):
        origin = extremum = a
        trend = 0
        quiet_step = minimum * 1e-6
        for i in range(a + 1, b):
            if trend == 0:
                if abs(values[i] - values[origin]) < quiet_step:
                    origin = i
                delta = values[i] - values[origin]
                if abs(delta) >= minimum:
                    trend = 1 if delta > 0 else -1
                    extremum = i
            elif (values[i] - values[extremum]) * trend >= 0:
                extremum = i
            elif (values[extremum] - values[i]) * trend >= minimum:
                yield origin, extremum, trend
                origin, extremum, trend = extremum, i, -trend
        if trend:
            yield origin, extremum, trend


def hysteresis(values, lower, upper):
    active = False
    selected = np.zeros(len(values), dtype=bool)
    for index, value in enumerate(values):
        active = np.isfinite(value) and value <= (upper if active else lower)
        selected[index] = active
    return selected


def stable_intervals(values, variation):
    """Mark sustained low excursion without filling missing samples."""
    stable = np.zeros(len(values), bool)
    for a, b in runs(np.isfinite(values)):
        if b - a >= 5:
            windows = np.lib.stride_tricks.sliding_window_view(values[a:b], 5)
            stable[a + 2:b - 2] = np.ptp(windows, axis=1) <= variation
    for a, b in runs(stable):
        if b - a < 3:
            stable[a:b] = False
    return stable


def event_phrase(field, state):
    if state == "hold":
        if field.id == "pelvis_yaw":
            return "Body maintains its facing direction."
        return f"{field.part} stays steady."
    if state == "near_hold":
        if field.state == "pair_proximity":
            return f"{field.part} stay close together."
        return "Hands stay close together." if field.state == "together" else f"{field.part} stays near the {field.state}."
    if state in {"ahead_hold", "behind_hold"}:
        side = "ahead of" if state == "ahead_hold" else "behind"
        return f"Left ankle stays {side} the right ankle."
    if state == "across_midline":
        return f"{field.part} stays across the body midline."
    if state == "horizontal_hold":
        return "Torso stays approximately horizontal."
    if state == "repeat":
        return f"{field.part} varies cyclically."
    verb = field.verbs[state == "decrease"]
    if field.near is not None and field.state not in {"together", "pair_proximity"}:
        verb += " the " + field.state
    if field.state and field.state.startswith(("forward:", "height:")):
        verb += " the " + field.state.split(":", 1)[1]
    return f"{field.part} {verb}."


def field_role(field):
    if field.id in PRIORITY_RELATIONS:
        return "priority_relation"
    if field.id in VALIDATED_PAIR_RELATIONS:
        return "validated_pair_relation"
    if field.state == "smd_body":
        return "smd_body_angle"
    if field.state in {"pair_proximity", "pair_width", "ankle_order"}:
        return "pair_review_candidate"
    if field.state in {"ankle", "horizontal", "forward:chest", "head_torso", "ankle_pelvis"}:
        return "visual_review_candidate"
    if not field.enabled:
        return "numeric_evidence"
    if field.source == ("SMD",):
        return "core_kinematics"
    return "exploratory_relation"


def transition_core(values, edges, a, b):
    """Central 10–90% displacement range, distinct from the enclosing event."""
    segment = values[a:b]
    span = segment[-1] - segment[0]
    if abs(span) < 1e-12:
        return None
    progress = (segment - segment[0]) / span
    centers = (edges[a:b] + edges[a + 1:b + 1]) / 2
    marks = []
    for fraction in (0.1, 0.9):
        i = int(np.flatnonzero(progress >= fraction)[0])
        amount = (fraction - progress[i - 1]) / (progress[i] - progress[i - 1])
        estimate = centers[i - 1] + amount * (centers[i] - centers[i - 1])
        marks.append(round(float(np.clip(round(estimate / STEP) * STEP, edges[a], edges[b])), 6))
    return marks if marks[0] < marks[1] else None


def repetitions(values, change):
    """Find repeat runs with at least three closed, similarly sized cycles."""
    for start, stop in runs(np.isfinite(values)):
        turns = list(direction_intervals(values[start:stop], max(change, 8)))
        i = 0
        while i + 6 <= len(turns):
            count = 0
            for n in range(6, len(turns) - i + 1, 2):
                block = turns[i:i + n]
                amplitudes = np.array([abs(values[start+b] - values[start+a]) for a, b, _ in block])
                spans = np.array([b-a for a, b, _ in block])
                typical_amp, typical_span = np.median(amplitudes), np.median(spans)
                if not (
                    2 <= typical_span <= 20
                    and np.all(abs(amplitudes - typical_amp) <= typical_amp * 0.40)
                    and np.all(abs(spans - typical_span) <= max(1, typical_span * 0.30))
                    and all(left[2] != right[2] for left, right in zip(block, block[1:]))
                    and all(abs(values[start+block[j][0]] - values[start+block[j+1][1]]) <= typical_amp * 0.35
                            for j in range(0, n, 2))
                ):
                    break
                count = n
            if count:
                yield start + turns[i][0], start + turns[i+count-1][1] + 1, count // 2
            i += max(1, count)


def is_single_part(field):
    return field.source == ("SMD",) or field.state in {"ankle", "horizontal"}


def events_for(field, values, edges, support, *, full_body=False):
    if not field.enabled:
        return []
    observed = np.asarray(values, dtype=float)
    values = smooth(observed, np.arange(len(observed)), 1)
    events = []

    def emit(state, a, b, text, score):
        if edges[b] - edges[a] < 0.2 - 1e-8:
            return
        start = a - 1 if a and np.isfinite(values[a-1]) else a
        end = b + 1 if b < len(values) and np.isfinite(values[b]) else b
        event = {
            "rule_id": field.id, "state_id": state, "template_id": f"{field.id}.{state}",
            "t_start_s": round(float(edges[a]), 6), "t_end_s": round(float(edges[b]), 6),
            "text": text, "source": field.source, "salience": round(float(score), 6),
            "evidence": [{"signal": field.id, "slot_start": a, "slot_end": b,
                          "start_value": round(float(values[a]), 6), "end_value": round(float(values[b-1]), 6),
                          "read_slot_start": start, "read_slot_end": end,
                          "raw_frame_start": int(support[start, 0]), "raw_frame_end": int(support[end-1, 1])}],
        }
        if state in {"increase", "decrease"}:
            core = transition_core(values, edges, a, b)
            if core:
                event["transition_core_s"] = core
        events.append(event)

    stable = stable_intervals(values, field.change * 0.65)
    active = values.copy()
    active[stable] = np.nan
    directional = list(direction_intervals(active, field.change))
    for a, end, trend in directional:
        if not field.report_trend:
            continue
        amplitude = abs(values[end] - values[a]) / field.change
        if field.near is not None and min(values[a], values[end]) > field.far + field.change and amplitude < 2:
            continue
        state = "increase" if trend > 0 else "decrease"
        emit(state, a, end + 1, event_phrase(field, state), amplitude)

    complete_static_angle = (
        field.unit == "deg" and full_body and is_single_part(field) and not directional
        and len(values) >= 6 and np.isfinite(values).all() and np.ptp(values) <= field.change * 0.65
    )
    def emit_hold(a, b, score):
        emit("hold", a, b, event_phrase(field, "hold"), score)
        events[-1]["hold_angle_deg"] = int(round(float(np.mean(values[a:b]))))

    if complete_static_angle:
        emit_hold(0, len(values), 1.0)
    elif field.unit == "deg" and (directional or (full_body and is_single_part(field))):
        for a, b in runs(stable):
            if edges[b] - edges[a] >= 0.6 - 1e-8:
                emit_hold(a, b, 1.5 + min(2, edges[b] - edges[a]))
    if full_body and is_single_part(field):
        if field.unit == "deg" and field.id != "pelvis_yaw":
            for a, b, count in repetitions(values, field.change):
                emit("repeat", a, b, event_phrase(field, "repeat"), float(count))
                events[-1]["cycles"] = count
    if field.near is not None:
        # A second smoother may hide a brief crossing of the exit threshold.
        # Let the numeric-grid observations veto persistence across that slot.
        near = hysteresis(values, field.near, field.far) & (observed <= field.far)
        message = event_phrase(field, "near_hold")
        for a, b in runs(near):
            emit("near_hold", a, b, message, 2 + min(2, edges[b] - edges[a]))
    if field.state == "midline":
        for a, b in runs(hysteresis(values, -0.15, -0.05) & (observed <= -0.05)):
            emit("across_midline", a, b, event_phrase(field, "across_midline"), 2 + min(2, edges[b] - edges[a]))
    if field.state == "horizontal":
        near_horizontal = hysteresis(abs(values - 90), 20, 25) & (abs(observed - 90) <= 25)
        for a, b in runs(near_horizontal):
            if edges[b] - edges[a] >= 0.6 - 1e-8:
                emit("horizontal_hold", a, b, event_phrase(field, "horizontal_hold"), 2 + min(2, edges[b] - edges[a]))
    if field.state == "ankle_order":
        for sign, state in ((-1, "ahead_hold"), (1, "behind_hold")):
            mask = hysteresis(sign * values, -0.14, -0.10) & (sign * observed <= -0.10)
            for a, b in runs(mask):
                if edges[b] - edges[a] >= 0.3 - 1e-8:
                    emit(state, a, b, event_phrase(field, state), 2 + min(2, edges[b] - edges[a]))
    return events


def combined_templates():
    for target in ("head", "chest"):
        yield (f"left_hand_{target}_distance_norm", f"right_hand_{target}_distance_norm",
               f"both_hands_{target}", f"Both hands stay near the {target}.", "near_hold")
    for target in ("head", "chest"):
        yield (f"both_hands_{target}", "hand_gap", f"hands_together_{target}",
               f"Both hands stay close together near the {target}.", "near_hold")
    for state, flex, distance in (("increase", "bend", "away from"), ("decrease", "extend", "closer to")):
        for joint in ("elbow", "knee"):
            yield (f"left_{joint}_flex", f"right_{joint}_flex", f"both_{joint}s", f"Both {joint}s {flex}.", state)
        for target in ("head", "chest"):
            yield (f"left_hand_{target}_distance_norm", f"right_hand_{target}_distance_norm",
                   f"both_hands_{target}", f"Both hands move {distance} the {target}.", state)


def combine(events):
    """Merge overlapping hold facts and retain sufficiently long unmatched tails."""
    events = list(events)

    def merge(first_rule, second_rule, rule, text, state="near_hold"):
        while True:
            overlaps = []
            for i, first in enumerate(events):
                if (first["rule_id"], first["state_id"]) != (first_rule, state):
                    continue
                for j, second in enumerate(events):
                    if (second["rule_id"], second["state_id"]) != (second_rule, state):
                        continue
                    a = max(first["t_start_s"], second["t_start_s"])
                    b = min(first["t_end_s"], second["t_end_s"])
                    minimum = 0.2
                    if state != "near_hold":
                        minimum = max(minimum, 0.8 * max(
                            first["t_end_s"] - first["t_start_s"],
                            second["t_end_s"] - second["t_start_s"],
                        ))
                    if b - a >= minimum - 1e-8:
                        overlaps.append((b - a, -a, i, j, a, b))
            if not overlaps:
                return
            _, _, i, j, a, b = max(overlaps)
            first, second = events[i], events[j]
            for index in sorted((i, j), reverse=True):
                events.pop(index)
            if state == "near_hold":
                for event in (first, second):
                    if a - event["t_start_s"] >= 0.2 - 1e-8:
                        events.append(dict(event, t_end_s=a))
                    if event["t_end_s"] - b >= 0.2 - 1e-8:
                        events.append(dict(event, t_start_s=b))
            event = {
                "rule_id": rule, "state_id": state, "template_id": f"{rule}.{state}",
                "t_start_s": a, "t_end_s": b, "text": text,
                "source": tuple(sorted(set(first["source"] + second["source"] + ("MotionScript",)))),
                "salience": max(first["salience"], second["salience"]) + 0.5,
                "evidence": first["evidence"] + second["evidence"],
            }
            cores = [row.get("transition_core_s") for row in (first, second)]
            if all(cores):
                core = [max(a, *(pair[0] for pair in cores)), min(b, *(pair[1] for pair in cores))]
                if core[0] < core[1]:
                    event["transition_core_s"] = core
            events.append(event)

    for definition in combined_templates():
        merge(*definition)
    return sorted(events, key=lambda row: (row["t_start_s"], row["rule_id"], row["t_end_s"]))


def select(events, duration):
    """Prioritize a compact set, reserving the strongest event from each family."""
    def family(event):
        name = event["rule_id"]
        if name == "pelvis_yaw" and event["state_id"] in {"increase", "decrease"}:
            return "heading"
        if name.startswith("pelvis_") or event["state_id"] == "horizontal_hold":
            return "trajectory"
        if name.startswith("head_torso_"):
            return "head_alignment"
        if name.endswith("_ankle_pelvis_forward"):
            return "ankle_fore_aft"
        if name == "ankle_fore_aft_order":
            return "ankle_fore_aft"
        if "_wrist_" in name:
            return "cross_part"
        if name in {"elbow_gap", "knee_gap"}:
            return "joint_separation"
        if "hand" in name:
            return "hand_relation"
        if "stance" in name or name.endswith("_ankle_height"):
            return "stance"
        return "angles"

    ranked = sorted(events, key=lambda row: (-row["salience"], row["t_start_s"], row["rule_id"]))
    budget = max(6, int(np.ceil(3 * duration)))
    winners = {}
    for event in ranked:
        winners.setdefault(family(event), event)
    selected = list(winners.values())[:budget]
    best_hold = next((event for event in ranked if event["state_id"] == "near_hold"), None)
    if best_hold and best_hold not in selected and len(selected) < budget:
        selected.append(best_hold)
    # A nearby reversal changes the reading of an apparently one-way movement.
    for name in ("heading", "stance"):
        primary = winners.get(name)
        if not primary or primary not in selected or primary["state_id"] not in {"increase", "decrease"}:
            continue
        reversal = next((
            event for event in ranked
            if event["rule_id"] == primary["rule_id"]
            and {event["state_id"], primary["state_id"]} == {"increase", "decrease"}
            and max(event["t_start_s"], primary["t_start_s"]) - min(event["t_end_s"], primary["t_end_s"]) <= 0.30
        ), None)
        if reversal and len(selected) < budget:
            selected.append(reversal)
    count = Counter(event["rule_id"] for event in selected)
    for event in ranked:
        if len(selected) >= budget:
            break
        rule = event["rule_id"]
        if event not in selected and count.get(rule, 0) < 3:
            selected.append(event)
            count[rule] = count.get(rule, 0) + 1
    return sorted(selected, key=lambda row: (row["t_start_s"], row["rule_id"], row["t_end_s"]))


def grid_edges(skeleton):
    edges = np.arange(int(np.ceil(skeleton.duration / STEP - 1e-9)) + 1) * STEP
    edges[-1] = skeleton.duration
    return edges


def convert(skeleton, overrides=None, *, profile="exploratory"):
    if profile not in PROFILES:
        raise ValueError(f"unrecognized description profile {profile!r}")
    measured, scales = measure(skeleton)
    if overrides and set(overrides) - measured.keys():
        raise ValueError(f"unregistered signals: {sorted(set(overrides) - measured.keys())}")
    ends = grid_edges(skeleton)
    values = {}
    events = []
    registry = {}
    templates = {}
    single_part = set()
    frame_support = None
    for key, (field, source) in measured.items():
        role = field_role(field)
        if profile in {"berd-first", "smd-body"} and role == "exploratory_relation":
            field = replace(field, enabled=False)
        if profile == "smd-body" and role in {"smd_body_angle", "validated_pair_relation"}:
            field = replace(field, enabled=True)
        if overrides and key in overrides:
            config = overrides[key]
            if set(config) - {"change", "near", "far", "enabled", "report_trend"}:
                raise ValueError(f"{key}: unsupported rule override")
            field = replace(field, **config)
            if "near" in config and measured[key][0].near is None:
                raise ValueError(f"{key}: proximity thresholds require an existing near-state template")
            if not np.isfinite(field.change) or field.change <= 0:
                raise ValueError(f"{key}: change threshold must be positive")
            if (field.near is None) != (field.far is None) or (
                field.near is not None and not (np.isfinite(field.near) and field.near <= field.far < np.inf)
            ):
                raise ValueError(f"{key}: thresholds must satisfy near <= far")
        row, frame_support = align(source, skeleton, ends)
        values[key] = [round(float(value), 6) if np.isfinite(value) else None for value in row]
        registry[key] = dict(asdict(field), source=field.source, role=role)
        if is_single_part(field):
            single_part.add(key)
        if field.enabled:
            states = ["increase", "decrease"] if field.report_trend else []
            if field.unit == "deg":
                states.append("hold")
                if profile == "smd-body" and is_single_part(field) and key != "pelvis_yaw":
                    states.append("repeat")
            if field.near is not None:
                states.append("near_hold")
            if field.state == "midline":
                states.append("across_midline")
            if field.state == "horizontal":
                states.append("horizontal_hold")
            if field.state == "ankle_order":
                states.extend(("ahead_hold", "behind_hold"))
            templates.update({f"{key}.{state}": event_phrase(field, state) for state in states})
        events.extend(events_for(field, row, ends, frame_support, full_body=profile == "smd-body"))
    active = {(key, state) for key, state in (name.split(".") for name in templates)}
    for first, second, rule, phrase, state in combined_templates():
        if profile == "smd-body" and (first in single_part or second in single_part):
            continue
        if {(first, state), (second, state)} <= active:
            templates[f"{rule}.{state}"] = phrase
            active.add((rule, state))
    if profile == "smd-body":
        body = [event for event in events if event["rule_id"] in single_part]
        relations = combine([event for event in events if event["rule_id"] not in single_part])
        candidates = body + relations
        events = sorted(body + select(relations, skeleton.duration),
                        key=lambda event: (event["t_start_s"], event["rule_id"], event["t_end_s"]))
    else:
        candidates = combine(events)
        events = select(candidates, skeleton.duration)
    for index, event in enumerate(events, 1):
        event["event_id"] = index
    return {
        "version": VERSION, "description_profile": profile, "grid_step_s": STEP,
        "dataset": skeleton.dataset, "clip_id": skeleton.path.stem,
        "mapping_version": MAPPING_VERSION, "source_fps": skeleton.fps, "source_joints": dict(zip(JOINTS, skeleton.source_joints)),
        "frame_numbers": skeleton.frame_numbers.tolist(), "scale_m": scales,
        "source_smoothing": {"window_radius_frames": round(0.05 * skeleton.fps), "within_valid_contiguous_runs": True},
        "grid_edges_s": ends.round(6).tolist(), "frame_support": frame_support.tolist(),
        "fields": registry, "templates": templates, "values": values, "events": events,
        "candidate_event_count": len(candidates),
    }


def render_text(result, timing="envelope"):
    """Render a model-facing description without identifiers or dataset labels."""
    def interval(event):
        outer = (event["t_start_s"], event["t_end_s"])
        return event.get("transition_core_s", outer) if timing == "core" else outer

    description = []
    for event in sorted(result["events"], key=lambda row: (*interval(row), row["rule_id"])):
        a, b = interval(event)
        description.append(f"[{a:.2f}s–{b:.2f}s] {event['text']}")
    return "\n".join(description) + ("\n" if description else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rules", type=Path, help="JSON field overrides calibrated on BERD")
    parser.add_argument("--profile", choices=PROFILES, default="exploratory",
                        help="berd-first emits the priority relations plus core kinematics")
    parser.add_argument("--text-out", type=Path, help="Write an identifier-free text view alongside the numeric JSON")
    parser.add_argument("--time-view", choices=("envelope", "core"), default="envelope")
    args = parser.parse_args()
    if args.input.resolve() in {target.resolve() for target in (args.out, args.text_out) if target is not None}:
        parser.error("output files must reference paths other than the input skeleton")
    if args.text_out and args.text_out.resolve() == args.out.resolve():
        parser.error("--text-out and --out must reference different files")
    loader = {".csv": load_berd, ".bvh": load_kdae}.get(args.input.suffix.lower())
    if loader is None:
        parser.error("expected a BERD .csv or a KDAE .bvh")
    overrides = json.loads(args.rules.read_text(encoding="utf-8")) if args.rules else None
    result = convert(loader(args.input), overrides, profile=args.profile)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.text_out:
        args.text_out.parent.mkdir(parents=True, exist_ok=True)
        args.text_out.write_text(render_text(result, args.time_view), encoding="utf-8")
    print(f"{result['dataset']} {result['clip_id']}: {len(result['frame_support'])} rows, {len(result['events'])} events")


if __name__ == "__main__":
    main()
