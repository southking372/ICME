"""Compare native KDAE and an antialiased lower-rate view of the same raw clips."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .audit import inspect_result
from .convert import PROFILES, VERSION, convert, runs
from .skeleton import load_berd, load_kdae


FAMILIES = {
    "wrist_distance": ("hand_gap",),
    "wrist_to_head": ("left_hand_head_distance_norm", "right_hand_head_distance_norm", "both_hands_head"),
    "stance": ("stance_width",),
    "heading": ("pelvis_yaw",),
}


def downsample(skeleton, output_rate):
    if not 0 < output_rate < skeleton.fps:
        raise ValueError("output frame rate must be lower than the source frame rate")
    timeline = np.arange(int(np.floor(skeleton.duration * output_rate + 1e-9))) / output_rate
    if not len(timeline):
        raise ValueError("clip is shorter than one target frame")
    # Symmetric windowed-sinc FIR. Filter each observed run before interpolation.
    radius = int(np.ceil(4 * skeleton.fps / output_rate))
    taps = np.arange(-radius, radius + 1)
    cutoff = 0.40 * output_rate / skeleton.fps
    weights = 2 * cutoff * np.sinc(2 * cutoff * taps) * np.hamming(len(taps))
    weights /= weights.sum()
    source_time = skeleton.time
    coords = np.full((len(timeline), *skeleton.positions.shape[1:]), np.nan)
    for joint in range(coords.shape[1]):
        points = skeleton.positions[:, joint]
        for a, b in runs(np.isfinite(points).all(axis=1), skeleton.frame_numbers):
            inside = (timeline >= source_time[a] - 1e-9) & (timeline <= source_time[b-1] + 1e-9)
            samples = np.pad(points[a:b], ((radius, radius), (0, 0)), mode="edge")
            for axis in range(3):
                filtered = np.convolve(samples[:, axis], weights, mode="valid")
                coords[inside, joint, axis] = np.interp(timeline[inside], source_time[a:b], filtered)
    # Preserve NaNs and the original world origin. Times are relative to the input's first frame.
    return replace(skeleton, fps=output_rate, positions=coords, frame_numbers=np.arange(len(timeline)))


def interval_overlap(left, right):
    a, b = left["t_start_s"], left["t_end_s"]
    c, d = right["t_start_s"], right["t_end_s"]
    return max(0.0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))


def match(left, right, minimum_iou=0.5):
    ordered = sorted((
        (interval_overlap(a, b), i, j)
        for i, a in enumerate(left) for j, b in enumerate(right)
        if (a["rule_id"], a["state_id"]) == (b["rule_id"], b["state_id"])
    ), reverse=True)
    used_left, used_right = set(), set()
    pairs = []
    for overlap, i, j in ordered:
        if overlap < minimum_iou or i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        pairs.append((overlap, left[i], right[j]))
    return pairs


def event_agreement(pairs, count_left, count_right):
    return {
        "native": count_left, "comparison": count_right, "matched": len(pairs),
        "f1_at_iou_0_5": round(2 * len(pairs) / (count_left + count_right), 4) if count_left + count_right else None,
        "median_iou": median(iou for iou, _, _ in pairs),
        "median_onset_error_s": median(abs(a["t_start_s"] - b["t_start_s"]) for _, a, b in pairs),
        "median_offset_error_s": median(abs(a["t_end_s"] - b["t_end_s"]) for _, a, b in pairs),
    }


def median(items):
    values = list(items)
    return round(float(np.median(values)), 4) if values else None


def run_rate_audit(rows, root, rate, profile):
    results = defaultdict(lambda: {"left": 0, "right": 0, "pairs": [], "seen": set()})
    clip_errors = defaultdict(list)
    durations = []
    for row in rows:
        if row["dataset"] != "kdae":
            continue
        source = load_kdae(root / row["path"])
        comparison = downsample(source, rate)
        native, reduced = convert(source, profile=profile), convert(comparison, profile=profile)
        inspect_result(native)
        inspect_result(reduced)
        durations.append(float(source.duration - comparison.duration))
        for name in native["values"]:
            a = np.asarray(native["values"][name], float)
            b = np.asarray(reduced["values"][name], float)
            n = min(len(a), len(b))
            a, b = a[:n], b[:n]
            valid = np.isfinite(a) & np.isfinite(b)
            if valid.any():
                clip_errors[name].append(float(np.median(abs(a[valid] - b[valid]))))
        for name, rules in FAMILIES.items():
            left = [e for e in native["events"] if e["rule_id"] in rules]
            right = [e for e in reduced["events"] if e["rule_id"] in rules]
            summary = results[name]
            if left or right:
                summary["seen"].add(row["subject"])
            summary["left"] += len(left)
            summary["right"] += len(right)
            summary["pairs"].extend(match(left, right))
    if not durations:
        raise ValueError("manifest does not contain KDAE clips")
    return {
        "clips": len(durations), "output_rate_hz": rate, "max_discarded_tail_s": round(max(durations), 6),
        "median_per_clip_grid_absolute_error": {name: median(values) for name, values in clip_errors.items()},
        "events": {name: {**event_agreement(data["pairs"], data["left"], data["right"]),
                          "subjects_with_events": len(data["seen"])} for name, data in sorted(results.items())},
    }


def basis_signals(skeleton):
    left = skeleton.joint("left_wrist")
    right = skeleton.joint("right_wrist")
    head = skeleton.joint("head")
    hip_axis = (skeleton.joint("right_hip") - skeleton.joint("left_hip"))[:, [0, 2]]
    hip_norm = np.linalg.norm(hip_axis, axis=1)
    hip_axis = np.divide(hip_axis, hip_norm[:, None], out=np.full_like(hip_axis, np.nan), where=hip_norm[:, None] > 1e-8)
    ankles = (skeleton.joint("right_ankle") - skeleton.joint("left_ankle"))[:, [0, 2]]
    return {
        "hand_gap": np.linalg.norm(left - right, axis=1),
        "left_hand_head_distance_norm": np.linalg.norm(left - head, axis=1),
        "right_hand_head_distance_norm": np.linalg.norm(right - head, axis=1),
        "stance_width": np.abs((ankles * hip_axis).sum(axis=1)),
    }


def read_raw_transition(values, time, a, b, margin):
    """Reference direction from robust raw endpoint windows, with the middle left out."""
    width = min(0.2, (b - a) / 3)
    before = values[(time >= a) & (time < a + width)]
    after = values[(time >= b - width) & (time < b)]
    if len(before) < 2 or len(after) < 2 or not np.isfinite(before).all() or not np.isfinite(after).all():
        return "unverifiable"
    delta = float(np.median(after) - np.median(before))
    if abs(delta) < margin:
        return "too_small"
    return "increase" if delta > 0 else "decrease"


def ramp_reference(values, time, a, b, expected_sign):
    """Fit a constant-ramp-constant reference locally to unfiltered coordinates."""
    observed = (time >= a - 0.35) & (time < b + 0.35)
    coords = time[observed]
    target = values[observed]
    if len(coords) < 8 or not np.isfinite(target).all():
        return None
    # Fit in a continuous-time grid independent of the converter's 0.1 s grid.
    left = np.arange(max(coords[0], a - 0.30), min(b - 0.10, a + 0.30) + 1e-9, 0.025)
    right = np.arange(max(a + 0.10, b - 0.30), min(coords[-1], b + 0.30) + 1e-9, 0.025)
    if not len(left) or not len(right):
        return None
    onset, offset = np.meshgrid(left, right)
    duration = offset - onset
    valid = duration >= 0.15
    if not valid.any():
        return None
    start, stop, width = onset[valid], offset[valid], duration[valid]
    ramps = np.clip((coords[None, :] - start[:, None]) / width[:, None], 0, 1)
    ramps -= ramps.mean(axis=1, keepdims=True)
    centered = target - target.mean()
    energy = np.square(ramps).sum(axis=1)
    covariance = (ramps * centered).sum(axis=1)
    valid = (energy > 1e-12) & (expected_sign * covariance > 0)
    if not valid.any() or np.square(centered).sum() < 1e-12:
        return None
    score = np.zeros(len(energy))
    score[valid] = np.square(covariance[valid]) / energy[valid] / np.square(centered).sum()
    best = int(np.argmax(score))
    if score[best] < 0.8 or abs(covariance[best] / energy[best]) < 0.03:
        return None
    return float(start[best]), float(stop[best])


def raw_direction_audit(rows, root, profile):
    counts = defaultdict(lambda: defaultdict(int))
    holds = defaultdict(list)
    timing = defaultdict(list)
    core_timing = defaultdict(list)
    tried = defaultdict(int)
    for row in rows:
        ds = row["dataset"]
        skeleton = {"berd": load_berd, "kdae": load_kdae}[ds](root / row["path"])
        signals = basis_signals(skeleton)
        result = convert(skeleton, profile=profile)
        for event in result["events"]:
            key, state = event["rule_id"], event["state_id"]
            if state == "near_hold":
                a, b = event["t_start_s"], event["t_end_s"]
                mask = (skeleton.time >= a) & (skeleton.time < b)
                predicates = []
                for entry in event["evidence"]:
                    signal = entry["signal"]
                    spec = result["fields"][signal]
                    if signal not in signals or spec["far"] is None:
                        predicates = []
                        break
                    scale = result["scale_m"][spec["unit"]]
                    if scale is None:
                        predicates = []
                        break
                    run = signals[signal][mask]
                    predicates.append(np.isfinite(run) & (run <= spec["far"] * scale))
                if predicates and mask.any():
                    holds[f"{ds}:{key}"].append(float(np.mean(np.logical_and.reduce(predicates))))
            if state not in ("increase", "decrease"):
                continue
            if key in signals:
                reference = [key]
            elif key == "both_hands_head":
                reference = ["left_hand_head_distance_norm", "right_hand_head_distance_norm"]
            else:
                continue
            opinions = [read_raw_transition(signals[name], skeleton.time, event["t_start_s"], event["t_end_s"], 0.02)
                        for name in reference]
            status = "agrees" if all(opinion == state for opinion in opinions) else (
                "unverifiable" if "unverifiable" in opinions else "weak" if "too_small" in opinions else "disagrees"
            )
            counts[f"{ds}:{key}"][status] += 1
            # Bilateral text covers the intersection of the two local observations.
            group = f"{ds}:{'wrist_to_head' if key != 'hand_gap' and key != 'stance_width' else key}"
            tried[group] += 1
            a, b = event["t_start_s"], event["t_end_s"]
            fits = [ramp_reference(signals[name], skeleton.time, a, b, 1 if state == "increase" else -1)
                    for name in reference]
            if all(fit is not None for fit in fits):
                onset = max(fit[0] for fit in fits)
                offset = min(fit[1] for fit in fits)
                if onset < offset:
                    timing[group].append((a - onset, b - offset))
                    if "transition_core_s" in event:
                        lo, hi = event["transition_core_s"]
                        core_timing[group].append(((abs(a - onset), abs(b - offset)),
                                                   (abs(lo - onset), abs(hi - offset))))
    return (
        {key: dict(value) for key, value in sorted(counts.items())},
        {name: {"tested": total, "clear_ramp_fit": len(timing[name]),
                "median_signed_onset_error_s": median(pair[0] for pair in timing[name]),
                "median_signed_offset_error_s": median(pair[1] for pair in timing[name]),
                "median_onset_error_s": median(abs(pair[0]) for pair in timing[name]),
                "median_offset_error_s": median(abs(pair[1]) for pair in timing[name]),
                "both_boundaries_within_0_15_s": sum(max(map(abs, pair)) <= 0.15 + 1e-9 for pair in timing[name]),
                "paired_core_comparison": {
                    "events": len(core_timing[name]),
                    "enclosing_median_onset_error_s": median(pair[0][0] for pair in core_timing[name]),
                    "core_median_onset_error_s": median(pair[1][0] for pair in core_timing[name]),
                    "enclosing_median_offset_error_s": median(pair[0][1] for pair in core_timing[name]),
                    "core_median_offset_error_s": median(pair[1][1] for pair in core_timing[name]),
                }}
         for name, total in sorted(tried.items())},
        {key: {"events": len(values), "median_supported_raw_frame_fraction": median(values),
               "events_below_80_percent_support": sum(value < 0.8 for value in values)}
         for key, values in sorted(holds.items())},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--rate", type=float, default=30.0)
    parser.add_argument("--profile", choices=PROFILES, default="exploratory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    direction, boundaries, holds = raw_direction_audit(rows, args.data_root, args.profile)
    result = {"version": VERSION, "description_profile": args.profile,
              "native_vs_lower_rate": run_rate_audit(rows, args.data_root, args.rate, args.profile),
              "raw_geometry_direction": direction, "raw_near_hold_support": holds,
              "local_raw_ramp_boundary_diagnostic": boundaries}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
