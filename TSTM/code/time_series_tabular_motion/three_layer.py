"""Extract a shared skeleton or export aligned text and numeric motion views."""

import argparse
import json
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory

import numpy as np

from .audit import inspect_result
from .convert import VERSION, combined_templates, convert
from .export import LOADERS, validate_manifest
from .skeleton import JOINTS, MAPPING_VERSION


FORMAT = "1.0"
PROFILE = "smd-body"
SOURCE_TYPES = {".csv": "berd", ".bvh": "kdae"}
FLEXION_BANDS = {
    "knee": (15, 60),
    "elbow": (15, 90),
}
POSTURE_WORDS = ("nearly straight", "bent", "deeply bent")
UNITS = {
    "deg": "degrees", "m": "m", "m/s": "m/s",
    "torso_length": "torso lengths", "shoulder_width": "shoulder widths",
}
METRIC_COMPANIONS = {
    "left_hand_head_distance_norm": "left_hand_head_distance",
    "right_hand_head_distance_norm": "right_hand_head_distance",
    "hand_gap": "hand_gap_m",
    "stance_width": "stance_width_m",
}


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def read_skeleton(path):
    dataset = SOURCE_TYPES.get(path.suffix.lower())
    if dataset is None:
        raise ValueError("expected a BERD Expertise .csv or a KDAE .bvh")
    return LOADERS[dataset](path)


def extract(skeleton):
    return {
        "mapping_version": MAPPING_VERSION,
        "source_fps": skeleton.fps,
        "source_joints": dict(zip(JOINTS, skeleton.source_joints)),
        "frame_numbers": skeleton.frame_numbers.tolist(),
        "time_s": skeleton.time.tolist(),
        "joint_names": list(JOINTS),
        "xyz_m": np.where(np.isfinite(skeleton.positions), skeleton.positions, None).tolist(),
        "valid": np.isfinite(skeleton.positions).all(axis=2).tolist(),
    }


def posture_text(rule, angle):
    for joint, (low, high) in FLEXION_BANDS.items():
        if rule.endswith(f"_{joint}_flex"):
            index = 0 if angle < low else 1 if angle < high else 2
            side = rule.split("_", 1)[0].capitalize()
            return f"{side} {joint} stays {POSTURE_WORDS[index]}."
    return None


def field_catalog(result):
    fields = result["fields"]
    channels = list(fields)
    combinations = {}
    for first, second, rule, _, state in combined_templates():
        template_id = f"{rule}.{state}"
        if template_id in result["templates"]:
            combinations[template_id] = [first, second]
    return {
        "format_version": FORMAT,
        "ruleset_version": VERSION,
        "profile": PROFILE,
        "mapping_version": MAPPING_VERSION,
        "grid_step_s": result["grid_step_s"],
        "channel_order": channels,
        "fields": fields,
        "direct_and_combined_templates": result["templates"],
        "combination_inputs": combinations,
        "flexion_hold_bands_deg": FLEXION_BANDS,
        "flexion_hold_words": POSTURE_WORDS,
        "metric_display_companions": METRIC_COMPANIONS,
    }


def event_numbering(result, event, edge_index):
    """Return typed measurements with their channel and time-slot provenance."""
    state = event["state_id"]
    rule = event["rule_id"]
    a, b = (edge_index[event[k]] for k in ("t_start_s", "t_end_s"))
    arguments = []
    for entry in event["evidence"]:
        signal = entry["signal"]
        reference = METRIC_COMPANIONS.get(signal, signal)
        values = result["values"][reference][a:b]
        if any(value is None for value in values):
            reference = signal
            values = result["values"][reference][a:b]
        field = result["fields"][reference]
        unit = field["unit"]
        argument = {"channel": reference, "unit": unit, "slot_start": a, "slot_end": b}
        if state == "hold":
            argument.update(kind="representative_angle", values=[event["hold_angle_deg"]])
        elif state == "repeat":
            argument.update(kind="cycle_count", unit="cycles", values=[event["cycles"]])
        elif state in {"increase", "decrease"} and rule == signal:
            # These values use the detector's second smoother. A metric copy is
            # proportional to the detector's signal and uses the same endpoints.
            scale = 1 if reference == signal else result["scale_m"][result["fields"][signal]["unit"]]
            argument.update(kind="detector_endpoints", values=[
                round(entry[key] * scale, 6) for key in ("start_value", "end_value")
            ])
        else:
            # A composed event can cover only the intersection of two detections.
            argument.update(kind="observed_range", values=[min(values), max(values)])
        arguments.append(argument)
    return arguments


def format_measurement(argument, fields, *, show_channel):
    unit = UNITS.get(argument["unit"], argument["unit"])
    values = [format(value, ".6g") for value in argument["values"]]
    kind = argument["kind"]
    if kind == "cycle_count":
        phrase = f"{values[0]} cycles"
    elif kind == "representative_angle":
        phrase = f"representative angle {values[0]} {unit}"
    elif kind == "detector_endpoints":
        phrase = f"from {values[0]} to {values[1]} {unit}"
    else:
        phrase = f"observed range {values[0]} to {values[1]} {unit}"
    if show_channel:
        field = fields[argument["channel"]]
        return f"{field['part']} ({field['definition'].split(';')[0]}): {phrase}"
    return phrase


def build_views(result):
    inspect_result(result)
    edges = result["grid_edges_s"]
    edge_index = {t: i for i, t in enumerate(edges)}
    columns = list(zip(*result["values"].values()))
    matrix = [[0 if value is None else value for value in row] for row in columns]
    valid = [[int(value is not None) for value in row] for row in columns]
    qualitative, quantified, events = [], [], []
    for event in result["events"]:
        text = event["text"]
        if event["state_id"] == "hold":
            text = posture_text(event["rule_id"], event["hold_angle_deg"]) or text
        measurements = event_numbering(result, event, edge_index)
        annotation = "; ".join(
            format_measurement(arg, result["fields"], show_channel=len(measurements) > 1)
            for arg in measurements
        )
        qualitative.append(text)
        quantified.append(f"{text.removesuffix('.')} ({annotation}).")
        events.append({
            **{key: value for key, value in event.items() if key != "text"},
            "line_index": len(qualitative) - 1,
            "slot_start": edge_index[event["t_start_s"]],
            "slot_end": edge_index[event["t_end_s"]],
            "numeric_arguments": measurements,
        })
    return qualitative, quantified, [edges, matrix, valid], events


def write_clip(folder, result):
    qualitative, quantified, numeric, events = build_views(result)
    folder.mkdir()
    for name, lines in (("layer1.txt", qualitative), ("layer2.txt", quantified)):
        (folder / name).write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    dump(folder / "layer3.json", numeric)
    dump(folder / "events.json", {
        "events": events,
        **{k: result[k] for k in ("frame_support", "frame_numbers", "scale_m", "source_fps", "source_smoothing")},
    })


def export_clips(inputs, destination, *, batch):
    if destination.exists():
        raise FileExistsError(f"export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".three-layer-", dir=destination.parent) as staging:
        output = Path(staging) / "complete"
        output.mkdir()
        provenance = []
        catalog = None
        for row, path in inputs:
            skeleton = LOADERS[row["dataset"]](path)
            result = convert(skeleton, profile=PROFILE)
            current = field_catalog(result)
            if catalog is None:
                catalog = current
            elif catalog != current:
                raise ValueError(f"inconsistent channel or event catalog: {path}")
            key = secrets.token_hex(16) if batch else "clip"
            write_clip(output / key, result)
            source = {name: row[name] for name in ("dataset", "path", "subject", "split", "label") if name in row}
            provenance.append({"id": key, **source, "source_joints": result["source_joints"]})
        dump(output / "catalog.json", catalog)
        dump(output / "provenance.json", provenance)
        output.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("clip", "extract", "batch"):
        cmd = commands.add_parser(name)
        cmd.add_argument("input", type=Path)
        cmd.add_argument("--out", type=Path, required=True)
        if name == "batch":
            cmd.add_argument("--data-root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "batch":
        rows = json.loads(args.input.read_text(encoding="utf-8-sig"))
        inputs = validate_manifest(rows, args.data_root)
        secrets.SystemRandom().shuffle(inputs)
        export_clips(inputs, args.out, batch=True)
    elif args.command == "clip":
        dataset = SOURCE_TYPES.get(args.input.suffix.lower())
        if dataset is None:
            parser.error("clip expects a BERD Expertise .csv or a KDAE .bvh")
        export_clips([({"dataset": dataset, "path": str(args.input)}, args.input)], args.out, batch=False)
    else:
        payload = extract(read_skeleton(args.input))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8") as output:
            json.dump(payload, output, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
