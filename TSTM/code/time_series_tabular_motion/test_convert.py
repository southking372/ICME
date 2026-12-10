import json
from tempfile import TemporaryDirectory
import unittest
from pathlib import Path

import numpy as np

from .audit import inspect_result
from .convert import Field, align, convert, direction_intervals, events_for, measure, render_text, repetitions, select, transition_core, upper_arm_elevation
from .export import export_manifest, validate_manifest
from .rate_audit import downsample, match, ramp_reference
from .skeleton import JOINTS, prepare


def gesture(fps, gap=False):
    time = np.arange(5 * fps) / fps
    frames = np.arange(len(time))
    neutral = np.array([
        [0, 1.0, 0], [0, 1.2, 0], [0, 1.5, 0], [0, 1.65, 0],
        [-0.08, 1.48, 0], [-0.20, 1.46, 0], [-0.37, 1.30, 0], [-0.54, 1.2, 0.12],
        [0.08, 1.48, 0], [0.20, 1.46, 0], [0.37, 1.30, 0], [0.54, 1.2, 0.12],
        [-0.10, 0.95, 0], [-0.13, 0.54, 0], [-0.14, 0.09, 0],
        [0.10, 0.95, 0], [0.13, 0.54, 0], [0.14, 0.09, 0],
    ])
    xyz = np.repeat(neutral[None, ...], len(time), axis=0)
    move = np.clip(time - 1, 0, 1) * np.clip(4 - time, 0, 1)
    xyz[:, 7] += move[:, None] * [0.49, 0.43, 0]
    xyz[:, 11] += move[:, None] * [-0.49, 0.43, 0]
    if gap:
        keep = ~((time >= 2.6) & (time < 2.8))
        xyz, frames = xyz[keep], frames[keep]
    return prepare("synthetic", Path("gesture"), fps, xyz, frames, JOINTS)


class ConversionTests(unittest.TestCase):
    def test_dual_rate_same_physical_gesture(self):
        results = [convert(gesture(fps)) for fps in (30, 125)]
        for result in results:
            self.assertEqual(len(result["grid_edges_s"]), 51)
            self.assertGreater(inspect_result(result), 0)
            event, = [e for e in result["events"] if e["rule_id"] == "hands_together_head"]
            self.assertLess(event["t_start_s"], 2.1)
            self.assertGreater(event["t_end_s"], 2.9)
            self.assertEqual(len(event["evidence"]), 3)
        np.testing.assert_allclose(results[0]["values"]["hand_gap"], results[1]["values"]["hand_gap"], atol=0.05)

    def test_missing_source_frames_disconnect_events(self):
        source = gesture(30, gap=True)
        measured, _ = measure(source)
        signal, _ = align(measured["hand_gap"][1], source, np.arange(51) * 0.1)
        self.assertTrue(np.isnan(signal[26:28]).all())
        for event in convert(source)["events"]:
            self.assertFalse(event["t_start_s"] < 2.6 and event["t_end_s"] > 2.8)

    def test_small_steps_can_accumulate_to_a_real_transition(self):
        values = np.linspace(0, 0.5, 101)
        self.assertEqual(list(direction_intervals(values, 0.2)), [(0, 100, 1)])

    def test_lower_rate_preserves_gaps_and_primary_event(self):
        original = gesture(125)
        reduced = downsample(original, 30)
        self.assertEqual(reduced.fps, 30)
        self.assertEqual(reduced.duration, original.duration)
        coarse = convert(reduced, profile="berd-first")
        fine = convert(original, profile="berd-first")
        primary = lambda result: [event for event in result["events"] if event["rule_id"] == "hands_together_head"]
        self.assertEqual(len(match(primary(coarse), primary(fine))), 1)
        missing = convert(downsample(gesture(125, gap=True), 30), profile="berd-first")
        self.assertEqual(missing["values"]["hand_gap"][26:28], [None, None])

    def test_profile_retains_numeric_data_and_only_admits_priority_description_fields(self):
        source = gesture(30)
        exploratory = convert(source)
        primary = convert(source, profile="berd-first")
        self.assertEqual(primary["values"], exploratory["values"])
        self.assertTrue(primary["fields"]["left_hand_head_distance_norm"]["enabled"])
        self.assertFalse(primary["fields"]["left_hand_chest_distance_norm"]["enabled"])
        self.assertFalse(primary["fields"]["right_hand_midline"]["enabled"])
        self.assertFalse(any("chest" in key for key in primary["templates"]))

    def test_raw_ramp_reference_estimates_known_onset_and_offset(self):
        time = np.arange(0, 3, 1 / 125)
        signal = 0.2 + 0.3 * np.clip((time - 1.0) / 0.7, 0, 1)
        onset, offset = ramp_reference(signal, time, 0.85, 1.85, 1)
        self.assertAlmostEqual(onset, 1.0, places=2)
        self.assertAlmostEqual(offset, 1.7, places=2)

    def test_transition_core_excludes_flat_shoulders_of_either_direction(self):
        edges = np.arange(21) / 10
        centers = (edges[:-1] + edges[1:]) / 2
        samples = np.clip((centers - 0.4) / 1.1, 0, 1)
        for sign in (-1, 1):
            self.assertEqual(transition_core(sign * samples, edges, 0, 20), [0.5, 1.4])

    def test_arm_elevation_has_no_signed_wrap_or_sagittal_singularity(self):
        vectors = np.array([[0, -1, 0], [0, 0, 1], [0, 0, -1], [1, 0, 0],
                            [0, 1, 0], [0, 0, 0]], dtype=float)
        np.testing.assert_allclose(upper_arm_elevation(vectors), [0, 90, 90, 90, 180, np.nan])

    def test_model_text_uses_only_events_and_sorts_the_rendered_intervals(self):
        events = [
            {"rule_id": "first", "t_start_s": 0.0, "t_end_s": 2, "transition_core_s": [1.0, 1.9], "text": "First."},
            {"rule_id": "second", "t_start_s": 0.5, "t_end_s": 1, "text": "Second."},
        ]
        text = render_text({"clip_id": "F08SA0V1", "dataset": "kdae", "events": events}, timing="core")
        self.assertEqual(text.splitlines(), ["[0.50s–1.00s] Second.", "[1.00s–1.90s] First."])
        self.assertNotIn("F08SA0V1", text)

    def test_batch_export_separates_model_input_and_provenance(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "17_2_04.csv"
            synthetic = gesture(30)
            values = np.column_stack((synthetic.frame_numbers, synthetic.positions.reshape(-1, 54)))
            np.savetxt(source, values, delimiter=",", header="," + ",".join(str(i) for i in range(54)), comments="")
            row = {"dataset": "berd", "subject": "actor:17", "split": "dev", "path": source.name, "label": 2}
            with self.assertRaisesRegex(ValueError, "crosses splits"):
                validate_manifest([row, dict(row, split="train")], root)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps([row]))
            out = root / "export"
            self.assertEqual(export_manifest(manifest, root, out)["clips_by_dataset"], {"berd": 1})
            sample = json.loads((out / "model_inputs.jsonl").read_text())
            self.assertEqual(set(sample), {"id", "grid_edges_s", "values", "description"})
            self.assertNotIn(source.stem, json.dumps(sample))
            provenance, = json.loads((out / "provenance.json").read_text())
            self.assertEqual(provenance["id"], sample["id"])
            self.assertEqual(provenance["label"], 2)
            self.assertTrue((out / "evidence" / f"{sample['id']}.json").is_file())

    def test_brief_separation_breaks_smoothed_hands_together_claim(self):
        field = Field("hand_gap", "Hands", "shoulder_width", "Wrist separation", 0.22,
                      ("move apart", "move closer"), near=0.55, far=0.70, state="together")
        values = np.array([0.40, 0.51, 0.63, 0.73, 0.66])
        edges = np.arange(len(values) + 1) / 10
        supports = np.column_stack((np.arange(len(values)), np.arange(1, len(values) + 1)))
        outputs = [e for e in events_for(field, values, edges, supports) if e["state_id"] == "near_hold"]
        self.assertEqual([(e["t_start_s"], e["t_end_s"]) for e in outputs], [(0.0, 0.3)])

    def test_horizontal_torso_can_be_reported_without_a_preceding_change(self):
        field = Field("trunk_inclination", "Torso inclination", "deg", "Torso angle",
                      12, ("increases", "decreases"), state="horizontal")
        edges = np.arange(11) / 10
        supports = np.column_stack((np.arange(10), np.arange(1, 11)))
        event, = events_for(field, np.full(10, 92.0), edges, supports)
        self.assertEqual((event["state_id"], event["t_start_s"], event["t_end_s"]), ("horizontal_hold", 0.0, 1.0))

    def test_relative_fields_ignore_translation_and_head_field_ignores_rigid_torso_pitch(self):
        skeleton = gesture(30)
        args = skeleton.dataset, skeleton.path, skeleton.fps
        translated = skeleton.positions + skeleton.time[:, None, None] * [0.2, 0.1, 0.4]
        shifted = prepare(*args, translated, skeleton.frame_numbers, JOINTS)
        original, _ = measure(skeleton)
        moved, _ = measure(shifted)
        for key in ("head_torso_forward", "head_torso_lateral",
                    "left_ankle_pelvis_forward", "right_ankle_pelvis_forward"):
            np.testing.assert_allclose(moved[key][1], original[key][1], atol=1e-10)
        rotation = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
        tilted = prepare(*args, skeleton.positions @ rotation.T, skeleton.frame_numbers, JOINTS)
        values, _ = measure(tilted)
        np.testing.assert_allclose(values["head_torso_forward"][1], original["head_torso_forward"][1], atol=1e-10)

    def test_forward_head_and_ankle_changes_have_separate_evidence(self):
        skeleton = gesture(30)
        coords = skeleton.positions.copy()
        advance = np.clip(skeleton.time - 1.0, 0, 1)
        coords[:, JOINTS.index("head"), 2] += 0.13 * advance
        coords[:, JOINTS.index("right_ankle"), 2] += 0.25 * advance
        sk = prepare(skeleton.dataset, skeleton.path, skeleton.fps, coords, skeleton.frame_numbers, JOINTS)
        names = ("head_torso_forward", "right_ankle_pelvis_forward")
        result = convert(sk, {name: {"enabled": True} for name in names}, profile="berd-first")
        for name in names:
            event = next(e for e in result["events"] if e["rule_id"] == name and e["state_id"] == "increase")
            self.assertIn("moves forward relative to", event["text"])
            self.assertEqual([row["signal"] for row in event["evidence"]], [name])

    def test_repeat_requires_three_whole_cycles_and_never_joins_missing_signal(self):
        triangle = np.array([0, 10, 20, 30, 40, 30, 20, 10])
        series = np.r_[np.tile(triangle, 3), 0]
        self.assertEqual(list(repetitions(series, 8)), [(0, 25, 3)])
        self.assertEqual(list(repetitions(series[:17], 8)), [])
        gapped = series.astype(float)
        gapped[11] = np.nan
        self.assertEqual(list(repetitions(gapped, 8)), [])
        edges = np.arange(len(series) + 1) / 10
        support = np.column_stack((np.arange(len(series)), np.arange(1, len(series) + 1)))
        field = Field("right_elbow_flex", "Right elbow flexion", "deg", "Elbow", 8, ("increases", "decreases"))
        events = events_for(field, series, edges, support, full_body=True)
        repeats = [event for event in events if event["state_id"] == "repeat"]
        self.assertEqual([(event["cycles"], event["text"]) for event in repeats],
                         [(3, "Right elbow flexion varies cyclically.")])

    def test_smd_body_profile_keeps_angular_states_outside_relationship_budget(self):
        result = convert(gesture(30), profile="smd-body")
        self.assertGreater(inspect_result(result), 0)
        self.assertTrue(result["fields"]["neck_forward_inclination"]["enabled"])
        holds = [e for e in result["events"] if e["state_id"] == "hold" and e["t_start_s"] == 0 and e["t_end_s"] == 5]
        self.assertGreater(len(holds), 5)
        self.assertTrue(all(e["rule_id"] in result["fields"] for e in holds))
        self.assertTrue(all(isinstance(e["hold_angle_deg"], int) for e in holds))
        self.assertEqual(result["templates"]["hand_gap.decrease"], "Distance between the wrists decreases.")
        self.assertIn("left_elbow_flex.repeat", result["templates"])

    def test_smd_body_enables_validated_pair_rules_for_both_source_rates(self):
        pair_states = {
            "ankle_fore_aft_order": {"increase", "decrease", "ahead_hold", "behind_hold"},
            "elbow_gap": {"increase", "decrease"},
        }
        for fps in (30, 125):
            source = gesture(fps)
            primary = convert(source, profile="smd-body")
            control = convert(source, {name: {"enabled": False} for name in pair_states}, profile="smd-body")
            self.assertEqual(primary["values"], control["values"])
            for name, states in pair_states.items():
                self.assertTrue(primary["fields"][name]["enabled"])
                self.assertEqual({key.split(".")[1] for key in primary["templates"] if key.startswith(name + ".")}, states)
                self.assertFalse(control["fields"][name]["enabled"])
            for name in ("knee_gap", "left_wrist_opposite_elbow", "right_wrist_opposite_elbow",
                         "left_wrist_same_knee", "right_wrist_same_knee"):
                self.assertFalse(primary["fields"][name]["enabled"])

    def test_compact_output_preserves_turn_and_nearby_stance_reversal(self):
        def row(rule, state, a, b, score):
            return {"rule_id": rule, "state_id": state, "t_start_s": a, "t_end_s": b, "salience": score}

        turns = row("pelvis_yaw", "increase", 0.2, 0.7, 1)
        turns_back = row("pelvis_yaw", "decrease", 0.65, 1.1, 0.9)
        widen = row("stance_width", "increase", 0.5, 1.1, 2)
        narrow = row("stance_width", "decrease", 1.2, 1.7, 1)
        loud = [row("pelvis_lateral", "increase", i / 10, i / 10 + 0.2, 10 - i) for i in range(8)]
        selected = select(loud + [turns, turns_back, widen, narrow], duration=1.8)
        self.assertEqual(len(selected), 6)
        self.assertIn(turns, selected)
        self.assertIn(turns_back, selected)
        self.assertIn(widen, selected)
        self.assertIn(narrow, selected)


if __name__ == "__main__":
    unittest.main()
