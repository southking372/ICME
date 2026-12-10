import unittest

from .convert import convert
from .test_convert import gesture
from .three_layer import build_views, extract, field_catalog, posture_text


class ThreeLayerTests(unittest.TestCase):
    def test_both_text_layers_share_events_and_channel_evidence(self):
        result = convert(gesture(30), profile="smd-body")
        first, second, numeric, events = build_views(result)
        self.assertEqual(len(first), len(second))
        self.assertEqual(len(first), len(result["events"]))
        self.assertTrue(events)
        self.assertEqual(field_catalog(result)["channel_order"], list(result["values"]))
        for index, (plain, annotated, event, original) in enumerate(zip(first, second, events, result["events"])):
            self.assertFalse(any(character.isdecimal() for character in plain))
            self.assertTrue(annotated.startswith(plain.removesuffix(".") + " ("))
            self.assertTrue(any(character.isdecimal() for character in annotated))
            self.assertEqual(event["line_index"], index)
            self.assertEqual(event["event_id"], original["event_id"])
            self.assertEqual(numeric[0][event["slot_start"]], original["t_start_s"])
            self.assertEqual(numeric[0][event["slot_end"]], original["t_end_s"])
            for argument in event["numeric_arguments"]:
                self.assertIn(argument["channel"], result["values"])
                self.assertEqual(argument["slot_start"], event["slot_start"])
                self.assertEqual(argument["slot_end"], event["slot_end"])

    def test_numeric_matrix_keeps_zero_separate_from_missing(self):
        source = gesture(125, gap=True)
        result = convert(source, profile="smd-body")
        _, _, (edges, values, validity), _ = build_views(result)
        self.assertEqual(len(values) + 1, len(edges))
        self.assertEqual(len(values), len(validity))
        self.assertIn(0, [flag for row in validity for flag in row])
        for i, column in enumerate(result["values"].values()):
            self.assertEqual(
                [(row[i], flags[i]) for row, flags in zip(values, validity)],
                [(0, 0) if value is None else (value, 1) for value in column],
            )
        skeleton = extract(source)
        self.assertEqual(len(skeleton["joint_names"]), 18)
        self.assertEqual(len(skeleton["xyz_m"]), len(skeleton["frame_numbers"]))

    def test_qualitative_flexion_holds_describe_the_pose(self):
        self.assertEqual(posture_text("left_knee_flex", 10), "Left knee stays nearly straight.")
        self.assertEqual(posture_text("left_knee_flex", 30), "Left knee stays bent.")
        self.assertEqual(posture_text("left_knee_flex", 60), "Left knee stays deeply bent.")
        self.assertEqual(posture_text("right_elbow_flex", 90), "Right elbow stays deeply bent.")


if __name__ == "__main__":
    unittest.main()
