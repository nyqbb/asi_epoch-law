"""SUP-70-02 text-to-spacetime mapping records and priorities."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence import adapters  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402


class TextMappingTests(unittest.TestCase):
    """Cover mapping records, priority, missing units and ambiguity."""

    def test_explicit_binding_keeps_value_and_reports_missing_unit(self):
        result = adapters.map_language_scene({
            "text": "把 5 加到 B",
            "slot_bindings": [{"slot": "space_range", "value": 5, "start": 2, "end": 3}],
        })
        adopted = result["adopted_mapping"]["space_range"]
        self.assertEqual(5, adopted["value_or_ref"])
        self.assertIsNone(adopted["unit"])
        self.assertEqual("unit_missing", adopted["missing_reason"])
        mapping = next(item for item in result["mappings"] if item["status"] == "explicit")
        self.assertEqual(3, mapping["priority"])
        self.assertEqual("space_range", mapping["target_slot"])
        self.assertEqual("explicit.slot_binding.v1", mapping["evidence"][0]["rule_id"])
        self.assertEqual({"start": 2, "end": 3, "text": "5"}, mapping["text_span"])

    def test_nouns_and_hierarchy_never_become_six_values(self):
        tokens = [
            {"text": "木", "start": 0, "end": 1, "pos": "名词"},
            {"text": "林", "start": 1, "end": 2, "pos": "名词"},
            {"text": "森", "start": 2, "end": 3, "pos": "名词"},
        ]
        result = adapters.map_language_scene({"text": "木林森", "tokens": tokens})
        self.assertEqual([None] * 6, [result["adopted_mapping"][slot] for slot in adapters.SIX_SLOTS])
        self.assertEqual(6, len(result["missing"]))
        hierarchy = [item for item in result["mappings"] if "hierarchy" in (item["evidence"][0].get("rule_id") or "")]
        self.assertTrue(hierarchy)
        for item in hierarchy:
            self.assertIsNone(item["value_or_ref"])

    def test_quantity_requires_an_explicit_target(self):
        resolved = adapters.map_language_scene({"text": "3秒", "quantity_target": "time_range"})
        self.assertEqual(3, resolved["adopted_mapping"]["time_range"]["value_or_ref"])
        self.assertEqual("秒", resolved["adopted_mapping"]["time_range"]["unit"])
        unresolved = adapters.map_language_scene({"text": "3秒"})
        self.assertIsNone(unresolved["adopted_mapping"]["time_range"])
        self.assertIn("TARGET_AMBIGUOUS", [item["code"] for item in unresolved["questions"]])

    def test_same_priority_conflict_keeps_all_candidates_and_is_ambiguous(self):
        result = adapters.map_language_scene({
            "text": "甲乙",
            "slot_bindings": [
                {"slot": "time_base", "value": 1, "start": 0, "end": 1},
                {"slot": "time_base", "value": 2, "start": 1, "end": 2},
            ],
        })
        self.assertIsNone(result["adopted_mapping"]["time_base"])
        self.assertIn("same_priority_slot_conflict", [item.get("reason") for item in result["questions"]])

    def test_unconfirmed_model_output_stays_a_candidate(self):
        candidate = {
            "target_slot": "space_base", "value_or_ref": 9,
            "model_version": "model-1", "start": 0, "end": 1,
        }
        unconfirmed = adapters.map_language_scene({"text": "甲", "model_candidates": [candidate]})
        self.assertIsNone(unconfirmed["adopted_mapping"]["space_base"])
        self.assertEqual(0, next(item for item in unconfirmed["mappings"] if item["target_slot"] == "space_base")["priority"])
        confirmed = adapters.map_language_scene({"text": "甲", "model_candidates": [{**candidate, "confirmed": True}]})
        self.assertEqual(9, confirmed["adopted_mapping"]["space_base"]["value_or_ref"])
        self.assertEqual(2, confirmed["adopted_mapping"]["space_base"]["priority"])

    def test_unregistered_model_category_requires_spec(self):
        with self.assertRaises(StableError) as caught:
            adapters.map_language_scene({
                "text": "甲",
                "model_candidates": [{"target_slot": "unknown_slot", "value_or_ref": 1, "model_version": "m", "start": 0, "end": 1}],
            })
        self.assertEqual("SPEC_REQUIRED", caught.exception.code)


class AxisProfileTests(unittest.TestCase):
    """Cover SUP-70-07 axis order, direction signs and rate handling."""

    def assert_code(self, code, payload):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            adapters.map_axis_profile(payload)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    def test_image_row_column_alias_does_not_flip(self):
        result = adapters.map_axis_profile({
            "modality": "image", "shape": [2, 2], "pixel": [1, 0],
            "axis_profile": {"profile_id": "img-v1"},
        })
        self.assertEqual([0, 1], result["coordinate"])
        self.assertEqual(["x", "y"], result["axis_names"])
        self.assertEqual("pixel", result["unit"])
        self.assertEqual("img-v1", result["profile_id"])

    def test_image_up_down_requires_explicit_profile_sign(self):
        self.assert_code("TARGET_AMBIGUOUS", {
            "modality": "image", "shape": [2, 2], "direction": "上",
        })
        upward = adapters.map_axis_profile({
            "modality": "image", "shape": [2, 2], "direction": "上",
            "axis_profile": {"positive_y": "up"},
        })
        self.assertEqual(1, upward["direction"]["sign"])
        downward = adapters.map_axis_profile({
            "modality": "image", "shape": [2, 2], "direction": "上",
            "axis_profile": {"positive_y": "down"},
        })
        self.assertEqual(-1, downward["direction"]["sign"])

    def test_image_horizontal_direction_is_fixed(self):
        result = adapters.map_axis_profile({"modality": "image", "shape": [2, 2], "direction": "右"})
        self.assertEqual(0, result["direction"]["axis_index"])
        self.assertEqual(1, result["direction"]["sign"])

    def test_text_tick_is_token_index(self):
        result = adapters.map_axis_profile({"modality": "text", "length": 5})
        self.assertEqual(1, result["dimension"])
        self.assertEqual(["t"], result["axis_names"])
        self.assertEqual("token", result["unit"])
        self.assertEqual(1, result["tick_step"])

    def test_audio_up_down_needs_frequency_axis_and_rate_rules(self):
        self.assert_code("TARGET_AMBIGUOUS", {"modality": "audio", "direction": "上"})
        frequency = adapters.map_axis_profile({
            "modality": "audio", "direction": "上",
            "axis_profile": {"frequency_axis": True, "axis_order": ["tick", "frequency"]},
        })
        self.assertEqual("f", frequency["direction"]["axis_name"])
        self.assertEqual(1, frequency["direction"]["sign"])
        self.assertEqual("missing", frequency["sample_rate_status"])
        self.assert_code("SAMPLE_RATE_INVALID", {
            "modality": "audio", "physical_time": True,
            "axis_profile": {"frequency_axis": True},
        })

    def test_video_axis_order_and_physical_time(self):
        result = adapters.map_axis_profile({"modality": "video", "direction": "上"})
        self.assertEqual(["t", "y", "x"], result["axis_names"])
        self.assertEqual(1, result["direction"]["sign"])
        self.assert_code("DIRECTION_UNKNOWN", {"modality": "video", "direction": "前"})
        self.assert_code("SAMPLE_RATE_INVALID", {"modality": "video", "physical_time": True})

    def test_cross_modal_requires_explicit_mapping(self):
        self.assert_code("SPEC_REQUIRED", {"modality": "audio", "cross_modal": {"source_axis": "tick"}})
        mapped = adapters.map_axis_profile({
            "modality": "audio",
            "cross_modal": {"source_axis": "tick", "target_axis": "t", "sample_rate": 16000},
        })
        self.assertFalse(mapped["cross_modal"]["implicit_broadcast"])
        self.assertEqual(16000, mapped["cross_modal"]["sample_rate"])

    def test_unknown_modality(self):
        self.assert_code("MODALITY_UNKNOWN", {"modality": "hologram"})

    def test_default_modality_is_one_dimensional(self):
        # 未指明模态与内容时默认产生 1D 数据：文本、时间 1 维、空间缺省、六元素全 null。
        result = adapters.multimodal_map({})
        self.assertEqual("text", result["modality"])
        self.assertEqual([], result["units"])
        scene = result["scene"]
        self.assertEqual(1, scene["time"]["dimension"])
        self.assertEqual("adapter_coordinate_default", scene["time"]["dimension_status"])
        self.assertIsNone(scene["space"]["dimension"])
        self.assertEqual("not_applicable", scene["space"]["dimension_status"])
        self.assertEqual("missing_values_not_zero", result["six_element_status"])
        # 默认不掩盖校验：显式错误的模态名仍然拒绝。
        self.assert_code("MODALITY_UNKNOWN", {"modality": "hologram"})


if __name__ == "__main__":
    unittest.main()
