"""P0 tests for decoded multimodal provenance and deterministic references.

These tests exercise only JSON-decoded inputs.  No media decoder, model,
high-dimensional collision formula or inventory update is involved.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence import spacetime  # noqa: E402
from superintelligence.adapters import SIX_SLOTS, multimodal_map, resolve_references  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402


class MultimodalP0Tests(unittest.TestCase):
    """Missing data stays missing and every coordinate is source-addressable."""

    def assert_six(self, unit):
        """Assert both compact and explicit representations have six slots."""
        self.assertEqual(6, unit["element_count"])
        self.assertEqual(list(SIX_SLOTS), unit["fixed_elements"])
        self.assertEqual(list(SIX_SLOTS), list(unit["elements"]))
        for name in SIX_SLOTS:
            self.assertIn(name, unit)
        self.assertEqual(6, len(unit["elements"]))

    def test_text_spans_missing_token_offsets_and_empty_input(self):
        """Verified spans are retained; unknown token offsets are not invented."""
        result = multimodal_map({
            "text": "甲乙",
            "source_ref": "memory://input/1",
            "record_id": "doc-1",
            "record_version": 4,
            "tokens": [
                {"token_id": "t0", "text": "甲", "start": 0, "end": 1},
                {"token_id": "t1", "text": "乙"},
            ],
        })
        self.assertEqual([[0], [1]], result["coordinates"])
        self.assertEqual([0, 1], result["units"][0]["source"]["input_span"])
        self.assertEqual("/payload/tokens/0", result["units"][0]["source"]["input_path"])
        self.assertIsNone(result["units"][1]["source"]["input_span"])
        self.assertEqual("missing", result["units"][1]["source"]["span_status"])
        self.assertEqual("乙", result["units"][1]["text"])
        self.assertEqual("doc-1", result["units"][0]["source"]["record_id"])
        self.assertEqual(4, result["units"][0]["source"]["record_version"])
        self.assertIsNone(result["scene"]["space"]["dimension"])
        self.assertNotIn("dimension", result["scene"]["space"]["raw"])
        self.assertIsNone(result["scene"]["space"]["shape"])
        for unit in result["units"]:
            self.assert_six(unit)
            self.assertTrue(unit["missing_slots"])

        empty = multimodal_map({"text": ""})
        self.assertEqual([], empty["coordinates"])
        self.assertEqual([], empty["scene"]["time"]["values"])
        self.assertEqual([], empty["units"])

    def test_pixel_missing_coordinates_and_zero_extent_are_distinct(self):
        """No absent x/y/intensity is silently converted to true or zero."""
        result = multimodal_map({"pixels": [{}, {"x": 0, "y": 0, "intensity": 0}]})
        self.assertEqual([[None, None], [0, 0]], result["coordinates"])
        self.assertIsNone(result["cells"][0]["value"])
        self.assertEqual(0, result["cells"][1]["value"])
        self.assertEqual("/payload/pixels/0", result["coordinate_records"][0]["source"]["input_path"])
        self.assertIsNone(result["scene"]["time"]["dimension"])
        self.assertEqual(2, result["scene"]["space"]["dimension"])
        self.assertIsNone(result["scene"]["space"]["shape"])
        self.assertTrue(all(len(record["space_coordinate"]) == 2 for record in result["coordinate_records"]))
        self.assert_six(result["units"][0])

        zero = multimodal_map({"pixels": [], "width": 0, "height": 0})
        self.assertEqual([0, 0], zero["scene"]["space"]["shape"])

    def test_audio_sample_rate_and_independent_space_dimension(self):
        """Sample index is not duration and absent rate remains null."""
        result = multimodal_map({"samples": [0.1, None], "space": {"dimension": 2, "shape": [None, 4]}})
        self.assertEqual([[0], [1]], result["scene"]["time"]["coordinates"])
        self.assertEqual([0.1, None], result["scene"]["time"]["values"])
        self.assertIsNone(result["scene"]["time"]["sample_rate"])
        self.assertEqual("missing_sample_rate", result["scene"]["time"]["duration_status"])
        self.assertEqual(2, result["scene"]["space"]["dimension"])
        self.assertEqual([None, None], result["scene"]["space"]["coordinates"][0])
        self.assertEqual([None, 4], result["scene"]["space"]["shape"])
        self.assertIsNotNone(result["scene"]["space"]["cells"][0]["source"])
        self.assertIsInstance(result["units"][0]["source"]["input_span"], dict)

        rated = multimodal_map({"samples": [1], "sample_rate": 8000})
        self.assertEqual(8000, rated["scene"]["time"]["sample_rate"])
        self.assertEqual("not_computed_without_explicit_time_base", rated["scene"]["time"]["duration_status"])
        with self.assertRaises(StableError) as caught:
            multimodal_map({"samples": [1], "sample_rate": 0})
        self.assertEqual("SAMPLE_RATE_INVALID", caught.exception.code)

    def test_video_missing_region_keeps_null_and_frame_provenance(self):
        """An empty frame does not manufacture region (0,0)."""
        result = multimodal_map({"frames": [{"frame": 7, "timestamp": None}, {"frame": 8, "regions": [{"x": 2, "y": 3}]}]})
        self.assertEqual([[7, None, None], [8, 2, 3]], result["coordinates"])
        first, second = result["coordinate_records"]
        self.assertEqual({"frame_index": 0, "frame_number": 7, "input_path": "/payload/frames/0", "timestamp": None}, first["source"]["frame_ref"])
        self.assertEqual("/payload/frames/1/regions/0", second["source"]["input_path"])
        self.assertEqual(8, second["source"]["frame_ref"]["frame_number"])
        self.assertEqual([7, 8], [cell["coordinate"][0] for cell in result["scene"]["time"]["cells"]])
        self.assertIsNone(result["scene"]["space"]["values"][0])

    def test_explicit_dimension_shape_and_coordinate_validation(self):
        """Time and space are independent and shape rank is explicit."""
        result = multimodal_map({
            "modality": "image",
            "pixels": [{"space_coordinate": [1, 0, 4]}],
            "time": {"dimension": 1, "shape": [1]},
            "space": {"dimension": 3, "shape": [None, 2, 5]},
        })
        self.assertEqual([None, 1, 0, 4], result["coordinates"][0])
        self.assertEqual(1, result["scene"]["time"]["dimension"])
        self.assertEqual(3, result["scene"]["space"]["dimension"])

        bad_payloads = [
            ({"text": "x", "time": {"dimension": 0}}, "DIMENSION_MISSING"),
            ({"text": "x", "time": {"dimension": 2, "shape": [1]}}, "SHAPE_INCOMPATIBLE"),
            ({"pixels": [[1, 2]], "space": {"dimension": 1}}, "COORDINATE_DIMENSION_MISMATCH"),
            ({"pixels": [[4, 0]], "space": {"dimension": 2, "shape": [2, 4]}}, "COORDINATE_OUT_OF_BOUNDS"),
            ({"pixels": [[1, 3]], "width": 4, "height": 2}, "COORDINATE_OUT_OF_BOUNDS"),
            ({"frames": [{"regions": "bad"}]}, "ARRAY_INVALID"),
            ({"samples": "bad"}, "ARRAY_INVALID"),
            ({"pixels": [[1]]}, "PIXEL_INVALID"),
            ({"text": "x", "encoded_data": "AA=="}, "ENCODED_MEDIA_UNSUPPORTED"),
        ]
        for payload, code in bad_payloads:
            with self.subTest(code=code, payload=payload):
                with self.assertRaises(StableError) as caught:
                    multimodal_map(payload)
                self.assertEqual(code, caught.exception.code)

    def test_high_dimensions_add_axes_not_six_elements_or_formulas(self):
        """4D organization is retained without inventing high-D collisions."""
        result = multimodal_map({
            "samples": [{"time_coordinate": [0, 1, 2, 3], "value": 9}],
            "time": {"dimension": 4, "shape": [1, None, None, None]},
            "space": None,
        })
        self.assertEqual(4, result["scene"]["time"]["dimension"])
        self.assertEqual([0, 1, 2, 3], result["coordinates"][0])
        self.assertIn("organization_only", result["scene"]["time"]["dimension_status"])
        self.assertIn("SPEC_REQUIRED", result["high_dimension_status"])
        self.assert_six(result["units"][0])
        self.assertEqual(6, len([name for name in result["units"][0] if name.endswith(("_base", "_coefficient", "_range")) and not name.startswith("missing")]))

    def test_explicit_dense_matrix_uses_row_column_provenance_without_guessing(self):
        """Only pixel_format=matrix treats nested rows as y/x coordinates."""
        result = multimodal_map({"pixel_format": "matrix", "pixels": [[1, 2], [3, 4]]})
        self.assertEqual([[0, 0], [1, 0], [0, 1], [1, 1]], result["coordinates"])
        self.assertEqual([1, 2, 3, 4], result["scene"]["space"]["values"])
        self.assertEqual([2, 2], result["scene"]["space"]["shape"])
        self.assertEqual({"row": 1, "column": 0}, result["coordinate_records"][2]["source"]["matrix_ref"])
        self.assertEqual("/payload/pixels/1/0", result["coordinate_records"][2]["source"]["input_path"])
        with self.assertRaises(StableError) as caught:
            multimodal_map({"pixel_format": "matrix", "pixels": [[1], [2, 3]]})
        self.assertEqual("SHAPE_INCOMPATIBLE", caught.exception.code)

    def test_six_values_are_preserved_and_unknown_seventh_rejected(self):
        """Provided slots are not overwritten; extra operational axes fail."""
        elements = [1, None, 3, None, 5, None]
        result = multimodal_map({"pixels": [{}], "six_elements": elements})
        self.assertEqual(elements, [result["units"][0][name] for name in SIX_SLOTS])
        self.assertEqual(["time_coefficient", "space_base", "space_range"], result["units"][0]["missing_slots"])
        with self.assertRaises(StableError) as caught:
            multimodal_map({"pixels": [{}], "space_extra_base": 1})
        self.assertEqual("SIX_ELEMENT_COUNT_INVALID", caught.exception.code)


class ReferenceP0Tests(unittest.TestCase):
    """Deterministic record/version/target resolution and clarification."""

    def test_ordinal_resolves_record_and_explicit_version(self):
        """Second means position two unless an explicit index says otherwise."""
        result = resolve_references({
            "text": "第二项",
            "context_refs": ["memory://turn/1"],
            "candidates": [
                {"record_id": "a", "record_version": 1},
                {"record_id": "b", "record_version": 2},
            ],
        })
        resolution = result["resolutions"][0]
        self.assertFalse(result["must_clarify"])
        self.assertEqual("b", resolution["record_id"])
        self.assertEqual(2, resolution["record_version"])
        self.assertEqual("b", result["resolution"]["source_record"]["record_id"])
        self.assertEqual("第二项", resolution["original_text"])
        self.assertEqual([0, 3], resolution["input_span"])
        self.assertEqual(["memory://turn/1"], result["context_refs"])
        self.assertTrue(resolution["executable"])
        self.assertEqual("storage.get", result["resolution"]["execution"]["command"])

    def test_multiple_versions_are_not_silently_selected(self):
        """Same record at two versions remains ambiguous without current/explicit choice."""
        result = resolve_references({
            "text": "用刚才那条规则",
            "candidates": [
                {"record_id": "r", "record_version": 1, "kind": "rule"},
                {"record_id": "r", "record_version": 2, "kind": "rule"},
            ],
        })
        self.assertTrue(result["must_clarify"])
        self.assertIsNone(result["resolutions"][0]["record_id"])
        self.assertEqual("TARGET_AMBIGUOUS", result["resolutions"][0]["code"])
        self.assertEqual(2, len(result["resolutions"][0]["candidate_refs"]))
        self.assertIsNone(result["resolution"])

    def test_explicit_source_version_selects_one_record_without_default_change(self):
        """An explicit version is executable but does not alter candidate defaults."""
        result = resolve_references({
            "text": "刚才那条规则",
            "source_record_id": "r",
            "source_record_version": 1,
            "candidates": [
                {"record_id": "r", "record_version": 1, "kind": "rule"},
                {"record_id": "r", "record_version": 2, "kind": "rule"},
            ],
        })
        self.assertFalse(result["must_clarify"], result["clarification_questions"])
        self.assertEqual(1, result["resolutions"][0]["record_version"])
        self.assertEqual(2, result["candidate_count"])

    def test_missing_record_and_out_of_range_ordinal_are_stable_errors(self):
        """No candidates and no second item produce TARGET_NOT_FOUND, not a guess."""
        missing = resolve_references({"text": "刚才那条", "candidates": []})
        self.assertTrue(missing["must_clarify"])
        self.assertEqual("TARGET_NOT_FOUND", missing["resolutions"][0]["code"])
        self.assertFalse(missing["resolutions"][0]["executable"])

        absent = resolve_references({"text": "第九项", "candidates": [{"id": "a"}]})
        self.assertEqual("TARGET_NOT_FOUND", absent["resolutions"][0]["code"])

    def test_unique_current_context_and_latest_reference(self):
        """Explicit current and latest metadata can uniquely resolve demonstratives."""
        current = resolve_references({
            "text": "这个值",
            "context": {"records": [
                {"record_id": "old", "value": 1},
                {"record_id": "v", "version": 8, "current": True, "value": 5},
            ]},
            "context_refs": ["memory://turn/2"],
        })
        self.assertFalse(current["must_clarify"], current["clarification_questions"])
        self.assertEqual("v", current["resolutions"][0]["record_id"])
        self.assertEqual(8, current["resolutions"][0]["record_version"])
        self.assertIn("/payload/context/records/1", current["resolutions"][0]["context_refs"])

        latest = resolve_references({"text": "刚才那条", "candidates": [{"id": "old"}, {"id": "new", "latest": True}]})
        self.assertEqual("new", latest["resolutions"][0]["resolved_ref"])

    def test_value_to_second_item_builds_executable_single_target_mapping(self):
        """Natural language source/target resolves to one verified values path."""
        source_scene = {"time": {"dimension": 1, "values": []}, "space": {"dimension": 1, "values": [5]}}
        target_scene = {"time": {"dimension": 1, "values": []}, "space": {"dimension": 2, "shape": [2, 2], "values": [1, 2, 3, 4]}}
        payload = {
            "text": "把这个值加到第二项",
            "source_candidates": [{"record_id": "v", "record_version": 3, "current": True, "scene": source_scene}],
            "target_candidates": [{"record_id": "B", "record_version": 7, "current": True, "scene": target_scene}],
        }
        result = resolve_references(payload)
        self.assertFalse(result["must_clarify"], result["clarification_questions"])
        mapping = result["mapping"]
        self.assertEqual("add", mapping["op"])
        self.assertEqual("space", mapping["side"])
        self.assertEqual(["values", 1], mapping["target_path"])
        self.assertFalse(mapping["allow_broadcast"])
        self.assertEqual("v", mapping["source_record_id"])
        self.assertEqual(3, mapping["source_version"])
        self.assertEqual("B", mapping["target_record_id"])
        self.assertEqual(7, mapping["target_version"])
        self.assertTrue(mapping["target_path_verified"])
        self.assertEqual("第二项", result["resolutions"][1]["mention"])
        self.assertEqual("target", result["resolutions"][1]["role"])
        self.assertEqual("把这个值加到第二项", result["original_text"])
        self.assertTrue(result["resolution"]["execution"]["ready_to_execute"])

        execution = result["resolution"]["execution"]["payload"]
        guard = spacetime.guard(execution, apply_mapping=True)
        self.assertEqual("/values/1", guard["target_path"])
        self.assertEqual(7, guard["new_target_value"])
        self.assertEqual([1, 7, 3, 4], guard["result"]["space"]["values"])
        self.assertEqual(["/values/1"], guard["modified_targets"])

    def test_missing_target_and_unmapped_region_clarify(self):
        """Out-of-range ordinal and unnamed region never choose coordinates."""
        source = [{"record_id": "v", "current": True, "value": 5}]
        target = [{"record_id": "B", "current": True, "target_scene": {"space": {"dimension": 2, "values": [1]}}}]
        absent = resolve_references({"text": "把这个值放到第二项", "source_candidates": source, "target_candidates": target})
        self.assertTrue(absent["must_clarify"])
        self.assertEqual("TARGET_NOT_FOUND", absent["resolutions"][1]["code"])
        self.assertIsNone(absent["mapping"])

        region = resolve_references({"text": "把这个值放到左上角区域", "source_candidates": source, "target_candidates": target})
        self.assertTrue(region["must_clarify"])
        self.assertEqual("TARGET_NOT_FOUND", region["resolutions"][1]["code"])
        self.assertIsNone(region["resolutions"][1]["target_path"])

    def test_registered_region_and_explicit_version_are_traceable(self):
        """A registered alias maps to its declared scalar path and coordinate."""
        result = resolve_references({
            "text": "把这个值放到A区",
            "source_record": {"record_id": "v", "version": 1, "value": 2},
            "target_record": {
                "record_id": "B",
                "version": 9,
                "side": "space",
                "target_scene": {
                    "space": {
                        "dimension": 2,
                        "values": [0, 0],
                        "target_items": [
                            {"label": "A区", "target_path": [0], "target_coordinate": [0, 0]},
                        ],
                    },
                },
            },
        })
        self.assertFalse(result["must_clarify"], result["clarification_questions"])
        self.assertEqual(["values", 0], result["mapping"]["target_path"])
        self.assertEqual([0, 0], result["mapping"]["target_coordinate"])
        self.assertEqual("B", result["mapping"]["target_record_id"])
        self.assertEqual(9, result["mapping"]["target_version"])

    def test_two_current_targets_and_bad_paths_are_rejected(self):
        """Multiple current targets do not license record/path guessing."""
        ambiguous = resolve_references({
            "text": "把这个值放到第二项",
            "source_record": {"id": "v", "value": 1},
            "target_candidates": [{"id": "b1", "current": True}, {"id": "b2", "current": True}],
        })
        self.assertEqual("TARGET_AMBIGUOUS", ambiguous["resolutions"][1]["code"])
        self.assertIsNone(ambiguous["mapping"])

        with self.assertRaises(StableError) as caught:
            resolve_references({"text": "放到/*", "target_path": "/*"})
        self.assertEqual("TARGET_PATH_INVALID", caught.exception.code)

        pointer = resolve_references({
            "text": "把这个值放到指定位置",
            "source_record": {"id": "v", "value": 1},
            "target_scene": {"space": {"dimension": 2, "values": [0, 0]}},
            "target_path": "/values/1",
        })
        self.assertFalse(pointer["must_clarify"], pointer["clarification_questions"])
        self.assertEqual("/values/1", pointer["mapping"]["target_path"])
        self.assertTrue(pointer["mapping"]["target_path_verified"])

        declared_only = resolve_references({
            "text": "把这个值放到指定位置",
            "source_record": {"id": "v", "value": 1},
            "target_record": {"record_id": "B", "version": 2},
            "target_path": ["values", 1],
            "side": "space",
        })
        self.assertFalse(declared_only["must_clarify"], declared_only["clarification_questions"])
        self.assertFalse(declared_only["mapping"]["target_path_verified"])
        self.assertEqual("declared_unverified", declared_only["mapping"]["target_path_status"])


if __name__ == "__main__":
    unittest.main()
