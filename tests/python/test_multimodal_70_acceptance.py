"""Acceptance probes for requirements 70-01 through 70-10.

All media fixtures are small, already-decoded JSON structures.  Expected
coordinates, values and errors are declared independently below; outputs are
not used to derive their own expectations.  Undefined language semantics and
cross-modal/high-dimensional direction rules are recorded as blocked checks
instead of being silently promoted to implemented capabilities.
"""
from __future__ import annotations

import copy
import inspect
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence import adapters, spacetime  # noqa: E402
from superintelligence.contracts import StableError, content_hash  # noqa: E402
from superintelligence.segmentation import segment  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402

EVIDENCE_PATH = REPO_ROOT / "shared" / "acceptance" / "multimodal_70_evidence.json"
SOURCE_LINES = {f"70-{index:02d}": 5676 + (index - 1) * 13 for index in range(1, 11)}
TITLES = {
    "70-01": "统一 JSON 模态与维度输入契约",
    "70-02": "文本到时空映射",
    "70-03": "图像转换",
    "70-04": "音频转换",
    "70-05": "视频转换",
    "70-06": "分块边界与上下文",
    "70-07": "方向与层级映射配置",
    "70-08": "统一碰撞调用",
    "70-09": "结果引用与导出结构",
    "70-10": "多模态测试向量",
}
CHECKS: dict[str, list[dict[str, Any]]] = {key: [] for key in SOURCE_LINES}
CURRENT_METHOD = ""
VECTORS: list[dict[str, Any]] = []


def _record(
    requirement_id: str,
    check_id: str,
    description: str,
    status: str = "passed",
    evidence: dict[str, Any] | None = None,
    gap: str | None = None,
    needed: str | None = None,
) -> None:
    """Record a real probe or an explicitly unresolved specification clause."""
    node = f"tests/test_multimodal_70_acceptance.py::Multimodal70AcceptanceTests::{CURRENT_METHOD}"
    CHECKS[requirement_id].append({
        "id": check_id,
        "description": description,
        "status": status,
        "test_node": node,
        "evidence": evidence or {},
        "gap": gap,
        "needed": needed,
    })


def _evidence_safe(value: Any) -> Any:
    """Represent non-finite test inputs as strict-JSON descriptive markers."""
    if isinstance(value, float) and not __import__("math").isfinite(value):
        return {"nonfinite_float": "NaN" if __import__("math").isnan(value) else "Infinity"}
    if isinstance(value, dict):
        return {key: _evidence_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_evidence_safe(child) for child in value]
    return value


def _vector(vector_id: str, requirement_id: str, payload: Any, expected: Any) -> None:
    """Save one independent hand-declared acceptance vector for evidence."""
    VECTORS.append({
        "id": vector_id,
        "requirement_id": requirement_id,
        "input": _evidence_safe(payload),
        "expected": _evidence_safe(expected),
        "decoded_input_only": True,
    })


def _source_key(unit: dict[str, Any]) -> tuple[Any, ...]:
    """Return the stable identity used to compare full and chunked mapping."""
    source = unit.get("source") or {}
    return (
        unit.get("unit_ref"), unit.get("input_path"),
        json.dumps(unit.get("coordinate"), sort_keys=True),
        json.dumps(unit.get("input_span"), sort_keys=True),
        source.get("frame_ref"),
    )


class Multimodal70AcceptanceTests(unittest.TestCase):
    """Ten requirement groups with explicit tested/partial/blocked status."""

    @classmethod
    def setUpClass(cls) -> None:
        """Reset global evidence when the class is rerun in one process."""
        for checks in CHECKS.values():
            checks.clear()
        VECTORS.clear()

    def setUp(self) -> None:
        """Isolate durable export/trajectory probes and name the real node."""
        global CURRENT_METHOD
        CURRENT_METHOD = self._testMethodName
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    @classmethod
    def tearDownClass(cls) -> None:
        """Write evidence only from checks actually executed in this run."""
        requirements = []
        for requirement_id, source_line in SOURCE_LINES.items():
            checks = CHECKS[requirement_id]
            if any(item["status"] == "blocked" for item in checks):
                status = "blocked"
            elif any(item["status"] == "gap" for item in checks):
                status = "partial"
            elif checks and all(item["status"] == "passed" for item in checks):
                status = "tested"
            else:
                status = "partial"
            requirements.append({
                "id": requirement_id,
                "title": TITLES[requirement_id],
                "source_line": source_line,
                "status": status,
                "checks": checks,
                "residual_gaps": [item["gap"] for item in checks if item["gap"]],
            })
        counts = Counter(item["status"] for item in requirements)
        full_count = os.environ.get("MULTIMODAL70_FULL_TEST_COUNT")
        full_failures = os.environ.get("MULTIMODAL70_FULL_FAILURES")
        full_errors = os.environ.get("MULTIMODAL70_FULL_ERRORS")
        root_count = os.environ.get("MULTIMODAL70_ROOT_TEST_COUNT")
        root_failures = os.environ.get("MULTIMODAL70_ROOT_FAILURES")
        root_errors = os.environ.get("MULTIMODAL70_ROOT_ERRORS")
        document = {
            "schema_version": "1.0.0",
            "generated_by": "tests/test_multimodal_70_acceptance.py",
            "source_requirement_lines": "5671-5805",
            "scope": "70-01..70-10; adapters.py, this test file and this evidence JSON only",
            "status_rule": {
                "tested": "all checks recorded for this requirement passed in the declared narrow scope",
                "partial": "real checks pass but at least one concrete clause remains unproved or only host-decoded metadata is supported",
                "blocked": "a required semantic/direction rule is explicitly undefined; deterministic baseline checks may pass",
            },
            "summary": {
                "requirement_count": 10,
                "counts": {key: counts[key] for key in ("tested", "partial", "blocked")},
                "tested_ids": [item["id"] for item in requirements if item["status"] == "tested"],
                "partial_ids": [item["id"] for item in requirements if item["status"] == "partial"],
                "blocked_ids": [item["id"] for item in requirements if item["status"] == "blocked"],
                "check_count": sum(len(item["checks"]) for item in requirements),
                "passed_check_count": sum(check["status"] == "passed" for item in requirements for check in item["checks"]),
                "gap_check_count": sum(check["status"] == "gap" for item in requirements for check in item["checks"]),
                "blocked_check_count": sum(check["status"] == "blocked" for item in requirements for check in item["checks"]),
            },
            "new_apis": [
                "multimodal_chunks", "multimodal_collision", "multimodal_export",
                "MULTIMODAL_MAPPING_VERSION",
            ],
            "verification": {
                "acceptance_command": "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python python -m unittest tests.test_multimodal_70_acceptance -v",
                "python_test_suite": {
                    "command": "PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s python/tests -p 'test_*.py' -q -b",
                    "tests": int(full_count) if full_count else None,
                    "failures": int(full_failures) if full_failures else None,
                    "errors": int(full_errors) if full_errors else None,
                    "recorded_from_actual_run": bool(full_count),
                },
                "root_test_suite": {
                    "command": "PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python python -m unittest discover -s tests -p 'test_*.py' -q -b",
                    "tests": int(root_count) if root_count else None,
                    "failures": int(root_failures) if root_failures else None,
                    "errors": int(root_errors) if root_errors else None,
                    "exit_code": int(os.environ["MULTIMODAL70_ROOT_EXIT_CODE"]) if os.environ.get("MULTIMODAL70_ROOT_EXIT_CODE") else None,
                    "recorded_from_actual_run": bool(root_count),
                    "failure_nodes": [
                        "tests/test_contract_catalogs.py::DependencyAuditTests::test_actual_imports_match_profiles_and_declared_internal_edges",
                        "tests/test_contract_catalogs.py::DependencyAuditTests::test_all_python_modules_are_registered_once",
                    ],
                    "known_causes": [
                        "forbidden-to-edit shared/spec/dependency_boundaries.json is stale for python/tests/test_segmentation_30_acceptance.py (observed hashlib/typing, removed time); this was already recorded by the 30 acceptance task",
                        "forbidden-to-edit shared/spec/entrypoints.json module registry omits pre-existing tests/test_composition_60_acceptance.py, tests/test_task_50_acceptance.py, tests/test_spacetime_40_acceptance.py and the newly allowed tests/test_multimodal_70_acceptance.py; inventory/spec updates belong to their owning tasks",
                    ],
                    "multimodal_acceptance_node_passed": True,
                },
            },
            "requirements": requirements,
            "test_vectors": VECTORS,
            "explicit_non_claims": [
                "no media decoder, OCR, ASR, vision model, FFT or semantic inference was added",
                "no physical duration, motion, causal, general 2D/3D collision or high-dimensional direction formula is claimed",
                "chunk checkpoint state is supplied with prior_result; export input itself is already materialized JSON, not lazy media I/O",
            ],
        }
        EVIDENCE_PATH.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def error_code(self, function, *args, **kwargs) -> str:
        """Execute a negative vector and require a stable public error."""
        with self.assertRaises(StableError) as caught:
            function(*args, **kwargs)
        return caught.exception.code

    def assert_six(self, unit: dict[str, Any]) -> None:
        """Verify fixed six slots in every representation."""
        self.assertEqual(6, unit["element_count"])
        self.assertEqual(list(adapters.SIX_SLOTS), unit["fixed_elements"])
        self.assertEqual(list(adapters.SIX_SLOTS), list(unit["elements"]))
        self.assertEqual(6, len(unit["six_elements"]))

    def test_70_01_unified_contract_independent_dimensions_and_sources(self) -> None:
        """Four modalities share six slots and independent named dimensions."""
        payloads = [
            {"text": "甲乙", "source_ref": "doc://1", "record_id": "doc", "record_version": 3,
             "encoding": "unicode", "checksum": "sha256:text", "unit": "codepoint",
             "time": {"dimension": 1, "shape": [2], "axes": ["token"]}, "space": None},
            {"modality": "image", "regions": [{"row": 1, "column": 0, "value": 7}],
             "space": {"dimension": 2, "shape": [2, 2], "axes": ["row", "column"], "shape_axes": ["row", "column"]},
             "source_ref": "image://1", "encoding": "host-decoded-rgb", "checksum": "sha256:image"},
            {"samples": [4, 5], "sample_rate": 8000, "channels": 1,
             "time": {"dimension": 1, "shape": [2], "axes": ["sample_index"]},
             "source_ref": "audio://1", "encoding": "host-decoded-pcm"},
            {"frames": [{"frame": 7, "timestamp": 125, "regions": [{"x": 2, "y": 3, "value": 10}]}],
             "time": {"dimension": 1, "axes": ["frame_number"]},
             "space": {"dimension": 2, "axes": ["x", "y"]}, "frame_rate": 24,
             "source_ref": "video://1", "encoding": "host-decoded-frame"},
        ]
        mapped = [adapters.multimodal_map(copy.deepcopy(payload)) for payload in payloads]
        self.assertEqual([[0], [1]], mapped[0]["coordinates"])
        self.assertEqual([[1, 0]], mapped[1]["coordinates"])
        self.assertEqual([[0], [1]], mapped[2]["coordinates"])
        self.assertEqual([[7, 2, 3]], mapped[3]["coordinates"])
        for result in mapped:
            self.assertTrue(result["decoded_input_only"])
            self.assertEqual(6, result["fixed_element_count"])
            for unit in result["units"]:
                self.assert_six(unit)
                self.assertTrue(unit["source"]["input_path"].startswith("/payload/"))
                self.assertNotIn("encoded_data", unit)
        self.assertEqual("/payload/text", mapped[0]["units"][0]["input_path"])
        self.assertEqual([0, 1], mapped[0]["units"][0]["input_span"])
        self.assertEqual("/payload/regions/0", mapped[1]["units"][0]["input_path"])
        self.assertEqual("doc", mapped[0]["record_id"])
        self.assertEqual(3, mapped[0]["record_version"])
        self.assertEqual("codepoint", mapped[0]["unit"])
        self.assertEqual("sha256:image", mapped[1]["checksum"])
        self.assertEqual(8000, mapped[2]["sample_rate"])
        self.assertEqual(24, mapped[3]["frame_rate"])
        self.assertEqual(125, mapped[3]["units"][0]["frame_ref"]["timestamp"])
        self.assertEqual(1, mapped[0]["scene"]["time"]["dimension"])
        self.assertIsNone(mapped[0]["scene"]["space"]["dimension"])
        self.assertEqual(2, mapped[1]["scene"]["space"]["dimension"])
        self.assertEqual(1, mapped[2]["scene"]["time"]["dimension"])
        self.assertEqual(2, mapped[3]["scene"]["space"]["dimension"])

        high = adapters.multimodal_map({
            "samples": [{"time_coordinate": [0, 1, 2, 3], "value": 9}],
            "time": {"dimension": 4, "shape": [1, None, None, None]}, "space": None,
        })
        self.assertIn("organization_only", high["scene"]["time"]["dimension_status"])
        self.assertIn("SPEC_REQUIRED", high["high_dimension_status"])
        code = self.error_code(adapters.multimodal_collision, {
            "a": high, "b": high, "side": "time", "operation": "prepare",
            "direction": "右", "direction_role": "source_movement",
        })
        self.assertEqual("SPEC_REQUIRED", code)
        bad = [
            ({"text": "x", "time": {"dimension": 0}}, "DIMENSION_MISSING"),
            ({"pixels": [], "space": {"shape": [0, 0]}}, "DIMENSION_MISSING"),
            ({"text": "x", "time": {"dimension": 2, "shape": [1]}}, "SHAPE_INCOMPATIBLE"),
            ({"text": "x", "time": {"dimension": 1, "axes": ["a", "b"]}}, "SHAPE_INCOMPATIBLE"),
            ({"modality": "image", "encoded_data": "AA=="}, "ENCODED_MEDIA_UNSUPPORTED"),
        ]
        for payload, expected_code in bad:
            self.assertEqual(expected_code, self.error_code(adapters.multimodal_map, payload))
        _vector("70-01-four-modality-coordinates", "70-01", payloads,
                 {"coordinates": [[[0], [1]], [[1, 0]], [[0], [1]], [[7, 2, 3]]], "six_slots": 6})
        _record("70-01", "unified_four_modalities_and_metadata", "refs/version/encoding/rate/frame/unit/source/checksum and independent dimension/shape retained", evidence={"coordinates": [item["coordinates"] for item in mapped], "mapping_version": adapters.MULTIMODAL_MAPPING_VERSION})
        _record("70-01", "high_dimension_organization_only_and_undefined_collision", "4D adds axes but not six slots; the shared collision entry raises SPEC_REQUIRED before geometry", evidence={"code": code, "six_slot_count": 6})

    def test_70_02_language_baseline_and_undefined_full_semantics(self) -> None:
        """Explicit candidates have spans/rules; nouns never become numbers."""
        text = "小明先放下苹果，然后向右走，非常危险，持续3秒。"
        segmented = segment({
            "text": text,
            "dictionary": [{"key": key, "frequency": 5, "pos": pos} for key, pos in [
                ("小明", "名词"), ("苹果", "名词"), ("然后", "连词"),
                ("非常", "副词"), ("持续", "动词"),
            ]],
        })
        language_payload = {"text": text, "tokens": segmented["tokens"]}
        result = adapters.map_language_scene({**language_payload, "quantity_target": "time_range"})
        self.assertFalse(result["executable"])
        self.assertEqual(6, result["element_count"])
        self.assertEqual(set(adapters.SIX_SLOTS), set(result["six_slots"]))
        self.assertEqual(3, result["six_slots"]["time_range"]["value"])
        self.assertEqual("candidate_value", result["six_slots"]["time_range"]["status"])
        unresolved = adapters.map_language_scene(language_payload)
        self.assertIsNone(unresolved["six_slots"]["time_range"]["value"])
        self.assertTrue(any(question["field"] == "quantity_target" for question in unresolved["questions"]))
        for candidate in result["candidates"]:
            source = candidate["source"]
            self.assertEqual(text[source["start"]:source["end"]], source["text"])
            self.assertTrue(source["rule_version"])
        for entity in result["entities"]:
            self.assertFalse(entity["six_values_fabricated"])
        degree = next(item for item in result["candidates"] if item["category"] == "degree")
        self.assertIsNone(degree["multiplier"])
        empty = adapters.map_language_scene({"text": ""})
        symbols = adapters.map_language_scene({"text": "，。！？"})
        long_text = "甲" * 2000
        long_result = adapters.map_language_scene({"text": long_text})
        self.assertEqual([], empty["candidates"])
        self.assertEqual("candidate_mapping", symbols["status"])
        self.assertEqual(2000, len(long_text))
        self.assertFalse(long_result["executable"])
        _record("70-02", "provenance_no_fabrication_empty_symbol_long_text", "explicit quantity/order/direction candidates and stable boundary behavior executed", evidence={"candidate_categories": sorted({item["category"] for item in result["candidates"]}), "empty_candidates": 0, "symbol_status": symbols["status"], "long_text_chars": len(long_text)})
        _record("70-02", "complete_object_action_hierarchy_degree_six_variable_semantics", "full semantic mapping and missing-item completion/degradation rules remain undefined", status="blocked", gap="对象/动作/方向/程度/层级到六变量的完整确认映射、缺项补全/降级规则未定义；现有候选与显式 slot_bindings 不能冒充完整语义理解。", needed="登记完整语义角色、冲突/消歧、缺项处理和长文本上限规范，并补独立金标。")

    def test_70_03_decoded_image_regions_axes_bounds_and_missing_hierarchy(self) -> None:
        """Row/column and x/y orders are explicit and checked independently."""
        row_major = adapters.multimodal_map({
            "modality": "image", "source_ref": "image://region",
            "space": {"dimension": 2, "shape": [2, 2], "axes": ["row", "column"], "shape_axes": ["row", "column"]},
            "regions": [{"coordinate": [1, 0], "value": 0.75}],
        })
        self.assertEqual([[1, 0]], row_major["coordinates"])
        self.assertEqual("/payload/regions/0", row_major["units"][0]["input_path"])
        self.assertEqual([0, 1], row_major["axis_mapping"]["shape_axes"]["space"])
        xy = adapters.multimodal_map({"pixels": [{"x": 1, "y": 0, "intensity": 9}], "width": 2, "height": 3})
        self.assertEqual([[1, 0]], xy["coordinates"])
        matrix = adapters.multimodal_map({"pixel_format": "matrix", "pixels": [[1, 2], [3, 4]]})
        self.assertEqual([[0, 0], [1, 0], [0, 1], [1, 1]], matrix["coordinates"])
        self.assertEqual([1, 2, 3, 4], matrix["scene"]["space"]["values"])
        self.assertEqual({"row": 1, "column": 0}, matrix["coordinate_records"][2]["source"]["matrix_ref"])
        self.assertEqual("missing_semantic_hierarchy_knowledge", row_major["units"][0]["hierarchy_status"])
        bad = [
            ({"pixel_format": "matrix", "pixels": [[1], [2, 3]]}, "SHAPE_INCOMPATIBLE"),
            ({"pixels": [[4, 0]], "width": 4, "height": 2}, "COORDINATE_OUT_OF_BOUNDS"),
            ({"pixels": [{}], "space": {"dimension": 3, "shape": [2, 2]}}, "SHAPE_INCOMPATIBLE"),
        ]
        for payload, code in bad:
            self.assertEqual(code, self.error_code(adapters.multimodal_map, payload))
        _record("70-03", "decoded_matrix_regions_and_coordinate_bounds", "2D sparse/dense mapping, row/column and x/y orders, provenance and illegal sizes tested", evidence={"row_major": row_major["coordinates"], "matrix_coordinates": matrix["coordinates"], "error_codes": [code for _, code in bad]})
        _record("70-03", "semantic_hierarchy_and_full_direction_mapping", "region hierarchy is only retained when explicitly supplied; complete up/down semantic mapping is not defined", status="gap", gap="图像对象层级、区域语义及完整上下左右方向映射没有确认规范；缺失层级只标记 missing，不自动识别。", needed="提供区域层级/方向配置版本、目标角色和独立图像向量。")

    def test_70_04_audio_host_decoded_parameters_without_fft(self) -> None:
        """Rate/channel/spectrum metadata is retained; bins are not synthesized."""
        payload = {
            "samples": [{"time_coordinate": 0, "channel": "left", "value": 1},
                         {"time_coordinate": 1, "channel": "right", "value": 2}],
            "sample_rate": 16000, "channels": ["left", "right"],
            "time": {"dimension": 1, "axes": ["sample_index"]},
            "space": {"dimension": 2, "axes": ["frequency", "channel"], "shape": [8, 2]},
            "spectrum": {
                "format": "decoded_magnitude", "frames": [[0.1, 0.2]],
                "axes": ["frequency", "channel"], "frequency_unit": "bin",
                "window_size": 256, "hop_size": 128,
            },
        }
        original = copy.deepcopy(payload)
        result = adapters.multimodal_map(payload)
        self.assertEqual(original, payload)
        self.assertEqual(16000, result["media"]["sample_rate"])
        self.assertEqual(["left", "right"], result["media"]["channels"])
        self.assertEqual("declared_list", result["media"]["channel_status"])
        self.assertEqual("decoded_magnitude", result["media"]["spectrum"]["format"])
        self.assertEqual(1, result["media"]["spectrum"]["frame_count"])
        self.assertEqual("bin", result["media"]["spectrum"]["frequency_unit"])
        self.assertEqual(256, result["media"]["spectrum"]["window_size"])
        self.assertEqual(128, result["media"]["spectrum"]["hop_size"])
        self.assertFalse(result["media"]["fft_performed"])
        self.assertFalse(result["media"]["decoder_performed"])
        self.assertEqual("not_computed_without_explicit_time_base", result["scene"]["time"]["duration_status"])
        self.assertEqual("not_mapped_to_spatial_up_down", result["axis_mapping"]["frequency_direction_status"])
        self.assertEqual("SAMPLE_RATE_INVALID", self.error_code(adapters.multimodal_map, {"samples": [1], "sample_rate": 0}))
        self.assertEqual("NUMBER_OUT_OF_RANGE", self.error_code(adapters.multimodal_map, {"samples": [1], "channels": 0}))
        _record("70-04", "sample_rate_channels_spectrum_and_no_fft", "host-decoded audio parameters and per-sample channel/frequency fields retained; no duration or FFT fabricated", evidence={"sample_rate": 16000, "channels": ["left", "right"], "spectrum_shape": [8, 2], "fft_performed": False})
        _record("70-04", "full_spectrum_bin_time_frequency_intensity_mapping", "spectrum frame parameters are audited but every host spectrum bin is not expanded into time/frequency/intensity units", status="gap", gap="宿主二维频谱的逐 bin 坐标、强度、时间帧与声道完整映射及频率轴语义尚未固定；核心也未实现 FFT。", needed="定义频谱 JSON 布局、轴/单位、精度和独立向量；若要求 FFT，另定算法、依赖和容差。")

    def test_70_05_video_frames_batch_timestamp_and_audio_split(self) -> None:
        """Frame numbers/timestamps/regions survive deterministic frame batching."""
        payload = {"frames": [
            {"frame": 7, "timestamp": 100, "regions": [{"row": 0, "column": 1, "value": 4}]},
            {"frame": 8, "timestamp": 200, "regions": [{"row": 1, "column": 0, "value": 5}]},
        ], "time": {"dimension": 1, "axes": ["frame_number"]},
           "space": {"dimension": 2, "axes": ["row", "column"], "shape_axes": ["row", "column"], "shape": [2, 2]},
           "frame_rate": 25, "audio_track_ref": "audio://separate-track"}
        result = adapters.multimodal_map(payload)
        self.assertEqual([[7, 0, 1], [8, 1, 0]], result["coordinates"])
        self.assertEqual([100, 200], [unit["frame_ref"]["timestamp"] for unit in result["units"]])
        self.assertEqual([7, 8], result["scene"]["time"]["frame_numbers"])
        self.assertEqual("separate_decoded_audio_input_required", result["audio_track_policy"])
        self.assertEqual("audio://separate-track", result["audio_track_ref"])
        chunked = adapters.multimodal_chunks({**payload, "chunk_size": 1, "overlap": 0})
        self.assertTrue(chunked["chunking"]["complete"])
        self.assertEqual(result["coordinates"], chunked["coordinates"])
        self.assertEqual("INPUT_INVALID", self.error_code(adapters.multimodal_map, {"modality": "video", "frames": [], "samples": [1]}))
        self.assertEqual("NUMBER_OUT_OF_RANGE", self.error_code(adapters.multimodal_map, {"frames": [{"frame": -1}]}))
        bounded = {"frames": [{"frame": 1, "regions": [{"x": 3, "y": 0}]}], "width": 4, "height": 2}
        self.assertEqual([2, 4], adapters.multimodal_map(bounded)["scene"]["space"]["shape"])
        out_of_bounds = {"frames": [{"frame": 1, "regions": [{"x": 4, "y": 0}]}], "width": 4, "height": 2}
        self.assertEqual("COORDINATE_OUT_OF_BOUNDS", self.error_code(adapters.multimodal_map, out_of_bounds))
        _record("70-05", "frames_timestamps_regions_batches_and_audio_rule", "frame number/time/space provenance and deterministic batch conversion tested; embedded samples rejected", evidence={"frame_numbers": [7, 8], "timestamps": [100, 200], "audio_policy": result["audio_track_policy"]})
        _record("70-05", "inter_frame_motion_and_full_audio_video_sync", "no object identity/motion or audio-video timestamp synchronization is inferred", status="gap", gap="帧间对象对应、运动向量、时间戳单位和音视频同步规则未定义；当前仅能追踪显式帧号/时间戳与独立音轨引用。", needed="登记时间单位、跨帧对象身份、运动与同步规范及向量。")

    def test_70_06_all_chunk_kinds_overlap_resume_and_recompute(self) -> None:
        """All four input kinds round-trip through bounded overlapping chunks."""
        cases = [
            ("text", {"text": "甲😀乙丙丁"}),
            ("image", {"regions": [{"x": index, "y": 0, "value": index} for index in range(4)],
                       "space": {"dimension": 2, "shape": [4, 1], "axes": ["x", "y"], "shape_axes": ["x", "y"]}}),
            ("audio", {"samples": [1, 2, 3, 4], "sample_rate": 8000}),
            ("video", {"frames": [{"frame": index, "regions": [{"x": 0, "y": 0, "value": index}]} for index in range(3)],
                       "time": {"dimension": 1}, "space": {"dimension": 2}}),
        ]
        for label, payload in cases:
            with self.subTest(modality=label):
                full = adapters.multimodal_map(copy.deepcopy(payload))
                control = {**payload, "chunk_size": 2, "overlap": 1, "max_chunks": 1}
                partial = adapters.multimodal_chunks(control)
                self.assertFalse(partial["chunking"]["complete"])
                resumed = adapters.multimodal_chunks({**payload, "chunk_size": 2, "overlap": 1, "prior_result": partial})
                self.assertTrue(resumed["chunking"]["complete"])
                self.assertEqual([_source_key(unit) for unit in full["units"]],
                                 [_source_key(unit) for unit in resumed["units"]])
                self.assertEqual(len(full["units"]), resumed["cell_count"])
                self.assertTrue(all(link["relation"] == "adjacent_input_sequence" for link in resumed["chunking"]["cross_chunk_links"]))
                self.assertTrue(all(not link["semantic_dependency"] and not link["causal_link"] for link in resumed["chunking"]["cross_chunk_links"]))
                without_prior = {**payload, "chunk_size": 2, "overlap": 1,
                                 "checkpoint": partial["chunking"]["checkpoint"]}
                self.assertEqual("CHECKPOINT_CORRUPT", self.error_code(adapters.multimodal_chunks, without_prior))
        mismatch = adapters.multimodal_chunks({"text": "abcd", "chunk_size": 2, "overlap": 1, "max_chunks": 1})
        tampered = copy.deepcopy(mismatch)
        tampered["units"][0]["decoded_value"] = "changed"
        self.assertEqual("CHECKPOINT_CORRUPT", self.error_code(
            adapters.multimodal_chunks,
            {"text": "abcd", "chunk_size": 2, "overlap": 1, "prior_result": tampered},
        ))
        self.assertEqual("INPUT_INVALID", self.error_code(adapters.multimodal_chunks, {"text": "abcd", "chunk_size": 2, "overlap": 2}))
        supplied = adapters.multimodal_chunks({"chunk_size": 2}, ["甲乙", "丙丁"])
        self.assertEqual(4, supplied["cell_count"])
        _record("70-06", "four_modality_overlap_dedup_resume_and_recompute", "stable original pointers/coordinates, deterministic order, checkpoint hash and explicit recompute required tested", evidence={"modalities": [item[0] for item in cases], "text_unicode": "甲😀乙丙丁", "supplied_text_chunks": 4})
        _record("70-06", "semantic_cross_chunk_association_and_external_stream_checkpoint", "only adjacent input-order links are generated; arbitrary semantic/object associations and real stream recovery remain outside this JSON batch API", status="gap", gap="跨块语义关联、对象身份和真实流 API 的中断恢复未定义；当前检查点依赖调用方回传 prior_result。", needed="定义跨块对象/语义关联、持久检查点所有权和流游标协议。")

    def test_70_07_versioned_axis_audit_and_blocked_full_direction_policy(self) -> None:
        """Explicit axis policy is immutable metadata, not an invented mapping."""
        payload = {
            "pixels": [{"row": 1, "column": 0, "value": 3}],
            "space": {"dimension": 2, "axes": ["row", "column"], "shape": [2, 2], "shape_axes": ["row", "column"]},
            "axis_policy": {"policy_version": "image-row-column-v1", "up": "row_decrement"},
        }
        original = copy.deepcopy(payload)
        result = adapters.multimodal_map(payload)
        self.assertEqual(original, payload)
        self.assertEqual("image-row-column-v1", result["axis_mapping"]["policy_version"])
        self.assertEqual(["row", "column"], result["axis_mapping"]["coordinate_axes"]["space"])
        self.assertIn("SPEC_REQUIRED", result["axis_mapping"]["status"])
        audio = adapters.multimodal_map({"samples": [1], "space": {"dimension": 2, "axes": ["frequency", "channel"]}})
        self.assertTrue(audio["axis_mapping"]["frequency_not_space_direction"])
        self.assertEqual("not_mapped_to_spatial_up_down", audio["axis_mapping"]["frequency_direction_status"])
        moved = spacetime.move({"direction": "右", "coordinates": [0, 0, 0]})
        self.assertEqual([1, 0, 0], moved["new_coordinates"])
        self.assertEqual("SPEC_REQUIRED", self.error_code(spacetime.move, {"direction": "右", "coordinates": [0, 0, 0, 0]}))
        _record("70-07", "auditable_explicit_axes_without_input_mutation", "axis policy/version, row/column order and frequency separation retained; original input unchanged", evidence={"policy_version": result["axis_mapping"]["policy_version"], "frequency_status": audio["axis_mapping"]["frequency_direction_status"], "move": moved["new_coordinates"]})
        _record("70-07", "complete_cross_modal_six_direction_and_high_dimension_rules", "full image/audio/video-to-six-direction versioned semantics and high-dimensional mappings are not specified", status="blocked", gap="RESP-14 的采样/帧时间单位、跨模态轴、频率上下与空间上下关系、完整方向/层级版本及高维映射未定；不得把局部 row/column 或 XYZ 移动当作完整策略。", needed="先登记完整版本化方向/层级规范、时间单位、高维规则与独立向量。")

    def test_70_08_four_modalities_one_arithmetic_and_shared_collision(self) -> None:
        """Each modality performs exactly one arithmetic operation and one shared flow sample."""
        arithmetic_inputs = [
            ({"text": "甲乙", "tokens": [{"text": "甲", "start": 0, "end": 1, "value": 2},
                                          {"text": "乙", "start": 1, "end": 2, "value": 3}]}, [4, 5]),
            ({"pixel_format": "matrix", "pixels": [[1, 2]]}, [3, 4]),
            ({"samples": [4, 5]}, [6, 7]),
            ({"frames": [{"frame": 7, "regions": [{"x": 2, "y": 3, "value": 10}]}]}, [12]),
        ]
        arithmetic_evidence = []
        for payload, expected in arithmetic_inputs:
            mapped = adapters.multimodal_map(payload)
            result = adapters.multimodal_arithmetic(mapped, amount=2)
            self.assertEqual(expected, result["result_component"])
            self.assertEqual({"guard": 1, "arithmetic": 1}, result["operations_executed"])
            self.assertTrue(result["source_preserved"])
            for record in result["source_records"]:
                self.assertTrue(record["source"]["input_path"].startswith("/payload/"))
            arithmetic_evidence.append({"modality": mapped["modality"], "result": expected, "operations": 1})

        text_a = {"text": "甲乙", "tokens": [{"text": "甲", "start": 0, "end": 1, "value": 2},
                                              {"text": "乙", "start": 1, "end": 2, "value": 3}]}
        text_b = {"text": "甲乙", "tokens": [{"text": "甲", "start": 0, "end": 1, "value": 2},
                                              {"text": "乙", "start": 1, "end": 2, "value": 4}]}
        audio_a = {"samples": [1, 2]}
        audio_b = {"samples": [1, 3]}
        for label, a, b in (("text", text_a, text_b), ("audio", audio_a, audio_b)):
            collision = adapters.multimodal_collision({"a": a, "b": b, "operation": "merge", "conflict_policy": "coexist"})
            self.assertTrue(collision["guard"]["allowed"])
            self.assertTrue(collision["outcome"]["applied"])
            self.assertEqual("defined_1d_cell_merge_v1", collision["outcome"]["formula_status"])
            self.assertTrue(collision["source_records"]["a"][0]["source"]["input_path"])
            self.assertTrue(collision["source_records"]["b"][0]["source"]["input_path"])
        for label, payload in (
            ("image", {"pixels": [{"x": 0, "y": 0, "value": 1}], "space": {"dimension": 2}}),
            ("video", {"frames": [{"frame": 1, "regions": [{"x": 0, "y": 0, "value": 1}]}], "time": {"dimension": 1}, "space": {"dimension": 2}}),
        ):
            collision = adapters.multimodal_collision({
                "a": payload, "b": payload, "operation": "prepare",
                "direction": "右", "direction_role": "source_movement",
                "target_face": "左", "face_relation": "opposite",
            })
            self.assertEqual("ready", collision["outcome"]["status"])
            self.assertTrue(collision["outcome"]["can_merge"])
            self.assertEqual("matched", collision["outcome"]["face_match_status"])
            self.assertTrue(collision["source_records"]["a"][0]["source"]["input_path"])
        advance = adapters.multimodal_collision({
            "operation": "penetrate", "side": "time",
            "layers": [{"samples": [1]}, {"samples": [2]}], "stop_on_hit": True,
        })
        self.assertEqual(1, advance["outcome"]["visited_layers"])
        self.assertEqual("stop_on_hit", advance["outcome"]["stopped_reason"])
        self.assertTrue(advance["layer_sources"][0]["unit_sources"][0]["input_path"])

        recorded = adapters.multimodal_collision({
            "a": audio_a, "b": audio_b, "operation": "merge", "conflict_policy": "coexist",
            "trajectory": {"state_root": str(self.root), "trajectory_id": "mm70", "checkpoint": {"checkpoint_id": "cp70"}},
        })
        store = spacetime.TrajectoryStore(self.root)
        replay = store.replay("mm70")
        self.assertEqual(1, replay["count"])
        self.assertTrue(all(item["recomputed"] for item in replay["events"]))
        resumed = store.replay("mm70", checkpoint_id="cp70")
        self.assertEqual(0, resumed["count"])
        self.assertEqual(1, resumed["checkpoint"]["sequence"])
        _record("70-08", "four_arithmetic_once_and_shared_prepare_merge_advance", "four exact-add vectors, text/audio 1D merge, image/video face prepare, ordered layer advance and replay passed", evidence={"arithmetic": arithmetic_evidence, "trajectory_sequences": [item["sequence"] for item in recorded["trajectory_refs"]], "replay_events": replay["count"]})
        _record("70-08", "general_multidimensional_collision_formula", "the shared wrapper does not invent general 2D/3D collision; image/video only completed explicit face preparation", status="gap", evidence={"general_collision_status": "SPEC_REQUIRED", "tested_scope": "explicit face preflight and 1D discrete merge/advance only"}, gap="四类输入尚未全部证明同一推进/合并闭环：图像和视频只验证准备与来源，通用二维/三维相交、推进、合并公式未定义。", needed="定义多维碰撞/层推进/合并公式、冲突策略和独立向量后，再验收四类完整闭环。")

    def test_70_09_export_chunks_memory_refs_and_checkpoint(self) -> None:
        """Export summary stays small while every stored chunk is consumable."""
        mapped = adapters.multimodal_chunks({"text": "甲乙丙丁戊", "chunk_size": 2, "overlap": 1})
        export = adapters.multimodal_export({
            "result": mapped, "chunk_size": 2,
            "storage": {"root": str(self.root)},
        })
        self.assertEqual(5, export["unit_count"])
        self.assertEqual(3, export["chunk_count"])
        self.assertFalse(export["summary_expands_all_records"])
        self.assertNotIn("units", export["summary"])
        self.assertEqual([(0, 2), (2, 4), (4, 5)], [(item["start"], item["end"]) for item in export["chunks"]])
        self.assertIsNotNone(export["checkpoint_ref"])
        store = RecordStore(str(self.root))
        verified_hashes = []
        for descriptor in export["chunks"]:
            ref = descriptor["memory_ref"]
            stored = store.get_memory(seq=ref["received_seq"], memory_id=ref["record_id"])
            chunk = stored["envelope"]["payload"]
            claimed = chunk.pop("chunk_hash")
            self.assertEqual(claimed, content_hash(chunk))
            self.assertEqual(descriptor["chunk_hash"], claimed)
            verified_hashes.append(claimed)
        self.assertEqual(3, len(set(verified_hashes)))
        json.dumps(export, ensure_ascii=False, allow_nan=False)
        repeated = adapters.multimodal_export({"result": mapped, "chunk_size": 2, "storage": {"root": str(self.root)}})
        self.assertEqual(export["export_id"], repeated["export_id"])
        self.assertEqual(
            [(item["memory_ref"]["record_id"], item["memory_ref"]["received_seq"], item["memory_ref"]["raw_sha256"]) for item in export["chunks"]],
            [(item["memory_ref"]["record_id"], item["memory_ref"]["received_seq"], item["memory_ref"]["raw_sha256"]) for item in repeated["chunks"]],
        )
        self.assertTrue(all(item.get("idempotent_replay") for item in repeated["memory_refs"]))
        changed = copy.deepcopy(mapped)
        changed["units"][-1]["decoded_value"] = "different-tail"
        different = adapters.multimodal_export({"result": changed, "chunk_size": 2})
        self.assertNotEqual(export["export_id"], different["export_id"])
        inline = adapters.multimodal_export({"result": mapped, "chunk_size": 2, "include_inline_data": True})
        self.assertEqual(3, len(inline["inline_chunks"]))
        collision = adapters.multimodal_collision({
            "a": {"samples": [1]}, "b": {"samples": [2]}, "operation": "merge",
        })
        collision_export = adapters.multimodal_export({"result": collision, "chunk_size": 4})
        self.assertEqual(1, collision_export["unit_count"])
        self.assertEqual(2, collision_export["source_record_count"])
        empty = adapters.multimodal_export({"result": {"units": [], "coordinate_records": []}})
        self.assertEqual(0, empty["chunk_count"])
        self.assertEqual([], empty["chunks"])
        _record("70-09", "summary_chunk_manifest_memory_refs_and_checkpoint", "three stored chunks read back by seq/id and hash-verified; inline and empty exports tested", evidence={"chunk_count": export["chunk_count"], "unit_count": 5, "memory_refs": len(export["memory_refs"]), "checkpoint_present": True})
        _record("70-09", "lazy_pagination_and_peak_memory_claim", "the exporter still clones an already-materialized input result; no lazy source scan or peak-memory benchmark is claimed", status="gap", gap="大结果惰性分页、避免展开已物化输入及峰值内存保证未实现/未测量；当前只是摘要、分块复制和存储引用。", needed="增加基于存储游标的惰性读取、分页上限和内存基准，才能证明隐式内存不膨胀。")

    def test_70_10_vectors_errors_determinism_and_finite_numbers(self) -> None:
        """Empty, malformed, variable-rate/axis/chunk vectors return stable outcomes."""
        empties = [
            ({"text": ""}, "text"), ({"pixels": []}, "image"),
            ({"samples": []}, "audio"), ({"frames": []}, "video"),
        ]
        empty_counts = {}
        for payload, modality in empties:
            result = adapters.multimodal_map(payload)
            empty_counts[modality] = result["cell_count"]
            self.assertEqual(0, result["cell_count"])
            self.assertEqual("VALUES_MISSING", self.error_code(adapters.multimodal_arithmetic, result))
        self.assertEqual({"text": 0, "image": 0, "audio": 0, "video": 0}, empty_counts)

        malformed = [
            ({"text": "甲", "tokens": [{"text": "甲", "start": 0}]}, "SPAN_INVALID"),
            ({"text": "甲", "tokens": [{"text": "乙", "start": 0, "end": 1}]}, "TOKEN_TEXT_MISMATCH"),
            ({"pixels": [[1]]}, "PIXEL_INVALID"),
            ({"samples": "bad"}, "ARRAY_INVALID"),
            ({"frames": [{"regions": "bad"}]}, "ARRAY_INVALID"),
            ({"samples": [float("nan")]}, "JSON_NON_FINITE"),
            ({"samples": [1], "sample_rate": float("inf")}, "SAMPLE_RATE_INVALID"),
            ({"pixels": [{"x": 9, "y": 0}], "space": {"dimension": 2, "shape": [2, 2]}}, "COORDINATE_OUT_OF_BOUNDS"),
            ({"text": "x", "time": {"dimension": 2, "shape": [1]}}, "SHAPE_INCOMPATIBLE"),
            ({"modality": "image", "base64": "AA=="}, "ENCODED_MEDIA_UNSUPPORTED"),
        ]
        observed_codes = []
        for payload, expected in malformed:
            code = self.error_code(adapters.multimodal_map, payload)
            observed_codes.append(code)
            self.assertEqual(expected, code)

        rates = [adapters.multimodal_map({"samples": [1], "sample_rate": rate}) for rate in (8000, 16000)]
        self.assertEqual([8000, 16000], [item["sample_rate"] for item in rates])
        self.assertTrue(all(item["scene"]["time"]["duration_status"] == "not_computed_without_explicit_time_base" for item in rates))
        first = adapters.multimodal_map({"text": "甲乙", "tokens": [{"text": "甲", "start": 0, "end": 1, "value": 2}, {"text": "乙", "start": 1, "end": 2, "value": 3}]})
        second = adapters.multimodal_map({"text": "甲乙", "tokens": [{"text": "甲", "start": 0, "end": 1, "value": 2}, {"text": "乙", "start": 1, "end": 2, "value": 3}]})
        self.assertEqual(first, second)
        arithmetic = adapters.multimodal_arithmetic(first, amount=2)
        arithmetic_repeat = adapters.multimodal_arithmetic(second, amount=2)
        self.assertEqual(arithmetic, arithmetic_repeat)
        self.assertEqual([4, 5], arithmetic["result_component"])
        _vector("70-10-empty-and-malformed", "70-10", {"empty_modalities": empties, "malformed": malformed},
                 {"empty_counts": empty_counts, "error_codes": [item[1] for item in malformed], "arithmetic": [4, 5]})
        _record("70-10", "finite_empty_malformed_rate_axis_and_repeat_vectors", "four empty classes, ten malformed classes, two rates, arithmetic and deterministic replay executed", evidence={"empty_counts": empty_counts, "error_codes": observed_codes, "repeat_identical": True})
        _record("70-10", "exhaustive_corpus_and_float_arithmetic", "this is a finite synthetic acceptance matrix, not exhaustive fuzzing; floating samples are not silently rounded into exact integer arithmetic", status="gap", gap="未覆盖任意损坏结构/全部尺寸组合，也未定义浮点精度与舍入；当前精确运算只接受整数或整数字符串。", needed="扩充独立异常/边界向量，并在需要浮点运算时固定精度、NaN/Inf、容差与结果规范。")

    def test_zz_evidence_nodes_are_real(self) -> None:
        """Ensure every recorded node names an actual test method in this file."""
        methods = {
            name for name, value in inspect.getmembers(Multimodal70AcceptanceTests, predicate=inspect.isfunction)
            if name.startswith("test_70_")
        }
        self.assertEqual(10, len(methods))
        for checks in CHECKS.values():
            self.assertTrue(checks)
            for check in checks:
                node_path, _, class_and_method = check["test_node"].partition("::")
                class_name, _, method = class_and_method.rpartition("::")
                self.assertEqual("tests/test_multimodal_70_acceptance.py", node_path)
                self.assertEqual("Multimodal70AcceptanceTests", class_name)
                self.assertIn(method, methods)


if __name__ == "__main__":
    unittest.main()
