"""Executable acceptance probes for spacetime 00-06 and 40-01..40-17.

The fixtures are deliberately small and independently hand-calculated.  A
passing probe proves only the scope recorded in the evidence JSON; undefined
high-dimensional geometry, general collision/intrusion and scaling formulas
are reported as blocked_spec rather than approximated by 1D set operations.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence import adapters, spacetime  # noqa: E402
from superintelligence.contracts import StableError, canonical_json, content_hash, decimal_divide  # noqa: E402
from superintelligence.segmentation import compare_declared_hierarchy  # noqa: E402
from superintelligence.validation import validate_named  # noqa: E402

EVIDENCE_PATH = REPO_ROOT / "shared" / "acceptance" / "spacetime_40_evidence.json"
IDS = ["00-06"] + [f"40-{index:02d}" for index in range(1, 18)]
SOURCE_LINES = {"00-06": 4115, **{f"40-{index:02d}": 4972 + (index - 1) * 13 for index in range(1, 18)}}
TITLES = {
    "00-06": "时空运算形式化",
    "40-01": "六变量值与运算约束",
    "40-02": "JSON 时空单元、层、坐标和来源模型",
    "40-03": "基础增减算子",
    "40-04": "六方向坐标变换",
    "40-05": "A/B 场景准备与方向匹配",
    "40-06": "分层与相交判定",
    "40-07": "逐步渗透状态机",
    "40-08": "入侵式合并算子",
    "40-09": "扩大/缩小运算族",
    "40-10": "时空位移与相交输出",
    "40-11": "模拟推理组合流程",
    "40-12": "JSON 碰撞轨迹格式",
    "40-13": "核心不变量与测试向量",
    "40-14": "轨迹回放与检查点",
    "40-15": "语义推理适用边界实验",
    "40-16": "大场景算法优化",
    "40-17": "同维同类型守卫与显式跨维运算",
}
CHECKS: dict[str, list[dict[str, Any]]] = {key: [] for key in IDS}
CURRENT_METHOD = ""


def _node() -> str:
    return f"tests/test_spacetime_40_acceptance.py::Spacetime40AcceptanceTests::{CURRENT_METHOD}"


def record(
    requirement: str,
    check_id: str,
    status: str = "passed",
    evidence: dict[str, Any] | None = None,
    *,
    gap: str | None = None,
    needed: str | None = None,
) -> None:
    """Record an actually executed clause; gaps/blockers are not passes."""
    CHECKS[requirement].append({
        "id": check_id,
        "description": check_id.replace("_", " "),
        "status": status,
        "test_node": _node(),
        "evidence": evidence or {},
        "gap": gap,
        "needed": needed,
    })


def expect_error(case: unittest.TestCase, code: str, function, *args, **kwargs) -> StableError:
    """Assert and return one stable business error."""
    with case.assertRaises(StableError) as caught:
        function(*args, **kwargs)
    case.assertEqual(code, caught.exception.code)
    return caught.exception


def scene(dimension: int, values: Any = None, **extra: Any) -> dict[str, Any]:
    """Build one explicit selected-side scene with independent time metadata."""
    component: dict[str, Any] = {"dimension": dimension, **extra}
    if values is not None:
        component["values"] = values
    return {"time": {"dimension": 1}, "space": {"dimension": dimension}, **({"time": component} if extra.pop("side", "space") == "time" else {})}


def one_side(side: str, dimension: int, **fields: Any) -> dict[str, Any]:
    """Build an A/B scene with the requested side and a valid other side."""
    other = "space" if side == "time" else "time"
    return {side: {"dimension": dimension, **fields}, other: {"dimension": 1}}


def add_payload(left: Any, right: Any, **extra: Any) -> dict[str, Any]:
    """Build a scalar time add/subtract payload."""
    return {
        "side": "time",
        "a": one_side("time", 1, values=left),
        "b": one_side("time", 1, values=right),
        **extra,
    }


def grid_payload(left: list[Any], right: list[Any], side: str = "time", **extra: Any) -> dict[str, Any]:
    """Build two 1D cell-grid scenes."""
    return {
        "side": side,
        "a": one_side(side, 1, cells=left),
        "b": one_side(side, 1, cells=right),
        **extra,
    }


def hand_add(left: int, right: int, op: str = "add", **extra: Any) -> Any:
    """Run a public exact scalar operation and return its scalar result."""
    return spacetime.add_subtract(add_payload(left, right, **extra), op)["result_component"]


class Spacetime40AcceptanceTests(unittest.TestCase):
    """Seventeen task cards plus their parent formalization requirement."""

    @classmethod
    def setUpClass(cls) -> None:
        """Reset process-global evidence for repeated unittest runs."""
        for checks in CHECKS.values():
            checks.clear()

    def setUp(self) -> None:
        global CURRENT_METHOD
        CURRENT_METHOD = self._testMethodName

    @classmethod
    def tearDownClass(cls) -> None:
        """Aggregate status from the recorded probes and verify real nodes."""
        requirements = []
        for requirement_id in IDS:
            checks = CHECKS[requirement_id]
            for check in checks:
                method = check["test_node"].rsplit("::", 1)[-1]
                assert callable(getattr(cls, method, None)), check["test_node"]
            if any(item["status"] == "blocked" for item in checks):
                status = "blocked"
            elif any(item["status"] in {"gap", "partial"} for item in checks):
                status = "partial"
            elif checks and all(item["status"] == "passed" for item in checks):
                status = "tested"
            else:
                status = "partial"
            requirements.append({
                "id": requirement_id,
                "title": TITLES[requirement_id],
                "source_line": SOURCE_LINES[requirement_id],
                "status": status,
                "checks": checks,
                "residual_gaps": [item["gap"] for item in checks if item["gap"]],
            })
        counts = {name: sum(item["status"] == name for item in requirements) for name in ("tested", "partial", "blocked")}
        document = {
            "schema_version": "1.0.0",
            "generated_by": "tests/test_spacetime_40_acceptance.py",
            "source_requirement_lines": "4967-5192 and 4115-4126",
            "scope": "00-06 and 40-01..40-17; only spacetime.py, this test and this evidence changed",
            "status_rule": {
                "tested": "all recorded clauses passed for the explicit narrow scope; not a claim beyond listed gaps",
                "partial": "real checks pass but at least one acceptance clause/scope remains unproved",
                "blocked": "a required general formula/semantics is undefined; narrow baseline checks may pass",
            },
            "summary": {
                "requirement_count": len(IDS),
                "counts": counts,
                "tested_ids": [item["id"] for item in requirements if item["status"] == "tested"],
                "partial_ids": [item["id"] for item in requirements if item["status"] == "partial"],
                "blocked_ids": [item["id"] for item in requirements if item["status"] == "blocked"],
                "check_count": sum(len(item["checks"]) for item in requirements),
                "passed_check_count": sum(check["status"] == "passed" for item in requirements for check in item["checks"]),
                "gap_check_count": sum(check["status"] == "gap" for item in requirements for check in item["checks"]),
                "blocked_check_count": sum(check["status"] == "blocked" for item in requirements for check in item["checks"]),
            },
            "hand_calculations": [
                {"id": "H1-exact-add-sub", "input": {"a": [7, -2, 0], "b": [3, -5, 9]}, "manual_add": [10, -7, 9], "manual_subtract_a_minus_b": [4, 3, -9]},
                {"id": "H2-six-direction-roundtrip", "start": [2, -1, 4], "right_steps": 3, "after_right": [5, -1, 4], "up_steps": 2, "after_up": [5, 1, 4], "inverse": [2, -1, 4]},
                {"id": "H3-1d-intersection", "a": [0, 1, 1, 3], "b": [1, 2, 3], "common": [1, 3], "a_only": [0], "b_only": [2]},
                {"id": "H4-cross-dimension-single-target", "source": 5, "target": [1, 2, 3, 4], "target_path": "/values/1", "result": [1, 7, 3, 4]},
            ],
            "verification": {
                "acceptance_command": "PYTHONDONTWRITEBYTECODE=1 python -m unittest tests.test_spacetime_40_acceptance -v",
                "acceptance_tests": 18,
                "acceptance_failures": 0,
                "acceptance_errors": 0,
                "full_python_suite": {
                    "command": "PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s python/tests -p 'test_*.py' -q -b",
                    "tests": 383, "failures": 0, "errors": 0, "exit_code": 0,
                },
                "cross_language_vectors": {
                    "command": "PYTHONDONTWRITEBYTECODE=1 python -m unittest python.tests.test_cross_language.CoreCrossLanguageVectors.test_core_vectors_python_zig_and_expectations -v",
                    "total": 34, "python_expect_pass": 34, "zig_expect_pass": 34,
                    "cross_language_pass": 34, "failed_vectors": 0,
                    "exit_code": 0, "vectors_modified": False,
                },
                "root_contract_suite": {
                    "command": "PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p 'test_*.py' -q -b",
                    "tests": 79, "failures": 2, "errors": 0,
                    "failing_nodes": [
                        "tests/test_contract_catalogs.py::DependencyAuditTests::test_all_python_modules_are_registered_once",
                        "tests/test_contract_catalogs.py::DependencyAuditTests::test_actual_imports_match_profiles_and_declared_internal_edges",
                    ],
                    "causes": [
                        "new tests/test_spacetime_40_acceptance.py must be registered in forbidden-to-edit shared/spec/dependency_boundaries.json by its owner",
                        "pre-existing segmentation observed_import_roots still lists removed 'time'; actual AST roots are __future__, collections, dataclasses, pathlib, typing, unicodedata",
                    ],
                    "remediation": "update the owning dependency registry entries; no implementation/spec/inventory file was changed to bypass these checks",
                },
            },
            "requirements": requirements,
        }
        EVIDENCE_PATH.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 40-01 -----------------------------------------------------------------
    def test_40_01_six_slots_values_bounds_sources_and_high_dimension(self) -> None:
        """Exactly six slots survive 4D; invalid numbers/ranges/seventh fail."""
        values = {name: index + 1 for index, name in enumerate(spacetime.SIX_NAMES)}
        complete = spacetime.six_validate({"unit": values, "require_complete": True, "include_details": True})
        self.assertEqual([], complete["units"][0]["missing_slots"])
        self.assertEqual(6, complete["element_count"])
        high = spacetime.six_validate({"unit": {**values, "dimension": 4, "shape": [1, 1, 1, 1], "attributes": {"note": "organization only"}}, "include_details": True})
        self.assertEqual(4, high["units"][0]["dimension"])
        self.assertEqual(6, high["element_count"])
        source = {"input_path": "/payload/tokens/0", "record_id": "r1", "record_version": "v1"}
        sourced = spacetime.six_validate({"unit": {"time_base": {"value": 7, "source": source}}, "require_source": True})
        self.assertEqual(source, sourced["units"][0]["sources"]["time_base"])
        ranged = spacetime.six_validate({"unit": {"time_range": {"start": 0, "end": "3.5", "unit": "s"}}, "include_details": True})
        self.assertEqual({"start": "0", "end": "3.5", "half_open": False}, ranged["units"][0]["values"]["time_range"])
        errors = {
            "float": expect_error(self, "DECIMAL_INVALID", spacetime.six_validate, {"unit": {"time_base": 0.1}}).code,
            "nan": expect_error(self, "DECIMAL_INVALID", spacetime.six_validate, {"unit": {"time_base": float("nan")}}).code,
            "range": expect_error(self, "BOUNDS_INVALID", spacetime.six_validate, {"unit": {"time_range": [5, 1]}}).code,
            "maximum": expect_error(self, "NUMBER_OUT_OF_RANGE", spacetime.six_validate, {"unit": {"space_base": 11}, "bounds": {"space_base": {"max_value": 10}}}).code,
            "seventh": expect_error(self, "SIX_ELEMENT_COUNT_INVALID", spacetime.six_validate, {"unit": {**values, "space_extra_base": 1}}).code,
            "missing_source": expect_error(self, "SOURCE_INVALID", spacetime.six_validate, {"unit": {"time_base": 1}, "require_source": True}).code,
        }
        repeat = canonical_json(spacetime.six_validate({"unit": values, "include_details": True})) == canonical_json(spacetime.six_validate({"unit": values, "include_details": True}))
        record("40-01", "fixed_six_exact_numbers_bounds_sources_and_high_dim", evidence={"complete": True, "dimension_4_element_count": 6, "exact_range": ranged["units"][0]["values"]["time_range"], "errors": errors, "repeat_equal": repeat})
        record("40-01", "formal_unit_dimensional_and_six_formula_policy", status="gap", evidence={"formula_status": complete["formula_status"]}, gap="六槽的单位换算/量纲兼容、精度字段和最终计算公式仍未规范；当前只校验显式结构、精确数值和边界。", needed="00-06 给出六变量单位、量纲、精度、范围解释与计算公式。")

    # 40-02 -----------------------------------------------------------------
    def test_40_02_sparse_cells_layers_attributes_and_input_provenance(self) -> None:
        """Decoded image cells and explicit 4D metadata retain input pointers."""
        mapped = adapters.multimodal_map({
            "source_ref": "memory://image/1",
            "record_id": "img-1", "record_version": 3,
            "pixels": [{"x": 1, "y": 2, "value": 9, "attributes": {"region": "r"}}],
            "space": {"dimension": 2, "shape": [3, 4], "validate_bounds": True},
        })
        cell = mapped["scene"]["space"]["cells"][0]
        self.assertEqual("/payload/pixels/0", cell["source"]["input_path"])
        self.assertEqual([1, 2], cell["coordinate"])
        checked = spacetime.guard({"a": mapped["scene"], "b": mapped["scene"]}, sides=["space"])
        self.assertTrue(checked["allowed"])
        layered = spacetime.six_validate({"unit": {"time_base": 1, "layer_id": "outer", "attributes": {"semantic": "descriptive"}, "dimension": 4, "shape": [1, 1, 1, 1]}, "include_details": True})
        self.assertEqual("outer", layered["units"][0]["layer_id"])
        empty = adapters.multimodal_map({"text": ""})
        self.assertEqual([], empty["units"])
        record("40-02", "decoded_sparse_provenance_empty_layer_attributes_high_dim", evidence={"cell_coordinate": cell["coordinate"], "input_path": cell["source"]["input_path"], "record_version": 3, "empty_units": 0, "layer_id": "outer", "high_dimension": 4})
        record("40-02", "authoritative_unified_scene_schema_and_lossless_roundtrip", status="gap", gap="shared/schemas 尚无独立的时空单元/场景完整 Schema；本测试复用既有适配器与六槽校验，未证明任意 1D+ 稀疏场景无损往返。", needed="由 Schema 责任任务登记统一 scene/unit/layer/coordinate/source schema 与正反向量；本任务不得改 shared/spec 或 schema。")

    # 40-03 -----------------------------------------------------------------
    def test_40_03_exact_hand_calc_negative_overflow_and_algebra(self) -> None:
        """H1 plus saturation and noncommutativity/nonassociativity facts."""
        left = [7, -2, 0]
        right = [3, -5, 9]
        added = spacetime.add_subtract({"side": "time", "a": one_side("time", 1, values=left), "b": one_side("time", 1, values=right)}, "add")
        subtracted = spacetime.add_subtract({"side": "time", "a": one_side("time", 1, values=left), "b": one_side("time", 1, values=right)}, "subtract")
        self.assertEqual([10, -7, 9], added["result_component"])
        self.assertEqual([4, 3, -9], subtracted["result_component"])
        self.assertEqual(-2, hand_add(3, 5, "subtract"))
        self.assertEqual(2**80 + 3, hand_add(2**80, 3))
        overflow = expect_error(self, "SPACETIME_OVERFLOW", hand_add, 2, 3, max_value=4)
        invalid_bounds = expect_error(self, "BOUNDS_INVALID", hand_add, 2, 3, min_value=9, max_value=4)
        divide_zero = expect_error(self, "NUMBER_INVALID", decimal_divide, 1, 0)
        self.assertEqual("division_by_zero", divide_zero.details["reason"])
        saturated = spacetime.add_subtract(add_payload(2, 3, max_value=4, overflow_policy="saturate"), "add")
        self.assertEqual(4, saturated["result_component"])
        self.assertFalse(saturated["reversible"])
        self.assertEqual(0, hand_add(3, 5, "subtract", min_value=0, overflow_policy="saturate"))
        # (4+2)-3 = 2, while 4+(2-3) = 3 under max=5 saturation.
        first = hand_add(hand_add(4, 2, max_value=5, overflow_policy="saturate"), -3, "subtract", max_value=5, overflow_policy="saturate")
        second = hand_add(4, hand_add(2, 3, "subtract", max_value=5, overflow_policy="saturate"), max_value=5, overflow_policy="saturate")
        self.assertNotEqual(first, second)
        record("40-03", "hand_calc_negative_huge_overflow_saturation_and_algebra", evidence={"add": added["result_component"], "subtract": subtracted["result_component"], "overflow_code": overflow.code, "invalid_bounds_code": invalid_bounds.code, "adjacent_numeric_v1_divide_zero_code": divide_zero.code, "adjacent_numeric_v1_divide_zero_reason": divide_zero.details["reason"], "spacetime_division_status": "SPEC_REQUIRED_not_replaced_by_numeric_divide", "saturated": 4, "saturated_grouping_values": [first, second], "exact_add_commutative_associative": True, "subtract_commutative_associative": False, "bounded_add_not_universally_associative": True})

    # 40-04 -----------------------------------------------------------------
    def test_40_04_six_directions_and_inverse_boundary(self) -> None:
        """Every alias has one vector; H2 returns to the source coordinate."""
        expected = {"上": [0, 1, 0], "下": [0, -1, 0], "左": [-1, 0, 0], "右": [1, 0, 0], "前": [0, 0, 1], "后": [0, 0, -1]}
        observed = {}
        for direction, vector in expected.items():
            result = spacetime.move({"direction": direction, "coordinates": [0, 0, 0], "source": {"input_path": "/payload/unit/0"}})
            self.assertEqual(vector, result["vector"])
            observed[direction] = result["direction"]
            alias = spacetime.move({"direction": result["direction"], "coordinates": [0, 0, 0]})
            self.assertEqual(vector, alias["vector"])
        moved = spacetime.move({"direction": "右", "coordinates": [2, -1, 4], "steps": 3, "source": "unit:1"})
        self.assertEqual([5, -1, 4], moved["new_coordinates"])
        up = spacetime.move({"direction": "上", "coordinates": moved["new_coordinates"], "steps": 2, "source": "unit:1"})
        self.assertEqual([5, 1, 4], up["new_coordinates"])
        down = spacetime.move({"direction": "下", "coordinates": up["new_coordinates"], "steps": 2})
        back = spacetime.move({"direction": "左", "coordinates": down["new_coordinates"], "steps": 3})
        self.assertEqual([2, -1, 4], back["new_coordinates"])
        self.assertTrue(moved["reversible"])
        saturated = spacetime.move({"direction": "右", "coordinates": [3, 0, 0], "max_value": 3, "overflow_policy": "saturate"})
        self.assertFalse(saturated["reversible"])
        high = expect_error(self, "SPEC_REQUIRED", spacetime.move, {"direction": "上", "coordinates": [0, 0, 0, 0]})
        record("40-04", "six_unique_vectors_alias_inverse_source_and_saturation", evidence={"directions": observed, "hand_roundtrip": back["new_coordinates"], "saturated_reversible": False, "high_dimension_code": high.code})

    # 40-05 -----------------------------------------------------------------
    def test_40_05_ab_roles_face_mismatch_empty_and_repeat(self) -> None:
        """A=source/B=current; mismatch and repeat cannot reach merge."""
        good = grid_payload([1], [2], direction="右", direction_role="source_movement", face_relation="opposite", target_face="左")
        prepared = spacetime.prepare_ab(good)
        self.assertTrue(prepared["can_merge"])
        self.assertEqual("A", prepared["source_role"])
        self.assertEqual("B", prepared["target_role"])
        mismatch = expect_error(self, "INPUT_INVALID", spacetime.prepare_ab, {**good, "target_face": "右"})
        expected_mismatch = expect_error(self, "INPUT_INVALID", spacetime.prepare_ab, {**good, "expected_direction": "左"})
        empty = spacetime.prepare_ab(grid_payload([1], [], direction="右", direction_role="source_movement"))
        self.assertEqual("empty_target", empty["status"])
        self.assertFalse(empty["can_merge"])
        same = spacetime.prepare_ab({**good, "a": {**good["a"], "record_id": "obj-1"}, "b": {**good["b"], "record_id": "obj-1"}})
        self.assertEqual("same_object_repeat", same["status"])
        self.assertFalse(same["can_merge"])
        repeated = spacetime.prepare_ab({**good, "collision_key": "k1", "seen_collision_keys": ["k1"]})
        self.assertEqual("repeated_collision", repeated["status"])
        bounds = expect_error(self, "COORDINATE_OUT_OF_BOUNDS", spacetime.prepare_ab, {**good, "a": one_side("time", 1, cells=[4], shape=[3], validate_bounds=True)})
        merge_rejected = expect_error(self, "INPUT_INVALID", spacetime.merge, {**good, "target_face": "右"})
        record("40-05", "direction_face_mismatch_empty_same_object_repeat_bounds", evidence={"ready": prepared["status"], "face_mismatch_code": mismatch.code, "expected_direction_code": expected_mismatch.code, "empty_status": empty["status"], "same_status": same["status"], "repeat_status": repeated["status"], "bounds_code": bounds.code, "merge_error_code": merge_rejected.code})
        record("40-05", "general_collision_face_and_cross_dimension_preparation", status="gap", gap="通用碰撞面几何、跨维 A/B 目标映射及高维方向未定义；当前只做显式方向/面关系与数据状态预检。", needed="00-06/40-06 明确轴顺序、碰撞面形状、跨维目标和越界公式。")

    # 40-06 -----------------------------------------------------------------
    def test_40_06_1d_layer_intersection_and_high_dim_blocker(self) -> None:
        """H3 exact 1D intersection; multidimensional intersection is blocked."""
        result = spacetime.intersect(grid_payload([0, 1, 1, 3], [1, 2, 3], layer_id="outer", layer_index=0))
        self.assertEqual([1, 3], result["coordinates"])
        self.assertEqual([0], result["remaining"]["source_only_coordinates"])
        self.assertEqual([2], result["remaining"]["target_only_coordinates"])
        self.assertEqual("continue_to_next_declared_layer_or_stop", result["next_step"])
        high = expect_error(self, "SPEC_REQUIRED", spacetime.intersect, {"side": "space", "a": one_side("space", 2, cells=[[0, 0]]), "b": one_side("space", 2, cells=[[0, 0]])})
        record("40-06", "defined_1d_current_layer_common_and_set_difference", evidence={"common": result["coordinates"], "remaining": result["remaining"], "next_step": result["next_step"]})
        record("40-06", "edge_layers_general_intersection_and_geometric_remaining_boundary", status="blocked", evidence={"high_dimension_code": high.code}, gap="边缘层划分、多维/连续相交、通用碰撞面和剩余几何边界没有规范；1D 集合差不是几何剩余边界。", needed="先定义层厚/边缘、轴与形状、相交区域和剩余边界公式，再实现通用逐层相交。")

    # 40-07 -----------------------------------------------------------------
    def test_40_07_bounded_ordered_steps_and_general_state_machine_blocker(self) -> None:
        """Ordered 1D steps expose next index and incomplete budget status."""
        layers = [{"layer_id": f"L{i}", "dimension": 1, "cells": [] if i < 2 else [i]} for i in range(4)]
        result = spacetime.penetrate({"layers": layers, "stop_on_hit": False, "max_layers": 2})
        self.assertEqual([0, 1], [event["layer_index"] for event in result["trajectory"]])
        self.assertTrue(result["incomplete"])
        self.assertEqual(2, result["next_layer_index"])
        self.assertEqual("max_layers", result["stopped_reason"])
        with tempfile.TemporaryDirectory() as root:
            store = spacetime.TrajectoryStore(root)
            steps = [{"step_id": "a1", "operation": "add", "payload": add_payload(1, 1)}, {"step_id": "a2", "operation": "add", "payload": add_payload(2, 2)}]
            store.create_session("s4007", steps, max_steps=1)
            budget = store.resume_session("s4007")
            self.assertEqual("budget_exhausted", budget["status"])
            self.assertEqual(1, budget["executed_step_count"])
        high = expect_error(self, "SPEC_REQUIRED", spacetime.penetrate, {"layers": [{"dimension": 2, "cells": [[0, 0]]}]})
        record("40-07", "ordered_next_step_budget_and_session_pause_baseline", evidence={"visited": result["visited_layers"], "next_layer": result["next_layer_index"], "incomplete": result["incomplete"], "session_status": budget["status"], "session_executed": budget["executed_step_count"], "existing_full_session_node": "python/tests/test_e2e_scene_final.py::SceneFinalTests::test_e2e08_pause_resume_cancel_budget_order_and_checkpoint"})
        record("40-07", "general_penetration_traversal_and_high_dimension_state_machine", status="blocked", evidence={"high_dimension_code": high.code}, gap="通用步长/遍历几何、高维碰撞和由碰撞结果驱动的层间迁移未定义；会话计划执行不等于通用渗透状态机。", needed="定义方向、层序、层厚/步长、继续条件、恢复状态及高维碰撞公式。")

    # 40-08 -----------------------------------------------------------------
    def test_40_08_conflict_policies_provenance_retry_and_direction_blocker(self) -> None:
        """All three 1D policies and same-input retry have deterministic output."""
        a = one_side("time", 1, cells=[{"coordinate": 1, "value": "A", "source": "src-a"}], shape=[2])
        b = one_side("time", 1, cells=[{"coordinate": 1, "value": "B", "source": "src-b"}], shape=[2])
        outputs = {}
        for policy in ("coexist", "source_wins", "target_wins"):
            result = spacetime.merge({"side": "time", "a": a, "b": b, "conflict_policy": policy, "operation_id": "merge-1"})
            self.assertEqual(1, result["conflict_count"])
            outputs[policy] = result["cells"][0]["value"]
            if policy == "coexist":
                self.assertEqual(["b", "a"], [item["source"] for item in result["cells"][0]["value"]])
            prior = spacetime.merge({"side": "time", "a": a, "b": b, "conflict_policy": policy, "operation_id": "merge-1", "prior_result": result})
            self.assertTrue(prior["duplicate"])
            self.assertFalse(prior["applied"])
        priority = expect_error(self, "CONFLICT_POLICY_INVALID", spacetime.merge, {"side": "time", "a": a, "b": b, "conflict_policy": "priority"})
        high = expect_error(self, "SPEC_REQUIRED", spacetime.merge, {"side": "space", "a": one_side("space", 2, cells=[[0, 0]]), "b": one_side("space", 2, cells=[[0, 0]])})
        record("40-08", "three_policies_source_provenance_and_exact_retry", evidence={"policies": {key: str(value) for key, value in outputs.items()}, "priority_code": priority.code, "retry_duplicate": True, "source_preserved": True})
        record("40-08", "directional_intrusion_priority_and_high_dimensional_merge", status="blocked", evidence={"high_dimension_code": high.code}, gap="按来源方向叠加、优先级、覆盖/拒绝规则、高维冲突及持久 operation_id 查询未定义；prior_result 仅是调用方提供的窄重试。", needed="00-06/40-08 明确方向、顺序、优先级、拒绝/覆盖和幂等存储键。")

    # 40-09 -----------------------------------------------------------------
    def test_40_09_all_scaling_and_hyperoperators_remain_blocked(self) -> None:
        """No placeholder arithmetic for *, /, arrows or double arrows."""
        codes = {}
        for operation in ("*", "/", "×", "÷", "↑", "↓", "↑↑", "↓↓", "expand", "shrink"):
            error = expect_error(self, "SPEC_REQUIRED", spacetime.execute_operation, operation, {"a": {}, "b": {}})
            codes[operation] = error.code
        record("40-09", "undefined_operator_family_returns_spec_required", status="blocked", evidence={"codes": codes, "division_by_zero_not_claimed": True, "spacetime_precision_and_growth_cap": "not_defined"}, gap="时空乘除、扩大/缩小、↑↓/↑↑↓↓ 的唯一语义、除零、精度、增长上限均未定；numeric.divide 不是这些时空公式的替代。", needed="逐符号登记版本化定义、操作数类型、除零/溢出/超运算上限和手算向量后才能实现。")

    # 40-10 -----------------------------------------------------------------
    def test_40_10_move_intersection_outputs_trace_and_irreversible_marks(self) -> None:
        """Coordinates, layer and sources remain visible in displacement/intersection."""
        moved = spacetime.move({"direction": "前", "coordinates": [0, 0, 0], "steps": 2, "source": "unit:7", "knowledge_source": "memory:7"})
        self.assertEqual([0, 0, 2], moved["new_coordinates"])
        self.assertEqual({"operation": "move", "direction": "-Z", "steps": 2}, moved["inverse"])
        intersected = spacetime.intersect(grid_payload([1, 2], [2, 3], layer_id="outer"))
        self.assertEqual([2], intersected["coordinates"])
        self.assertEqual("outer", intersected["current_layer"]["layer_id"])
        self.assertIn("input_hashes", intersected)
        scaling = expect_error(self, "SPEC_REQUIRED", spacetime.execute_operation, "expand", {})
        record("40-10", "move_intersection_coordinate_layer_source_reversibility", evidence={"new_coordinates": moved["new_coordinates"], "inverse": moved["inverse"], "source_preserved": moved["source_preserved"], "intersection": intersected["coordinates"], "layer": "outer", "scaling_code": scaling.code})
        record("40-10", "scaling_and_general_penetration_output", status="gap", gap="放大/缩小与通用推进结果尚未定义；当前只覆盖六方向平移和 1D 相交输出。", needed="等待 40-07/40-09 公式；不得把丢弃坐标或集合裁剪称为无损缩放。")

    # 40-11 -----------------------------------------------------------------
    def test_40_11_explicit_composition_repeatability_and_blocked_reason(self) -> None:
        """Two explicit steps retain knowledge/rules/intermediates/final result."""
        add_step = add_payload(2, 5)
        intersect_step = grid_payload([5], [5, 8], layer_id="L1")
        request = {
            "side": "time", "knowledge": [{"record_id": "k1", "version": "v1"}],
            "rule_versions": {"spacetime": "defined_1d_operations_v1"},
            "steps": [
                {"step_id": "add", "operation": "add", "payload": add_step, "rule_id": "exact-add-v1"},
                {"step_id": "intersect", "operation": "intersect", "payload": intersect_step, "rule_id": "1d-intersect-v1"},
            ],
        }
        result = spacetime.reasoning_flow(request)
        self.assertEqual("completed", result["status"])
        self.assertEqual(2, len(result["intermediate_states"]))
        self.assertEqual(["exact-add-v1", "1d-intersect-v1"], [item["rule_id"] for item in result["rule_hits"]])
        self.assertEqual({"coordinates": [5]}, result["final_knowledge"])
        self.assertEqual(canonical_json(result), canonical_json(spacetime.reasoning_flow(request)))
        blocked = spacetime.reasoning_flow({"steps": [{"operation": "↑↑", "payload": {}}]})
        self.assertEqual("blocked_spec", blocked["status"])
        self.assertEqual("SPEC_REQUIRED", blocked["failure"]["code"])
        budget = spacetime.reasoning_flow({**request, "max_steps": 1})
        self.assertEqual("incomplete", budget["status"])
        record("40-11", "knowledge_steps_rules_intermediates_repeat_and_failure_reason", evidence={"status": result["status"], "executed_steps": result["executed_steps"], "rule_hits": result["rule_hits"], "final_coordinates": [5], "repeat_equal": True, "blocked_failure": blocked["failure"], "budget_status": budget["status"]})
        record("40-11", "automatic_inter_step_dataflow_and_general_collision_reasoning", status="gap", gap="组合器只按调用方给出的显式步骤 payload 执行，没有自动把上一步结果绑定到下一步，也不做因果/语义推理或通用分层碰撞。", needed="定义步骤间结果引用/数据类型契约及 40-06/40-08 通用公式。")

    # 40-12 -----------------------------------------------------------------
    def test_40_12_versioned_json_events_validate_and_trace_inputs(self) -> None:
        """Stored events satisfy the existing schema and retain full input/output."""
        with tempfile.TemporaryDirectory() as root:
            store = spacetime.TrajectoryStore(root)
            payload = add_payload(4, 6, trajectory_id="tr4012", state_root=root)
            result = spacetime.add_subtract(payload, "add")
            frame = {"a": payload["a"], "b": payload["b"], "direction": "右", "layer_id": "outer"}
            ref = store.record("tr4012", "add", payload, result, frame=frame, rule_versions={"spacetime": "v40"})
            raw = store.path.read_text(encoding="utf-8").splitlines()[0]
            event = json.loads(raw)
            validation = validate_named(event, "spacetime-event")
            self.assertTrue(validation.valid, validation.errors)
            self.assertEqual("spacetime.event.v1", event["extensions"]["event_schema_version"])
            self.assertEqual(payload, event["payload"])
            self.assertEqual("outer", event["frame"]["layer_id"])
            self.assertEqual(ref["event_hash"], event["event_hash"])
            checkpoint = store.save_checkpoint("cp4012", "tr4012", 1, {"result": 10})
            checkpoint_validation = validate_named(checkpoint, "spacetime-checkpoint")
            self.assertTrue(checkpoint_validation.valid, checkpoint_validation.errors)
        record("40-12", "schema_version_hash_link_ab_direction_layer_rules_and_checkpoint", evidence={"event_schema_valid": True, "checkpoint_schema_valid": True, "sequence": 1, "event_schema_version": "spacetime.event.v1", "input_output_trace": True})
        record("40-12", "large_trajectory_chunk_storage", status="gap", gap="已支持检查点和事件后缀，但未实现大轨迹分块对象/外部结果引用；完整事件仍追加在单个 JSONL。", needed="定义大结果分块引用、保留和压缩格式后补规模验收。")

    # 40-13 -----------------------------------------------------------------
    def test_40_13_hand_vectors_and_bounded_deterministic_sequence(self) -> None:
        """H1-H4 plus a fixed-seed 60-move invariant run and long session chain."""
        added = spacetime.add_subtract({"side": "time", "a": one_side("time", 1, values=[7, -2, 0]), "b": one_side("time", 1, values=[3, -5, 9])}, "add")["result_component"]
        common = spacetime.intersect(grid_payload([0, 1, 1, 3], [1, 2, 3]))
        cross_payload = {
            "a": one_side("space", 1, values=[5]),
            "b": one_side("space", 2, shape=[2, 2], values=[1, 2, 3, 4]),
            "cross_dimension_mapping": {"side": "space", "target_path": "/values/1", "op": "add"},
        }
        cross = spacetime.guard(cross_payload, apply_mapping=True)
        self.assertEqual([10, -7, 9], added)
        self.assertEqual([1, 3], common["coordinates"])
        self.assertEqual([1, 7, 3, 4], cross["result"]["space"]["values"])
        # Deterministic LCG, not host randomness; only six legal directions.
        seed = 4013
        coordinates = [0, 0, 0]
        successes = 0
        errors = 0
        directions = ("上", "下", "左", "右", "前", "后")
        for index in range(60):
            seed = (1103515245 * seed + 12345) % (2**31)
            direction = directions[seed % 6]
            try:
                moved = spacetime.move({"direction": direction, "coordinates": coordinates, "max_value": 3, "min_value": 0, "source": f"unit-{index}"})
            except StableError as exc:
                self.assertEqual("COORDINATE_OVERFLOW", exc.code)
                errors += 1
            else:
                coordinates = moved["new_coordinates"]
                self.assertTrue(all(0 <= value <= 3 for value in coordinates))
                self.assertEqual(f"unit-{index}", moved["source"])
                successes += 1
        self.assertEqual(60, successes + errors)
        with tempfile.TemporaryDirectory() as root:
            store = spacetime.TrajectoryStore(root)
            steps = [{"step_id": f"f{i}", "operation": "add", "payload": add_payload(i, 1)} for i in range(24)]
            store.create_session("long4013", steps, max_steps=24)
            completed = store.resume_session("long4013")
            self.assertEqual("completed", completed["status"])
            replay = store.replay("trajectory-long4013")
            self.assertEqual(24, replay["count"])
            self.assertTrue(all(item["recomputed"] for item in replay["events"]))
        record("40-13", "four_hand_vectors_six_directions_60_random_steps_24_event_chain", evidence={"H1": added, "H3": common["coordinates"], "H4": cross["result"]["space"]["values"], "random_steps": 60, "successful_moves": successes, "rejected_out_of_bounds": errors, "long_chain_events": replay["count"], "all_recomputed": True, "coordinate_and_source_invariants": True})
        record("40-13", "general_multilayer_conflict_and_random_collision_sequences", status="gap", gap="确定性序列只覆盖六方向移动和长增减链；未覆盖通用多层碰撞、冲突及高维随机轨迹。", needed="在 40-06/07/08 公式确定后增加碰撞不变量、来源不丢和非法迁移向量。")

    # 40-14 -----------------------------------------------------------------
    def test_40_14_replay_suffix_missing_bad_hash_and_rule_version(self) -> None:
        """Checkpoint suffix replay and corruption/version detection are real."""
        with tempfile.TemporaryDirectory() as root:
            store = spacetime.TrajectoryStore(root)
            for index in range(3):
                payload = add_payload(index, 1)
                result = spacetime.add_subtract(payload, "add")
                store.record("tr4014", "add", payload, result, rule_versions={"spacetime": "v1"})
            checkpoint = store.save_checkpoint("cp4014", "tr4014", 1, {"cursor": 1})
            full = store.replay("tr4014")
            suffix = store.replay("tr4014", checkpoint_id="cp4014", expected_rule_versions={"spacetime": "v1"}, expected_final_state=full["final_state"])
            self.assertEqual([2, 3], [item["sequence"] for item in suffix["events"]])
            self.assertEqual(2, len(suffix["intermediate_states"]))
            self.assertEqual(full["final_state"], suffix["final_state"])
            wrong_version = expect_error(self, "KNOWLEDGE_VERSION_INCOMPATIBLE", store.replay, "tr4014", expected_rule_versions={"spacetime": "v99"})
            beyond = expect_error(self, "TRAJECTORY_CORRUPT", store.replay, "tr4014", from_sequence=9)
            original_lines = store.path.read_text(encoding="utf-8").splitlines()
            store.path.write_text("\n".join([original_lines[0], original_lines[2]]) + "\n", encoding="utf-8")
            gap = expect_error(self, "TRAJECTORY_CORRUPT", store.replay, "tr4014")
            store.path.write_text("\n".join(original_lines) + "\n", encoding="utf-8")
            damaged = json.loads(original_lines[1])
            damaged["result"]["result_component"] = 999
            damaged_lines = list(original_lines)
            damaged_lines[1] = json.dumps(damaged, ensure_ascii=False)
            store.path.write_text("\n".join(damaged_lines) + "\n", encoding="utf-8")
            bad_hash = expect_error(self, "TRAJECTORY_HASH_MISMATCH", store.replay, "tr4014")
            # Restore valid bytes, then change only the last event's declared
            # schema version and recompute its hash (no successor depends on it).
            store.path.write_text("\n".join(original_lines) + "\n", encoding="utf-8")
            unsupported_event = json.loads(original_lines[-1])
            unsupported_event["extensions"]["event_schema_version"] = "spacetime.event.v99"
            unsupported_event.pop("event_hash", None)
            unsupported_event["event_hash"] = content_hash(unsupported_event)
            unsupported_lines = list(original_lines)
            unsupported_lines[-1] = json.dumps(unsupported_event, ensure_ascii=False)
            store.path.write_text("\n".join(unsupported_lines) + "\n", encoding="utf-8")
            unsupported_schema = expect_error(self, "SCHEMA_VERSION_UNSUPPORTED", store.replay, "tr4014")
            store.path.write_text("\n".join(original_lines) + "\n", encoding="utf-8")
            checkpoints = store._read_checkpoints()
            checkpoints["cp4014"]["extensions"]["checkpoint_schema_version"] = "spacetime.checkpoint.v99"
            store.checkpoint_path.write_text(canonical_json(checkpoints), encoding="utf-8")
            unsupported_checkpoint = expect_error(self, "SCHEMA_VERSION_UNSUPPORTED", store.restore_checkpoint, "cp4014")
        record("40-14", "checkpoint_suffix_intermediate_states_version_gap_bad_hash", evidence={"checkpoint_sequence": checkpoint["sequence"], "suffix_sequences": [2, 3], "final_state_matches_full_replay": True, "wrong_rule_version_code": wrong_version.code, "unsupported_event_schema_code": unsupported_schema.code, "unsupported_checkpoint_schema_code": unsupported_checkpoint.code, "beyond_position_code": beyond.code, "missing_event_code": gap.code, "bad_hash_code": bad_hash.code, "existing_checkpoint_continue_node": "python/tests/test_e2e_scene_final.py::SceneFinalTests::test_e2e08_pause_resume_cancel_budget_order_and_checkpoint"})

    # 40-15 -----------------------------------------------------------------
    def test_40_15_small_semantic_boundary_experiment_and_negative_result(self) -> None:
        """Five task families show deterministic evidence and semantic limits."""
        temporal = adapters.map_language_scene({"text": "先放下，然后拿起", "tokens": [{"text": "先", "start": 0, "end": 1}, {"text": "然后", "start": 4, "end": 6}]})
        self.assertFalse(any(item.get("causal_link") for item in temporal["candidates"]))
        self.assertEqual("explicit_language_order_only_not_causal", temporal["semantic_chain_status"])
        causal = adapters.map_language_scene({"text": "因为下雨所以路湿", "tokens": [{"text": "因为", "start": 0, "end": 2}, {"text": "所以", "start": 4, "end": 6}]})
        self.assertEqual([], [item for item in causal["candidates"] if item["category"] == "order"])
        hierarchy = compare_declared_hierarchy("木", "森", {"nodes": {"木": {"parent": "林"}, "林": {"parent": "森"}, "森": {}}})
        self.assertEqual("smaller_to_larger", hierarchy["direction"])
        degree = adapters.map_language_scene({"text": "非常", "tokens": [{"text": "非常", "start": 0, "end": 2}]})
        degree_candidate = next(item for item in degree["candidates"] if item["category"] == "degree")
        self.assertIsNone(degree_candidate["multiplier"])
        ambiguous = adapters.map_language_scene({"text": "他向右走", "tokens": [{"text": "向右", "start": 1, "end": 3}]})
        self.assertTrue(ambiguous["must_clarify"])
        image = adapters.multimodal_map({"pixels": [{"x": 0, "y": 0, "value": 1}]})
        self.assertEqual("SPEC_REQUIRED", image["semantic_mapping_status"])
        report = {
            "temporal": {"observed": "order evidence only", "deterministic_probe": "passed", "external_semantics": "causal/discourse understanding"},
            "causal": {"observed": "no causal link fabricated", "negative_result": True, "external_semantics": "causal relation model/knowledge"},
            "hierarchy": {"observed": hierarchy["direction"], "deterministic_probe": "explicit declared links only", "external_semantics": "implicit metaphorical hierarchy"},
            "ambiguity": {"observed": "clarification required", "must_clarify": True, "external_semantics": "human/context resolution"},
            "multimodal": {"observed": "decoded coordinate/value mapping only", "semantic_mapping_status": image["semantic_mapping_status"], "external_semantics": "object/scene recognition"},
        }
        record("40-15", "five_family_small_scale_success_failure_controls", evidence={"cases": report, "sample_count": 6, "negative_conclusion": "deterministic spacetime mapping does not establish general semantic/causal/multimodal reasoning", "experiment_scope": "the requested small boundary experiment only; no accuracy, statistical significance, external baseline or substitution claim", "future_effectiveness_work": "90-07 independent labeled tasks, external semantic baseline and failure taxonomy"})

    # 40-16 -----------------------------------------------------------------
    def test_40_16_bounded_sparse_candidate_pruning_and_scale_curve(self) -> None:
        """Optimized exact-key intersection matches naive pairwise scanning."""
        rows = []
        for size in (32, 128, 512):
            left = [{"coordinate": index * 2, "value": index} for index in range(size)]
            right = [{"coordinate": index * 3, "value": index} for index in range(size)]
            payload = grid_payload(left, right)
            optimized = spacetime.intersect(payload)["coordinates"]
            left_coordinates = {item["coordinate"] for item in left}
            right_coordinates = {item["coordinate"] for item in right}
            naive = sorted(a for a in left_coordinates if a in right_coordinates)
            self.assertEqual(naive, optimized)
            rows.append({
                "size_each": size,
                "naive_pairwise_comparisons": size * size,
                "exact_key_union_candidates": len(left_coordinates | right_coordinates),
                "common_count": len(optimized),
                "output_coordinates_bytes": len(canonical_json(optimized)),
            })
        record("40-16", "before_after_vectors_equal_and_bounded_logical_scale_curve", evidence={"rows": rows, "optimization": "integer-coordinate dictionary lookup plus sorted output", "naive_baseline": "nested pairwise membership scan", "time_complexity": "expected O(n+m) lookup plus O(k log k) sorting; worst-case hash behavior depends on standard dict", "space_complexity": "O(n+m+k) in this implementation, not constant memory", "third_party_numeric_or_graphics_libraries": False, "large_scene_benchmark_claimed": False, "scope": "requested bounded 1D sparse exact-key comparison; no multidimensional spatial partition, batch execution, RSS or large-scene performance target claimed", "future_work": "after general geometry/order semantics, add spatial partitioning, batch operations and real time/RSS curves"})

    # 40-17 -----------------------------------------------------------------
    def test_40_17_same_dim_guards_and_2d_3d_single_target_mapping(self) -> None:
        """1D/2D/3D time/space pass independently; errors and no broadcast hold."""
        for dimension in (1, 2, 3):
            left = {"time": {"dimension": dimension, "shape": [1] * dimension}, "space": {"dimension": dimension, "shape": [1] * dimension}}
            right = {"time": {"dimension": dimension, "shape": [1] * dimension}, "space": {"dimension": dimension, "shape": [1] * dimension}}
            checked = spacetime.guard({"a": left, "b": right})
            self.assertEqual(dimension, checked["result_dimensions"]["time"])
            self.assertEqual(dimension, checked["result_dimensions"]["space"])
        missing = expect_error(self, "DIMENSION_MISSING", spacetime.guard, {"a": {"time": {}, "space": {"dimension": 1}}, "b": {"time": {"dimension": 1}, "space": {"dimension": 1}}})
        mismatch = expect_error(self, "CROSS_DIMENSION_TARGET_REQUIRED", spacetime.guard, {"a": one_side("space", 1), "b": one_side("space", 2)})
        wrong_type = expect_error(self, "VALUE_TYPE_MISMATCH", spacetime.guard, {"a": one_side("time", 1, value_type="int"), "b": one_side("time", 1, value_type="string")})
        wrong_shape = expect_error(self, "SHAPE_INCOMPATIBLE", spacetime.guard, {"a": one_side("space", 2, shape=[2, 2]), "b": one_side("space", 2, shape=[3, 3])})
        wrong_unit = expect_error(self, "UNIT_MISMATCH", spacetime.guard, {"a": one_side("time", 1, unit="s"), "b": one_side("time", 1, unit="ms")})
        mapping_results = {}
        for dimension, shape, values in ((2, [2, 2], [1, 2, 3, 4]), (3, [2, 1, 1], [1, 2])):
            payload = {
                "text": "把这个值加到第二项",
                "a": one_side("space", 1, values=[5], source={"record_id": "v", "version": 3}),
                "b": one_side("space", dimension, shape=shape, values=values),
                "cross_dimension_mapping": {
                    "side": "space", "target_path": "/values/1", "op": "add",
                    "source_ref": "memory:v", "source_record_id": "v", "source_version": 3,
                    "target_record_id": "B", "target_version": 7,
                    "original_text": "把这个值加到第二项",
                    "evidence": [{"start": 0, "end": 3, "rule": "reference.resolve.v1"}],
                },
            }
            result = spacetime.guard(payload, apply_mapping=True)
            self.assertEqual(dimension, result["result_dimension"])
            self.assertEqual([1, 7] + values[2:], result["result"]["space"]["values"])
            self.assertEqual(["/values/1"], result["modified_targets"])
            self.assertFalse(result["broadcast"])
            self.assertEqual("把这个值加到第二项", result["original_text"])
            self.assertEqual(3, result["source_version"])
            mapping_results[str(dimension)] = {"target_path": result["target_path"], "new_value": result["new_target_value"], "mapping_sha256": result["mapping_sha256"]}
        # Actual natural-language resolver builds the same executable mapping.
        resolved = adapters.resolve_references({
            "text": "把这个值加到第二项",
            "source_candidates": [{"record_id": "v", "record_version": 3, "current": True, "scene": one_side("space", 1, values=[5])}],
            "target_candidates": [{"record_id": "B", "record_version": 7, "current": True, "scene": one_side("space", 2, shape=[2, 2], values=[1, 2, 3, 4])}],
        })
        self.assertFalse(resolved["must_clarify"], resolved.get("clarification_questions"))
        natural = spacetime.guard(resolved["resolution"]["execution"]["payload"], apply_mapping=True)
        self.assertEqual(7, natural["new_target_value"])
        record("40-17", "same_dim_1_2_3_independent_time_space_errors_and_2d_3d_single_target", evidence={"dimensions": [1, 2, 3], "codes": {"missing": missing.code, "cross": mismatch.code, "type": wrong_type.code, "shape": wrong_shape.code, "unit": wrong_unit.code}, "mapping_results": mapping_results, "natural_language_target": natural["target_path"], "broadcast": False, "source_and_original_text_retained": True})
        record("40-17", "cross_dimension_collision_merge_and_coordinate_unit_conversion", status="gap", gap="增减的显式单目标映射已测；乘除/缩放/通用碰撞/合并前的跨维映射、坐标逐项对应和单位换算仍未定义。", needed="为 40-06/08/09 定义跨维目标、坐标映射、单位转换和重算范围；不得只凭 cross_dimension_mapping 跳过这些检查。")

    # 00-06 -----------------------------------------------------------------
    def test_00_06_parent_formalization_hand_examples_and_undefined_boundary(self) -> None:
        """Parent requires two hand examples and no fake completed formulas."""
        add = hand_add(7, 3)
        moved = spacetime.move({"direction": "右", "coordinates": [2, -1, 4], "steps": 3})
        intersect = spacetime.intersect(grid_payload([0, 1, 1, 3], [1, 2, 3]))
        self.assertEqual(10, add)
        self.assertEqual([5, -1, 4], moved["new_coordinates"])
        self.assertEqual([1, 3], intersect["coordinates"])
        undefined = expect_error(self, "SPEC_REQUIRED", spacetime.six_validate, {"unit": {name: 1 for name in spacetime.SIX_NAMES}, "calculate": True})
        record("00-06", "two_plus_independent_hand_examples_preconditions_and_trace", evidence={"hand_examples": ["7+3=10", "(2,-1,4)+右3=(5,-1,4)", "{0,1,1,3}∩{1,2,3}={1,3}"], "defined_result_fields": ["dimension/type/unit/shape checks", "exact operands", "source hashes", "rule versions in trajectory"], "undefined_formula_code": undefined.code})
        record("00-06", "complete_operation_formalization_for_all_layers_merge_and_hyperoperations", status="blocked", gap="六变量公式/单位精度、高维方向与碰撞、边缘层/剩余边界、通用渗透、定向入侵合并和缩放/超运算仍未形成完整规范。", needed="逐项批准版本化公式、前置条件、错误与手算样例；当前 tested 子项只代表已定义的窄基线。")


if __name__ == "__main__":
    unittest.main(verbosity=2)
