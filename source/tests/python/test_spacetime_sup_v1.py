"""Executable checks for the sup-v1 extensions of SUP-00-06.

The legacy default profile must keep returning ``SPEC_REQUIRED`` for the
operations that were undefined before this change.  Only an explicit
``profile=sup-v1`` enables interval six-slot arithmetic, scalar scaling and
space-axis expand/shrink with the documented limits.
"""
from __future__ import annotations

import unittest

from superintelligence import spacetime
from superintelligence.contracts import StableError


class SixSlotArithmeticTests(unittest.TestCase):
    """Six-slot interval add/subtract and scalar multiply/divide."""

    def test_default_profile_keeps_every_new_operation_undefined(self):
        payload = {"side": "time", "a": {"dimension": 1, "time_base": 1}}
        pair = {"side": "time", "a": {"dimension": 1, "time_base": 1}, "b": {"dimension": 1, "time_base": 2}}
        for operation, body in (("multiply", payload), ("divide", payload), ("除", payload), ("expand", payload), ("shrink", payload), ("↑↑", payload), ("↓↓", payload), ("six.add", pair)):
            with self.subTest(operation=operation):
                with self.assertRaises(StableError) as caught:
                    spacetime.execute_operation(operation, body)
                self.assertEqual("SPEC_REQUIRED", caught.exception.code)

    def test_interval_add_matches_the_published_example(self):
        result = spacetime.execute_operation("six.add", {
            "profile": "sup-v1",
            "side": "time",
            "a": {"dimension": 1, "time_base": 10, "time_range": [2, 4]},
            "b": {"dimension": 1, "time_base": 5, "time_range": [1, 3]},
        })
        self.assertEqual(15, result["six_elements"]["time_base"])
        self.assertEqual([3, 7], result["six_elements"]["time_range"])
        self.assertIsNone(result["six_elements"]["space_base"])
        self.assertEqual(["time_coefficient", "space_base", "space_coefficient", "space_range"], result["missing_slots"])
        self.assertEqual("defined_six_slot_interval_add_sub_sup_v1", result["formula_status"])

    def test_interval_subtract_uses_opposite_endpoints(self):
        result = spacetime.six_add_subtract({
            "profile": "sup-v1",
            "side": "time",
            "a": {"dimension": 1, "time_range": [2, 4]},
            "b": {"dimension": 1, "time_range": [1, 3]},
        }, "subtract")
        self.assertEqual([-1, 3], result["six_elements"]["time_range"])

    def test_a_one_sided_slot_is_missing_not_zero(self):
        with self.assertRaises(StableError) as caught:
            spacetime.six_add_subtract({
                "profile": "sup-v1",
                "side": "time",
                "a": {"dimension": 1, "time_base": 1},
                "b": {"dimension": 1},
            }, "add")
        self.assertEqual("SIX_ELEMENT_MISSING", caught.exception.code)

    def test_bounds_overflow_and_saturation(self):
        base = {
            "profile": "sup-v1",
            "side": "time",
            "a": {"dimension": 1, "time_base": 10},
            "b": {"dimension": 1, "time_base": 5},
            "max_value": 12,
        }
        with self.assertRaises(StableError) as caught:
            spacetime.six_add_subtract(base, "add")
        self.assertEqual("SPACETIME_OVERFLOW", caught.exception.code)
        saturated = spacetime.six_add_subtract({**base, "overflow_policy": "saturate"}, "add")
        self.assertEqual(12, saturated["six_elements"]["time_base"])
        self.assertEqual(["SPACETIME_SATURATED"], [item["code"] for item in saturated["warnings"]])

    def test_scalar_multiply_divide_and_negative_endpoint_swap(self):
        unit = {"dimension": 1, "time_base": 10, "time_range": [2, 4]}
        product = spacetime.six_scale({"profile": "sup-v1", "side": "time", "a": unit, "scalar": 3}, "multiply")
        self.assertEqual(30, product["six_elements"]["time_base"])
        self.assertEqual([6, 12], product["six_elements"]["time_range"])
        quotient = spacetime.six_scale({"profile": "sup-v1", "side": "time", "a": unit, "scalar": 4}, "divide")
        self.assertEqual("2.5", quotient["six_elements"]["time_base"])
        self.assertEqual(["0.5", 1], quotient["six_elements"]["time_range"])
        negative = spacetime.six_scale({"profile": "sup-v1", "side": "time", "a": unit, "scalar": -1}, "multiply")
        self.assertEqual([-4, -2], negative["six_elements"]["time_range"])

    def test_division_uses_28_significant_digits_half_even(self):
        result = spacetime.six_scale({
            "profile": "sup-v1",
            "side": "time",
            "a": {"dimension": 1, "time_base": 1},
            "scalar": 3,
        }, "divide")
        self.assertEqual("0." + "3" * 28, result["six_elements"]["time_base"])
        self.assertEqual(28, result["precision"])
        self.assertEqual("half_even", result["rounding"])

    def test_division_by_zero_and_non_scalar_are_rejected(self):
        unit = {"dimension": 1, "time_base": 10}
        with self.assertRaises(StableError) as caught:
            spacetime.six_scale({"profile": "sup-v1", "side": "time", "a": unit, "scalar": 0}, "divide")
        self.assertEqual("NUMBER_INVALID", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            spacetime.six_scale({"profile": "sup-v1", "side": "time", "a": unit, "scalar": [1, 2]}, "multiply")
        self.assertEqual("SPEC_REQUIRED", caught.exception.code)


class ExpandShrinkTests(unittest.TestCase):
    """Space-axis expand/shrink with the documented cell limits."""

    def test_expand_maps_coordinates_and_leaves_new_cells_missing(self):
        result = spacetime.execute_operation("expand", {
            "profile": "sup-v1",
            "space": {"dimension": 2, "shape": [3, 2], "cells": [[0, 0], [2, 1]]},
            "axis": "X",
            "k": 2,
        })
        self.assertEqual([6, 2], result["new_shape"])
        self.assertEqual([[0, 0], [4, 1]], [item["coordinate"] for item in result["kept_cells"]])
        self.assertEqual(6, result["old_cell_count"])
        self.assertEqual(12, result["new_cell_count"])
        self.assertEqual(10, result["missing_cell_count"])
        self.assertEqual(2, result["factor"])

    def test_repeated_expand_uses_the_compound_factor(self):
        result = spacetime.execute_operation("↑↑", {
            "profile": "sup-v1",
            "space": {"dimension": 1, "shape": [3], "cells": [2]},
            "axis": 0,
            "k": 2,
            "n": 3,
        })
        self.assertEqual([24], result["new_shape"])
        self.assertEqual(8, result["factor"])
        self.assertEqual([[16]], [item["coordinate"] for item in result["kept_cells"]])

    def test_shrink_keeps_indices_and_reports_dropped_cells(self):
        result = spacetime.execute_operation("shrink", {
            "profile": "sup-v1",
            "space": {"dimension": 1, "shape": [8], "cells": [1, 5]},
            "axis": 0,
            "k": 2,
        })
        self.assertEqual([4], result["new_shape"])
        self.assertEqual([[1]], [item["coordinate"] for item in result["kept_cells"]])
        self.assertEqual(4, result["dropped_cells"])
        self.assertEqual(1, result["dropped_occupied_cells"])

    def test_expand_and_shrink_report_lossy_parameters_and_version(self):
        expanded = spacetime.execute_operation("↑", {
            "profile": "sup-v1",
            "space": {"dimension": 1, "shape": [4]},
            "axis": 0,
            "k": 2,
        })
        self.assertFalse(expanded["lossy"])
        self.assertEqual("↑", expanded["operator"])
        self.assertEqual({"k": 2, "n": 1, "axis_index": 0}, expanded["parameters"])
        self.assertEqual("sup-v1", expanded["version"])
        shrunk = spacetime.execute_operation("↓", {
            "profile": "sup-v1",
            "space": {"dimension": 1, "shape": [8]},
            "axis": 0,
            "k": 2,
        })
        self.assertTrue(shrunk["lossy"])
        self.assertEqual(4, shrunk["dropped_cells"])
        self.assertEqual("↓", shrunk["operator"])

    def test_published_expand_then_shrink_round_trip_is_lossy(self):
        expanded = spacetime.execute_operation("↑", {
            "profile": "sup-v1",
            "space": {"dimension": 1, "shape": [4]},
            "axis": 0,
            "k": 2,
        })
        self.assertEqual([8], expanded["new_shape"])
        shrunk = spacetime.execute_operation("↓", {
            "profile": "sup-v1",
            "space": {"dimension": 1, "shape": expanded["new_shape"]},
            "axis": 0,
            "k": 2,
        })
        self.assertEqual([4], shrunk["new_shape"])
        self.assertTrue(shrunk["lossy"])

    def test_repeated_shrink_floors_each_step(self):
        result = spacetime.execute_operation("↓↓", {
            "profile": "sup-v1",
            "space": {"dimension": 1, "shape": [16]},
            "axis": 0,
            "k": 2,
            "n": 2,
        })
        self.assertEqual([4], result["new_shape"])
        self.assertEqual(12, result["dropped_cells"])

    def test_expanded_shape_above_max_cells_is_rejected_without_partial_result(self):
        payload = {
            "profile": "sup-v1",
            "space": {"dimension": 2, "shape": [1024, 1024]},
            "axis": 0,
            "k": 2,
        }
        with self.assertRaises(StableError) as caught:
            spacetime.execute_operation("expand", payload)
        self.assertEqual("SPACETIME_OVERFLOW", caught.exception.code)
        self.assertEqual("1048576", caught.exception.details["max_cells"])

    def test_k_n_and_axis_validation(self):
        base = {"profile": "sup-v1", "space": {"dimension": 1, "shape": [4]}, "axis": 0}
        with self.assertRaises(StableError) as caught:
            spacetime.execute_operation("expand", {**base, "k": 1})
        self.assertEqual("NUMBER_OUT_OF_RANGE", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            spacetime.execute_operation("↑↑", {**base, "k": 2, "n": 0})
        self.assertEqual("NUMBER_OUT_OF_RANGE", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            spacetime.execute_operation("expand", {**base, "k": 2, "n": 2})
        self.assertEqual("POLICY_INVALID", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            spacetime.execute_operation("expand", {**base, "k": 2, "axis": 1})
        self.assertEqual("DIMENSION_MISMATCH", caught.exception.code)

    def test_out_of_shape_cell_and_unknown_profile(self):
        with self.assertRaises(StableError) as caught:
            spacetime.execute_operation("expand", {
                "profile": "sup-v1",
                "space": {"dimension": 1, "shape": [3], "cells": [3]},
                "axis": 0,
                "k": 2,
            })
        self.assertEqual("COORDINATE_OUT_OF_BOUNDS", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            spacetime.execute_operation("expand", {
                "profile": "sup-v2",
                "space": {"dimension": 1, "shape": [3]},
                "axis": 0,
                "k": 2,
            })
        self.assertEqual("POLICY_INVALID", caught.exception.code)


class LayerIntersectionTests(unittest.TestCase):
    """SUP-40-06 layered 1-3D discrete intersection and stop policies."""

    def assert_code(self, code, function, payload):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            function(payload)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    @staticmethod
    def layer(index, dimension, shape, cells, layer_id=None):
        """Build one explicit discrete layer."""
        return {
            "layer_index": index,
            "layer_id": layer_id or f"L{index}",
            "dimension": dimension,
            "shape": list(shape),
            "cells": list(cells),
        }

    def test_two_dimensional_published_example(self):
        result = spacetime.intersect_layers({
            "a_layers": [self.layer(0, 2, [2, 2], [[0, 0], [1, 1]])],
            "b_layers": [self.layer(0, 2, [2, 2], [[1, 1]])],
        })
        layer = result["layers"][0]
        self.assertEqual([[1, 1]], layer["intersection"])
        self.assertEqual([[0, 0]], layer["source_only"])
        self.assertEqual([], layer["target_only"])
        self.assertEqual("defined_1d_to_3d_discrete_layer_intersection_sup_v1", result["formula_status"])

    def test_three_dimensional_layer_is_supported(self):
        result = spacetime.intersect_layers({
            "a_layers": [self.layer(0, 3, [2, 2, 2], [
                {"coordinates": [0, 0, 0], "value": "a"},
                {"coordinates": [1, 1, 1], "value": "b"},
            ])],
            "b_layers": [self.layer(0, 3, [2, 2, 2], [
                {"coordinates": [1, 1, 1], "value": "c"},
            ])],
        })
        layer = result["layers"][0]
        self.assertEqual([[1, 1, 1]], layer["intersection"])
        self.assertEqual("b", layer["intersection_cells"][0]["source_value"])
        self.assertEqual("c", layer["intersection_cells"][0]["target_value"])

    def test_more_than_three_dimensions_require_spec(self):
        self.assert_code("SPEC_REQUIRED", spacetime.intersect_layers, {
            "a_layers": [self.layer(0, 4, [2, 2, 2, 2], [[0, 0, 0, 0]])],
            "b_layers": [self.layer(0, 4, [2, 2, 2, 2], [[0, 0, 0, 0]])],
        })

    def test_dimension_and_shape_mismatch_are_distinct(self):
        self.assert_code("DIMENSION_MISMATCH", spacetime.intersect_layers, {
            "a_layers": [self.layer(0, 1, [2], [0])],
            "b_layers": [self.layer(0, 2, [2, 2], [[0, 0]])],
        })
        self.assert_code("SHAPE_INCOMPATIBLE", spacetime.intersect_layers, {
            "a_layers": [self.layer(0, 2, [2, 2], [[0, 0]])],
            "b_layers": [self.layer(0, 2, [3, 3], [[0, 0]])],
        })

    def test_grid_and_coordinate_errors_are_stable(self):
        self.assert_code("GRID_REQUIRED", spacetime.intersect_layers, {
            "a_layers": [{"layer_index": 0, "dimension": 2, "shape": [2, 2]}],
            "b_layers": [self.layer(0, 2, [2, 2], [[0, 0]])],
        })
        self.assert_code("GRID_INTERVAL_INVALID", spacetime.intersect_layers, {
            "a_layers": [self.layer(0, 2, [2, 2], [[2, 0]])],
            "b_layers": [self.layer(0, 2, [2, 2], [[0, 0]])],
        })
        self.assert_code("GRID_INTERVAL_INVALID", spacetime.intersect_layers, {
            "a_layers": [self.layer(1, 2, [2, 2], [[0, 0]])],
            "b_layers": [self.layer(1, 2, [2, 2], [[0, 0]])],
        })

    def test_continuous_geometry_requires_spec(self):
        layer = self.layer(0, 2, [2, 2], [[0, 0]])
        layer["geometry"] = {"type": "curve"}
        self.assert_code("SPEC_REQUIRED", spacetime.intersect_layers, {
            "a_layers": [layer],
            "b_layers": [self.layer(0, 2, [2, 2], [[0, 0]])],
        })

    def test_start_layer_out_of_range(self):
        self.assert_code("TARGET_NOT_FOUND", spacetime.intersect_layers, {
            "a_layers": [self.layer(0, 1, [2], [0])],
            "b_layers": [self.layer(0, 1, [2], [0])],
            "start_layer": 3,
        })

    def test_stop_on_hit_and_miss_policies(self):
        layers = {
            "a_layers": [
                self.layer(0, 1, [4], [0]),
                self.layer(1, 1, [4], [1]),
            ],
            "b_layers": [
                self.layer(0, 1, [4], [0]),
                self.layer(1, 1, [4], [2]),
            ],
        }
        stopped = spacetime.intersect_layers({**layers, "stop_on_hit": True})
        self.assertEqual(1, stopped["visited_layers"])
        self.assertEqual("stop_on_hit", stopped["stopped_reason"])
        continued = spacetime.intersect_layers(layers)
        self.assertEqual(2, continued["visited_layers"])
        self.assertEqual([], continued["layers"][1]["intersection"])
        self.assertEqual("innermost_layer_reached", continued["stopped_reason"])
        missed = spacetime.intersect_layers({**layers, "start_layer": 1, "stop_on_miss": True})
        self.assertEqual("stop_on_miss", missed["stopped_reason"])

    def test_max_layers_marks_incomplete_and_next_layer(self):
        layers = {
            "a_layers": [self.layer(index, 1, [8], [index]) for index in range(3)],
            "b_layers": [self.layer(index, 1, [8], [index + 4]) for index in range(3)],
        }
        result = spacetime.intersect_layers({**layers, "max_layers": 1})
        self.assertEqual(1, result["visited_layers"])
        self.assertEqual("max_layers", result["stopped_reason"])
        self.assertTrue(result["incomplete"])
        self.assertEqual(1, result["next_layer_index"])

    def test_outer_result_is_not_copied_inward(self):
        result = spacetime.intersect_layers({
            "a_layers": [self.layer(0, 1, [3], [0, 1]), self.layer(1, 1, [3], [0])],
            "b_layers": [self.layer(0, 1, [3], [1]), self.layer(1, 1, [3], [2])],
        })
        self.assertEqual([[1]], result["layers"][0]["intersection"])
        self.assertEqual([], result["layers"][1]["intersection"])
        self.assertEqual([[0]], result["layers"][1]["source_only"])
        self.assertEqual([[2]], result["layers"][1]["target_only"])

    def test_operation_dispatch(self):
        result = spacetime.execute_operation("spacetime.intersect_layers", {
            "a_layers": [self.layer(0, 1, [2], [0])],
            "b_layers": [self.layer(0, 1, [2], [0])],
        })
        self.assertEqual([[0]], result["layers"][0]["intersection"])


class PenetrationStateMachineTests(unittest.TestCase):
    """SUP-40-07 stepwise penetration, stop policies and checkpoints."""

    def assert_code(self, code, function, payload):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            function(payload)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    @staticmethod
    def layer(index, shape, cells):
        """Build one 1D discrete layer for penetration."""
        return {"layer_index": index, "dimension": 1, "shape": list(shape), "cells": list(cells)}

    def test_published_stop_on_hit_example(self):
        result = spacetime.penetrate_steps({
            "layers": [self.layer(0, [5], [0, 1])],
            "start_coordinate": [0],
            "direction": "+X",
            "step_size": 1,
            "max_steps": 10,
            "stop_on_hit": True,
        })
        self.assertEqual(1, result["visited_layers"])
        self.assertEqual(1, len(result["hits"]))
        self.assertEqual("stop_on_hit", result["stopped_reason"])
        self.assertTrue(result["max_steps_respected"])
        self.assertEqual([1], result["hits"][0]["coordinate"])

    def test_stop_on_miss(self):
        result = spacetime.penetrate_steps({
            "layers": [self.layer(0, [5], [0, 3])],
            "start_coordinate": [0],
            "direction": "+X",
            "stop_on_miss": True,
        })
        self.assertEqual([], result["hits"])
        self.assertEqual("stop_on_miss", result["stopped_reason"])

    def test_max_steps_marks_incomplete_without_repeating_steps(self):
        result = spacetime.penetrate_steps({
            "layers": [self.layer(0, [10], [0])],
            "start_coordinate": [0],
            "direction": "+X",
            "max_steps": 2,
        })
        self.assertEqual(2, result["steps_executed"])
        self.assertEqual("max_steps", result["stopped_reason"])
        self.assertTrue(result["incomplete"])
        step_numbers = [event["step_no"] for event in result["trajectory"] if event["state"] == "step"]
        self.assertEqual([1, 2], step_numbers)

    def test_layer_transition_and_state_sequence(self):
        result = spacetime.penetrate_steps({
            "layers": [self.layer(0, [3], [0]), self.layer(1, [3], [0])],
            "start_coordinate": [0],
            "direction": "+X",
            "max_steps": 20,
        })
        self.assertEqual(2, result["visited_layers"])
        states = [event["state"] for event in result["trajectory"]]
        self.assertEqual("enter_layer", states[0])
        self.assertIn("step", states)
        self.assertIn("check_stop", states)
        self.assertIn("next_layer", states)
        self.assertEqual("innermost_layer_reached", result["stopped_reason"])

    def test_checkpoint_resume_continues_after_executed_steps(self):
        layers = [self.layer(0, [10], [0, 3])]
        first = spacetime.penetrate_steps({
            "layers": layers, "start_coordinate": [0], "direction": "+X",
            "max_steps": 1, "trajectory_id": "pen-test",
        })
        checkpoint = first["checkpoint"]
        self.assertEqual(1, checkpoint["seq"])
        self.assertEqual([1], checkpoint["coordinate"])
        resumed = spacetime.penetrate_steps({
            "layers": layers, "direction": "+X", "max_steps": 10,
            "stop_on_hit": True, "checkpoint": checkpoint,
        })
        self.assertTrue(resumed["resumed"])
        self.assertEqual("stop_on_hit", resumed["stopped_reason"])
        self.assertEqual([3], resumed["hits"][0]["coordinate"])
        self.assertEqual(3, resumed["checkpoint"]["seq"])
        step_numbers = [event["step_no"] for event in resumed["trajectory"] if event["state"] == "step"]
        self.assertEqual([2, 3], step_numbers)

    def test_empty_layers_and_unknown_direction(self):
        empty = spacetime.penetrate_steps({"layers": [], "allow_empty": True})
        self.assertEqual("empty_layers", empty["stopped_reason"])
        self.assert_code("LAYERS_EMPTY", spacetime.penetrate_steps, {"layers": []})
        self.assert_code("DIRECTION_UNKNOWN", spacetime.penetrate_steps, {
            "layers": [self.layer(0, [3], [0])], "start_coordinate": [0], "direction": "sideways",
        })

    def test_more_than_three_dimensions_require_spec(self):
        self.assert_code("SPEC_REQUIRED", spacetime.penetrate_steps, {
            "layers": [{"layer_index": 0, "dimension": 4, "shape": [2, 2, 2, 2], "cells": [[0, 0, 0, 0]]}],
            "start_coordinate": [0, 0, 0, 0], "direction": "+X",
        })

    def test_checkpoint_errors(self):
        self.assert_code("CHECKPOINT_NOT_FOUND", spacetime.penetrate_steps, {
            "layers": [self.layer(0, [3], [0])], "checkpoint": "cp-1",
        })
        self.assert_code("CHECKPOINT_CORRUPT", spacetime.penetrate_steps, {
            "layers": [self.layer(0, [3], [0])], "checkpoint": {"trajectory_id": "x"},
        })

    def test_operation_dispatch(self):
        result = spacetime.execute_operation("spacetime.penetrate_steps", {
            "layers": [self.layer(0, [3], [0, 1])],
            "start_coordinate": [0], "direction": "+X", "stop_on_hit": True,
        })
        self.assertEqual("stop_on_hit", result["stopped_reason"])


class MergeIntrusionTests(unittest.TestCase):
    """SUP-40-08 intrusion merge policies, provenance and idempotency."""

    def assert_code(self, code, function, payload):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            function(payload)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    @staticmethod
    def side(cells, source="side-source"):
        """Build one 2D merge side."""
        return {"dimension": 2, "shape": [2, 2], "cells": cells, "source": source}

    def payload(self, policy="coexist", a_cells=None, b_cells=None, **extra):
        """Build a merge payload with default conflicting cells."""
        return {
            "a": self.side(a_cells or [{"coordinates": [0, 0], "value": 1}], "A"),
            "b": self.side(b_cells or [{"coordinates": [0, 0], "value": 2}], "B"),
            "conflict_policy": policy,
            **extra,
        }

    def test_coexist_published_example(self):
        result = spacetime.merge_intrusion(self.payload())
        self.assertEqual(1, result["conflict_count"])
        self.assertEqual(1, len(result["cells"]))
        self.assertEqual("coexist", result["cells"][0]["resolution"])
        self.assertTrue(result["applied"])

    def test_equal_values_merge_once_with_both_sources(self):
        result = spacetime.merge_intrusion(self.payload(a_cells=[{"coordinates": [0, 0], "value": 5}], b_cells=[{"coordinates": [0, 0], "value": 5}]))
        self.assertEqual(0, result["conflict_count"])
        self.assertEqual("same", result["cells"][0]["resolution"])
        self.assertEqual({"a": "A", "b": "B"}, result["cells"][0]["sources"])

    def test_source_and_target_wins_discard_the_other_value(self):
        source = spacetime.merge_intrusion(self.payload("source_wins"))
        self.assertEqual(1, source["cells"][0]["value"])
        self.assertEqual("b", source["cells"][0]["discarded"]["source"])
        target = spacetime.merge_intrusion(self.payload("target_wins"))
        self.assertEqual(2, target["cells"][0]["value"])
        self.assertEqual(1, target["conflict_values_discarded"])

    def test_overlay_uses_direction_and_overwrites_conflict(self):
        result = spacetime.merge_intrusion(self.payload("overlay", direction="+X"))
        self.assertEqual("+X", result["applied_direction"])
        self.assertEqual(2, result["cells"][0]["value"])
        self.assertEqual(1, result["cells"][0]["overwritten"]["value"])

    def test_reject_does_not_write_and_returns_conflicts(self):
        result = spacetime.merge_intrusion(self.payload("reject"))
        self.assertFalse(result["applied"])
        self.assertEqual("rejected", result["status"])
        self.assertEqual([], result["cells"])
        self.assertEqual(1, len(result["conflicts"]))
        self.assertEqual(1, result["conflicts"][0]["source_value"])

    def test_invalid_policy_and_dimension_errors(self):
        self.assert_code("CONFLICT_POLICY_INVALID", spacetime.merge_intrusion, self.payload("priority"))
        mismatched = self.payload()
        mismatched["b"] = {"dimension": 1, "shape": [2], "cells": [0]}
        self.assert_code("DIMENSION_MISMATCH", spacetime.merge_intrusion, mismatched)
        incompatible = self.payload()
        incompatible["b"] = {"dimension": 2, "shape": [3, 3], "cells": [{"coordinates": [0, 0], "value": 2}]}
        self.assert_code("SHAPE_INCOMPATIBLE", spacetime.merge_intrusion, incompatible)

    def test_more_than_three_dimensions_require_spec(self):
        self.assert_code("SPEC_REQUIRED", spacetime.merge_intrusion, {
            "a": {"dimension": 4, "shape": [2, 2, 2, 2], "cells": [[0, 0, 0, 0]]},
            "b": {"dimension": 4, "shape": [2, 2, 2, 2], "cells": [[0, 0, 0, 0]]},
        })

    def test_idempotent_replay_and_conflict(self):
        payload = self.payload(operation_id="op-1")
        first = spacetime.merge_intrusion(payload)
        replay = spacetime.merge_intrusion({**payload, "prior_result": first})
        self.assertTrue(replay["duplicate"])
        self.assertFalse(replay["applied"])
        tampered = {**first, "input_hash": "0" * 64}
        self.assert_code("IDEMPOTENCY_CONFLICT", spacetime.merge_intrusion, {**payload, "prior_result": tampered})

    def test_operation_dispatch(self):
        result = spacetime.execute_operation("spacetime.merge_intrusion", self.payload("source_wins"))
        self.assertEqual("source_wins", result["conflict_policy"])


class CollisionTrajectoryViewTests(unittest.TestCase):
    """SUP-80-07 read-only collision timeline projection."""

    def assert_code(self, code, function, payload):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            function(payload)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    @staticmethod
    def step(seq, status="done", checkpoint_ref=None, coordinate=None):
        """Build one view step."""
        return {
            "seq": seq, "phase": "penetrate", "layer_index": 0,
            "a_ref": "A", "b_ref": "B", "direction": "+X",
            "coordinate": coordinate, "hits": [], "conflicts": [],
            "operations": ["penetrate"], "checkpoint_ref": checkpoint_ref,
            "status": status,
        }

    def test_published_seek_example(self):
        result = spacetime.collision_trajectory_view({
            "trajectory_id": "tr-1",
            "axis_names": ["x"],
            "steps": [self.step(1), self.step(2, checkpoint_ref="cp-1"), self.step(3)],
            "seek": 2,
        })
        self.assertEqual(2, result["seek"]["seq"])
        self.assertEqual(2, result["seek"]["steps_returned"])
        self.assertTrue(result["seek"]["replayed_from_checkpoint"])
        self.assertEqual("done", result["seek"]["step"]["status"])
        self.assertFalse(result["recomputed"])

    def test_seq_must_be_continuous(self):
        self.assert_code("TRAJECTORY_CORRUPT", spacetime.collision_trajectory_view, {
            "trajectory_id": "tr-1", "steps": [self.step(1), self.step(3)],
        })

    def test_candidate_or_waiting_never_becomes_success(self):
        self.assert_code("TRAJECTORY_CORRUPT", spacetime.collision_trajectory_view, {
            "trajectory_id": "tr-1", "steps": [self.step(1, status="candidate")],
        })

    def test_source_hash_mismatch(self):
        self.assert_code("TRAJECTORY_HASH_MISMATCH", spacetime.collision_trajectory_view, {
            "trajectory_id": "tr-1", "steps": [self.step(1)], "source_hash": "0" * 64,
        })

    def test_coordinates_require_axis_names(self):
        self.assert_code("SPEC_REQUIRED", spacetime.collision_trajectory_view, {
            "trajectory_id": "tr-1", "steps": [self.step(1, coordinate=[1])],
        })
        result = spacetime.collision_trajectory_view({
            "trajectory_id": "tr-1", "axis_names": ["x"], "steps": [self.step(1, coordinate=[1])],
        })
        self.assertEqual([1], result["steps"][0]["coordinate"])
        self.assertEqual(["x"], result["steps"][0]["axis_names"])

    def test_large_trajectory_is_chunked_with_digests(self):
        result = spacetime.collision_trajectory_view({
            "trajectory_id": "tr-1",
            "steps": [self.step(seq) for seq in range(1, 6)],
            "chunk_size": 2,
        })
        self.assertEqual(3, len(result["chunks"]))
        self.assertEqual([], result["steps"])
        self.assertTrue(result["summary"]["chunked"])
        self.assertEqual(5, result["summary"]["step_count"])
        self.assertEqual(2, result["chunks"][0]["count"])
        self.assertTrue(result["controls"]["load_chunk"])
        self.assertTrue(all(len(chunk["digest"]) == 64 for chunk in result["chunks"]))

    def test_seek_checkpoint_not_found(self):
        self.assert_code("CHECKPOINT_NOT_FOUND", spacetime.collision_trajectory_view, {
            "trajectory_id": "tr-1", "steps": [self.step(1)],
            "seek": 1, "seek_checkpoint_ref": "cp-missing",
        })

    def test_undeclared_projection_requires_spec(self):
        self.assert_code("SPEC_REQUIRED", spacetime.collision_trajectory_view, {
            "trajectory_id": "tr-1", "steps": [self.step(1)], "projection": "render3d",
        })

    def test_operation_dispatch(self):
        result = spacetime.execute_operation("spacetime.trajectory_view", {
            "trajectory_id": "tr-1", "steps": [self.step(1)],
        }, record=False)
        self.assertEqual("projected", result["status"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
