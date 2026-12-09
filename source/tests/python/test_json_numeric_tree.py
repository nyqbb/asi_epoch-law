"""Regression tests for 10-01, 10-08 and 10-12 foundation gaps.

The shared numeric vectors are intentionally language-neutral.  These tests
execute them through the Python API and public CLI dispatch; they do not claim
Zig implementation parity.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence import validation  # noqa: E402
from superintelligence.cli import dispatch, handle_request  # noqa: E402
from superintelligence.contracts import (  # noqa: E402
    StableError,
    binary_reference_to_json,
    binary_to_json,
    canonical_json,
    decimal_divide,
    decimal_to_json,
    decimal_value,
    fixed_to_json,
    numeric_from_json,
)
from superintelligence.storage import RecordStore  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402
from superintelligence.validation import (  # noqa: E402
    config_schema,
    config_wiring,
    default_config,
    diff_json,
    filter_tree,
    merge_json,
    normalize_config,
    parse_json_strict,
    tree_get,
    update_tree,
    validate,
    validate_named,
    validate_normalized_config,
)

VECTOR_PATH = REPO_ROOT / "shared" / "vectors" / "numeric-v1.json"


def nested(depth: int, value=1):
    """Build nested objects without relying on recursion in production code."""
    for _ in range(depth):
        value = {"child": value}
    return value


class NumericV1Tests(unittest.TestCase):
    """Exact parsing, versioned representations, division and shared vectors."""

    def test_noninteger_tokens_are_exact_decimal_and_large_integers_stay_exact(self):
        value = parse_json_strict(
            '{"a":0.10,"b":0.2,"c":123456789012345678901234567890,"e":1e-3}'
        )
        self.assertIsInstance(value["a"], Decimal)
        self.assertEqual(Decimal("0.10"), value["a"])
        self.assertEqual("0.30", format(value["a"] + value["b"], "f"))
        self.assertEqual('{"n":0.10}', canonical_json({"n": Decimal("0.10")}))
        self.assertEqual(123456789012345678901234567890, value["c"])
        self.assertEqual(Decimal("0.001"), value["e"])
        encoded = canonical_json(value)
        reparsed = parse_json_strict(encoded)
        self.assertEqual(value, reparsed)
        self.assertNotIn("float", {type(item).__name__ for item in reparsed.values()})
        with self.assertRaises(StableError) as caught:
            decimal_value(0.1)
        self.assertEqual("DECIMAL_INVALID", caught.exception.code)
        self.assertEqual("JSON_NUMBER_OUT_OF_RANGE", self.error_code("1e99999"))

    def error_code(self, source: str) -> str:
        with self.assertRaises(StableError) as caught:
            parse_json_strict(source)
        return caught.exception.code

    def test_decimal_fixed_and_binary_lossless_roundtrip(self):
        cases = [
            decimal_to_json(Decimal("0.10")),
            decimal_to_json(Decimal("-0.00")),
            decimal_to_json("123456789012345678901234567890.000000000000000001"),
            fixed_to_json("12.3400", 4),
            fixed_to_json(Decimal("-42"), 0),
            binary_to_json(b"\x00hello\xff"),
            binary_to_json(b""),
        ]
        for representation in cases:
            with self.subTest(kind=representation["$type"], value=representation["value"] if "value" in representation else None):
                decoded = numeric_from_json(representation)
                if representation["$type"] == "binary-v1":
                    self.assertIsInstance(decoded, bytes)
                else:
                    self.assertIsInstance(decoded, Decimal)
                self.assertEqual(representation, json.loads(canonical_json(representation)))
                self.assertEqual(representation, numeric_encode_again(representation))
        reference = binary_reference_to_json(
            "memory://blob/abc",
            sha256="0123456789abcdef" * 4,
            length=1234,
            media_type="image/png",
        )
        self.assertEqual("memory://blob/abc", numeric_from_json(reference)["uri"])

    def test_fixed_rounding_is_explicit_and_zero_division_is_stable(self):
        with self.assertRaises(StableError) as caught:
            fixed_to_json("1.239", 2)
        self.assertEqual("DECIMAL_INVALID", caught.exception.code)
        self.assertEqual("scale_rounding_required", caught.exception.details["reason"])
        rounded = fixed_to_json("1.235", 2, rounding="half_even")
        self.assertEqual("1.24", rounded["value"])
        self.assertEqual("1.22", fixed_to_json("1.225", 2, rounding="half_even")["value"])
        self.assertEqual("1.00", fixed_to_json("1", 2)["value"])
        with self.assertRaises(StableError) as caught:
            decimal_divide(1, "0.00")
        self.assertEqual("NUMBER_INVALID", caught.exception.code)
        self.assertEqual("division_by_zero", caught.exception.details["reason"])
        self.assertEqual(Decimal("0.125"), decimal_divide(1, 8))
        self.assertEqual(Decimal("0.33333333"), decimal_divide(1, 3, precision=8))
        with self.assertRaises(StableError):
            decimal_divide(1, 3, rounding="expression:eval")
        with self.assertRaises(StableError) as caught:
            fixed_to_json("1" + "0" * 40 + ".123", 2, rounding="half_even")
        self.assertIn(caught.exception.code, {"NUMBER_OUT_OF_RANGE", "DECIMAL_INVALID"})

    def test_invalid_representations_fail_closed(self):
        valid = decimal_to_json("1.0")
        invalid_values = [
            {**valid, "$version": "numeric-v0"},
            {**valid, "extra": True},
            {**valid, "value": "1e3"},
            {**valid, "value": "01.0"},
            {"$type": "fixed-v1", "$version": "numeric-v1", "value": "1.00"},
            fixed_to_json("1.00", 2) | {"scale": 1},
            binary_to_json(b"x") | {"data": "AA==", "uri": "memory://blob/a", "sha256": "0" * 64, "length": 1},
            binary_to_json(b"x") | {"data": "A"},
            {"$type": "binary-v1", "$version": "numeric-v1", "uri": "memory://blob/a", "sha256": "A" * 64, "length": 1},
            {"$type": "binary-v1", "$version": "numeric-v1", "uri": "memory://blob/a", "sha256": "0" * 64},
        ]
        for value in invalid_values:
            with self.subTest(value=value):
                with self.assertRaises(StableError):
                    numeric_from_json(value)

    def test_numeric_schema_accepts_valid_and_rejects_wrong_shape(self):
        schema = validation.numeric_value_schema()
        for representation in (
            decimal_to_json("0.10"), fixed_to_json("1.00", 2), binary_to_json(b"x"),
            binary_reference_to_json("memory://blob/a", sha256="0" * 64, length=1),
        ):
            report = validate(representation, schema)
            self.assertTrue(report.valid, report.errors)
        self.assertFalse(validate({"$type": "decimal-v1", "$version": "numeric-v1", "value": 1.5}, schema).valid)
        self.assertFalse(validate(decimal_to_json("1") | {"extra": 1}, schema).valid)
        self.assertTrue(validate(decimal_to_json("1"), validation.numeric_value_schema("decimal-v1")).valid)

    def test_shared_numeric_vectors(self):
        document = json.loads(VECTOR_PATH.read_text(encoding="utf-8"))
        self.assertEqual("numeric-v1", document["version"])
        for vector in document["vectors"]:
            with self.subTest(vector=vector["id"]):
                if vector["kind"] in {"roundtrip", "validate_only", "invalid"}:
                    if vector["kind"] == "invalid":
                        with self.assertRaises(StableError) as caught:
                            numeric_from_json(vector["value"])
                        self.assertEqual(vector["code"], caught.exception.code)
                    else:
                        decoded = numeric_from_json(vector["value"])
                        if vector["kind"] == "roundtrip":
                            self.assertEqual(vector["value"], numeric_encode_again(vector["value"]))
                        self.assertEqual(
                            vector["canonical_json"],
                            canonical_json(vector["value"]),
                        )
                        if "decimal" in vector["decode"]:
                            self.assertEqual(vector["decode"]["decimal"], format(decoded, "f"))
                        if "base64" in vector["decode"]:
                            import base64
                            self.assertEqual(vector["decode"]["base64"], base64.b64encode(decoded).decode("ascii"))
                            self.assertEqual(vector["decode"]["length"], len(decoded))
                elif vector["kind"] == "division":
                    if vector.get("code"):
                        with self.assertRaises(StableError) as caught:
                            decimal_divide(
                                vector["dividend"], vector["divisor"],
                                precision=vector["precision"], rounding=vector["rounding"],
                            )
                        self.assertEqual(vector["code"], caught.exception.code)
                        self.assertEqual(vector["reason"], caught.exception.details["reason"])
                    else:
                        result = decimal_divide(
                            vector["dividend"], vector["divisor"],
                            precision=vector["precision"], rounding=vector["rounding"],
                        )
                        self.assertEqual(vector["result"], format(result, "f"))

    def test_cli_decimal_string_is_preserved_exactly(self):
        encoded = dispatch("numeric.encode", {"value": "0.10"})
        self.assertEqual("0.10", encoded["value"])
        response = handle_request({
            "id": "decimal-cli", "command": "numeric.decode",
            "payload": {"value": encoded},
        })
        self.assertEqual("0.10", response["payload"]["decimal"])

    def test_cli_numeric_commands_and_error_envelope(self):
        encoded = dispatch("numeric.encode", {"kind": "decimal-v1", "value": "0.10"})
        self.assertEqual("0.10", encoded["value"])
        decoded = dispatch("numeric.decode", {"value": encoded})
        self.assertEqual("0.10", decoded["decimal"])
        quotient = dispatch("numeric.divide", {"dividend": 1, "divisor": 8})
        self.assertEqual("0.125", quotient["decimal"])
        response = handle_request({
            "id": "zero", "command": "numeric.divide",
            "payload": {"dividend": 1, "divisor": 0},
        })
        self.assertEqual("error", response["kind"])
        self.assertEqual("NUMBER_INVALID", response["payload"]["error"]["code"])
        self.assertEqual("division_by_zero", response["payload"]["error"]["details"]["reason"])


def numeric_encode_again(representation):
    """Re-encode a validated representation while preserving its exact form."""
    if representation["$type"] == "binary-v1":
        if "data" in representation:
            decoded = numeric_from_json(representation)
            return binary_to_json(decoded, media_type=representation.get("media_type", "application/octet-stream"))
        return binary_reference_to_json(
            representation["uri"], sha256=representation["sha256"],
            length=representation["length"], media_type=representation["media_type"],
        )
    decoded = numeric_from_json(representation)
    if representation["$type"] == "fixed-v1":
        # Input scale is validated; adding trailing zeroes is lossless.
        exponent = decoded.as_tuple().exponent
        scale = max(0, -exponent)
        return fixed_to_json(decoded, scale)
    return decimal_to_json(decoded)


class ConfigUnknownFieldsTests(unittest.TestCase):
    """All three policies and policy-specific schema acceptance agree."""

    def test_preserved_normalized_object_validates_under_matching_schema(self):
        left = {"max_steps": 25, "unknown_fields": "preserve", "custom": {"b": 2, "a": 1}}
        right = {"custom": {"a": 1, "b": 2}, "unknown_fields": "preserve", "max_steps": 25}
        first = normalize_config(left)
        second = normalize_config(right)
        self.assertEqual(first, second)
        self.assertEqual(list(first), sorted(first))
        report = validate_normalized_config(left)
        self.assertTrue(report.valid, report.errors)
        self.assertTrue(validate_named(first, "config", allow_additional=True).valid)
        self.assertEqual(0, len(validate(first, config_schema("preserve")).errors))
        # The shipped closed schema remains intentionally strict for reject.
        closed = validate_named(first, "config")
        self.assertFalse(closed.valid)
        self.assertEqual("ADDITIONAL_PROPERTY", closed[0]["code"])

    def test_reject_drop_preserve_aliases_ranges_and_input_immutability(self):
        with self.assertRaises(StableError) as caught:
            normalize_config({"typo": 1})
        self.assertEqual("FIELD_UNKNOWN", caught.exception.code)
        dropped = normalize_config({"unknown_fields": "drop", "typo": 1})
        self.assertNotIn("typo", dropped)
        self.assertTrue(validate_normalized_config({"unknown_fields": "drop", "typo": 1}).valid)
        preserved = normalize_config({"unknown_fields": "preserve", "cache_entries": 9, "z": [3, 2]})
        self.assertEqual(9, preserved["page_cache_entries"])
        self.assertEqual([3, 2], preserved["z"])
        original = copy.deepcopy(preserved)
        normalize_config(preserved)
        self.assertEqual(original, preserved)
        with self.assertRaises(StableError) as caught:
            normalize_config({"unknown_fields": "preserve", "cache_entries": 1, "page_cache_entries": 2})
        self.assertEqual("CONFIG_ALIAS_CONFLICT", caught.exception.code)
        with self.assertRaises(StableError):
            normalize_config({"unknown_fields": "preserve", "custom": {"api_key": "x"}})
        with self.assertRaises(StableError):
            normalize_config({"unknown_fields": "preserve", "max_steps": 0})
        with self.assertRaises(StableError):
            normalize_config({"retry_backoff_ms": 500, "retry_max_backoff_ms": 100})
        self.assertEqual(set(default_config()), set(normalize_config()))

    def test_preserved_extensions_are_bounded_before_recursive_walk(self):
        with self.assertRaises(StableError) as caught:
            normalize_config({"unknown_fields": "preserve", "x": nested(129)})
        self.assertEqual("JSON_DEPTH_LIMIT", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            normalize_config({"unknown_fields": "preserve", "max_json_bytes": 64, "x": "é" * 100})
        self.assertEqual("JSON_SIZE_LIMIT", caught.exception.code)

    def test_config_wiring_is_explicit_and_host_mapping_is_executable(self):
        wiring = config_wiring()
        self.assertFalse(wiring["task_engine"]["wired"])
        self.assertIn("retry_backoff_ms", wiring["remaining_unit_gap"])
        self.assertEqual("wired", wiring["fields"]["unknown_fields"]["status"])
        normalized = normalize_config({
            "max_steps": 17, "max_effects": 4, "max_supplement_rounds": 2,
            "max_external_requests": 1, "max_total_correction_rounds": 5,
            "max_recomputed_steps": 6, "max_corrections_per_problem": 2,
            "retry_max_attempts": 4, "page_cache_entries": 7,
        })
        with tempfile.TemporaryDirectory() as root:
            store = RecordStore(root, config=normalized)
            self.assertEqual(7, store.cache.capacity)
            engine = TaskEngine(root)
            budget = {
                "max_steps": normalized["max_steps"],
                "max_effects": normalized["max_effects"],
                "max_supplements": normalized["max_supplement_rounds"],
                "max_external_effects": normalized["max_external_requests"],
                "max_total_corrections": normalized["max_total_correction_rounds"],
                "max_recomputed_steps": normalized["max_recomputed_steps"],
                "max_corrections_per_problem": normalized["max_corrections_per_problem"],
            }
            task = engine.submit_task({
                "task_id": "task-config-map", "capability": "external.ai.request",
                "input": {}, "auto_execute": False, "budget": budget,
            })
            self.assertEqual(17, task["budget"]["max_steps"])
            self.assertEqual(2, task["budget"]["max_supplements"])
            self.assertEqual(1, task["budget"]["max_external_effects"])
        mapped_retry = {"max_attempts": normalized["retry_max_attempts"]}
        self.assertEqual({"max_attempts": 4}, mapped_retry)

    def test_cli_schema_and_wiring(self):
        schema = dispatch("config.schema", {"unknown_fields": "preserve"})
        self.assertIs(True, schema["additionalProperties"])
        report = dispatch("config.validate_normalized", {"config": {"unknown_fields": "preserve", "x": 1}})
        self.assertTrue(report["valid"])
        self.assertFalse(dispatch("config.wiring", {})["task_engine"]["wired"])


class BoundedTreeTests(unittest.TestCase):
    """Every public tree entrypoint checks new subtrees and preserves inputs."""

    def setUp(self):
        self.root = {"null": None, "object": {"value": 1}, "array": [10], "scalar": 1}

    def test_pointer_statuses_and_empty_key(self):
        cases = {
            "/null": "null", "/missing": "missing", "/object/missing": "missing",
            "/array/2": "path_out_of_bounds", "/array/x": "path_type_error",
            "/scalar/child": "path_type_error", "relative": "pointer_invalid",
            "/object~2value": "pointer_invalid",
        }
        for pointer, status in cases.items():
            with self.subTest(pointer=pointer):
                self.assertEqual(status, tree_get(self.root, pointer)["status"])
        self.assertEqual("value", tree_get({"": 7}, "/")["status"])
        self.assertEqual(7, tree_get({"": 7}, "/")["value"])
        self.assertEqual("value", tree_get(self.root, "")["status"])

    def test_merge_diff_filter_update_are_immutable(self):
        base = {"a": {"x": 1, "keep": [1]}, "null": "old", "array": [1]}
        patch = {"a": {"y": 2}, "null": None, "array": [2], "new": {"z": 3}}
        base_before = copy.deepcopy(base)
        patch_before = copy.deepcopy(patch)
        merged = merge_json(base, patch)
        self.assertEqual({"x": 1, "keep": [1], "y": 2}, merged["a"])
        self.assertIsNone(merged["null"])
        self.assertEqual([2], merged["array"])
        merged["a"]["x"] = 99
        self.assertEqual(1, base["a"]["x"])
        self.assertEqual(base_before, base)
        self.assertEqual(patch_before, patch)
        differences = diff_json(base, {**base, "a": {**base["a"], "x": 2}})
        self.assertEqual("/a/x", differences[0]["path"])
        filtered = filter_tree(base, ["/a/x", "/null", "/missing", "/array/0"])
        self.assertEqual(["value", "value", "missing", "value"], [item["status"] for item in filtered])
        records = filter_tree([
            {"kind": "a", "v": 1}, {"kind": "b", "v": 2}, {"kind": "a", "v": 3},
        ], where={"field": "kind", "equals": "a"})
        self.assertEqual(["/0", "/2"], [item["pointer"] for item in records])
        updated = update_tree(base, "/a/y", 4, create_missing=True)
        self.assertEqual(4, updated["a"]["y"])
        self.assertNotIn("y", base["a"])
        replaced = update_tree(base, "/null", None)
        self.assertIsNone(replaced["null"])
        with self.assertRaises(StableError) as caught:
            update_tree(base, "/missing", 1)
        self.assertEqual("POINTER_NOT_FOUND", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            update_tree(base, "/array/9", 1)
        self.assertEqual("POINTER_NOT_FOUND", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            update_tree(base, "/scalar/child", 1, create_missing=True) if "scalar" in base else update_tree(base, "/null/child", 1, create_missing=True)
        self.assertEqual("POINTER_TYPE_ERROR", caught.exception.code)

    def test_depth_node_and_byte_limits_cover_new_subtrees_all_entrypoints(self):
        deep = nested(129)
        operations = [
            lambda: merge_json({}, {"new": deep}),
            lambda: diff_json({}, {"new": deep}),
            lambda: filter_tree({"new": deep}, ["/new"]),
            lambda: update_tree({}, "/new", deep, create_missing=True),
            lambda: tree_get({"new": deep}, "/new"),
        ]
        for operation in operations:
            with self.assertRaises(StableError) as caught:
                operation()
            self.assertIn(caught.exception.code, {"JSON_DEPTH_LIMIT", "LIMIT_EXCEEDED", "JSON_SIZE_LIMIT"})
        with self.assertRaises(StableError) as caught:
            merge_json({"a": 1}, {"a": {"b": 2}}, max_depth=1)
        self.assertEqual("JSON_DEPTH_LIMIT", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            merge_json({}, {"new": {"x": "héllo"}}, max_bytes=8)
        self.assertEqual("JSON_SIZE_LIMIT", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            diff_json({}, {"new": {"x": 1}}, max_nodes=2)
        self.assertEqual("LIMIT_EXCEEDED", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            update_tree({}, "/new", {"x": 1}, create_missing=True, max_nodes=1)
        self.assertEqual("LIMIT_EXCEEDED", caught.exception.code)

    def test_no_expression_evaluation_in_filter(self):
        with self.assertRaises(StableError):
            filter_tree([{"x": 1}], where={"expression": "__import__('os').system('true')"})
        source = (REPO_ROOT / "python" / "superintelligence" / "validation.py").read_text(encoding="utf-8")
        self.assertNotIn("eval(", source)
        self.assertNotIn("exec(", source)

    def test_cli_tree_commands(self):
        merged = dispatch("tree.merge", {"base": {"a": 1}, "patch": {"b": 2}})
        self.assertEqual({"a": 1, "b": 2}, merged)
        status = dispatch("tree.get", {"root": self.root, "pointer": "/null"})
        self.assertEqual("null", status["status"])
        differences = dispatch("tree.diff", {"expected": {"a": 1}, "actual": {"a": 2}})
        self.assertEqual("/a", differences[0]["path"])
        filtered = dispatch("tree.filter", {"root": {"a": 1}, "pointers": ["/a"]})
        self.assertEqual(1, filtered[0]["value"])
        updated = dispatch("tree.update", {"root": {}, "pointer": "/a", "new_value": 1, "create_missing": True})
        self.assertEqual({"a": 1}, updated)


if __name__ == "__main__":
    unittest.main()
