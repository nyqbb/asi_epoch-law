"""P0 tests for strict JSON, subset Schema validation and configuration."""
from __future__ import annotations

import ast
import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError, envelope, error_result, pointer_resolve  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402
from superintelligence.validation import (  # noqa: E402
    CONFIG_SPECS,
    ERROR_CATALOG_PATH,
    SCHEMA_DIR,
    apply_error_classification,
    canonical_config_json,
    classify_error,
    default_config,
    is_valid,
    load_error_catalog,
    load_schema,
    normalize_config,
    parse_json_strict,
    pointer_join,
    validate,
    validate_named,
    validate_or_raise,
)


class StrictJsonTests(unittest.TestCase):
    """Duplicate keys, exact integers, limits and JSON Pointer locations."""

    def test_duplicate_nested_key_has_escaped_pointer(self):
        text = '{"a/b":{"~key":1,"~key":2}}'
        with self.assertRaises(StableError) as caught:
            parse_json_strict(text)
        self.assertEqual("JSON_DUPLICATE_KEY", caught.exception.code)
        self.assertEqual("/a~1b/~0key", caught.exception.path)

    def test_duplicate_selection_is_sorted_not_dependent_on_hook_order(self):
        text = '{"z":1,"z":2,"a":1,"a":2}'
        with self.assertRaises(StableError) as caught:
            parse_json_strict(text)
        self.assertEqual("/a", caught.exception.path)

    def test_large_integer_is_exact_and_digit_limit_is_distinct(self):
        value = parse_json_strict('{"n":123456789012345678901234567890}')
        self.assertEqual(123456789012345678901234567890, value["n"])
        self.assertGreater(value["n"], 2**53 - 1)
        with self.assertRaises(StableError) as caught:
            parse_json_strict('1234567890', max_integer_digits=5)
        self.assertEqual("JSON_INTEGER_LIMIT", caught.exception.code)
        huge = parse_json_strict("9" * 5000, max_integer_digits=5000)
        self.assertEqual(10**5000, huge + 1)

    def test_invalid_nonfinite_size_and_depth_have_stable_codes(self):
        for text, code in [
            ('{"a":}', "JSON_INVALID"),
            ("NaN", "JSON_NON_FINITE"),
            ("Infinity", "JSON_NON_FINITE"),
            ("1e9999", "JSON_NUMBER_OUT_OF_RANGE"),
        ]:
            with self.subTest(text=text):
                with self.assertRaises(StableError) as caught:
                    parse_json_strict(text)
                self.assertEqual(code, caught.exception.code)
        with self.assertRaises(StableError) as caught:
            parse_json_strict('"é"', max_bytes=2)
        self.assertEqual("JSON_SIZE_LIMIT", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            parse_json_strict("[[1]]", max_depth=1)
        self.assertEqual("JSON_DEPTH_LIMIT", caught.exception.code)
        self.assertEqual("/0", caught.exception.path)

    def test_invalid_surrogate_and_wrong_source_type(self):
        with self.assertRaises(StableError) as caught:
            parse_json_strict("\ud800")
        self.assertEqual("JSON_INVALID", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            parse_json_strict(b"{}")
        self.assertEqual("JSON_INVALID", caught.exception.code)

    def test_pointer_join_rfc6901_and_array_indexes(self):
        self.assertEqual("/", pointer_join("", ""))
        self.assertEqual("/a~1b/~0x/12", pointer_join(pointer_join("/a~1b", "~x"), 12))
        self.assertEqual("/items/0", pointer_join("/items", 0))
        value = {"a/b": {"~key": [10]}, "items": [1]}
        self.assertEqual(10, pointer_resolve(value, "/a~1b/~0key/0"))
        with self.assertRaises(StableError) as caught:
            pointer_resolve(value, "/items/3")
        self.assertEqual("POINTER_NOT_FOUND", caught.exception.code)
        self.assertEqual("/items/3", caught.exception.path)
        with self.assertRaises(StableError) as caught:
            pointer_resolve(value, "items/0")
        self.assertEqual("POINTER_INVALID", caught.exception.code)


class SchemaSubsetTests(unittest.TestCase):
    """Every advertised keyword and deterministic issue behavior."""

    def test_type_required_properties_and_unknown_field_pointer(self):
        schema = {
            "type": "object",
            "required": ["text", "nested"],
            "properties": {
                "text": {"type": "string", "minLength": 2, "maxLength": 4},
                "nested": {
                    "type": "object",
                    "properties": {"value": {"type": "integer", "minimum": 1, "maximum": 3}},
                    "additionalProperties": False,
                },
            },
            "additionalProperties": False,
        }
        report = validate({"text": "x", "nested": {"value": 9, "extra": True}, "unknown": 1}, schema)
        pairs = [(item["code"], item["path"]) for item in report.errors]
        self.assertEqual([
            ("ADDITIONAL_PROPERTY", "/nested/extra"),
            ("MAXIMUM", "/nested/value"),
            ("MIN_LENGTH", "/text"),
            ("ADDITIONAL_PROPERTY", "/unknown"),
        ], pairs)
        self.assertFalse(report.valid)
        self.assertEqual(4, report["error_count"])
        self.assertEqual(report.as_dict()["errors"], report.errors)

        missing = validate({}, schema)
        self.assertEqual([
            ("REQUIRED_MISSING", "/nested"),
            ("REQUIRED_MISSING", "/text"),
        ], [(e["code"], e["path"]) for e in missing.errors])
        validate_or_raise({"text": "okay", "nested": {"value": 2}}, schema)
        with self.assertRaises(StableError) as caught:
            validate_or_raise({"text": "x", "nested": {"value": 2}}, schema)
        self.assertEqual("MIN_LENGTH", caught.exception.code)
        self.assertEqual("/text", caught.exception.path)

    def test_json_types_keep_bool_separate_from_integer(self):
        schema = {"type": "object", "properties": {
            "i": {"type": "integer"},
            "n": {"type": "number"},
            "b": {"type": "boolean"},
        }, "additionalProperties": False}
        self.assertTrue(is_valid({"i": 2**80, "n": 1.5, "b": False}, schema))
        for value, path in [
            ({"i": True, "n": 1, "b": True}, "/i"),
            ({"i": 1.0, "n": 1, "b": True}, "/i"),
            ({"i": 1, "n": "1", "b": True}, "/n"),
            ({"i": 1, "n": 1, "b": 0}, "/b"),
        ]:
            report = validate(value, schema)
            self.assertEqual("TYPE_MISMATCH", report[0]["code"], value)
            self.assertEqual(path, report[0]["path"], value)

    def test_enum_const_and_boolean_integer_equality(self):
        schema = {"type": "object", "properties": {
            "kind": {"const": "task"},
            "mode": {"enum": ["off", "on"]},
            "choice": {"enum": [1, True, None]},
        }, "additionalProperties": False}
        self.assertTrue(is_valid({"kind": "task", "mode": "off", "choice": 1}, schema))
        self.assertTrue(is_valid({"kind": "task", "mode": "on", "choice": True}, schema))
        self.assertFalse(is_valid({"kind": "task", "mode": "on", "choice": 0}, schema))
        self.assertEqual("CONST_MISMATCH", validate({"kind": "other"}, schema)[0]["code"])

    def test_items_and_array_bounds(self):
        schema = {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 3}
        self.assertTrue(is_valid([1, 2], schema))
        self.assertEqual("MIN_ITEMS", validate([1], schema)[0]["code"])
        self.assertEqual("MAX_ITEMS", validate([1, 2, 3, 4], schema)[0]["code"])
        report = validate([1, "x", False], schema)
        self.assertEqual(["TYPE_MISMATCH", "TYPE_MISMATCH"], [e["code"] for e in report.errors])
        self.assertEqual(["/1", "/2"], [e["path"] for e in report.errors])

    def test_additional_properties_schema(self):
        schema = {"type": "object", "properties": {"known": {"type": "integer"}}, "additionalProperties": {"type": "string"}}
        self.assertTrue(is_valid({"known": 1, "x": "a", "y": "b"}, schema))
        report = validate({"x": 2}, schema)
        self.assertEqual("TYPE_MISMATCH", report[0]["code"])
        self.assertEqual("/x", report[0]["path"])

    def test_one_of_any_of_branch_counts(self):
        schema = {"oneOf": [{"type": "string"}, {"type": "integer"}]}
        self.assertTrue(is_valid("x", schema))
        self.assertEqual("ONE_OF_MISMATCH", validate(True, schema)[0]["code"])
        overlapping = {"oneOf": [{"type": "number"}, {"type": "integer"}]}
        self.assertEqual("ONE_OF_MISMATCH", validate(1, overlapping)[0]["code"])
        any_schema = {"anyOf": [{"type": "string"}, {"const": 1}]}
        self.assertTrue(is_valid(1, any_schema))
        self.assertEqual("ANY_OF_MISMATCH", validate(False, any_schema)[0]["code"])

    def test_error_cap_and_schema_path_are_stable(self):
        schema = {"type": "object", "additionalProperties": False, "properties": {}}
        report = validate({"z": 1, "a": 2, "m": 3}, schema, max_errors=2)
        self.assertEqual(2, len(report.errors))
        self.assertEqual(["/a", "/m"], [e["path"] for e in report.errors])
        self.assertEqual("#/additionalProperties", report[0]["schema_path"])
        self.assertTrue(all(set(e) >= {"code", "path", "message", "schema_path"} for e in report.errors))

    def test_unsupported_ref_is_not_silently_ignored_or_fetched(self):
        report = validate({"x": 1}, {"$ref": "https://example.invalid/schema.json"})
        self.assertEqual("SCHEMA_KEYWORD_UNSUPPORTED", report[0]["code"])
        self.assertEqual("#/$ref", report[0]["schema_path"])
        self.assertFalse(is_valid({}, {"pattern": ".*"}))

    def test_max_depth(self):
        schema = {"type": "object", "properties": {"child": {"type": "object", "properties": {"child": {}}}}}
        report = validate({"child": {"child": {}}}, schema, max_depth=1)
        self.assertTrue(any(e["code"] == "JSON_DEPTH_LIMIT" for e in report.errors))

    def test_invalid_schema_constraints_and_nonfinite_instance(self):
        report = validate("x", {"minLength": -1, "maxItems": True, "minimum": float("nan")})
        codes = [e["code"] for e in report.errors]
        self.assertEqual(3, codes.count("SCHEMA_INVALID"), report.errors)
        nonfinite = validate(float("inf"), {})
        self.assertEqual("JSON_NON_FINITE", nonfinite[0]["code"])
        huge_bound = 10**5000
        self.assertTrue(is_valid(huge_bound, {"minimum": huge_bound, "maximum": huge_bound}))
        with self.assertRaises(StableError) as caught:
            validate({}, {}, max_errors=0)
        self.assertEqual("VALIDATION_LIMIT_INVALID", caught.exception.code)


class ConfigTests(unittest.TestCase):
    """Defaults, ranges, aliases, unknown policy, determinism and no environment."""

    def test_defaults_are_complete_and_fresh(self):
        first = default_config()
        second = default_config()
        first["max_steps"] = 1
        self.assertNotEqual(first["max_steps"], second["max_steps"])
        self.assertEqual(set(CONFIG_SPECS), set(first))
        self.assertEqual(100, second["max_steps"])
        self.assertEqual(128, first["page_cache_entries"])
        self.assertEqual("check_only", first["organize_mode"])

    def test_partial_config_and_range_type_validation(self):
        normalized = normalize_config({"max_steps": 25, "storage_root": "/state"})
        self.assertEqual(25, normalized["max_steps"])
        self.assertEqual(3, normalized["max_supplement_rounds"])
        self.assertEqual("/state", normalized["storage_root"])
        for key, value, code in [
            ("max_steps", 0, "MINIMUM"),
            ("max_steps", 1.5, "TYPE_MISMATCH"),
            ("max_steps", True, "TYPE_MISMATCH"),
            ("page_cache_entries", -1, "MINIMUM"),
            ("organize_mode", "sometimes", "ENUM_MISMATCH"),
            ("storage_root", "", "MIN_LENGTH"),
        ]:
            with self.subTest(key=key, value=value):
                with self.assertRaises(StableError) as caught:
                    normalize_config({key: value})
                self.assertEqual(code, caught.exception.code)
                self.assertEqual(f"/{key}", caught.exception.path)

    def test_unknown_field_reject_drop_preserve(self):
        with self.assertRaises(StableError) as caught:
            normalize_config({"typo": 1})
        self.assertEqual("FIELD_UNKNOWN", caught.exception.code)
        self.assertEqual("/typo", caught.exception.path)
        dropped = normalize_config({"unknown_fields": "drop", "typo": 1})
        self.assertNotIn("typo", dropped)
        preserved = normalize_config({"unknown_fields": "preserve", "z": {"b": 2, "a": 1}, "a": [3, 2]})
        self.assertEqual({"a": 1, "b": 2}, preserved["z"])
        self.assertEqual([3, 2], preserved["a"])
        self.assertTrue(is_valid(normalize_config(), load_schema("config")))

    def test_aliases_and_conflict(self):
        normalized = normalize_config({"max_supplements": 7, "run_on_first_open": True, "max_total_steps": 42})
        self.assertEqual(7, normalized["max_supplement_rounds"])
        self.assertTrue(normalized["organize_run_on_first_open"])
        self.assertEqual(42, normalized["max_steps"])
        self.assertNotIn("run_on_first_open", normalized)
        with self.assertRaises(StableError) as caught:
            normalize_config({"max_supplements": 7, "max_supplement_rounds": 8})
        self.assertEqual("CONFIG_ALIAS_CONFLICT", caught.exception.code)

    def test_retry_cross_field_range(self):
        with self.assertRaises(StableError) as caught:
            normalize_config({"retry_backoff_ms": 500, "retry_max_backoff_ms": 100})
        self.assertEqual("CONFIG_RETRY_RANGE_INVALID", caught.exception.code)

    def test_same_json_same_bytes_and_input_not_mutated(self):
        left = {"max_steps": 10, "unknown_fields": "preserve", "custom": {"z": 1, "a": 2}}
        right = {"custom": {"a": 2, "z": 1}, "unknown_fields": "preserve", "max_steps": 10}
        left_before = json.dumps(left, sort_keys=True)
        first = normalize_config(left)
        second = normalize_config(right)
        self.assertEqual(first, second)
        self.assertEqual(canonical_config_json(left), canonical_config_json(right))
        self.assertEqual(left_before, json.dumps(left, sort_keys=True))
        self.assertEqual(list(first), sorted(first))
        parsed = json.loads(canonical_config_json())
        self.assertEqual(default_config(), parsed)

    def test_environment_is_not_read_and_secrets_rejected(self):
        env = {
            "SUPERINTELLIGENCE_MAX_STEPS": "1",
            "MAX_STEPS": "2",
            "API_KEY": "should-not-be-used",
        }
        with mock.patch.dict(os.environ, env, clear=True):
            normalized = normalize_config({})
        self.assertEqual(100, normalized["max_steps"])
        for key in ("api_key", "access_token", "password"):
            with self.assertRaises(StableError) as caught:
                normalize_config({"unknown_fields": "preserve", key: "secret"})
            self.assertEqual("SECRET_FIELD_FORBIDDEN", caught.exception.code)
            self.assertEqual(f"/{key}", caught.exception.path)


class ErrorCatalogTests(unittest.TestCase):
    """Existing stable codes are classified; unknown codes fail safe."""

    def test_catalog_is_valid_and_covers_existing_stable_error_calls(self):
        catalog = load_error_catalog()
        self.assertGreaterEqual(len(catalog["codes"]), 150)
        for code, entry in catalog["codes"].items():
            self.assertIn(entry["category"], catalog["categories"], code)
            self.assertIsInstance(entry["retryable"], bool, code)
            self.assertIsInstance(entry["human_required"], bool, code)
        source_root = Path(__file__).resolve().parents[2] / "python" / "superintelligence"
        found = set()
        for path in source_root.glob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "StableError" and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        found.add(first.value)
        for path in (Path(__file__).resolve().parents[2] / "python" / "superintelligence" / "validation.py",):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add" and node.args:
                    first = node.args[0]
                    if isinstance(first, ast.Constant) and isinstance(first.value, str):
                        found.add(first.value)
        # Terminal reasons and warnings are also part of the diagnostic
        # vocabulary even when not raised directly as StableError.
        code_pattern = re.compile(r"[\"']([A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+)[\"']")
        suffixes = ("_INVALID", "_FAILED", "_REQUIRED", "_NOT_FOUND", "_LIMIT", "_EXHAUSTED", "_CONFLICT", "_MISMATCH", "_UNKNOWN", "_TIMEOUT", "_CANCELLED", "_TERMINAL", "_EXISTS", "_EMPTY", "_UNSUPPORTED", "_OUT_OF_RANGE", "_OUT_OF_BOUNDS", "_OVERFLOW", "_UNDERFLOW", "_EXCEEDED", "_DENIED", "_CORRUPT", "_DEGRADED", "_MISSING", "_SATURATED", "_PARTIAL", "_AMBIGUOUS", "_GAP", "_USED", "_EXCLUDED", "_RESTRICTED")
        for path in source_root.glob("*.py"):
            for candidate in code_pattern.findall(path.read_text(encoding="utf-8")):
                if candidate.endswith(suffixes):
                    found.add(candidate)
        missing = sorted(found - set(catalog["codes"]))
        self.assertEqual([], missing, "uncatalogued stable/validation error codes")

    def test_retryable_human_waiting_and_unknown_policy(self):
        transient = classify_error("STORAGE_READ_FAILED")
        self.assertTrue(transient["known"])
        self.assertTrue(transient["retryable"])
        self.assertFalse(transient["human_required"])
        self.assertEqual("transient", transient["category"])
        missing = classify_error("KNOWLEDGE_REQUIRED")
        self.assertFalse(missing["retryable"])
        self.assertTrue(missing["waiting_required"])
        clarification = classify_error("TARGET_AMBIGUOUS")
        self.assertTrue(clarification["human_required"])
        self.assertTrue(clarification["waiting_required"])
        unknown = classify_error("FUTURE_CODE_NOT_IN_CATALOG")
        self.assertFalse(unknown["known"])
        self.assertFalse(unknown["retryable"])
        self.assertTrue(unknown["human_required"])
        self.assertEqual("unknown", unknown["category"])

    def test_unknown_code_fails_closed_even_if_catalog_policy_is_bad(self):
        broken_catalog = {
            "categories": {},
            "codes": {},
            "unknown_code_policy": {"retryable": True, "human_required": False},
        }
        with mock.patch("superintelligence.validation.load_error_catalog", return_value=broken_catalog):
            unknown = classify_error("NEW_CODE")
        self.assertFalse(unknown["retryable"])
        self.assertTrue(unknown["human_required"])

    def test_caller_cannot_make_unknown_or_permanent_code_retryable(self):
        original = {"code": "NOT_KNOWN", "message": "x", "path": "/x", "retryable": True, "missing": [], "details": {}}
        classified = apply_error_classification(original)
        self.assertFalse(classified["retryable"])
        self.assertTrue(classified["human_required"])
        self.assertTrue(original["retryable"])
        permanent = apply_error_classification({"code": "JSON_INVALID", "retryable": True})
        self.assertFalse(permanent["retryable"])
        self.assertTrue(permanent["classification"]["known"])


class ContractExamplesTests(unittest.TestCase):
    """Shared positive/negative examples and real task/error objects."""

    def test_all_shared_contract_examples(self):
        document = parse_json_strict((SCHEMA_DIR / "contract_examples.json").read_text(encoding="utf-8"))
        self.assertEqual("1.0.0", document["schema_version"])
        total_valid = total_invalid = 0
        for group in document["cases"]:
            schema_name = group["schema"]
            schema = load_schema(schema_name)
            for case in group["valid"]:
                with self.subTest(schema=schema_name, valid=case["name"]):
                    report = validate(case["value"], schema)
                    self.assertTrue(report.valid, report.errors)
                total_valid += 1
            for case in group["invalid"]:
                with self.subTest(schema=schema_name, invalid=case["name"]):
                    report = validate(case["value"], schema)
                    self.assertFalse(report.valid)
                    self.assertEqual(case["code"], report[0]["code"], report.errors)
                    self.assertEqual(case["path"], report[0]["path"], report.errors)
                total_invalid += 1
        self.assertGreaterEqual(total_valid, 8)
        self.assertGreaterEqual(total_invalid, 10)

    def test_schema_files_parse_and_use_only_supported_assertions(self):
        for path in sorted(SCHEMA_DIR.glob("*.schema.json")):
            with self.subTest(schema=path.name):
                schema = parse_json_strict(path.read_text(encoding="utf-8"))
                report = validate(schema, {"type": "object"})
                self.assertTrue(report.valid, report.errors)
                text = path.read_text(encoding="utf-8")
                self.assertNotIn('"$ref"', text)

    def test_real_stable_error_and_error_envelope_match_schema(self):
        error = StableError("FIELD_REQUIRED", "missing text", "/payload/text", details={"field": "text"})
        self.assertTrue(validate_named(error.as_dict(), "error").valid)
        response = error_result("req-1", error)
        self.assertTrue(validate_named(response, "error-envelope").valid)
        success = envelope("ping", "req-1", {"pong": True})
        self.assertTrue(validate_named(success, "envelope").valid)
        command = {"id": "req-1", "command": "ping", "payload": {}}
        self.assertTrue(validate_named(command, "command-request").valid)

    def test_real_task_and_pending_effect_match_schemas(self):
        with tempfile.TemporaryDirectory() as root:
            engine = TaskEngine(root)
            submitted = engine.submit_task({"capability": "unknown.capability", "input": {"value": 1}})
            task = engine.get_task(submitted["task_id"])
            task_report = validate_named(task, "task")
            self.assertTrue(task_report.valid, task_report.errors)
            self.assertTrue(task["pending_effects"])
            for effect in task["pending_effects"]:
                effect_report = validate_named(effect, "effect-request")
                self.assertTrue(effect_report.valid, effect_report.errors)

    def test_named_schema_missing_and_path_traversal(self):
        with self.assertRaises(StableError) as caught:
            load_schema("does-not-exist")
        self.assertEqual("SCHEMA_NOT_FOUND", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            load_schema("../task_inventory")
        self.assertEqual("SCHEMA_NAME_INVALID", caught.exception.code)


if __name__ == "__main__":
    unittest.main()
