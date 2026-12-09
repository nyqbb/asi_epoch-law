"""Runtime tests for unified command/event contracts and stream folding.

These tests exercise Python behavior only.  Catalog examples are executed as
real request envelopes; they do not prove that every host language or every
business-level command preflight implements the same semantics.
"""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence import cli, validation  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402


def error_code(response: dict) -> str:
    return response["payload"]["error"]["code"]


def error_path(response: dict) -> str:
    return response["payload"]["error"]["path"]


class CommandRequestValidationTests(unittest.TestCase):
    """Known command schemas, JSON Pointers, versions and validation modes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = json.loads(validation.COMMAND_EVENTS_PATH.read_text(encoding="utf-8"))

    def test_every_catalog_command_has_a_runtime_kind_mapping(self) -> None:
        _, kinds = validation._command_catalog_indexes()
        for command in self.catalog["commands"]:
            name = command["command"]
            self.assertIn(name, kinds, name)
            self.assertEqual("command", kinds[name]["kind_class"], name)
            self.assertEqual(name, kinds[name]["command"], name)
            self.assertIsInstance(command.get("payload_schema"), dict, name)

    def test_every_valid_command_example_passes_a_strict_request(self) -> None:
        for command in self.catalog["commands"]:
            name = command["command"]
            for case in command["examples"]["valid"]:
                with self.subTest(command=name, case=case["name"]):
                    request = {"id": "runtime-valid", "command": name, "payload": copy.deepcopy(case["value"])}
                    original = copy.deepcopy(request)
                    report = validation.validate_command_request(request, mode="strict")
                    self.assertTrue(report.valid, report.errors)
                    self.assertTrue(report.accepted)
                    self.assertTrue(report.contract_valid)
                    self.assertEqual(original, request, "validation must not mutate or apply defaults")

    def test_every_invalid_command_example_is_located_below_payload(self) -> None:
        for command in self.catalog["commands"]:
            name = command["command"]
            for case in command["examples"]["invalid"]:
                with self.subTest(command=name, case=case["name"]):
                    request = {"command": name, "payload": copy.deepcopy(case["value"])}
                    report = validation.validate_command_request(request, mode="strict")
                    self.assertFalse(report.valid)
                    expected_path = "/payload" + case["path"]
                    self.assertTrue(
                        any(issue["code"] == case["code"] and issue["path"] == expected_path for issue in report.errors),
                        (case["code"], expected_path, report.errors),
                    )

    def test_unknown_and_mismatched_kind_have_pointer_and_stable_code(self) -> None:
        unknown = validation.validate_command_request(
            {"kind": "unknown.kind", "command": "ping", "payload": {}}, mode="strict",
        )
        self.assertFalse(unknown.valid)
        self.assertEqual("COMMAND_KIND_MISMATCH", unknown.errors[0]["code"])
        self.assertEqual("/kind", unknown.errors[0]["path"])
        self.assertEqual("unknown_kind", unknown.errors[0]["details"]["reason"])

        mismatched = validation.validate_command_request(
            {"kind": "segment", "command": "text.offsets", "payload": {"text": "甲"}}, mode="strict",
        )
        self.assertFalse(mismatched.valid)
        relation = next(issue for issue in mismatched.errors if issue["path"] == "/kind")
        self.assertEqual("COMMAND_KIND_MISMATCH", relation["code"])
        self.assertEqual("segment", relation["details"]["mapped_command"])

        self.assertTrue(validation.validate_command_request(
            {"kind": "command.request", "command": "ping", "payload": {}}, mode="strict",
        ).valid)
        self.assertTrue(validation.validate_command_request(
            {"kind": "ping", "command": "ping", "payload": {}}, mode="strict",
        ).valid)

    def test_unknown_command_is_rejected_only_as_contract_failure_in_warn(self) -> None:
        request = {"command": "no.such.command", "payload": {}}
        warn = validation.validate_command_request(request)
        self.assertFalse(warn.valid, "valid describes contract conformance even in warn")
        self.assertTrue(warn.accepted, "warn is non-blocking")
        self.assertFalse(warn.contract_valid)
        self.assertEqual("COMMAND_UNKNOWN", warn.warnings[0]["code"])
        strict = validation.validate_command_request(request, mode="strict")
        self.assertFalse(strict.valid)
        self.assertEqual("/command", strict.errors[0]["path"])
        off = validation.validate_command_request(request, mode="off")
        self.assertTrue(off.valid)
        self.assertEqual([], off.warnings)

    def test_payload_pointer_escaping_and_non_object_payload(self) -> None:
        report = validation.validate_command_request(
            {"command": "ping", "payload": {"a/b~": 1}}, mode="strict",
        )
        issue = next(item for item in report.errors if item["code"] == "ADDITIONAL_PROPERTY")
        self.assertEqual("/payload/a~1b~0", issue["path"])

        non_object = validation.validate_command_request(
            {"command": "ping", "payload": None}, mode="strict",
        )
        self.assertFalse(non_object.valid)
        self.assertTrue(any(issue["path"] == "/payload" for issue in non_object.errors))

    def test_version_negotiation_defaults_without_migration(self) -> None:
        omitted = validation.negotiate_schema_version({"command": "ping"})
        self.assertEqual("1.0.0", omitted["negotiated_version"])
        self.assertTrue(omitted["defaulted"])
        self.assertFalse(omitted["migrator_available"])
        explicit = validation.negotiate_schema_version({"schema_version": "1.0.0"})
        self.assertFalse(explicit["defaulted"])
        for version in ("0.9.0", "2.0.0", None, 1):
            with self.subTest(version=version):
                with self.assertRaises(StableError) as caught:
                    validation.negotiate_schema_version({"schema_version": version})
                self.assertEqual("SCHEMA_VERSION_UNSUPPORTED", caught.exception.code)
                self.assertEqual("/schema_version", caught.exception.path)

    def test_old_version_is_rejected_even_when_schema_validation_off(self) -> None:
        for mode in ("strict", "warn", "off"):
            with self.subTest(mode=mode):
                response = cli.handle_request({
                    "schema_version": "0.9.0", "command": "ping", "payload": {},
                    "schema_validation": mode,
                })
                self.assertEqual("error", response["kind"])
                self.assertEqual("SCHEMA_VERSION_UNSUPPORTED", error_code(response))
                self.assertEqual("/schema_version", error_path(response))
        with self.assertRaises(StableError):
            validation.validate_command_request(
                {"schema_version": "0.9.0", "command": "ping", "payload": {}}, mode="off",
            )

    def test_invalid_mode_is_rejected(self) -> None:
        with self.assertRaises(StableError) as caught:
            validation.validate_command_request({"command": "ping"}, mode="lax")
        self.assertEqual("VALIDATION_LIMIT_INVALID", caught.exception.code)
        response = cli.handle_request({"command": "ping", "schema_validation": "lax"})
        self.assertEqual("VALIDATION_LIMIT_INVALID", error_code(response))

    def test_extensions_can_select_mode_and_top_level_wins(self) -> None:
        response = cli.handle_request({
            "command": "ping", "payload": {"extra": True},
            "extensions": {"schema_validation": "strict"},
        })
        self.assertEqual("error", response["kind"])
        self.assertEqual("ADDITIONAL_PROPERTY", error_code(response))

        report = validation.request_validation_mode({
            "schema_validation": "off", "extensions": {"schema_validation": "strict"},
        })
        self.assertEqual(("off", "/schema_validation"), report)


class CliValidationModeTests(unittest.TestCase):
    """CLI compatibility, warning location and fail-before-dispatch behavior."""

    def test_default_warn_preserves_success_core_and_adds_extension(self) -> None:
        request = {"id": "warn-1", "command": "ping", "payload": {"unexpected": True}}
        response = cli.handle_request(request)
        self.assertEqual("ping", response["kind"])
        self.assertEqual("warn-1", response["id"])
        self.assertTrue(response["payload"]["pong"])
        metadata = response["extensions"]["schema_validation"]
        self.assertEqual("warn", metadata["mode"])
        self.assertFalse(metadata["valid"])
        self.assertTrue(metadata["accepted"])
        self.assertEqual(1, metadata["warning_count"])
        self.assertEqual("/payload/unexpected", metadata["warnings"][0]["path"])
        self.assertNotIn("schema_validation", response["payload"])

    def test_default_warn_preserves_legacy_business_error_and_path(self) -> None:
        response = cli.handle_request({"command": "text.offsets", "payload": {}})
        self.assertEqual("TEXT_INVALID", error_code(response))
        self.assertEqual("/text", error_path(response))
        warnings = response["extensions"]["schema_validation"]["warnings"]
        self.assertTrue(any(item["path"] == "/payload/text" for item in warnings))

    def test_strict_rejects_before_dispatch(self) -> None:
        request = {
            "command": "text.offsets", "payload": {}, "schema_validation": "strict",
        }
        with mock.patch.object(cli, "dispatch") as dispatch:
            response = cli.handle_request(request)
        dispatch.assert_not_called()
        self.assertEqual("REQUIRED_MISSING", error_code(response))
        self.assertEqual("/payload/text", error_path(response))

    def test_strict_unknown_kind_command_and_payload(self) -> None:
        cases = [
            ({"kind": "unknown.kind", "command": "ping", "payload": {}}, "COMMAND_KIND_MISMATCH", "/kind"),
            ({"kind": "segment", "command": "text.offsets", "payload": {"text": "甲"}}, "COMMAND_KIND_MISMATCH", "/kind"),
            ({"command": "no.such.command", "payload": {}}, "COMMAND_UNKNOWN", "/command"),
            ({"command": "ping", "payload": {"unexpected": True}}, "ADDITIONAL_PROPERTY", "/payload/unexpected"),
        ]
        for request, code, path in cases:
            with self.subTest(code=code, path=path):
                request["schema_validation"] = "strict"
                response = cli.handle_request(request)
                self.assertEqual(code, error_code(response), response)
                self.assertEqual(path, error_path(response), response)

    def test_off_skips_schema_assertions_but_not_dispatch_or_version(self) -> None:
        missing_text = cli.handle_request({
            "command": "text.offsets", "payload": {}, "schema_validation": "off",
        })
        self.assertEqual("TEXT_INVALID", error_code(missing_text))
        self.assertEqual("off", missing_text["extensions"]["schema_validation"]["mode"])
        self.assertFalse(missing_text["extensions"]["schema_validation"]["checked"])

        unknown_kind = cli.handle_request({
            "kind": "unknown.kind", "command": "ping", "payload": {"extra": True},
            "schema_validation": "off",
        })
        self.assertEqual("ping", unknown_kind["kind"])
        self.assertTrue(unknown_kind["payload"]["pong"])

        unknown_command = cli.handle_request({
            "command": "no.such.command", "payload": {}, "schema_validation": "off",
        })
        self.assertEqual("COMMAND_UNKNOWN", error_code(unknown_command))

    def test_explicit_target_is_checked_in_every_mode(self) -> None:
        for mode in ("strict", "warn", "off"):
            with self.subTest(mode=mode):
                response = cli.handle_request({
                    "command": "ping", "target": "another-runtime", "payload": {},
                    "schema_validation": mode,
                })
                self.assertEqual("TARGET_NOT_FOUND", error_code(response))
                self.assertEqual("/target", error_path(response))
        accepted = cli.handle_request({
            "command": "ping", "target": "python", "payload": {}, "schema_validation": "strict",
        })
        self.assertEqual("ping", accepted["kind"])

    def test_argument_overrides_mode_and_conflict_is_rejected(self) -> None:
        response = cli.handle_request(
            {"command": "ping", "payload": {"x": 1}}, schema_validation="strict",
        )
        self.assertEqual("ADDITIONAL_PROPERTY", error_code(response))
        conflict = cli.handle_request(
            {"command": "ping", "schema_validation": "warn"}, schema_validation="strict",
        )
        self.assertEqual("CONFIG_ALIAS_CONFLICT", error_code(conflict))


class EventValidationAndFoldTests(unittest.TestCase):
    """Registered event payloads plus duplicate, late and gap classification."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = json.loads(validation.COMMAND_EVENTS_PATH.read_text(encoding="utf-8"))

    def test_every_catalog_event_valid_example_passes(self) -> None:
        for event in self.catalog["events"]:
            for case in event["examples"]["valid"]:
                with self.subTest(event=event["event_type"], case=case["name"]):
                    report = validation.validate_event(event["event_type"], case["value"])
                    self.assertTrue(report.valid, report.errors)

    def test_every_invalid_event_example_is_rejected_with_pointer(self) -> None:
        for event in self.catalog["events"]:
            for case in event["examples"]["invalid"]:
                with self.subTest(event=event["event_type"], case=case["name"]):
                    with self.assertRaises(StableError) as caught:
                        validation.validate_event(
                            event["event_type"], case["value"], mode="strict", raise_on_error=True,
                        )
                    self.assertEqual(case["code"], caught.exception.code)
                    self.assertEqual("/payload" + case["path"], caught.exception.path)

    def test_full_event_envelope_and_old_version(self) -> None:
        event = {
            "schema_version": "1.0.0",
            "event_id": "event-1",
            "event_seq": 1,
            "event_type": "task.cancelled",
            "logical_time": 3,
            "payload": {"request_id": "req-1", "reason": "operator"},
            "extensions": {},
        }
        self.assertTrue(validation.validate_event(event, raise_on_error=True).valid)
        old = {**event, "schema_version": "0.8.0"}
        for mode in ("strict", "warn", "off"):
            with self.subTest(mode=mode):
                with self.assertRaises(StableError) as caught:
                    validation.validate_event(old, mode=mode)
                self.assertEqual("SCHEMA_VERSION_UNSUPPORTED", caught.exception.code)

    def test_shared_event_record_example_also_satisfies_kind_payload(self) -> None:
        examples = json.loads(validation.SCHEMA_DIR.joinpath("contract_examples.json").read_text(encoding="utf-8"))
        group = next(item for item in examples["cases"] if item["schema"] == "event-record")
        for case in group["valid"]:
            with self.subTest(case=case["name"]):
                self.assertTrue(validation.validate_named(case["value"], "event-record").valid)
                report = validation.validate_event(case["value"], mode="strict")
                self.assertTrue(report.valid, report.errors)

    def test_unknown_event_kind_strict_and_off(self) -> None:
        strict = validation.validate_event("not.registered", {}, mode="strict")
        self.assertFalse(strict.valid)
        self.assertEqual("COMMAND_KIND_MISMATCH", strict.errors[0]["code"])
        off = validation.validate_event("not.registered", {}, mode="off")
        self.assertTrue(off.valid)

    @staticmethod
    def operation_event(event_id: str, sequence: int, reason: str = "ok") -> dict:
        return {
            "event_id": event_id,
            "event_seq": sequence,
            "event_type": "task.cancelled",
            "task_id": "task-1",
            "logical_time": sequence,
            "payload": {"request_id": event_id, "reason": reason},
        }

    def test_duplicate_and_late_events_do_not_apply_twice(self) -> None:
        first = self.operation_event("e1", 1)
        second = self.operation_event("e2", 2)
        old_unseen = self.operation_event("e-old", 1, "late")
        result = validation.fold_events([first, second, copy.deepcopy(second), old_unseen])
        self.assertEqual(2, len(result["state"]))
        self.assertEqual(2, result["counts"]["applied"])
        self.assertEqual(1, result["counts"]["duplicate"])
        self.assertEqual(1, result["counts"]["late"])
        self.assertEqual(2, result["position"])
        self.assertTrue(result["complete"])
        self.assertEqual(["e2"], [item["event_id"] for item in result["duplicates"]])
        self.assertEqual(["e-old"], [item["event_id"] for item in result["late"]])

    def test_same_id_conflicting_content_and_sequence_reuse_are_rejected(self) -> None:
        first = self.operation_event("e1", 1)
        changed = self.operation_event("e1", 1, "different")
        with self.assertRaises(StableError) as caught:
            validation.fold_events([first, changed])
        self.assertEqual("IDEMPOTENCY_CONFLICT", caught.exception.code)

        other = self.operation_event("e-other", 1)
        with self.assertRaises(StableError) as caught:
            validation.fold_events([first, other])
        self.assertEqual("REPLAY_MISMATCH", caught.exception.code)

    def test_sequence_gap_error_record_and_explicit_apply(self) -> None:
        first = self.operation_event("e1", 1)
        third = self.operation_event("e3", 3)
        with self.assertRaises(StableError) as caught:
            validation.fold_events([first, third])
        self.assertEqual("REPLAY_MISMATCH", caught.exception.code)

        recorded = validation.fold_events([first, third], on_gap="record")
        self.assertEqual(1, len(recorded["state"]))
        self.assertEqual(1, recorded["counts"]["gap"])
        self.assertFalse(recorded["complete"])
        self.assertEqual(1, recorded["gaps"][0]["missing_count"])

        applied = validation.fold_events([first, third], on_gap="apply")
        self.assertEqual(2, len(applied["state"]))
        self.assertEqual(2, applied["counts"]["applied"])
        self.assertEqual(1, applied["counts"]["gap"])
        self.assertFalse(applied["complete"])

    def test_zero_based_stream_and_first_sequence_do_not_create_false_gap(self) -> None:
        zero = self.operation_event("e0", 0)
        two = self.operation_event("e2", 2)
        result = validation.fold_events([zero, self.operation_event("e1", 1), two])
        self.assertEqual(3, result["counts"]["applied"])
        self.assertEqual([], result["gaps"])
        with self.assertRaises(StableError):
            validation.fold_events([zero, two])
        # A stream whose first observed event is 3 has no proven missing
        # prefix; only gaps after an observed/cursor position are classified.
        self.assertEqual(1, validation.fold_events([self.operation_event("e3", 3)])["counts"]["applied"])

    def test_seen_and_position_can_continue_a_later_suffix(self) -> None:
        first = validation.fold_events([self.operation_event("e1", 1), self.operation_event("e2", 2)])
        duplicate = copy.deepcopy(first["state"][1])
        late = self.operation_event("e-old", 1, "late")
        second = validation.fold_events(
            [duplicate, late], seen=first["seen"], current_sequence=first["position"],
        )
        self.assertEqual([], second["state"])
        self.assertEqual(1, second["counts"]["duplicate"])
        self.assertEqual(1, second["counts"]["late"])

    def test_reducer_is_explicit_and_input_state_is_cloned(self) -> None:
        initial = {"applied": []}
        calls = []

        def reducer(state, event):
            calls.append(event["event_id"])
            return {"applied": [*state["applied"], event["event_seq"]]}

        result = validation.fold_events(
            [self.operation_event("e1", 1), self.operation_event("e2", 2)],
            state=initial, reducer=reducer,
        )
        self.assertEqual({"applied": [1, 2]}, result["state"])
        self.assertEqual({"applied": []}, initial)
        self.assertEqual(["e1", "e2"], calls)


if __name__ == "__main__":
    unittest.main()
