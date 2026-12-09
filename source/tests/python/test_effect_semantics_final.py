"""Final generic effect semantics for 00-09 and 10-05.

The tests exercise host-owned catalog effects through the same registration,
receipt, status/query-reconcile and cancellation surfaces.  They deliberately
do not perform or fake real storage/search/model/event I/O.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
sys.path.insert(0, str(PYTHON_ROOT))

from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.task_engine import EXTERNAL_EFFECT_CATALOG, TaskEngine  # noqa: E402
from superintelligence.validation import validate, validate_named  # noqa: E402

CATALOG_PATH = REPO_ROOT / "shared" / "spec" / "effect_catalog.json"
EFFECT_TYPES = (
    "read_block",
    "append",
    "commit",
    "external_understand",
    "search",
    "request_decision",
    "record_event",
)


def expect_error(test: unittest.TestCase, code: str, call, *args, **kwargs) -> StableError:
    with test.assertRaises(StableError) as caught:
        call(*args, **kwargs)
    test.assertEqual(code, caught.exception.code)
    return caught.exception


class EffectSemanticsFinalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        cls.catalog_by_type = {item["effect_type"]: item for item in catalog["effects"]}

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        self.engine = TaskEngine(self.root, now=0)
        self.counter = 0
        self.task_number = 0
        self.use_new_task("main")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def use_new_task(self, label: str) -> None:
        self.task_number += 1
        self.task = self.engine.submit_task({
            "task_id": f"task-effect-final-{label}-{self.task_number}",
            "capability": "external.ai.request",
            "input": {},
            "auto_execute": False,
        })
        self.step_id = self.task["step_id"]

    def register(self, effect_type: str, **changes: Any) -> dict[str, Any]:
        self.counter += 1
        details = dict(self.catalog_by_type[effect_type]["input"]["example"])
        details.update(changes.pop("details", {}))
        payload = {
            "task_id": self.task["task_id"],
            "effect_type": effect_type,
            "effect_id": changes.pop("effect_id", f"effect-{effect_type}-{self.counter}"),
            "step_id": self.step_id,
            "idempotency_key": changes.pop("idempotency_key", f"idem-{effect_type}-{self.counter}"),
            "details": details,
            "schema_version": "1.0.0",
            "now": self.counter,
        }
        payload.update(changes)
        return self.engine.register_external_effect(payload)

    def receipt(self, registration: dict[str, Any], receipt_id: str, status: str, **changes: Any) -> dict[str, Any]:
        payload = {
            "task_id": self.task["task_id"],
            "receipt_id": receipt_id,
            "effect_id": registration["effect_id"],
            "effect_type": registration["effect_type"],
            "step_id": self.step_id,
            "idempotency_key": registration["idempotency_key"],
            "status": status,
            "now": 100 + self.counter,
        }
        if status in {"failed", "unknown", "cancelled"}:
            payload["error"] = {
                "code": {
                    "failed": "EXTERNAL_EFFECT_FAILED",
                    "unknown": "EFFECT_RESULT_UNKNOWN",
                    "cancelled": "EFFECT_CANCELLED",
                }[status],
                "message": f"host {status}",
                "path": "/host",
                "retryable": False,
            }
        if status in {"success", "succeeded"}:
            payload["result"] = {
                "effect_type": registration["effect_type"],
                "host_ref": f"host-result-{receipt_id}",
            }
        payload.update(changes)
        return self.engine.receipt(payload)

    def stored_effect(self, effect_id: str) -> dict[str, Any]:
        task = self.engine.get_task(self.task["task_id"])
        for collection in ("pending_effects", "completed_effects"):
            for effect in task[collection]:
                if effect["effect_id"] == effect_id:
                    return effect
        raise AssertionError(f"effect {effect_id} not found")

    def test_01_catalog_and_registration_metadata_are_versioned_with_io_refs(self) -> None:
        catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
        catalog_types = {item["effect_type"] for item in catalog["effects"]}
        self.assertTrue(set(EFFECT_TYPES) <= catalog_types)
        for item in catalog["effects"]:
            self.assertEqual({"success", "failure", "unknown", "cancelled"}, set(item["outcomes"]))
            self.assertIn("idempotency", item)
            self.assertIn("input", item)
            self.assertIn("output", item)

        for effect_type in EFFECT_TYPES:
            with self.subTest(effect_type=effect_type):
                self.use_new_task(f"metadata-{effect_type}")
                registered = self.register(effect_type)
                input_schema = self.catalog_by_type[effect_type]["input"]["schema"]
                stored = self.stored_effect(registered["effect_id"])
                host_input = self.engine._effect_input_details(stored["details"])
                input_validation = validate(host_input, input_schema)
                self.assertTrue(input_validation.valid, input_validation.errors)
                self.assertTrue(input_schema["required"])
                self.assertTrue(self.catalog_by_type[effect_type]["output"]["schema"]["required"])
                self.assertTrue(registered["effect_id"])
                self.assertEqual(effect_type, registered["effect_type"])
                self.assertEqual("1.0.0", registered["schema_version"])
                self.assertEqual("1.0.0", registered["effect_schema_version"])
                self.assertEqual(EXTERNAL_EFFECT_CATALOG[effect_type][0], registered["catalog_effect_id"])
                self.assertEqual("task_id+effect_type+idempotency_key", registered["idempotency_scope"])
                self.assertTrue(registered["request_fingerprint"])
                self.assertTrue(registered["input_hash"])
                self.assertTrue(registered["input_ref"])
                self.assertIsNone(registered["output_ref"])
                self.assertEqual("pending", registered["status"])
                self.assertEqual("pending", registered["outcome"])
                self.assertFalse(registered["io_performed_by_core"])
                self.assertTrue(registered["registered_external"])

                raw = self.stored_effect(registered["effect_id"])
                request_validation = validate_named(raw, "effect-request")
                self.assertTrue(request_validation.valid, request_validation.errors)
                semantics = raw["extensions"]["effect_semantics"]
                self.assertEqual(registered["input_hash"], semantics["input_hash"])
                self.assertEqual(registered["request_fingerprint"], semantics["request_fingerprint"])

    def test_02_same_key_replay_and_content_conflict_do_not_create_second_effect(self) -> None:
        first = self.register("append", idempotency_key="stable-key")
        task_before = self.engine.get_task(self.task["task_id"])
        count_before = len(task_before["pending_effects"])
        replay = self.engine.effect_submit({
            "task_id": self.task["task_id"],
            "effect_type": "storage.append",
            "effect_id": first["effect_id"],
            "step_id": self.step_id,
            "idempotency_key": "stable-key",
            "details": first["effect"]["input_ref"] and self._original_details(first),
        })
        self.assertTrue(replay["duplicate"])
        self.assertFalse(replay["applied"])
        self.assertEqual(first["effect_id"], replay["effect_id"])
        self.assertEqual(count_before, len(self.engine.get_task(self.task["task_id"])["pending_effects"]))

        conflict = expect_error(
            self, "IDEMPOTENCY_CONFLICT", self.engine.effect_submit,
            task_id=self.task["task_id"], effect_type="append",
            idempotency_key="stable-key", step_id=self.step_id,
            details={"different": "input"},
        )
        self.assertFalse(conflict.retryable)
        self.assertEqual(count_before, len(self.engine.get_task(self.task["task_id"])["pending_effects"]))

    def _original_details(self, registered: dict[str, Any]) -> dict[str, Any]:
        # Registration embeds the original host input plus correlation fields;
        # retrieve only the host-provided keys used by this test fixture.
        raw = self.stored_effect(registered["effect_id"])
        details = dict(raw["details"])
        for key in (
            "correlation", "id_version", "effect_uid", "task_uid", "root_task_id",
            "root_task_uid", "run_id", "run_uid", "step_uid", "message_id",
            "message_uid", "execution_message_id", "execution_message_uid",
            "trajectory_id", "trajectory_uid",
        ):
            details.pop(key, None)
        return details

    def test_03_success_and_duplicate_receipt_have_one_result_and_no_reexecution(self) -> None:
        for effect_type in EFFECT_TYPES:
            with self.subTest(effect_type=effect_type):
                self.use_new_task(f"success-{effect_type}")
                registered = self.register(effect_type)
                first = self.receipt(registered, f"success-{effect_type}", "success")
                self.assertTrue(first["applied"])
                self.assertFalse(first["duplicate"])
                self.assertEqual("succeeded", first["effect_status"])
                self.assertEqual("success", first["effect_outcome"])
                status = self.engine.effect_status(self.task["task_id"], registered["effect_id"])
                self.assertEqual("success", status["outcome"])
                self.assertTrue(status["terminal"])
                self.assertTrue(status["output_ref"])
                self.assertTrue(status["output_hash"])

                task = self.engine.get_task(self.task["task_id"])
                result_count = len(task["result_refs"])
                memory_count = len(task["memory_refs"])
                receipt_count = len(task["receipts"])
                duplicate = self.receipt(registered, f"success-{effect_type}", "success")
                self.assertTrue(duplicate["duplicate"])
                self.assertFalse(duplicate["applied"])
                self.assertEqual("succeeded", duplicate["effect_status"])
                after = self.engine.get_task(self.task["task_id"])
                self.assertEqual(result_count, len(after["result_refs"]))
                self.assertEqual(memory_count, len(after["memory_refs"]))
                self.assertEqual(receipt_count, len(after["receipts"]))

                conflicting = dict(self._receipt_payload(registered, f"success-{effect_type}", "success"))
                conflicting["result"] = {"different": True}
                expect_error(self, "RECEIPT_ID_CONFLICT", self.engine.receipt, conflicting)

    def _receipt_payload(self, registration: dict[str, Any], receipt_id: str, status: str) -> dict[str, Any]:
        # Helper used only for conflict construction; the normal builder above
        # adds status-specific evidence.
        return {
            "task_id": self.task["task_id"], "receipt_id": receipt_id,
            "effect_id": registration["effect_id"], "effect_type": registration["effect_type"],
            "step_id": self.step_id, "idempotency_key": registration["idempotency_key"],
            "status": status, "result": {"effect_type": registration["effect_type"], "host_ref": f"host-result-{receipt_id}"},
            "now": 100 + self.counter,
        }

    def test_04_failure_is_uniform_and_never_disguised_as_success(self) -> None:
        for effect_type in EFFECT_TYPES:
            with self.subTest(effect_type=effect_type):
                self.use_new_task(f"failure-{effect_type}")
                registered = self.register(effect_type)
                failed = self.receipt(registered, f"failure-{effect_type}", "failed")
                self.assertTrue(failed["applied"])
                self.assertEqual("failed", failed["effect_status"])
                self.assertEqual("failure", failed["effect_outcome"])
                self.assertEqual("failed", failed["state"])
                status = self.engine.effect_status(self.task["task_id"], registered["effect_id"])
                self.assertTrue(status["terminal"])
                self.assertEqual("EXTERNAL_EFFECT_FAILED", status["error"]["code"])
                self.assertIsNone(status["output_ref"])

    def test_05_unknown_enters_reconciliation_and_query_reconcile_without_ordinary_retry(self) -> None:
        for effect_type in EFFECT_TYPES:
            with self.subTest(effect_type=effect_type):
                self.use_new_task(f"unknown-{effect_type}")
                registered = self.register(effect_type)
                unknown = self.receipt(registered, f"unknown-{effect_type}", "unknown")
                self.assertTrue(unknown["query_pending"])
                self.assertEqual("query_pending", unknown["reconciliation_status"])
                self.assertFalse(unknown["ordinary_retry"])
                self.assertIsNone(unknown["next_retry_at"])
                self.assertEqual("unknown", unknown["effect_outcome"])
                stored = self.engine.get_task(self.task["task_id"])
                self.assertEqual([], stored["extensions"].get("retry_history", []))
                self.assertIsNone(stored["extensions"].get("next_retry_at"))
                blocked = self.engine.execute_task(self.task["task_id"], now=10)
                self.assertTrue(blocked["reconciliation_delayed"])
                self.assertFalse(blocked["applied"])

                queried = self.engine.effect.query_reconcile({
                    "task_id": self.task["task_id"], "effect_id": registered["effect_id"], "now": 11,
                })
                self.assertEqual("reconciling", queried["reconciliation_status"])
                self.assertTrue(queried["reconciling"])
                self.assertFalse(queried["ordinary_retry"])
                self.assertFalse(queried["host_query_performed"])
                self.assertFalse(queried["io_performed_by_core"])

                reconciled = self.receipt(registered, f"reconciled-{effect_type}", "succeeded")
                self.assertEqual("succeeded", reconciled["effect_status"])
                self.assertEqual("success", reconciled["effect_outcome"])
                self.assertEqual("succeeded", reconciled["state"])
                status = self.engine.effect_status(self.task["task_id"], registered["effect_id"])
                self.assertFalse(status["reconciling"])
                self.assertIsNone(status["reconciliation_status"])

    def test_06_cancel_request_and_confirm_match_operator_and_late_receipts_do_not_advance(self) -> None:
        for effect_type in EFFECT_TYPES:
            with self.subTest(effect_type=effect_type):
                self.use_new_task(f"cancel-{effect_type}")
                registered = self.register(effect_type)
                requested = self.engine.cancel_request({
                    "task_id": self.task["task_id"],
                    "request_id": f"cancel-request-{effect_type}", "now": 20,
                })
                self.assertEqual("cancelled", requested["state"])
                self.assertTrue(requested["applied"])
                self.assertTrue(requested["cancellation_confirmed"])
                self.assertEqual("cancelled", requested["effect_status"])
                position = self.engine.get_task(self.task["task_id"])["extensions"]["event_position"]

                repeated_request = self.engine.cancel_request({
                    "task_id": self.task["task_id"],
                    "request_id": f"cancel-request-{effect_type}", "now": 21,
                })
                self.assertTrue(repeated_request["duplicate"])
                self.assertFalse(repeated_request["applied"])
                confirmed = self.engine.cancel_confirm({
                    "task_id": self.task["task_id"], "effect_id": registered["effect_id"],
                    "request_id": f"cancel-request-{effect_type}", "now": 22,
                })
                self.assertTrue(confirmed["duplicate"])
                self.assertFalse(confirmed["applied"])
                self.assertEqual("cancelled", confirmed["effect_status"])
                after = self.engine.get_task(self.task["task_id"])
                self.assertEqual(position, after["extensions"]["event_position"])

                late = self.receipt(registered, f"late-success-{effect_type}", "success")
                self.assertTrue(late["late"])
                self.assertFalse(late["applied"])
                self.assertEqual("cancelled", late["state"])
                self.assertEqual("cancelled", late["effect_status"])
                self.assertEqual("cancelled", self.engine.effect_status(
                    self.task["task_id"], registered["effect_id"],
                )["outcome"])

    def test_07_cancelled_receipt_and_operator_cancel_converge(self) -> None:
        registered = self.register("request_decision")
        cancelled = self.receipt(registered, "cancel-confirm-receipt", "cancelled")
        self.assertEqual("cancelled", cancelled["state"])
        self.assertTrue(cancelled["cancellation_confirmed"])
        self.assertEqual("cancelled", cancelled["effect_status"])
        duplicate = self.receipt(registered, "cancel-confirm-receipt", "cancelled")
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual("cancelled", duplicate["state"])

        self.use_new_task("operator-cancel")
        other = self.register("search")
        operator = self.engine.cancel_task(self.task["task_id"], now=30)
        self.assertTrue(operator["applied"])
        self.assertFalse(operator["duplicate"])
        self.assertEqual("cancelled", operator["state"])
        self.assertEqual("cancelled", self.engine.effect_status(
            self.task["task_id"], other["effect_id"],
        )["status"])
        repeated = self.engine.cancel_task(self.task["task_id"], now=31)
        self.assertTrue(repeated["duplicate"])
        self.assertFalse(repeated["applied"])

    def test_08_unknown_then_cancel_keeps_reconcilable_effect_without_reopening_task(self) -> None:
        registered = self.register("commit")
        unknown = self.receipt(registered, "unknown-before-cancel", "unknown")
        self.assertEqual("query_pending", unknown["reconciliation_status"])
        cancelled = self.engine.cancel_request({"task_id": self.task["task_id"], "now": 31})
        self.assertEqual("cancelled", cancelled["state"])
        status = self.engine.effect_status(self.task["task_id"], registered["effect_id"])
        self.assertEqual("unknown", status["outcome"])
        self.assertTrue(status["cancellation_confirmed"])
        self.assertTrue(status["reconciling"])

        queried = self.engine.query_reconcile({
            "task_id": self.task["task_id"], "effect_id": registered["effect_id"], "now": 32,
        })
        self.assertEqual("reconciling", queried["reconciliation_status"])
        reconciled = self.receipt(registered, "late-definite-success", "success")
        self.assertTrue(reconciled["late"])
        self.assertFalse(reconciled["applied"])
        self.assertTrue(reconciled["effect_applied"])
        self.assertEqual("cancelled", reconciled["state"])
        self.assertEqual("succeeded", reconciled["effect_status"])
        self.assertEqual("success", reconciled["effect_outcome"])
        stored = self.engine.get_task(self.task["task_id"])
        self.assertIsNone(stored["result"])
        self.assertEqual("cancelled", stored["state"])

    def test_09_late_old_step_and_wrong_identity_are_rejected_without_effect_advance(self) -> None:
        registered = self.register("record_event")
        late = self.receipt(registered, "old-step-success", "success", step_id="old-step")
        self.assertTrue(late["late"])
        self.assertFalse(late["applied"])
        self.assertEqual("pending", self.engine.effect_status(
            self.task["task_id"], registered["effect_id"],
        )["status"])

        wrong_type = self._receipt_payload(registered, "wrong-type", "failed")
        wrong_type["effect_type"] = "search"
        expect_error(self, "SOURCE_INVALID", self.engine.receipt, wrong_type)
        wrong_key = self._receipt_payload(registered, "wrong-key", "failed")
        wrong_key["idempotency_key"] = "different-key"
        expect_error(self, "IDEMPOTENCY_CONFLICT", self.engine.receipt, wrong_key)
        unknown_effect = self._receipt_payload(registered, "unknown-effect", "failed")
        unknown_effect["effect_id"] = "effect-does-not-exist"
        expect_error(self, "SOURCE_INVALID", self.engine.receipt, unknown_effect)

    def test_10_query_by_key_restart_and_payload_form_are_supported(self) -> None:
        registered = self.register("read_block", idempotency_key="query-by-key")
        reopened = TaskEngine(self.root, now=40)
        by_key = reopened.effect_status({
            "task_id": self.task["task_id"], "idempotency_key": "query-by-key",
        })
        self.assertEqual(registered["effect_id"], by_key["effect_id"])
        self.assertTrue(by_key["found"])
        by_namespace = reopened.effect.status(self.task["task_id"], registered["effect_id"])
        self.assertEqual("pending", by_namespace["status"])
        expect_error(self, "EFFECT_UNKNOWN", reopened.effect_status, task_id=self.task["task_id"], effect_id="missing")

        # A host-supplied query answer uses the same receipt dedupe/fold path.
        answer = self._receipt_payload(registered, "host-query-answer", "failed")
        queried = reopened.query_reconcile({
            "task_id": self.task["task_id"], "effect_id": registered["effect_id"],
            "receipt": answer,
        })
        self.assertTrue(queried["applied"])
        self.assertEqual("failure", queried["effect_outcome"])
        duplicate = reopened.query_reconcile({
            "task_id": self.task["task_id"], "effect_id": registered["effect_id"],
            "receipt": answer,
        })
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])

    def test_11_generic_path_does_not_fabricate_catalog_io(self) -> None:
        # Successful generic receipts persist the task result as the existing
        # receipt machinery always has.  They must additionally leave explicit
        # host I/O references untouched and must not claim real storage/event
        # execution for read_block/append/commit/search/record_event.
        for effect_type in ("read_block", "append", "commit", "search", "record_event"):
            with self.subTest(effect_type=effect_type):
                self.use_new_task(f"io-{effect_type}")
                registered = self.register(effect_type)
                self.assertFalse(registered["io_performed_by_core"])
                before_ref = registered["input_ref"]
                success = self.receipt(registered, f"io-success-{effect_type}", "success")
                status = self.engine.effect_status(self.task["task_id"], registered["effect_id"])
                self.assertFalse(status["io_performed_by_core"])
                self.assertTrue(success["applied"])
                self.assertEqual(before_ref, status["input_ref"])
                self.assertEqual("embedded_receipt_result", status["output_ref"]["kind"])
                self.assertNotIn("bytes_written", status)
                self.assertNotIn("event_id", (status["result"] or {}))


if __name__ == "__main__":
    unittest.main()
