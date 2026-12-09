"""Focused final evidence for E2E-05/06/07/17/20/24 task capabilities.

These tests exercise the real disk-backed engine, receipt journal, snapshots,
retry clock, correction audit memory and reference resolver.  All model hosts
are simulated; no HTTP or SDK call is made.  The shared acceptance matrix,
inventory, coverage and storage modules are intentionally untouched.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence import prompts, spacetime  # noqa: E402
from superintelligence.adapters import resolve_references  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402


def add_input(right: int = 3) -> dict:
    """Return a valid deterministic addition input."""
    return {
        "side": "time",
        "a": {"time": {"dimension": 1, "values": 2}},
        "b": {"time": {"dimension": 1, "values": right}},
    }


class TaskFinalE2ETests(unittest.TestCase):
    """One isolated durable state root per scenario group."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.engine = TaskEngine(self.root, now=100)

    def stable_error(self, code: str, function, *args, **kwargs) -> StableError:
        """Assert and return a stable business error."""
        with self.assertRaises(StableError) as caught:
            function(*args, **kwargs)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    def memory_records(self) -> list[dict]:
        """Return all memory envelopes, including terminal audits."""
        return self.engine.store.query("memory", view="all", limit=0)["records"]

    def queued_steps(self, task_id: str, steps: list[dict], *, retry: dict | None = None) -> dict:
        """Submit a sequential worker plan through the real queues."""
        payload = {
            "task_id": task_id,
            "capability": steps[0]["capability"],
            "auto_execute": False,
            "input": {"steps": steps},
            "result_version": f"{task_id}-result-v1",
            "step_version": f"{task_id}-step-v1",
            "versions": {"e2e_final": "v1"},
        }
        if retry is not None:
            payload["retry_policy"] = retry
        self.engine.queue_submit("message_queue", {
            "message_type": "task.submit", "task_id": task_id,
            "root_task_id": task_id, "step_id": steps[0]["step_id"],
            "idempotency_key": f"{task_id}-submit", "payload": payload,
        })
        self.engine.worker_drain(now=100)
        return self.engine.get_task(task_id)

    def receipt(self, task: dict, receipt_id: str, **changes) -> dict:
        """Build a current-effect success receipt."""
        effect = task["pending_effects"][0]
        payload = {
            "task_id": task["task_id"], "receipt_id": receipt_id,
            "effect_id": effect["effect_id"], "step_id": task["step_id"],
            "status": "success",
            "result": {"kind": "custom.result", "payload": {"answer": 42}},
        }
        payload.update(changes)
        return payload

    def assert_audit(self, task_id: str, reason: str) -> dict:
        """Assert persisted terminal reason plus retrievable memory audit."""
        task = TaskEngine(self.root).get_task(task_id)
        self.assertEqual(reason, task["terminal_reason"])
        ref = task["extensions"]["terminal_audit_ref"]
        stored = self.engine.store.get_memory(seq=ref["received_seq"])["envelope"]
        self.assertEqual("task.terminal_audit", stored["kind"])
        self.assertEqual(reason, stored["payload"]["terminal_reason"])
        self.assertTrue(stored["payload"]["result_versions"] is not None)
        self.assertIn(ref["received_seq"], [
            item.get("received_seq") for item in task["memory_refs"]
            if isinstance(item, dict)
        ])
        return task

    # E2E-05 -----------------------------------------------------------------

    def test_e2e05_receipt_resumes_original_step_and_rejects_invalid_without_knowledge(self) -> None:
        """Valid receipt stores original shape and runs the remaining add step."""
        task = self.queued_steps("e2e05-flow", [
            {"step_id": "external-1", "capability": "unknown.capability", "input": {"value": 1}},
            {"step_id": "add-2", "capability": "add", "input": add_input()},
        ])
        self.assertEqual("waiting_external", task["state"])
        self.assertEqual("external-1", task["step_id"])
        receipt = self.receipt(task, "e2e05-valid")
        accepted = self.engine.receipt(receipt)
        self.assertTrue(accepted["applied"])
        self.assertEqual("queued", accepted["state"], "receipt only completes the original step")
        self.assertEqual(1, self.engine.get_task("e2e05-flow")["extensions"]["worker_plan"]["cursor"])

        drained = self.engine.worker_drain(now=101)
        self.assertGreaterEqual(drained["count"], 1)
        final = TaskEngine(self.root).get_task("e2e05-flow")
        self.assertEqual("succeeded", final["state"])
        self.assertEqual(["external-1", "add-2"], final["completed_steps"])
        self.assertEqual(5, final["result"]["result_component"])
        self.assertEqual(2, final["counts"]["total_steps"])
        result_memories = [
            item for item in self.memory_records()
            if item["record"].get("kind") in {"custom.result", "task.result"}
        ]
        self.assertEqual(2, len(result_memories))
        external = next(item for item in result_memories if item["record"]["kind"] == "custom.result")
        self.assertEqual({"answer": 42}, external["record"]["payload"])
        self.assertEqual("external-1", external["record"]["extensions"]["step_id"])

        # Replaying the old external step/receipt cannot advance or append.
        before = len(self.memory_records())
        duplicate = TaskEngine(self.root).receipt(receipt)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual("succeeded", duplicate["state"])
        self.assertEqual(before, len(self.memory_records()))

        invalid_root = self.root / "invalid"
        invalid_engine = TaskEngine(invalid_root, now=100)
        invalid = invalid_engine.submit_task({"capability": "unknown.capability", "input": {}})
        baseline = {
            category: invalid_engine.store.query(category, view="all", limit=0)["count"]
            for category in ("knowledge", "rule", "logic", "memory")
        }
        bad_receipts = [
            {**self.receipt(invalid, "bad-json"), "receipt_json": '{"result":'},
            {**self.receipt(invalid, "bad-schema"), "result": {"kind": "custom.result"}},
            {**self.receipt(invalid, "bad-effect"), "effect_id": "effect-does-not-exist"},
            {**self.receipt(invalid, "bad-source"), "source_ref": "wrong-host"},
        ]
        # Make the source expectation explicit on the pending effect.
        tasks = invalid_engine._load_tasks()
        tasks[invalid["task_id"]]["pending_effects"][0]["details"]["expected_source"] = "host-a"
        invalid_engine._save_tasks(tasks)
        bad_receipts[-1]["source_ref"] = "host-b"
        for bad in bad_receipts:
            with self.subTest(receipt=bad["receipt_id"]):
                with self.assertRaises(StableError):
                    invalid_engine.receipt(bad)
                current = invalid_engine.get_task(invalid["task_id"])
                self.assertEqual("waiting_external", current["state"])
                self.assertEqual(1, len(current["pending_effects"]))
        after = {
            category: invalid_engine.store.query(category, view="all", limit=0)["count"]
            for category in ("knowledge", "rule", "logic", "memory")
        }
        self.assertEqual(baseline, after)

        # A corrected valid receipt remains usable after all rejected attempts.
        valid = invalid_engine.receipt(self.receipt(invalid, "valid-after-rejects"))
        self.assertTrue(valid["applied"])
        self.assertEqual("succeeded", valid["state"])
        self.assertEqual(0, invalid_engine.store.query("knowledge", view="all", limit=0)["count"])

    # E2E-06 -----------------------------------------------------------------

    def test_e2e06_backoff_cap_persistent_timeout_and_terminal_audit(self) -> None:
        """Logical time drives 5/10/20/20 backoff and a terminal audit."""
        task = self.engine.submit_task({
            "task_id": "e2e06-retry", "capability": "add", "input": add_input(),
            "auto_execute": False,
            "retry_policy": {"base_backoff": 5, "max_backoff": 20, "max_attempts": 4},
        })
        codes = ["EXTERNAL_TIMEOUT"] * 4
        with mock.patch("superintelligence.task_engine.execute_operation",
                        side_effect=[StableError(code, code, "/injected") for code in codes]) as operation:
            first = self.engine.execute_task(task["task_id"], now=100)
            self.assertEqual("queued", first["state"])
            self.assertEqual(105, first["extensions"]["next_retry_at"])
            blocked = self.engine.execute_task(task["task_id"], now=104)
            self.assertTrue(blocked["retry_delayed"])
            self.assertEqual(1, operation.call_count)

            second = self.engine.execute_task(task["task_id"], now=105)
            self.assertEqual(115, second["extensions"]["next_retry_at"])
            third = self.engine.execute_task(task["task_id"], now=115)
            self.assertEqual(135, third["extensions"]["next_retry_at"])
            fourth = self.engine.execute_task(task["task_id"], now=135)
            self.assertEqual("terminated", fourth["state"])
            self.assertEqual(4, operation.call_count)
        self.assertEqual([5, 10, 20, 20], [item["backoff"] for item in fourth["extensions"]["retry_history"]])
        self.assertEqual("retry_attempts_exhausted", fourth["extensions"]["terminal_cause"])
        audited = self.assert_audit("e2e06-retry", "EXTERNAL_TIMEOUT")
        self.assertIn("task.retry_exhausted", [item["event_type"] for item in audited["extensions"]["operation_events"]])

        # Overall timeout can stop before the attempt cap and remains durable.
        timeout_root = self.root / "timeout"
        timeout_engine = TaskEngine(timeout_root, now=200)
        timeout_task = timeout_engine.submit_task({
            "task_id": "e2e06-timeout", "capability": "add", "input": add_input(),
            "auto_execute": False,
            "retry_policy": {"base_backoff": 1, "max_backoff": 4, "max_attempts": 10, "timeout_steps": 12},
        })
        with mock.patch("superintelligence.task_engine.execute_operation",
                        side_effect=[StableError("EXTERNAL_TIMEOUT", "timeout", "/x") for _ in range(3)]):
            timeout_engine.execute_task(timeout_task["task_id"], now=200)
            timeout_engine.execute_task(timeout_task["task_id"], now=201)
            final = timeout_engine.execute_task(timeout_task["task_id"], now=212)
        self.assertEqual("terminated", final["state"])
        self.assertEqual("TASK_TIMEOUT", final["terminal_reason"])
        self.assertEqual("timeout", final["extensions"]["terminal_cause"])
        persisted = TaskEngine(timeout_root).get_task("e2e06-timeout")
        self.assertEqual("TASK_TIMEOUT", persisted["terminal_error"]["code"])
        self.assertIsNotNone(persisted["extensions"]["terminal_audit_ref"])
        timeout_audit = timeout_engine.store.get_memory(
            seq=persisted["extensions"]["terminal_audit_ref"]["received_seq"]
        )["envelope"]
        self.assertEqual("timeout", timeout_audit["payload"]["terminal_cause"])

        # Unknown errors fail closed rather than being retried indefinitely.
        unknown_root = self.root / "unknown"
        unknown_engine = TaskEngine(unknown_root)
        unknown = unknown_engine.submit_task({
            "task_id": "e2e06-unknown", "capability": "add", "input": add_input(),
            "auto_execute": False, "retry_policy": {"max_attempts": 5},
        })
        with mock.patch("superintelligence.task_engine.execute_operation",
                        side_effect=StableError("E2E_FUTURE_UNKNOWN", "unknown", "/x")):
            failed = unknown_engine.execute_task(unknown["task_id"], now=100)
        self.assertEqual("failed", failed["state"])
        self.assertFalse(failed["extensions"]["last_error_classification"]["retryable"])
        self.assertEqual("unknown", failed["extensions"]["last_error_classification"]["category"])
        self.assertEqual(1, failed["extensions"]["attempt"])

    # E2E-07 -----------------------------------------------------------------

    def test_e2e07_pending_result_written_committed_matrix_and_duplicates(self) -> None:
        """Save/restore at pending, result-written and committed checkpoints."""
        task = self.queued_steps("e2e07-matrix", [
            {"step_id": "external-1", "capability": "unknown.capability", "input": {}},
        ])
        self.engine.save_snapshot({"task_id": task["task_id"], "snapshot_id": "pending", "phase": "pending"})
        pending_doc = json.loads((self.root / "snapshots" / "pending.json").read_text(encoding="utf-8"))
        self.assertEqual("pending", pending_doc["checkpoint_matrix"]["phase"])
        self.assertFalse(pending_doc["checkpoint_matrix"]["result_written"])

        receipt = self.receipt(task, "e2e07-once")
        accepted = self.engine.receipt(receipt)
        self.assertEqual("succeeded", accepted["state"])
        result_seq = accepted["memory_refs"][0]["received_seq"]
        self.engine.save_snapshot({"task_id": task["task_id"], "snapshot_id": "committed", "phase": "committed"})
        committed_doc = json.loads((self.root / "snapshots" / "committed.json").read_text(encoding="utf-8"))
        self.assertTrue(committed_doc["checkpoint_matrix"]["result_written"])
        self.assertTrue(committed_doc["checkpoint_matrix"]["committed"])

        # Duplicate before restore neither advances nor appends.
        before = len(self.memory_records())
        duplicate = TaskEngine(self.root, now=101).receipt(receipt)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual(before, len(self.memory_records()))

        # Restoring pending intentionally rolls the task projection back while
        # the independent receipt journal still fences the committed ID.
        restored = self.engine.restore_snapshot({"snapshot_id": "pending"})
        self.assertEqual("waiting_external", restored["state"])
        self.assertEqual([task["pending_effects"][0]["effect_id"]],
                         [item["effect_id"] for item in restored["pending_effects"]])
        duplicate_after = TaskEngine(self.root, now=102).receipt(receipt)
        self.assertTrue(duplicate_after["duplicate"])
        self.assertFalse(duplicate_after["applied"])
        self.assertEqual("waiting_external", duplicate_after["state"])
        self.assertIsNone(duplicate_after["result"])
        self.assertEqual(1, len(self.engine.get_task(task["task_id"])["pending_effects"]))
        self.assertEqual(1, len(self.memory_records()))
        self.assertEqual({"answer": 42}, self.engine.store.get_memory(seq=result_seq)["envelope"]["payload"])

        # A distinct receipt after restore can commit a new result; the old
        # result remains readable and the new ID is independently deduped.
        second = self.engine.receipt(self.receipt(task, "e2e07-after-restore"))
        self.assertTrue(second["applied"])
        self.assertNotEqual(result_seq, second["memory_refs"][0]["received_seq"])

        # Simulate a crash after result memory + result_written journal append
        # but before the task snapshot commit.  Same-generation retry recovers
        # without appending a second result.
        crash_root = self.root / "crash"
        crash_engine = TaskEngine(crash_root, now=100)
        crash_task = crash_engine.submit_task({"capability": "unknown.capability", "input": {}})
        crash_receipt = self.receipt(crash_task, "crash-once")
        original_save = crash_engine._save_tasks

        def fail_post_result(tasks):
            current = tasks[crash_task["task_id"]]
            if current["state"] == "succeeded" and current.get("result_status") == "active":
                raise OSError("injected pre-commit crash")
            original_save(tasks)

        with mock.patch.object(crash_engine, "_save_tasks", side_effect=fail_post_result):
            with self.assertRaisesRegex(OSError, "injected pre-commit crash"):
                crash_engine.receipt(crash_receipt)
        entries = crash_engine._load_receipt_dedupe()[(crash_task["task_id"], "crash-once")]
        self.assertIn("result_written", [item["phase"] for item in entries])
        memory_before = len(crash_engine.store.query("memory", view="all", limit=0)["records"])
        recovered = TaskEngine(crash_root).receipt(crash_receipt)
        self.assertTrue(recovered["applied"])
        self.assertFalse(recovered["duplicate"])
        self.assertEqual("succeeded", recovered["state"])
        self.assertEqual(memory_before, len(TaskEngine(crash_root).store.query("memory", view="all", limit=0)["records"]))

    # E2E-17 -----------------------------------------------------------------

    def test_e2e17_unique_reference_execute_and_automatic_memory(self) -> None:
        """Resolve record/version from storage, execute one target, audit all."""
        self.engine.store.append("knowledge", {
            "key": "source-value",
            "scene": {"time": {"dimension": 1}, "space": {"dimension": 1, "values": [5]}},
        }, record_id="v", version=3, status="active")
        self.engine.store.append("knowledge", {
            "key": "target-scene",
            "scene": {"time": {"dimension": 1},
                      "space": {"dimension": 2, "shape": [1, 2], "values": [0, 0]}},
        }, record_id="B", version=7, status="active")
        payload = {
            "original_text": "把这个值加到第二项",
            "context_refs": ["memory://turn/context-17"],
            "context_records": [{"record_id": "v", "record_version": 3, "current": True}],
            "source_record_id": "v", "source_record_version": 3,
            "source_candidates": [{"record_id": "v", "record_version": 3, "current": True}],
            "target_candidates": [{"record_id": "B", "record_version": 7, "current": True}],
            "storage": {"root": str(self.root)},
            "task_id": "task-e2e17", "step_id": "resolve-1",
        }
        resolved = resolve_references(payload)
        self.assertFalse(resolved["must_clarify"], resolved["clarification_questions"])
        self.assertEqual("v", resolved["resolution"]["source_record"]["record_id"])
        self.assertEqual(3, resolved["resolution"]["source_record"]["record_version"])
        self.assertEqual("B", resolved["resolution"]["target_record"]["record_id"])
        self.assertEqual(7, resolved["resolution"]["target_record"]["record_version"])
        self.assertEqual(["values", 1], resolved["mapping"]["target_path"])
        self.assertEqual("v", resolved["mapping"]["source_record_id"])
        self.assertEqual(3, resolved["mapping"]["source_version"])
        self.assertTrue(resolved["resolution"]["execution"]["ready_to_execute"])

        executed = spacetime.guard(resolved["resolution"]["execution"]["payload"], apply_mapping=True)
        self.assertEqual([0, 5], executed["result"]["space"]["values"])
        self.assertEqual(["/values/1"], executed["modified_targets"])

        ref = resolved["memory_ref"]
        stored = self.engine.store.get_memory(seq=ref["received_seq"])["envelope"]
        self.assertEqual("memory.reference_resolution", stored["kind"])
        self.assertEqual("把这个值加到第二项", stored["payload"]["original_text"])
        self.assertIn("memory://turn/context-17", stored["payload"]["context_refs"])
        self.assertIn("/payload/context_records/0", stored["payload"]["context_refs"])
        self.assertEqual(resolved["resolution"], stored["payload"]["resolution"])
        self.assertEqual("task-e2e17", stored["payload"]["task_id"])
        self.assertFalse(stored["extensions"]["model_called"])

        # Same input is idempotent; ambiguous/missing context is also audited
        # but never guessed into an executable mapping.
        again = resolve_references(payload)
        self.assertEqual(ref["received_seq"], again["memory_ref"]["received_seq"])
        ambiguous = resolve_references({
            "text": "刚才那条", "context_refs": ["ctx-a"],
            "candidates": [{"record_id": "a"}, {"record_id": "b"}],
            "storage": {"root": str(self.root)},
        })
        self.assertTrue(ambiguous["must_clarify"])
        self.assertIsNone(ambiguous["resolution"])
        ambiguous_memory = self.engine.store.get_memory(seq=ambiguous["memory_ref"]["received_seq"])
        self.assertTrue(ambiguous_memory["envelope"]["payload"]["must_clarify"])
        self.assertEqual(1, self.engine.store.query("knowledge", record_id="v", view="all", limit=0)["count"])

        # The real task.execute path can consume the capability and link the
        # automatic audit plus result memory to the task.
        task = self.engine.submit_task({
            "task_id": "task-e2e17-exec", "capability": "reference.resolve",
            "input": {key: value for key, value in payload.items() if key not in {"task_id", "step_id"}},
        })
        self.assertEqual("succeeded", task["state"], task.get("error"))
        self.assertTrue(task["result"]["automatic_memory_audit"])
        # The resolver appends its own audit memory; the task result envelope
        # then durably stores the complete resolution (including memory_ref).
        self.assertEqual(1, len(task["memory_refs"]))
        self.assertEqual(4, len(self.memory_records()))
        audit_seq = task["result"]["memory_ref"]["received_seq"]
        self.assertEqual("memory.reference_resolution",
                         self.engine.store.get_memory(seq=audit_seq)["envelope"]["kind"])

    # E2E-20 -----------------------------------------------------------------

    def test_e2e20_fourth_no_improvement_uncorrectable_and_budget_audits(self) -> None:
        """All correction stops have terminal reason, versions and memory_ref."""
        base = {"capability": "add", "input": add_input()}
        fourth = self.engine.submit_task({**base, "task_id": "e2e20-fourth"})
        for attempt in range(1, 4):
            accepted = self.engine.correct({
                "task_id": fourth["task_id"], "problem_key": "same",
                "error": {"code": "E_VALUE", "path": "/value"},
                "correction": {"attempt": attempt},
            })
            self.assertEqual(attempt, accepted["attempt"])
            # Legacy counting path reopens each queued correction as failed.
            tasks = self.engine._load_tasks()
            tasks[fourth["task_id"]]["state"] = "failed"
            self.engine._save_tasks(tasks)
        with self.assertRaises(StableError) as caught:
            self.engine.correct({
                "task_id": fourth["task_id"], "problem_key": "same",
                "error": {"code": "E_VALUE", "path": "/value"},
                "correction": {"attempt": 4},
            })
        self.assertEqual("CORRECTION_LIMIT", caught.exception.code)
        self.assertIsNotNone(caught.exception.details["memory_ref"])
        self.assert_audit("e2e20-fourth", "CORRECTION_LIMIT")

        no_change = self.engine.submit_task({**base, "task_id": "e2e20-no-change"})
        correction = {"reason": "same", "input_patch": {"b": {"time": {"values": 10}}}}
        first = self.engine.correct({
            "task_id": no_change["task_id"], "problem_key": "repeat",
            "correction": correction,
        })
        self.assertEqual("queued", first["state"])
        repeated = self.engine.correct({
            "task_id": no_change["task_id"], "problem_key": "repeat",
            "correction": correction,
        })
        self.assertFalse(repeated["accepted"])
        self.assertEqual("NO_IMPROVEMENT", repeated["reason"])
        self.assertIsNotNone(repeated["memory_ref"])
        no_change_task = self.assert_audit("e2e20-no-change", "NO_IMPROVEMENT")
        self.assertEqual("failed", no_change_task["state"])
        with self.assertRaises(StableError):
            self.engine.correct({
                "task_id": no_change["task_id"], "problem_key": "repeat",
                "correction": {"reason": "different", "input_patch": {"b": {"time": {"values": 11}}}},
            })

        uncorrectable = self.engine.submit_task({**base, "task_id": "e2e20-uncorrectable"})
        with self.assertRaises(StableError) as caught:
            self.engine.correct({
                "task_id": uncorrectable["task_id"], "problem_key": "illegal-command",
                "correction": {"command": "rm -rf /", "input_patch": {}},
            })
        self.assertEqual("CORRECTION_UNCORRECTABLE", caught.exception.code)
        self.assert_audit("e2e20-uncorrectable", "CORRECTION_UNCORRECTABLE")

        total = self.engine.submit_task({
            **base, "task_id": "e2e20-total",
            "budget": {"max_total_corrections": 3},
        })
        for attempt, problem in enumerate(("p1", "p1", "p2"), 1):
            self.engine.correct({
                "task_id": total["task_id"], "problem_key": problem,
                "correction": {"problem": problem, "attempt": attempt},
            })
        with self.assertRaises(StableError) as caught:
            self.engine.correct({
                "task_id": total["task_id"], "problem_key": "p3",
                "correction": {"new": True},
            })
        self.assertEqual("TASK_CORRECTION_BUDGET_EXCEEDED", caught.exception.code)
        self.assertIsNotNone(caught.exception.details["memory_ref"])
        audited = self.assert_audit("e2e20-total", "TASK_CORRECTION_BUDGET_EXCEEDED")
        audit_payload = self.engine.store.get_memory(
            seq=audited["extensions"]["terminal_audit_ref"]["received_seq"]
        )["envelope"]["payload"]
        self.assertEqual(3, audit_payload["counts"]["correction_attempts"])
        self.assertIn("current_memory_ref", audit_payload)
        self.assertIn("result_versions", audit_payload)

    # E2E-24 -----------------------------------------------------------------

    def test_e2e24_pr09_invalid_json_timeout_rate_limit_duplicate_and_three_cap(self) -> None:
        """Simulated OpenAI receipts never activate candidates or call a model."""
        task = self.engine.submit_task({
            "task_id": "e2e24-pr09", "capability": "openai.chat", "input": {},
            "retry_policy": {"base_backoff": 1, "max_backoff": 2, "max_attempts": 3},
        })
        self.assertEqual("waiting_external", task["state"])
        duplicate_receipt = self.receipt(task, "pr09-duplicate", status="timeout",
                                         error={"code": "EXTERNAL_TIMEOUT", "message": "simulated"})
        first_duplicate = self.engine.receipt(duplicate_receipt)
        self.assertTrue(first_duplicate["applied"])
        report = prompts.simulate_pr09_receipts(
            self.engine, task["task_id"],
            outcomes=[
                {"type": "invalid_json", "receipt_id": "pr09-bad-json"},
                {"type": "schema_invalid", "receipt_id": "pr09-bad-schema"},
                {"type": "EXTERNAL_TIMEOUT", "receipt_id": "pr09-timeout"},
                {"type": "RATE_LIMITED", "receipt_id": "pr09-rate"},
                {"type": "duplicate", "receipt_id": "pr09-duplicate", "receipt": duplicate_receipt},
            ], now=100,
        )
        self.assertFalse(report["model_called"])
        self.assertFalse(report["real_model_called"])
        self.assertFalse(report["candidates_effective"])
        self.assertFalse(report["knowledge_pollution"])
        self.assertEqual("JSON_INVALID", report["observations"][0]["response"]["code"])
        self.assertEqual("SCHEMA_VALIDATION_FAILED", report["observations"][1]["response"]["code"])
        self.assertEqual(0, report["observations"][0]["memory_appended"])
        self.assertEqual(0, report["observations"][1]["memory_appended"])
        self.assertTrue(report["observations"][-1]["response"]["duplicate"])
        self.assertEqual(0, self.engine.store.query("knowledge", view="all", limit=0)["count"])
        self.assertEqual(0, self.engine.store.query("rule", view="all", limit=0)["count"])
        self.assertEqual(0, self.engine.store.query("logic", view="all", limit=0)["count"])

        # Three accepted proposals max per problem; the fourth gets a durable
        # terminal audit.  Candidate payloads remain memory-only.
        correction_task = self.engine.submit_task({**{"capability": "add", "input": add_input()},
                                                   "task_id": "e2e24-pr09-corrections"})
        for attempt in range(1, 4):
            accepted = self.engine.correct({
                "task_id": correction_task["task_id"], "problem_key": "pr09",
                "correction": {"attempt": attempt, "proposed_patch": {"value": attempt}},
            })
            self.assertEqual(attempt, accepted["attempt"])
            tasks = self.engine._load_tasks()
            tasks[correction_task["task_id"]]["state"] = "failed"
            self.engine._save_tasks(tasks)
        with self.assertRaises(StableError) as caught:
            self.engine.correct({
                "task_id": correction_task["task_id"], "problem_key": "pr09",
                "correction": {"attempt": 4, "proposed_patch": {"value": 4}},
            })
        self.assertEqual("CORRECTION_LIMIT", caught.exception.code)
        self.assertIsNotNone(caught.exception.details["memory_ref"])
        final = TaskEngine(self.root).get_task(correction_task["task_id"])
        self.assertEqual(3, final["problem_attempts"]["pr09"])
        self.assertIsNotNone(final["extensions"]["terminal_audit_ref"])
        self.assertEqual(0, self.engine.store.query("knowledge", view="all", limit=0)["count"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
