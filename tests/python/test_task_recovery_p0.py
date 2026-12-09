"""P0 recovery tests for idempotent execution and the correction recompute loop."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402


def add_input(right: int, *, left: int = 2, version=None) -> dict:
    """Build a valid deterministic spacetime addition input."""
    value = {
        "side": "time",
        "a": {"time": {"dimension": 1, "values": left}},
        "b": {"time": {"dimension": 1, "values": right}},
    }
    if version is not None:
        value["data_versions"] = {"knowledge": version}
    return value


class TaskRecoveryP0Tests(unittest.TestCase):
    """Exercise only the public engine/storage behavior plus failure injection."""

    def setUp(self):
        """Create an isolated durable engine root for each test."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.engine = TaskEngine(self.root)

    def tearDown(self):
        """Remove the isolated root."""
        self.temp.cleanup()

    def submit_add(self, right: int = 3, **kwargs) -> dict:
        """Submit and auto-execute one local addition task."""
        payload = {"capability": "add", "input": add_input(right, **kwargs)}
        return self.engine.submit_task(payload)

    def test_successful_execute_is_idempotent_and_terminal_states_stay_rejected(self):
        """Repeated success execution returns the same result without new effects."""
        first = self.submit_add()
        task_id = first["task_id"]
        self.assertEqual("succeeded", first["state"])
        self.assertEqual(5, first["result"]["result_component"])
        self.assertFalse(first["duplicate"])
        steps = first["counts"]["total_steps"]
        memory_count = len(first["memory_refs"])
        self.assertEqual(1, memory_count)
        original_memory = first["extensions"]["current_memory_ref"]

        restarted = TaskEngine(self.root)
        duplicate = restarted.execute_task(task_id)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual(first["result"], duplicate["result"])
        self.assertEqual(steps, duplicate["counts"]["total_steps"])
        self.assertEqual(memory_count, len(duplicate["memory_refs"]))
        self.assertEqual(original_memory, duplicate["extensions"]["current_memory_ref"])

        tasks = restarted._load_tasks()
        for state in ("cancelled", "terminated"):
            tasks[task_id]["state"] = state
            restarted._save_tasks(tasks)
            with self.assertRaises(StableError) as caught:
                restarted.execute_task(task_id)
            self.assertEqual("TASK_TERMINAL", caught.exception.code)
            self.assertEqual(state, caught.exception.details["state"])
            tasks = restarted._load_tasks()

    def test_failed_task_input_patch_recomputes_and_counts_one_new_step(self):
        """A failed addition can be corrected with a real input patch and rerun."""
        failed = self.submit_add(3, left="not-an-integer")
        self.assertEqual("failed", failed["state"])
        self.assertEqual("NUMBER_INVALID", failed["terminal_reason"])
        self.assertEqual(failed["error"], failed["terminal_error"])
        self.assertEqual(1, failed["counts"]["total_steps"])

        correction = self.engine.correct({
            "task_id": failed["task_id"],
            "problem_key": "invalid-left",
            "checkpoint_ref": "cp-failed-1",
            "correction": {"input_patch": {"a": {"time": {"values": 4}}}},
        })
        self.assertEqual("queued", correction["state"])
        self.assertEqual("queued", correction["correction"]["status"])
        self.assertEqual("cp-failed-1", correction["correction"]["checkpoint_ref"])
        self.assertIsNone(correction["correction"]["old_memory_ref"])

        recomputed = self.engine.execute_task(failed["task_id"])
        self.assertEqual("succeeded", recomputed["state"])
        self.assertFalse(recomputed["duplicate"])
        self.assertEqual(7, recomputed["result"]["result_component"])
        self.assertEqual(2, recomputed["counts"]["total_steps"])
        self.assertEqual(1, recomputed["counts"]["recomputed_steps"])
        self.assertEqual("recomputed", recomputed["correction_history"][0]["status"])
        self.assertEqual("cp-failed-1", recomputed["step_checkpoints"]["step-1"]["checkpoint_ref"])
        self.assertEqual(4, recomputed["input"]["a"]["time"]["values"])

    def test_success_correction_retains_old_and_new_memory_and_marks_old_superseded(self):
        """Successful correction links both results and appends invalidation audit."""
        original = self.submit_add(3)
        task_id = original["task_id"]
        old_ref = original["extensions"]["current_memory_ref"]
        old_envelope = self.engine.store.get_memory(seq=old_ref["received_seq"])["envelope"]
        self.assertEqual("task.result", old_envelope["kind"])
        self.assertEqual(5, old_envelope["payload"]["result_component"])
        self.assertEqual(task_id, old_envelope["extensions"]["task_id"])
        self.assertEqual(original["message_id"], old_envelope["extensions"]["message_id"])
        self.assertEqual("step-1", old_envelope["extensions"]["step_id"])
        self.assertIsNone(old_envelope["extensions"]["version"])
        self.assertEqual("unknown_not_fabricated", old_envelope["extensions"]["version_status"])

        corrected = self.engine.correct({
            "task_id": task_id,
            "problem_key": "wrong-right-value",
            "checkpoint_ref": "cp-before-correction",
            "correction": {"reason": "user supplied b=10"},
            "input_patch": {"b": {"time": {"values": 10}}},
        })
        self.assertEqual("queued", corrected["state"])
        self.assertEqual(old_ref, corrected["correction"]["old_memory_ref"])
        self.assertEqual(original["result"], corrected["correction"]["old_result"])
        queued_task = self.engine.get_task(task_id)
        self.assertEqual(corrected["correction"]["correction_id"], queued_task["extensions"]["active_correction_id"])

        recomputed = TaskEngine(self.root).execute_task(task_id)
        self.assertEqual("succeeded", recomputed["state"])
        self.assertEqual(12, recomputed["result"]["result_component"])
        self.assertEqual(2, recomputed["counts"]["total_steps"])
        self.assertEqual(3, len(recomputed["memory_refs"]))
        self.assertEqual("recomputed", recomputed["correction_history"][0]["status"])
        new_ref = recomputed["extensions"]["current_memory_ref"]
        self.assertNotEqual(old_ref["received_seq"], new_ref["received_seq"])
        self.assertTrue(TaskEngine._same_memory_ref(old_ref, recomputed["correction_history"][0]["old_memory_ref"]))
        self.assertEqual("superseded", recomputed["correction_history"][0]["old_memory_ref"]["status"])
        self.assertEqual(new_ref["received_seq"], recomputed["correction_history"][0]["new_memory_ref"]["received_seq"])
        invalidation_ref = recomputed["correction_history"][0]["invalidation_memory_ref"]

        old_projection = next(ref for ref in recomputed["memory_refs"] if ref["received_seq"] == old_ref["received_seq"])
        self.assertEqual("superseded", old_projection["status"])
        self.assertTrue(old_projection["invalidated"])
        self.assertEqual(new_ref["received_seq"], old_projection["superseded_by_memory_ref"]["received_seq"])
        self.assertEqual(invalidation_ref["received_seq"], old_projection["invalidation_memory_ref"]["received_seq"])
        old_result_record = next(record for record in recomputed["result_refs"] if record["memory_ref"]["received_seq"] == old_ref["received_seq"])
        self.assertEqual("superseded", old_result_record["status"])
        self.assertEqual("superseded", next(item for item in recomputed["extensions"]["result_history"] if item["memory_ref"]["received_seq"] == old_ref["received_seq"])["status"])
        self.assertEqual(1, len(recomputed["invalidated_memory_refs"]))

        old_memory = self.engine.store.get_memory(seq=old_ref["received_seq"])
        new_memory = self.engine.store.get_memory(seq=new_ref["received_seq"])
        invalidation_memory = self.engine.store.get_memory(seq=invalidation_ref["received_seq"])
        self.assertEqual(old_envelope, old_memory["envelope"], "historical memory bytes must not be deleted or rewritten")
        self.assertEqual("task.result", new_memory["envelope"]["kind"])
        self.assertEqual(12, new_memory["envelope"]["payload"]["result_component"])
        self.assertEqual(old_ref["received_seq"], new_memory["envelope"]["extensions"]["supersedes_memory_ref"]["received_seq"])
        self.assertEqual("correction/invalidation", invalidation_memory["envelope"]["kind"])
        self.assertEqual(old_ref["received_seq"], invalidation_memory["envelope"]["payload"]["target_memory_ref"]["received_seq"])
        self.assertEqual(new_ref["received_seq"], invalidation_memory["envelope"]["payload"]["replacement_memory_ref"]["received_seq"])
        for stored in (new_memory, invalidation_memory):
            extensions = stored["envelope"]["extensions"]
            self.assertEqual(task_id, extensions["task_id"])
            self.assertEqual(original["message_id"], extensions["message_id"])
            self.assertEqual("step-1", extensions["step_id"])
            self.assertEqual("correction-1", extensions["correction_id"])

        replayed = self.engine.execute_task(task_id)
        self.assertTrue(replayed["duplicate"])
        self.assertEqual(2, replayed["counts"]["total_steps"])
        self.assertEqual(3, len(replayed["memory_refs"]))

    def test_explicit_versions_are_preserved_without_fabricating_one(self):
        """Explicit input/result versions propagate; absent versions stay unknown."""
        original = self.submit_add(3, version="dict-v7")
        envelope = self.engine.store.get_memory(seq=original["extensions"]["current_memory_ref"]["received_seq"])["envelope"]
        self.assertIsNone(envelope["extensions"]["version"])
        self.assertEqual("unknown_not_fabricated", envelope["extensions"]["version_status"])
        self.assertEqual({"knowledge": "dict-v7"}, envelope["extensions"]["input_data_versions"])

    def test_duplicate_receipt_does_not_repeat_memory_or_effect_completion(self):
        """Repeated external receipts are folded before any result side effect."""
        submitted = self.engine.submit_task({"capability": "unknown.capability", "input": {}})
        task_id = submitted["task_id"]
        effect_id = submitted["pending_effects"][0]["effect_id"]
        receipt = {
            "task_id": task_id,
            "receipt_id": "receipt-once",
            "effect_id": effect_id,
            "status": "success",
            "result": {"kind": "custom.result", "payload": {"answer": 42}, "result_version": "model-v3"},
        }
        accepted = self.engine.receipt(receipt)
        self.assertTrue(accepted["applied"])
        self.assertEqual(1, len(accepted["memory_refs"]))
        first_memory = accepted["memory_refs"][0]
        duplicate = self.engine.receipt(receipt)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual(first_memory, duplicate["memory_refs"][0])
        task = self.engine.get_task(task_id)
        self.assertEqual(1, len(task["receipts"]))
        self.assertEqual(0, len(task["pending_effects"]))
        self.assertEqual(1, len(task["completed_effects"]))

        stored = self.engine.store.get_memory(seq=first_memory["received_seq"])["envelope"]
        self.assertEqual("custom.result", stored["kind"])
        self.assertEqual({"answer": 42}, stored["payload"])
        self.assertEqual("model-v3", stored["extensions"]["version"])
        self.assertEqual("result", stored["extensions"]["version_source"])
        self.assertEqual("receipt-once", stored["extensions"]["receipt_id"])

    def test_fourth_same_problem_correction_still_fails(self):
        """The per-problem cap remains three even when only counting attempts."""
        task = self.submit_add()
        task_id = task["task_id"]
        for attempt in range(1, 4):
            current = self.engine.get_task(task_id)
            if current["state"] == "succeeded":
                # A failed recompute is not required for the legacy counting
                # path: each correction is followed by another correction from
                # queued/running state, as in the original test's manual reset.
                tasks = self.engine._load_tasks()
                tasks[task_id]["state"] = "failed"
                self.engine._save_tasks(tasks)
            result = self.engine.correct({
                "task_id": task_id,
                "problem_key": "same-problem",
                "error": {"code": "E_VALUE", "path": "/value"},
                "correction": {"attempt": attempt, "value": attempt},
            })
            self.assertEqual(attempt, result["attempt"])
            tasks = self.engine._load_tasks()
            tasks[task_id]["state"] = "failed"
            self.engine._save_tasks(tasks)
        with self.assertRaises(StableError) as caught:
            self.engine.correct({
                "task_id": task_id,
                "problem_key": "same-problem",
                "error": {"code": "E_VALUE", "path": "/value"},
                "correction": {"attempt": 4, "value": 4},
            })
        self.assertEqual("CORRECTION_LIMIT", caught.exception.code)

    def test_step_and_external_budgets_have_explicit_terminal_errors(self):
        """Budget exhaustion leaves a stable error and terminal reason."""
        # submit_task validates max_steps>=1, so exhaust it through a persisted
        # snapshot-independent count to exercise execution's budget guard.
        submitted = self.submit_add()
        task_id = submitted["task_id"]
        tasks = self.engine._load_tasks()
        tasks[task_id]["state"] = "queued"
        tasks[task_id]["step_checkpoints"] = {}
        tasks[task_id]["counts"]["total_steps"] = tasks[task_id]["budget"]["max_steps"]
        self.engine._save_tasks(tasks)
        executed = self.engine.execute_task(task_id)
        self.assertEqual("failed", executed["state"])
        self.assertEqual("TASK_STEP_BUDGET_EXCEEDED", executed["terminal_reason"])
        self.assertEqual("TASK_STEP_BUDGET_EXCEEDED", executed["error"]["code"])
        self.assertEqual(executed["error"], executed["terminal_error"])

        external = self.engine.submit_task({
            "capability": "unknown.capability",
            "input": {},
            "budget": {"max_external_effects": 1},
        })
        external_id = external["task_id"]
        tasks = self.engine._load_tasks()
        tasks[external_id]["state"] = "queued"
        tasks[external_id]["counts"]["external_effects"] = 1
        self.engine._save_tasks(tasks)
        limited = self.engine.execute_task(external_id)
        self.assertEqual("failed", limited["state"])
        self.assertEqual("EXTERNAL_EFFECT_LIMIT", limited["terminal_reason"])
        self.assertEqual("EXTERNAL_EFFECT_LIMIT", limited["terminal_error"]["code"])

    def test_partial_result_write_is_recovered_without_duplicate_memory(self):
        """A crash after memory append but before task save replays cleanly."""
        original = self.submit_add()
        task_id = original["task_id"]
        correction = self.engine.correct({
            "task_id": task_id,
            "problem_key": "crash-window",
            "correction": {"input_patch": {"b": {"time": {"values": 20}}}},
        })
        correction_id = correction["correction"]["correction_id"]
        real_store = self.engine.store
        original_save = self.engine._save_tasks
        calls = {"count": 0}

        def fail_first_post_result_save(tasks):
            """Fail once after result and invalidation memories are appended."""
            calls["count"] += 1
            task = tasks[task_id]
            if task["state"] == "succeeded" and task.get("result_status") == "active":
                raise OSError("injected crash before task snapshot commit")
            return original_save(tasks)

        with mock.patch.object(self.engine, "_save_tasks", side_effect=fail_first_post_result_save):
            with self.assertRaises(OSError):
                self.engine.execute_task(task_id)

        # The on-disk task is still the queued correction; the deterministic
        # result ID was persisted in the pre-execution running snapshot.
        persisted = self.engine.get_task(task_id)
        self.assertEqual("running", persisted["state"])
        self.assertEqual(correction_id, persisted["extensions"]["active_correction_id"])
        memory_lines_before = len((self.root / "memory.jsonl").read_text(encoding="utf-8").splitlines())
        recovered = TaskEngine(self.root).execute_task(task_id)
        self.assertEqual("succeeded", recovered["state"])
        self.assertTrue(recovered["duplicate"])
        self.assertFalse(recovered["applied"])
        self.assertEqual(22, recovered["result"]["result_component"])
        self.assertEqual(memory_lines_before, len((self.root / "memory.jsonl").read_text(encoding="utf-8").splitlines()))
        self.assertEqual(3, len(recovered["memory_refs"]))
        self.assertEqual("recomputed", recovered["correction_history"][0]["status"])


if __name__ == "__main__":
    unittest.main()
