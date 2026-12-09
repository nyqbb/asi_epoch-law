"""Receipt deduplication across snapshot restoration and commit crashes."""
from __future__ import annotations

import gc
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402


class RecoveryIdempotencyTests(unittest.TestCase):
    """Keep the disk receipt authority independent of restored task state."""

    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.engine = TaskEngine(self.root)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def submit_external(self) -> dict:
        task = self.engine.submit_task({"capability": "external.ai.request", "input": {}})
        self.assertEqual("waiting_external", task["state"])
        self.assertEqual(1, len(task["pending_effects"]))
        return task

    def receipt_for(self, task: dict, receipt_id: str = "receipt-once", **changes) -> dict:
        receipt = {
            "task_id": task["task_id"],
            "receipt_id": receipt_id,
            "effect_id": task["pending_effects"][0]["effect_id"],
            "status": "success",
            "result": {"kind": "custom.result", "payload": {"answer": 7}},
        }
        receipt.update(changes)
        return receipt

    def memory_records(self) -> list[dict]:
        return self.engine.store.query("memory", view="all", limit=0)["records"]

    def test_receipt_processed_before_restore_is_duplicate_and_does_not_readvance(self) -> None:
        submitted = self.submit_external()
        task_id = submitted["task_id"]
        effect_id = submitted["pending_effects"][0]["effect_id"]
        self.engine.save_snapshot({"task_id": task_id, "snapshot_id": "before-request"})

        receipt = self.receipt_for(submitted)
        accepted = self.engine.receipt(receipt)
        self.assertTrue(accepted["applied"])
        self.assertFalse(accepted["duplicate"])
        seq = accepted["memory_refs"][0]["received_seq"]
        memory_count = len(self.memory_records())

        restored = TaskEngine(self.root).restore_snapshot({"snapshot_id": "before-request"})
        self.assertEqual("waiting_external", restored["state"])
        self.assertEqual([effect_id], [item["effect_id"] for item in restored["pending_effects"]])
        self.assertEqual({"answer": 7}, self.engine.store.get_memory(seq=seq)["envelope"]["payload"])

        replayed = TaskEngine(self.root).receipt(receipt)
        self.assertTrue(replayed["duplicate"])
        self.assertFalse(replayed["applied"])
        self.assertFalse(replayed["late"])
        self.assertEqual("waiting_external", replayed["state"])
        self.assertIsNone(replayed["result"])
        self.assertEqual([], replayed["memory_refs"])

        current = self.engine.get_task(task_id)
        self.assertEqual("waiting_external", current["state"])
        self.assertEqual([effect_id], [item["effect_id"] for item in current["pending_effects"]])
        self.assertEqual([], current["completed_effects"])
        self.assertEqual([], current["receipts"], "duplicate handling must not append future audit state")
        self.assertEqual(memory_count, len(self.memory_records()))

        with self.assertRaises(StableError) as caught:
            self.engine.receipt(self.receipt_for(submitted, result={"answer": 999}))
        self.assertEqual("RECEIPT_ID_CONFLICT", caught.exception.code)
        self.assertEqual("waiting_external", self.engine.get_task(task_id)["state"])
        self.assertEqual(memory_count, len(self.memory_records()))

        # The restored effect remains a valid pending effect for a distinct
        # receipt; dedupe blocks only replays of the already-seen receipt ID.
        distinct = self.engine.receipt(self.receipt_for(submitted, "receipt-after-restore", result={"answer": 8}))
        self.assertTrue(distinct["applied"])
        self.assertFalse(distinct["duplicate"])
        self.assertEqual("succeeded", distinct["state"])
        self.assertEqual(0, len(self.engine.get_task(task_id)["pending_effects"]))

    def test_late_step_rule_still_applies_after_restoring_older_step_snapshot(self) -> None:
        submitted = self.submit_external()
        task_id = submitted["task_id"]
        effect_id = submitted["pending_effects"][0]["effect_id"]
        self.engine.save_snapshot({"task_id": task_id, "snapshot_id": "step-one"})

        before_restore = self.engine.receipt(
            self.receipt_for(submitted, "late-before-restore", step_id="old-step")
        )
        self.assertTrue(before_restore["late"])
        self.assertFalse(before_restore["applied"])

        self.engine.restore_snapshot({"snapshot_id": "step-one"})
        late = self.engine.receipt(self.receipt_for(
            submitted,
            "late-after-restore",
            step_id="future-step-not-in-restored-task",
        ))
        self.assertTrue(late["late"])
        self.assertFalse(late["duplicate"])
        self.assertFalse(late["applied"])
        self.assertEqual("waiting_external", late["state"])

        current = self.engine.get_task(task_id)
        self.assertEqual("waiting_external", current["state"])
        self.assertEqual([effect_id], [item["effect_id"] for item in current["pending_effects"]])
        self.assertEqual(["late-after-restore"], [item["receipt_id"] for item in current["receipts"]])
        self.assertEqual([], self.memory_records())

        repeated_late = self.engine.receipt(self.receipt_for(
            submitted,
            "late-after-restore",
            step_id="future-step-not-in-restored-task",
        ))
        self.assertTrue(repeated_late["duplicate"])
        self.assertFalse(repeated_late["applied"])
        self.assertEqual(1, len(self.engine.get_task(task_id)["receipts"]))

        current_step = self.engine.receipt(self.receipt_for(submitted, "current-step-valid"))
        self.assertTrue(current_step["applied"])
        self.assertEqual("succeeded", current_step["state"])

    def test_crash_before_task_commit_replays_without_second_memory_or_effect(self) -> None:
        submitted = self.submit_external()
        task_id = submitted["task_id"]
        receipt = self.receipt_for(submitted)
        original_save = self.engine._save_tasks

        def fail_post_result_save(tasks) -> None:
            task = tasks[task_id]
            if task["state"] == "succeeded" and task.get("result_status") == "active":
                raise OSError("injected crash before receipt task commit")
            original_save(tasks)

        with mock.patch.object(self.engine, "_save_tasks", side_effect=fail_post_result_save):
            with self.assertRaisesRegex(OSError, "injected crash"):
                self.engine.receipt(receipt)

        pending = self.engine.get_task(task_id)
        self.assertEqual("waiting_external", pending["state"])
        self.assertEqual([], pending["receipts"])
        memory_count = len(self.memory_records())
        self.assertEqual(1, memory_count, "the deterministic result append is the only side effect")

        restarted = TaskEngine(self.root)
        recovered = restarted.receipt(receipt)
        self.assertTrue(recovered["applied"], "the task save did not commit, so this attempt may finish folding")
        self.assertFalse(recovered["duplicate"])
        self.assertEqual("succeeded", recovered["state"])
        self.assertEqual(memory_count, len(self.memory_records()))
        self.assertEqual(1, len(restarted.get_task(task_id)["receipts"]))
        self.assertEqual(0, len(restarted.get_task(task_id)["pending_effects"]))

        duplicate = restarted.receipt(receipt)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual(memory_count, len(self.memory_records()))

    def test_crash_after_task_commit_repairs_index_and_returns_duplicate(self) -> None:
        submitted = self.submit_external()
        task_id = submitted["task_id"]
        receipt = self.receipt_for(submitted)
        memory_count_before = len(self.memory_records())

        with mock.patch.object(
            self.engine,
            "_commit_prepared_receipt",
            side_effect=OSError("injected crash before dedupe commit marker"),
        ):
            with self.assertRaisesRegex(OSError, "injected crash"):
                self.engine.receipt(receipt)

        committed = self.engine.get_task(task_id)
        self.assertEqual("succeeded", committed["state"])
        self.assertEqual(1, len(committed["receipts"]))
        self.assertEqual(memory_count_before + 1, len(self.memory_records()))

        restarted = TaskEngine(self.root)
        duplicate = restarted.receipt(receipt)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual("succeeded", duplicate["state"])
        self.assertEqual(committed["result"], duplicate["result"])
        self.assertEqual(memory_count_before + 1, len(self.memory_records()))

        entries = restarted._load_receipt_dedupe()[(task_id, receipt["receipt_id"])]
        self.assertEqual("committed", entries[-1]["phase"])

    def test_restore_between_prepare_and_task_commit_does_not_replay_future_result(self) -> None:
        submitted = self.submit_external()
        task_id = submitted["task_id"]
        effect_id = submitted["pending_effects"][0]["effect_id"]
        self.engine.save_snapshot({"task_id": task_id, "snapshot_id": "old-pending"})
        receipt = self.receipt_for(submitted)
        original_save = self.engine._save_tasks

        def fail_post_result_save(tasks) -> None:
            task = tasks[task_id]
            if task["state"] == "succeeded":
                raise OSError("injected crash before task commit")
            original_save(tasks)

        with mock.patch.object(self.engine, "_save_tasks", side_effect=fail_post_result_save):
            with self.assertRaises(OSError):
                self.engine.receipt(receipt)
        self.assertEqual("waiting_external", self.engine.get_task(task_id)["state"])

        # Restoration changes the attempt generation.  The prepared entry is
        # still globally seen, but its interrupted operation belongs to the
        # pre-restore task and must not be projected into the older snapshot.
        self.engine.restore_snapshot({"snapshot_id": "old-pending"})
        replayed = TaskEngine(self.root).receipt(receipt)
        self.assertTrue(replayed["duplicate"])
        self.assertFalse(replayed["applied"])
        self.assertEqual("waiting_external", replayed["state"])

        current = self.engine.get_task(task_id)
        self.assertEqual("waiting_external", current["state"])
        self.assertEqual([effect_id], [item["effect_id"] for item in current["pending_effects"]])
        self.assertEqual([], current["receipts"])
        self.assertEqual(1, len(self.memory_records()))

    def test_legacy_task_receipt_history_is_exported_before_restore(self) -> None:
        submitted = self.submit_external()
        task_id = submitted["task_id"]
        receipt = self.receipt_for(submitted)
        self.engine.save_snapshot({"task_id": task_id, "snapshot_id": "legacy-pending"})
        accepted = self.engine.receipt(receipt)
        self.assertEqual("succeeded", accepted["state"])

        # Simulate an older task history written before receipts.jsonl existed.
        self.engine.receipts_path.unlink()
        self.engine.restore_snapshot({"snapshot_id": "legacy-pending"})
        replayed = TaskEngine(self.root).receipt(receipt)
        self.assertTrue(replayed["duplicate"])
        self.assertFalse(replayed["applied"])
        self.assertEqual("waiting_external", replayed["state"])
        self.assertEqual([], self.engine.get_task(task_id)["receipts"])

    def test_submission_sequence_count_closes_its_file(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ResourceWarning)
            for sequence in range(3):
                entry = self.engine.store.append_submission({
                    "accepted": True,
                    "task_id": f"task-submission-{sequence}",
                })
                self.assertEqual(sequence + 1, entry["submission_seq"])
            gc.collect()

        submission_warnings = [
            item for item in caught
            if issubclass(item.category, ResourceWarning) and "submissions.jsonl" in str(item.message)
        ]
        self.assertEqual([], [str(item.message) for item in submission_warnings])
        self.assertEqual(3, len(self.engine.store.submission_facts()))


if __name__ == "__main__":
    unittest.main()
