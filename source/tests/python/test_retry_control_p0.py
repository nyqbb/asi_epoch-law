"""P0 deterministic retry, cancellation and operations-view controls."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402
from superintelligence.validation import validate_named  # noqa: E402


def add_input(right: int = 3) -> dict:
    """Build a valid deterministic addition input."""
    return {
        "side": "time",
        "a": {"time": {"dimension": 1, "values": 2}},
        "b": {"time": {"dimension": 1, "values": right}},
    }


class RetryControlP0Tests(unittest.TestCase):
    """Inject transient/permanent failures at the execution boundary."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.now = 100
        self.engine = TaskEngine(self.root, now=lambda: self.now)

    def tearDown(self):
        self.temp.cleanup()

    def submit(self, **overrides) -> dict:
        """Submit a non-auto-executed local task with explicit retry policy."""
        payload = {
            "capability": "add",
            "input": add_input(),
            "auto_execute": False,
            "retry_policy": {
                "base_backoff": 5,
                "max_backoff": 20,
                "max_attempts": 4,
            },
        }
        payload.update(overrides)
        return self.engine.submit_task(payload)

    def fail_executions(self, *codes: str):
        """Patch only deterministic capability execution with stable errors."""
        return mock.patch(
            "superintelligence.task_engine.execute_operation",
            side_effect=[StableError(code, code, "/injected") for code in codes],
        )

    def test_backoff_not_due_then_due_retry_and_exponential_cap(self):
        """First delays are 5/10/20/20 and no work runs before deadline."""
        submitted = self.submit()
        task_id = submitted["task_id"]
        with self.fail_executions("EXTERNAL_TIMEOUT", "EXTERNAL_TIMEOUT", "EXTERNAL_TIMEOUT", "EXTERNAL_TIMEOUT") as operation:
            first = self.engine.execute_task(task_id, now=100)
            persisted = self.engine._load_tasks()[task_id]
            self.assertTrue(validate_named(persisted, "task").valid)
            self.assertEqual("queued", first["state"])
            self.assertEqual(1, first["extensions"]["attempt"])
            self.assertEqual(105, first["extensions"]["next_retry_at"])
            self.assertEqual(0, first["extensions"]["retry_count"])
            before = operation.call_count
            blocked = self.engine.execute_task(task_id, now=104)
            self.assertTrue(blocked["retry_delayed"])
            self.assertFalse(blocked["applied"])
            self.assertEqual(before, operation.call_count)
            worker_blocked = self.engine.worker_run_once("execution_queue", now=104)
            self.assertEqual(0, worker_blocked["claimed"])
            self.assertEqual(before, operation.call_count)

            due = self.engine.retry_due(now=104)
            self.assertEqual([], due["task_ids"])
            due = self.engine.retry_due(now=105)
            self.assertEqual([task_id], due["task_ids"])
            second = self.engine.execute_task(task_id, now=105)
            self.assertEqual(115, second["extensions"]["next_retry_at"])
            self.assertEqual(2, second["extensions"]["attempt"])

            self.engine.retry_due(now=115)
            third = self.engine.execute_task(task_id, now=115)
            self.assertEqual(135, third["extensions"]["next_retry_at"])
            self.assertEqual(3, third["extensions"]["attempt"])

            self.engine.retry_due(now=135)
            fourth = self.engine.execute_task(task_id, now=135)
            self.assertEqual("terminated", fourth["state"])
            self.assertEqual("EXTERNAL_TIMEOUT", fourth["terminal_reason"])
            self.assertEqual("retry_attempts_exhausted", fourth["extensions"]["terminal_cause"])
            self.assertEqual(4, fourth["extensions"]["attempt"])
            self.assertEqual(4, len(fourth["extensions"]["retry_history"]))
            self.assertIsNotNone(fourth["extensions"]["terminal_audit_ref"])
            self.assertEqual(0, len(fourth["pending_effects"]))
            self.assertIn("task.retry_exhausted", [event["event_type"] for event in fourth["extensions"]["operation_events"]])
            with self.assertRaises(StableError) as caught:
                self.engine.execute_task(task_id, now=1000)
            self.assertEqual("TASK_TERMINAL", caught.exception.code)
            self.assertEqual(4, operation.call_count)

    def test_persistent_timeout_terminates_without_infinite_loop(self):
        """A logical deadline stops even when retries remain."""
        submitted = self.submit(
            budget={"timeout_steps": 12},
            retry_policy={
                "base_backoff": 1, "max_backoff": 4, "max_attempts": 10,
                "timeout_steps": 12,
            },
        )
        task_id = submitted["task_id"]
        with self.fail_executions("EXTERNAL_TIMEOUT", "EXTERNAL_TIMEOUT"):
            first = self.engine.execute_task(task_id, now=100)
            self.assertEqual(112, first["extensions"]["timeout_at"])
            second = self.engine.execute_task(task_id, now=101)
            self.assertEqual("queued", second["state"])
            self.assertEqual(103, second["extensions"]["next_retry_at"])
            third = self.engine.execute_task(task_id, now=112)
        self.assertEqual("terminated", third["state"])
        self.assertEqual("TASK_TIMEOUT", third["terminal_reason"])
        self.assertFalse(third["error"]["retryable"])
        self.assertEqual("timeout", third["extensions"]["terminal_cause"])
        self.assertIsNone(third["extensions"]["next_retry_at"])
        persisted = TaskEngine(self.root, now=200).get_task(task_id)
        self.assertEqual("terminated", persisted["state"])
        self.assertEqual("TASK_TIMEOUT", persisted["terminal_error"]["code"])
        with self.assertRaises(StableError):
            TaskEngine(self.root, now=200).retry_task(task_id, now=200)

    def test_nonretryable_and_unknown_errors_stop_immediately(self):
        """Catalog classification fails closed and never schedules backoff."""
        for index, code in enumerate(("JSON_INVALID", "FUTURE_UNKNOWN_CODE")):
            with self.subTest(code=code):
                engine = TaskEngine(self.root / code, now=10)
                submitted = engine.submit_task({
                    "capability": "add", "input": add_input(), "auto_execute": False,
                    "retry_policy": {"max_attempts": 5, "base_backoff": 2},
                })
                with mock.patch(
                    "superintelligence.task_engine.execute_operation",
                    side_effect=StableError(code, "permanent", "/injected", retryable=True),
                ):
                    result = engine.execute_task(submitted["task_id"], now=10)
                self.assertEqual("failed", result["state"])
                classification = result["extensions"]["last_error_classification"]
                self.assertFalse(classification["retryable"])
                self.assertEqual("unknown" if code == "FUTURE_UNKNOWN_CODE" else "permanent", classification["category"])
                self.assertEqual(code == "JSON_INVALID", classification["known"])
                self.assertTrue(result["error"]["retryable"])  # Raised flag retained; not trusted.
                self.assertIsNone(result["extensions"]["next_retry_at"])
                self.assertEqual(1, result["extensions"]["attempt"])
                with self.assertRaises(StableError) as caught:
                    engine.retry_task(submitted["task_id"], now=11)
                self.assertEqual("TASK_STATE_TRANSITION_INVALID", caught.exception.code)
                forced = engine.retry_task(submitted["task_id"], now=11, force=True)
                self.assertTrue(forced["retry_scheduled"])
                self.assertEqual(11, forced["extensions"]["next_retry_at"])
                retry_messages = [
                    message for message in engine.queue_view("execution_queue")["messages"]
                    if message.get("idempotency_key", "").startswith("retry:")
                ]
                self.assertTrue(retry_messages)

    def test_cancel_queued_waiting_and_running_is_idempotent(self):
        """All active states use legal cancellation and terminal state is stable."""
        queued = self.engine.submit_task({
            "task_id": "task-cancel-queued", "capability": "add",
            "input": add_input(), "auto_execute": False,
        })
        first = self.engine.cancel_task(queued["task_id"], "stop queued", now=101)
        self.assertTrue(first["applied"])
        self.assertEqual("cancelled", first["state"])
        duplicate = self.engine.cancel_task({"task_id": queued["task_id"], "reason": "different reason", "now": 102})
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual("stop queued", duplicate["extensions"]["cancel_reason"])
        self.assertEqual(0, self.engine.worker_run_once("execution_queue", now=103)["claimed"])

        waiting = self.engine.submit_task({
            "task_id": "task-cancel-waiting", "capability": "external.ai.request", "input": {},
        })
        self.assertEqual("waiting_external", waiting["state"])
        cancelled_waiting = self.engine.cancel_task(waiting["task_id"], now=104)
        self.assertEqual("cancelled", cancelled_waiting["state"])
        self.assertEqual([], cancelled_waiting["pending_effects"])
        self.assertEqual("cancelled", cancelled_waiting["completed_effects"][-1]["status"])
        self.assertEqual("cancelled", self.engine.get_task(waiting["task_id"])["state"])

        running = self.engine.submit_task({
            "task_id": "task-cancel-running", "capability": "add",
            "input": add_input(), "auto_execute": False,
        })
        tasks = self.engine._load_tasks()
        tasks[running["task_id"]]["state"] = "running"
        self.engine._save_tasks(tasks)
        cancelled_running = self.engine.cancel_task(running["task_id"], now=105)
        self.assertEqual("cancelled", cancelled_running["state"])

        lease_task = self.engine.submit_task({
            "task_id": "task-cancel-leased", "capability": "add",
            "input": add_input(), "auto_execute": False,
        })
        leased = self.engine.queue_claim("execution_queue", worker="lease-worker", now=100, limit=10)["messages"]
        self.assertTrue(leased)
        self.engine.cancel_task(lease_task["task_id"], now=106)
        cancelled_ack = self.engine.queue_ack(
            "execution_queue", leased[0]["message_id"], leased[0]["lease_token"],
        )
        self.assertTrue(cancelled_ack["duplicate"])
        self.assertFalse(cancelled_ack["applied"])

        succeeded = self.engine.submit_task({"capability": "add", "input": add_input()})
        preserved = self.engine.cancel_task(succeeded["task_id"], now=106)
        self.assertFalse(preserved["applied"])
        self.assertTrue(preserved["ignored"])
        self.assertEqual("succeeded", preserved["state"])

    def test_worker_claim_and_restart_preserve_retry_deadline(self):
        """Direct queue claims and fresh engines enforce the same next_retry_at."""
        submitted = self.submit()
        task_id = submitted["task_id"]
        with self.fail_executions("EXTERNAL_TIMEOUT"):
            self.engine.execute_task(task_id, now=100)
        early = self.engine.queue_claim("execution_queue", now=104)
        self.assertEqual([], early["messages"])
        restarted = TaskEngine(self.root, now=105)
        due = restarted.queue_claim("execution_queue", now=105, limit=10)
        retry_message = next(item for item in due["messages"] if item.get("idempotency_key", "").startswith("retry:"))
        self.assertEqual(task_id, retry_message["task_id"])
        self.assertEqual(1, retry_message["attempt"])

    def test_worker_retry_reaches_success_after_backoff(self):
        """A due attempt-scoped queue message is processed and acked once."""
        submitted = self.submit()
        task_id = submitted["task_id"]
        with mock.patch(
            "superintelligence.task_engine.execute_operation",
            side_effect=[StableError("EXTERNAL_TIMEOUT", "timeout", "/injected"), {"result_component": 5}],
        ):
            first = self.engine.execute_task(task_id, now=100)
            self.assertEqual("queued", first["state"])
            report = self.engine.worker_drain(now=105)
        self.assertGreaterEqual(report["count"], 2)
        self.assertEqual("succeeded", report["processed"][-1]["state"])
        persisted = self.engine.get_task(task_id)
        self.assertEqual("succeeded", persisted["state"])
        self.assertEqual(2, persisted["extensions"]["attempt"])
        self.assertEqual(1, persisted["extensions"]["retry_count"])
        self.assertIsNone(persisted["extensions"]["next_retry_at"])

    def test_worker_respects_backoff_and_view_has_commands_budget_events_and_no_secrets(self):
        """The read-only projection explains when retry/cancel are legal."""
        submitted = self.engine.submit_task({
            "capability": "add", "input": add_input(), "auto_execute": False,
            "retry_policy": {"base_backoff": 7, "max_backoff": 7, "max_attempts": 2},
        })
        task_id = submitted["task_id"]
        # Simulate a legacy snapshot containing a credential-like field; the
        # outward projection must redact it even though new submissions reject
        # such fields before persistence.
        tasks = self.engine._load_tasks()
        tasks[task_id]["openai"] = {
            "model": "host-model", "params": {"temperature": 0},
            "api_key": "sk-should-not-leak",
        }
        self.engine._save_tasks(tasks)
        before = (self.root / "tasks.json").read_text(encoding="utf-8")
        early_view = self.engine.task_view(task_id, now=100)
        self.assertIn("task.cancel", early_view["available_commands"])
        self.assertNotIn("task.retry", early_view["available_commands"])
        self.assertEqual("queued", early_view["state"])
        self.assertIn("max_steps", early_view["budget"])
        self.assertEqual(7, early_view["retry_policy"]["base_backoff"])
        self.assertTrue(early_view["events"])
        self.assertEqual(before, (self.root / "tasks.json").read_text(encoding="utf-8"))

        with self.fail_executions("EXTERNAL_TIMEOUT"):
            failed = self.engine.execute_task(task_id, now=100)
        waiting = self.engine.task_view(task_id, now=101)
        self.assertFalse(waiting["retry_due"])
        self.assertNotIn("task.execute", waiting["available_commands"])
        self.assertIn("task.retry_due", waiting["available_commands"])
        self.assertEqual(107, waiting["next_retry_at"])
        self.assertEqual("<redacted>", waiting["openai"]["api_key"])
        self.assertNotIn("sk-should-not-leak", str(waiting))
        self.assertEqual([], waiting["pending_effects"])

        report = self.engine.worker_run_once("execution_queue", now=106)
        self.assertEqual(0, report["claimed"])
        due_view = self.engine.task_view(task_id, now=107)
        self.assertTrue(due_view["retry_due"])
        self.assertIn("task.execute", due_view["available_commands"])
        self.assertIn("task.retry_due", due_view["available_commands"])


if __name__ == "__main__":
    unittest.main()
