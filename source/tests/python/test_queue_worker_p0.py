"""P0 tests for the explicit deterministic two-queue sequential worker."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.cli import handle_request  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.task_engine import ROUTE_CATEGORIES, TaskEngine  # noqa: E402


def add_input(right: int, *, left: int = 2) -> dict:
    """Build a valid deterministic addition input."""
    return {
        "side": "time",
        "a": {"time": {"dimension": 1, "values": left}},
        "b": {"time": {"dimension": 1, "values": right}},
    }


def queue_payload(*, steps=None, capability: str = "add", input_value=None, auto_execute: bool = False) -> dict:
    """Build a non-auto-executed queue task definition."""
    value = {"steps": steps} if steps is not None else (input_value if input_value is not None else add_input(3))
    return {"capability": capability, "input": value, "auto_execute": auto_execute}


class DeterministicIds:
    """Small persistent-context-free generator driven by queue sequence."""

    def __init__(self, prefix: str = "1764806400.123456") -> None:
        self.prefix = prefix
        self.contexts = []

    def __call__(self, context: dict) -> str:
        self.contexts.append(dict(context))
        return f"{self.prefix}-{context['sequence']:06d}-{context['host']}-{context['queue']}"


class QueueWorkerP0Tests(unittest.TestCase):
    """Exercise durable queue events, worker crashes and idempotent replay."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def engine(self, **kwargs) -> TaskEngine:
        """Open a fresh engine instance over the same durable root."""
        return TaskEngine(self.root, **kwargs)

    def submit(self, engine: TaskEngine, task_id: str = "task-q1", *, payload=None, **message):
        """Submit one task.submit message without executing it in the API."""
        return engine.queue_submit("message_queue", {
            "message_type": "task.submit",
            "task_id": task_id,
            "root_task_id": task_id,
            "payload": payload or queue_payload(),
            "idempotency_key": f"submit:{task_id}",
            **message,
        })

    def memory_lines(self) -> list[str]:
        """Return raw memory append lines to verify no duplicate side effects."""
        path = self.root / "memory.jsonl"
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []

    def queue_events(self, queue: str) -> list[dict]:
        """Read raw queue events, including recover and duplicate ack facts."""
        path = self.root / f"{queue}.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_eight_route_groups_and_deterministic_linked_ids(self):
        """All eight major/object groups validate; IDs use injected context."""
        self.assertEqual(8, len(ROUTE_CATEGORIES))
        ids = DeterministicIds()
        engine = self.engine(now=100, id_factory=ids, host="hostA")
        for index, route in enumerate(ROUTE_CATEGORIES):
            message = engine.queue_submit("message_queue", {
                "message_type": "knowledge.missing",
                "category": {**route, "capability": "segmentation", "action": "collect"},
                "payload": {"index": index},
            })
            self.assertEqual(route, {key: message["category"][key] for key in ("major", "object_type")})
            self.assertEqual("segmentation", message["category"]["capability"])
            self.assertEqual("collect", message["category"]["action"])
            self.assertEqual(100, message["logical_time"])
            self.assertEqual("logical:100", message["created_at"])
            self.assertEqual("hostA", message["host"])

        worker_engine = TaskEngine(self.root / "linked", now=100, id_factory=ids, host="hostA")
        submitted = self.submit(worker_engine, task_id="task-ids")
        self.assertEqual("1764806400.123456-000001-hostA-message_queue", submitted["message_id"])
        self.assertEqual("run-task-ids", submitted["run_id"])
        drained = worker_engine.worker_drain(now=100)
        self.assertEqual(3, drained["count"])
        task = worker_engine.get_task("task-ids")
        self.assertEqual(submitted["message_id"], task["message_id"])
        step = next(item for item in worker_engine.queue_view("execution_queue")["messages"] if item["message_type"] == "execution.step")
        self.assertEqual(task["extensions"]["worker_plan"]["steps"][0]["message_id"], step["message_id"])
        self.assertEqual(step["run_id"], submitted["run_id"])
        memory = worker_engine.store.get_memory(memory_id=task["extensions"]["current_result_id"])
        extensions = memory["envelope"]["extensions"]
        self.assertEqual(task["task_id"], extensions["task_id"])
        self.assertEqual(submitted["message_id"], extensions["message_id"])
        self.assertEqual(step["message_id"], extensions["step_message_id"])
        self.assertEqual(step["run_id"], extensions["run_id"])
        self.assertEqual(step["step_id"], extensions["step_id"])

        with self.assertRaises(StableError) as caught:
            engine.queue_submit("message_queue", {"category": {"major": "bad", "object_type": "logic", "capability": "x", "action": "y"}})
        self.assertEqual("INPUT_INVALID", caught.exception.code)

    def test_duplicate_delivery_and_ack_do_not_duplicate_task_or_memory(self):
        """Same idempotency key/content and explicit ID replay one submission."""
        engine = self.engine(now=5)
        first = self.submit(engine, task_id="task-dup")
        repeated = self.submit(engine, task_id="task-dup")
        self.assertTrue(repeated["duplicate"])
        self.assertEqual(first["message_id"], repeated["message_id"])
        explicit = {
            "message_id": "fixed-message-id", "message_type": "task.submit", "task_id": "task-explicit",
            "payload": queue_payload(), "logical_time": 7,
        }
        original = engine.queue_submit("message_queue", explicit)
        self.assertEqual("fixed-message-id", original["message_id"])
        self.assertTrue(engine.queue_submit("message_queue", {**explicit, "logical_time": 8})["duplicate"])
        with self.assertRaises(StableError) as caught:
            engine.queue_submit("message_queue", {**explicit, "payload": queue_payload(input_value=add_input(99))})
        self.assertEqual("MESSAGE_ID_CONFLICT", caught.exception.code)

        engine.worker_run_once("message_queue", now=5)
        tasks = engine._load_tasks()
        self.assertEqual({"task-dup"}, set(tasks))
        self.submit(engine, task_id="task-dup", message_id="redelivery-1", idempotency_key="redelivery:1", priority=100)
        duplicate_delivery = engine.worker_run_once("message_queue", now=5)
        self.assertEqual(1, duplicate_delivery["claimed"])
        self.assertTrue(duplicate_delivery["processed"][0]["duplicate"])
        self.assertEqual({"task-dup"}, set(engine._load_tasks()))

        # The other explicit task remains queued until its own worker pass.
        self.assertNotIn("task-explicit", engine._load_tasks())
        decompose_count = sum(
            event["event_type"] == "submit" and event["message"].get("message_type") == "execution.decompose"
            for event in self.queue_events("execution_queue")
        )
        self.assertEqual(1, decompose_count)

        engine.worker_drain(now=5)
        task = engine.get_task("task-dup")
        memory_before = self.memory_lines()
        queue_counts_before = {queue: len(self.queue_events(queue)) for queue in ("message_queue", "execution_queue")}
        message_id = first["message_id"]
        ack_again = engine.queue_ack("message_queue", message_id, "stale-token")
        self.assertTrue(ack_again["duplicate"])
        self.assertFalse(ack_again["applied"])
        replayed = engine.execute_task("task-dup")
        self.assertTrue(replayed["duplicate"])
        self.assertFalse(replayed["applied"])
        self.assertEqual(task["result"], replayed["result"])
        self.assertEqual(1, replayed["counts"]["total_steps"])
        self.assertEqual(memory_before, self.memory_lines())
        self.assertEqual(queue_counts_before, {queue: len(self.queue_events(queue)) for queue in ("message_queue", "execution_queue")})
        self.assertEqual(0, len(task["pending_effects"]))
        self.assertEqual(0, task["counts"]["external_effects"])

    def test_crashed_unacked_submit_and_decompose_recover_after_restart(self):
        """Lease timeout and a new engine instance replay without duplicates."""
        engine = self.engine(now=0)
        submitted = self.submit(engine, task_id="task-crash")
        claimed = engine.queue_claim("message_queue", worker="dead-worker", now=10, lease_seconds=5)["messages"][0]
        self.assertEqual(submitted["message_id"], claimed["message_id"])
        restarted = self.engine(now=16, host="hostB")
        reclaimed = restarted.queue_claim("message_queue", worker="recovery-worker", now=16, lease_seconds=30)["messages"][0]
        self.assertEqual(2, reclaimed["attempt"])
        self.assertNotEqual(claimed["lease_token"], reclaimed["lease_token"])
        restarted.queue_recover("message_queue", now=16, message_ids=[submitted["message_id"]], reason="simulated_crash")
        message_report = restarted.worker_run_once("message_queue", worker="recovery-worker", now=16)
        self.assertEqual(1, message_report["count"])
        self.assertFalse(message_report["processed"][0]["duplicate"])
        self.assertEqual(0, restarted.worker_run_once("message_queue", now=16)["claimed"])

        decompose = next(item for item in restarted.queue_view("execution_queue")["messages"] if item["message_type"] == "execution.decompose")
        restarted.queue_claim("execution_queue", worker="dead-worker", now=16, lease_seconds=1)
        # A second worker cannot steal an unexpired lease.
        self.assertEqual(0, restarted.worker_run_once("execution_queue", worker="other", now=16)["claimed"])
        recovery = restarted.queue_recover("execution_queue", now=18)
        self.assertEqual(1, recovery["count"])
        drained = self.engine(now=18).worker_drain(worker="new-instance", now=18)
        self.assertGreaterEqual(drained["count"], 2)
        task = self.engine(now=18).get_task("task-crash")
        self.assertEqual("succeeded", task["state"])
        self.assertEqual(1, task["counts"]["total_steps"])
        self.assertEqual(1, len(task["completed_steps"]))
        self.assertEqual(1, len(self.memory_lines()))
        self.assertEqual(decompose["task_id"], task["task_id"])
        self.assertEqual(submitted["message_id"], task["message_id"])
        recover_events = [event for event in self.queue_events("execution_queue") if event["event_type"] == "recover"]
        self.assertTrue(recover_events)
        self.assertEqual("lease_expired", recover_events[-1]["message"]["last_recovery_reason"])

    def test_step_crash_after_memory_commit_recovers_without_new_side_effect(self):
        """A failure after result append but before task save is replayable."""
        engine = self.engine(now=2)
        self.submit(engine, task_id="task-partial")
        engine.worker_run_once("message_queue", now=2)
        engine.worker_run_once("execution_queue", now=2)  # decompose
        step_message = next(item for item in engine.queue_view("execution_queue")["messages"] if item["message_type"] == "execution.step")

        original_store_result = engine._store_successful_result
        injected = {"failed": False}

        def fail_after_result_append(task, result, correction, **kwargs):
            ref = original_store_result(task, result, correction, **kwargs)
            if not injected["failed"]:
                injected["failed"] = True
                raise OSError("injected worker crash after result append")
            return ref

        with mock.patch.object(engine, "_store_successful_result", side_effect=fail_after_result_append):
            with self.assertRaises(OSError):
                engine.worker_run_once("execution_queue", now=2)
        self.assertTrue(injected["failed"])
        persisted = engine.get_task("task-partial")
        self.assertEqual("running", persisted["state"])
        self.assertEqual(0, persisted["extensions"]["worker_plan"]["cursor"])
        memory_before = self.memory_lines()

        restarted = self.engine(now=62)
        report = restarted.worker_run_once("execution_queue", worker="recovery", now=62, lease_seconds=30)
        self.assertEqual(1, report["claimed"])
        outcome = report["processed"][0]
        self.assertTrue(outcome["duplicate"])
        self.assertFalse(outcome["applied"])
        task = restarted.get_task("task-partial")
        self.assertEqual("succeeded", task["state"])
        self.assertEqual(1, task["counts"]["total_steps"])
        self.assertEqual(1, task["extensions"]["worker_plan"]["cursor"])
        self.assertEqual(memory_before, self.memory_lines())
        self.assertEqual(step_message["message_id"], task["extensions"]["worker_step_message_id"])

        # ACK replay is idempotent and appends no second acknowledgement.
        ack_events_before = sum(event["event_type"] == "ack" for event in self.queue_events("execution_queue"))
        duplicate_ack = restarted.queue_ack("execution_queue", step_message["message_id"], "old-token")
        self.assertTrue(duplicate_ack["duplicate"])
        self.assertEqual(ack_events_before, sum(event["event_type"] == "ack" for event in self.queue_events("execution_queue")))

    def test_decompose_crash_after_step_enqueue_reuses_deterministic_message(self):
        """A crash between step append and plan save does not duplicate steps."""
        engine = self.engine(now=0)
        steps = [
            {"step_id": "one", "input": add_input(1)},
            {"step_id": "two", "input": add_input(2)},
        ]
        self.submit(engine, task_id="task-decompose", payload=queue_payload(steps=steps))
        engine.worker_run_once("message_queue", now=0)

        original_save = engine._save_tasks
        injected = {"failed": False}

        def fail_after_first_step_enqueue(tasks):
            plan = tasks["task-decompose"]["extensions"].get("worker_plan") or {}
            if not injected["failed"] and any(step.get("message_id") for step in plan.get("steps", [])):
                injected["failed"] = True
                raise OSError("injected decompose crash before plan linkage save")
            return original_save(tasks)

        with mock.patch.object(engine, "_save_tasks", side_effect=fail_after_first_step_enqueue):
            with self.assertRaises(OSError):
                engine.worker_run_once("execution_queue", now=0)
        self.assertTrue(injected["failed"])
        step_submits_before = [
            event for event in self.queue_events("execution_queue")
            if event["event_type"] == "submit" and event["message"].get("message_type") == "execution.step"
        ]
        self.assertEqual(1, len(step_submits_before))

        restarted = self.engine(now=61)
        recovered = restarted.queue_recover("execution_queue", now=61, message_ids=[step_submits_before[0]["message"].get("parent_message_id")])
        self.assertEqual(1, recovered["count"])
        drained = restarted.worker_drain(worker="recovery", now=61)
        self.assertGreaterEqual(drained["count"], 3)
        step_submits_after = [
            event for event in self.queue_events("execution_queue")
            if event["event_type"] == "submit" and event["message"].get("message_type") == "execution.step"
        ]
        self.assertEqual(2, len(step_submits_after))
        task = restarted.get_task("task-decompose")
        self.assertEqual("succeeded", task["state"])
        self.assertEqual(2, task["counts"]["total_steps"])
        self.assertEqual(2, len(self.memory_lines()))

    def test_sequential_steps_across_worker_instances_and_late_duplicates(self):
        """Only the cursor step runs; restart and old deliveries are no-ops."""
        engine = self.engine(now=0)
        steps = [
            {"step_id": "first", "capability": "add", "input": add_input(3)},
            {"step_id": "second", "capability": "add", "input": add_input(10)},
        ]
        self.submit(engine, task_id="task-seq", payload=queue_payload(steps=steps))
        engine.worker_run_once("message_queue", now=1)
        engine.worker_run_once("execution_queue", now=1)
        messages = [item for item in engine.queue_view("execution_queue")["messages"] if item["message_type"] == "execution.step"]
        self.assertEqual(["first", "second"], [item["step_id"] for item in messages])
        second = messages[1]

        # Direct out-of-order execution is rejected before any step runs.
        with self.assertRaises(StableError) as caught:
            engine._worker_step_locked(second)
        self.assertEqual("MESSAGE_STATE_INVALID", caught.exception.code)

        # The later queued step is filtered by the durable sequential cursor.
        blocked = engine.worker_run_once("execution_queue", now=1)
        self.assertEqual("first", blocked["processed"][0]["step_id"])
        after_first = engine.get_task("task-seq")
        self.assertEqual("queued", after_first["state"])
        self.assertEqual(1, after_first["extensions"]["worker_plan"]["cursor"])
        self.assertEqual(1, after_first["counts"]["total_steps"])

        restarted = self.engine(now=2)
        second_report = restarted.worker_run_once("execution_queue", now=2)
        self.assertEqual("second", second_report["processed"][0]["step_id"])
        final = restarted.get_task("task-seq")
        self.assertEqual("succeeded", final["state"])
        self.assertEqual(12, final["result"]["result_component"])
        self.assertEqual(2, final["counts"]["total_steps"])
        self.assertEqual(["first", "second"], final["completed_steps"])
        self.assertEqual(2, len(final["result_refs"]))
        self.assertEqual(2, len(self.memory_lines()))
        self.assertEqual(0, final["counts"]["external_effects"])
        self.assertEqual([], final["pending_effects"])

        # Reinsert/redeliver the old first message with the same deterministic
        # step idempotency key. It must not create a third step or calculation.
        duplicate_step = restarted.queue_submit("execution_queue", {
            "message_type": "execution.step", "task_id": "task-seq", "root_task_id": "task-seq",
            "parent_task_id": None, "parent_message_id": messages[0]["parent_message_id"],
            "step_id": "first", "run_id": messages[0]["run_id"], "priority": 0,
            "capability": "add", "step_index": 0, "step_count": 2,
            "payload": {"capability": "add", "input": add_input(3), "step_index": 0, "step_count": 2},
            "idempotency_key": "step:task-seq:first:0",
        })
        self.assertTrue(duplicate_step["duplicate"])
        memory_before = self.memory_lines()
        replay = restarted.worker_drain(now=3)
        self.assertEqual(0, replay["count"])
        self.assertEqual(memory_before, self.memory_lines())
        self.assertEqual("succeeded", restarted.get_task("task-seq")["state"])

    def test_external_capability_pauses_without_model_or_search(self):
        """Unknown work creates only the existing host effect request, no call."""
        engine = self.engine(now=0)
        self.submit(engine, task_id="task-external", payload=queue_payload(capability="unknown.capability", input_value={"value": 1}))
        result = engine.worker_drain(now=0)
        self.assertEqual(3, result["count"])
        task = engine.get_task("task-external")
        self.assertEqual("waiting_external", task["state"])
        self.assertEqual(1, len(task["pending_effects"]))
        self.assertEqual(1, task["counts"]["external_effects"])
        self.assertFalse(task["pending_effects"][0]["details"]["model_called"])
        self.assertEqual(0, len(self.memory_lines()))
        self.assertEqual(0, engine.worker_drain(now=0)["count"])

    def test_cli_worker_command_and_submit_task_default_unchanged(self):
        """worker is exposed through the normal envelope; auto-execute remains."""
        legacy_root = self.root / "legacy"
        legacy_engine = TaskEngine(legacy_root, now=9)
        legacy = legacy_engine.submit_task({"capability": "add", "input": add_input(4)})
        self.assertEqual("succeeded", legacy["state"])
        self.assertEqual(6, legacy["result"]["result_component"])
        self.assertEqual(1, legacy["counts"]["total_steps"])
        # Historical auto-execute queue entries are only acknowledged as duplicates.
        legacy_replay = TaskEngine(legacy_root).worker_drain(now=9)
        self.assertEqual(2, legacy_replay["count"])
        self.assertTrue(all(item["duplicate"] for item in legacy_replay["processed"]))
        self.assertEqual(1, TaskEngine(legacy_root).get_task(legacy["task_id"])["counts"]["total_steps"])

        deferred_root = self.root / "deferred"
        deferred_engine = TaskEngine(deferred_root, now=9)
        deferred = deferred_engine.submit_task({"capability": "add", "input": add_input(4), "auto_execute": False})
        self.assertEqual("queued", deferred["state"])
        deferred_report = deferred_engine.worker_drain(now=9)
        self.assertEqual(3, deferred_report["count"])
        self.assertEqual("succeeded", deferred_engine.get_task(deferred["task_id"])["state"])

        cli_root = self.root / "cli"
        root = str(cli_root)
        submitted = handle_request({
            "id": "cli-submit", "command": "queue.submit",
            "payload": {"state_root": root, "queue": "message_queue", "message": {
                "message_type": "task.submit", "task_id": "task-cli",
                "payload": queue_payload(),
            }},
        })
        self.assertNotEqual("error", submitted["kind"], submitted)
        response = handle_request({
            "id": "cli-worker", "command": "worker",
            "payload": {"state_root": root, "mode": "drain", "now": 9, "worker": "cli-worker"},
        })
        self.assertEqual("worker", response["kind"], response)
        self.assertEqual(3, response["payload"]["count"])
        self.assertTrue(response["payload"]["exhausted"])
        task_response = handle_request({"id": "cli-task", "command": "task.get", "payload": {"state_root": root, "task_id": "task-cli"}})
        self.assertEqual("succeeded", task_response["payload"]["state"])

        once = handle_request({"id": "cli-once", "command": "worker", "payload": {"state_root": root, "mode": "run_once", "queue": "execution_queue", "now": 9}})
        self.assertEqual("worker", once["kind"], once)
        self.assertEqual(0, once["payload"]["claimed"])


if __name__ == "__main__":
    unittest.main()
