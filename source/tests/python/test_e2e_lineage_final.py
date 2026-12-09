"""Scenario-specific full ID/version/event lineage for the remaining E2E gates.

The older supplemental tests prove several scenario capabilities, but their
assertions do not cover the complete queue/task/step/run/version/memory chain.
Every test here therefore submits its own real ``TaskEngine`` plan and executes
the capability named by the E2E scenario through an explicitly registered
``step_handlers`` callable (or the real receipt/correction state machine where
that is the scenario operation).

Persisted parent IDs are the causal links available in this implementation.
There is no separate ``causation_id`` column; tests never invent one.  Missing
knowledge/rule/logic/code versions are recorded as ``unknown_not_fabricated``.
"""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = ROOT / "python"
TESTS_ROOT = ROOT / "tests" / "python"
sys.path.insert(0, str(PYTHON_ROOT))
sys.path.insert(0, str(TESTS_ROOT))

from superintelligence import adapters, prompts, resource_report, spacetime  # noqa: E402
from superintelligence.cli import handle_request  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.logic_registry import LogicRegistry  # noqa: E402
from superintelligence.segmentation import segment, segment_stream  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402
import test_cross_language as cross_language  # noqa: E402
import test_e2e_acceptance as acceptance  # noqa: E402

LINEAGE_EVIDENCE_DIR = ROOT / "shared" / "acceptance" / "evidence" / "lineage"
UNKNOWN = "unknown_not_fabricated"


def add_payload(left: int = 2, right: int = 3) -> dict:
    """Return a valid exact integer addition input."""
    return {
        "side": "time",
        "a": {"time": {"dimension": 1, "values": left}},
        "b": {"time": {"dimension": 1, "values": right}},
    }


def source_sha256(module_name: str) -> str:
    """Return an actual source digest for code-version evidence."""
    path = PYTHON_ROOT / "superintelligence" / f"{module_name}.py"
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_versions(*module_names: str) -> dict[str, str]:
    """Return separate observed source digests for every executed module."""
    return {name: source_sha256(name) for name in module_names}


class E2ELineageFinalTests(unittest.TestCase):
    """Sixteen real scenario chains for E2E-01/02/03/05/06/08/09/11/12/16/17/20/22/23/24."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = RecordStore(self.root)
        self.handlers: dict[str, callable] = {}
        self.engine = TaskEngine(self.root, now=10, step_handlers=self.handlers)
        # Reuse the battle-tested primary lineage assertions, but attach them
        # to this isolated scenario root rather than inheriting 24 test methods.
        self.primary = acceptance.E2EAcceptanceTests("test_e2e_01_index_loop")
        self.primary.root = self.root
        self.primary.store = self.store
        self.primary.engine = self.engine
        self.evidence: dict[str, object] = {}

    def handler(self, name: str, function) -> None:
        """Register one explicit, trusted in-process scenario operation."""
        self.handlers[name] = function
        self.engine.step_handlers[name] = function

    def submit_plan(
        self,
        number: int,
        steps: list[dict],
        *,
        task_id: str | None = None,
        result_version: str | None = None,
        versions: dict | None = None,
        retry_policy: dict | None = None,
        budget: dict | None = None,
        run_id: str | None = None,
    ) -> tuple[str, dict]:
        """Submit an ordered plan through message_queue and persist its IDs."""
        task_id = task_id or f"task-e2e{number:02d}-lineage"
        run_id = run_id or f"run-e2e{number:02d}-lineage"
        for index, step in enumerate(steps):
            step.setdefault("step_id", f"e2e{number:02d}-step-{index + 1}")
            if index and "parent_step_id" not in step:
                step["parent_step_id"] = steps[index - 1]["step_id"]
        payload = {
            "task_id": task_id,
            "capability": steps[0]["capability"],
            "auto_execute": False,
            "input": {"steps": steps},
            "result_version": result_version or f"e2e{number:02d}-result-v1",
            "step_version": f"e2e{number:02d}-step-v1",
            "versions": versions or {},
        }
        if retry_policy is not None:
            payload["retry_policy"] = retry_policy
        if budget is not None:
            payload["budget"] = budget
        submission = self.engine.queue_submit("message_queue", {
            "message_type": "task.submit",
            "task_id": task_id,
            "root_task_id": task_id,
            "run_id": run_id,
            "idempotency_key": f"e2e{number:02d}-{task_id}-submit",
            "payload": payload,
        })
        return task_id, submission

    def drain(self, now: int = 11) -> dict:
        """Drain both queues with the same explicit logical clock."""
        report = self.engine.worker_drain(now=now)
        self.primary.engine = self.engine
        return report

    def run_plan(self, number: int, steps: list[dict], **kwargs) -> tuple[str, dict]:
        """Submit, drain and require terminal success for a straightforward chain."""
        task_id, submission = self.submit_plan(number, steps, **kwargs)
        drained = self.drain()
        task = self.engine.get_task(task_id)
        self.assertEqual("succeeded", task["state"], task.get("error"))
        self.assertGreaterEqual(drained["count"], 3)
        memory_before = len(self.store.query("memory", view="all", limit=0)["records"])
        replay = self.engine.execute_task(task_id, now=12)
        self.assertTrue(replay["duplicate"], replay)
        self.assertFalse(replay["applied"], replay)
        self.assertEqual(memory_before,
                         len(self.store.query("memory", view="all", limit=0)["records"]))
        self.evidence["submission"] = submission
        self.evidence["duplicate_replay"] = {
            "duplicate": True, "applied": False,
            "memory_count_unchanged": memory_before,
        }
        return task_id, task

    def current_task_from_disk(self, task_id: str) -> dict:
        """Read the task while a handler already holds the engine lock."""
        tasks = json.loads((self.root / "tasks.json").read_text(encoding="utf-8"))
        return tasks[task_id]

    def _raw_queue_events(self) -> dict[str, list[dict]]:
        result = {}
        for queue in ("message_queue", "execution_queue"):
            path = self.root / f"{queue}.jsonl"
            events = ([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                       if line.strip()] if path.is_file() else [])
            result[queue] = events
        return result

    def finish_lineage(
        self,
        number: int,
        task_ids: str | list[str],
        *,
        expected_versions: dict[str, object] | None = None,
        actual_versions: dict[str, object] | None = None,
        require_memory_run: bool = True,
        extra: dict | None = None,
    ) -> dict:
        """Assert and persist the complete chain for one or more real tasks."""
        if isinstance(task_ids, str):
            task_ids = [task_ids]
        probe = acceptance.Probe(self.primary, f"E2E-{number:02d}")
        self.primary.engine = self.engine
        lineage = self.primary._lineage(
            probe,
            expected_versions=expected_versions,
            require_memory_run=require_memory_run,
        )
        queues = self._raw_queue_events()
        causal = {}
        for queue, events in queues.items():
            self.assertEqual(list(range(1, len(events) + 1)),
                             [event["event_seq"] for event in events], queue)
            submitted: dict[str, dict] = {}
            submit_sequences = []
            for event in events:
                self.assertEqual(queue, event["queue"])
                message = event.get("message") or {}
                if event["event_type"] == "submit":
                    message_id = message["message_id"]
                    self.assertNotIn(message_id, submitted)
                    submitted[message_id] = message
                    submit_sequences.append(message["sequence"])
                    self.assertTrue(message.get("task_id"))
                    self.assertTrue(message.get("run_id"))
                elif event["event_type"] != "restore":
                    self.assertIn(message.get("message_id"), submitted,
                                   (queue, event["event_seq"]))
            self.assertEqual(list(range(1, len(submit_sequences) + 1)), submit_sequences)
            causal[queue] = [{
                "event_seq": event["event_seq"],
                "event_type": event["event_type"],
                "event_uid": event.get("event_uid"),
                "message_id": (event.get("message") or {}).get("message_id"),
            } for event in events]

        task_reports = {}
        for task_id in task_ids:
            task = self.engine.get_task(task_id)
            extensions = task["extensions"]
            identity = extensions["identity"]
            self.assertTrue(identity["task_uid"])
            self.assertTrue(identity["run_uid"])
            self.assertEqual(task_id, task["task_id"])
            self.assertEqual(extensions.get("run_id") or identity["run_id"],
                             identity["run_id"])
            root_message = self._find_submit(queues, "message_queue", task["message_id"])
            decompose = self._find_submit(queues, "execution_queue",
                                          task["execution_message_id"])
            self.assertEqual("task.submit", root_message["message_type"])
            self.assertIsNone(root_message.get("parent_message_id"))
            self.assertEqual(task["message_id"], decompose["parent_message_id"])
            self.assertEqual(root_message["run_id"], decompose["run_id"])
            plan = extensions.get("worker_plan") or {}
            plan_steps = plan.get("steps") or []
            self.assertEqual(task["completed_steps"],
                             [step["step_id"] for step in plan_steps])
            step_reports = []
            previous_step_id = None
            for index, step in enumerate(plan_steps):
                step_id = step["step_id"]
                self.assertTrue(step["step_uid"])
                self.assertTrue(step["message_id"])
                message = self._find_submit(queues, "execution_queue", step["message_id"])
                self.assertEqual("execution.step", message["message_type"])
                self.assertEqual(task_id, message["task_id"])
                self.assertEqual(step_id, message["step_id"])
                self.assertEqual(step["step_uid"], message["step_uid"])
                self.assertEqual(decompose["message_id"], message["parent_message_id"])
                self.assertEqual(decompose["run_id"], message["run_id"])
                if index:
                    # Plans in this suite explicitly declare the preceding
                    # step as parent; this is a real persisted step causal link.
                    self.assertEqual(previous_step_id, step.get("parent_step_id"))
                    self.assertEqual(previous_step_id, message.get("parent_step_id"))
                else:
                    self.assertIsNone(step.get("parent_step_id"))
                memories = [row for row in lineage["memory_lineage"]
                            if row["task_id"] == task_id and row["step_id"] == step_id]
                self.assertTrue(memories, f"missing result memory for {task_id}/{step_id}")
                system_memories = [row for row in memories if row["step_message_id"]]
                self.assertTrue(system_memories,
                                f"missing task result memory for {task_id}/{step_id}")
                for memory in system_memories:
                    self.assertEqual(step["message_id"], memory["step_message_id"])
                    self.assertEqual(plan["run_id"], memory["run_id"])
                    self.assertTrue(memory["memory_id"])
                    self.assertEqual(identity["task_uid"], memory["task_uid"])
                    self.assertTrue(memory["run_uid"])
                    if memory["version"] is None:
                        self.assertEqual(UNKNOWN, memory["version_status"])
                    else:
                        self.assertEqual("explicit", memory["version_status"])
                auxiliary = [row for row in memories if not row["step_message_id"]]
                for memory in auxiliary:
                    # Reference-resolver and scenario-authored audit memories
                    # are real linked task/step records, but this implementation
                    # does not inject the worker's run/message IDs into their
                    # independently constructed envelopes.  Record that fact
                    # instead of promoting them to task-result lineage.
                    self.assertEqual("task.result" == memory["memory_kind"], False)
                    self.assertIn(memory["memory_kind"], {
                        "memory.reference_resolution", "memory.lineage_probe"})
                    self.assertIsNone(memory["step_message_id"])
                    self.assertIsNone(memory["run_uid"])
                step_reports.append({
                    "step_id": step_id,
                    "step_uid": step["step_uid"],
                    "message_id": step["message_id"],
                    "parent_message_id": message["parent_message_id"],
                    "parent_step_id": message.get("parent_step_id"),
                    "run_id": message["run_id"],
                    "memory_ids": [item["memory_id"] for item in memories],
                    "versions": [{
                        "version": item["version"],
                        "version_source": item["version_source"],
                        "version_status": item["version_status"],
                    } for item in memories],
                })
                previous_step_id = step_id
            operation_events = [{
                "event_seq": event["event_seq"],
                "event_uid": event["event_uid"],
                "event_type": event["event_type"],
                "run_id": event.get("run_id"),
                "run_uid": event.get("run_uid"),
                "task_id": event.get("task_id"),
                "task_uid": event.get("task_uid"),
                "step_id": event.get("step_id"),
                "step_uid": event.get("step_uid"),
                "logical_time": event.get("logical_time"),
            } for event in extensions.get("event_log", [])]
            self.assertEqual(list(range(1, len(operation_events) + 1)),
                             [event["event_seq"] for event in operation_events])
            self.assertEqual(len({event["event_uid"] for event in operation_events}),
                             len(operation_events))
            task_reports[task_id] = {
                "task_uid": identity["task_uid"],
                "root_task_uid": identity["root_task_uid"],
                "parent_task_uid": identity.get("parent_task_uid"),
                "run_id": identity["run_id"],
                "run_uid": identity["run_uid"],
                "trajectory_id": identity.get("trajectory_id"),
                "message_id": task["message_id"],
                "message_uid": extensions.get("message_uid"),
                "execution_message_id": task["execution_message_id"],
                "execution_message_uid": extensions.get("execution_message_uid"),
                "state": task["state"],
                "result_version": extensions.get("result_version"),
                "step_version": extensions.get("step_version"),
                "declared_versions": extensions.get("versions", {}),
                "steps": step_reports,
                "history_sequences": [item["logical_sequence"] for item in task["history"]],
                "operation_event_sequence": operation_events,
                "receipts": task.get("receipts", []),
                "correction_history": task.get("correction_history", []),
            }
        observed_versions = actual_versions or {}
        normalized_versions = dict(observed_versions)
        for name in ("knowledge", "rule", "logic", "code"):
            normalized_versions.setdefault(name, UNKNOWN)
        version_report = {
            "actual": normalized_versions,
            "unknown_dimensions": [name for name, value in normalized_versions.items()
                                  if value == UNKNOWN or not value],
            "policy": "only observed record/logic/code versions are declared; absence is unknown_not_fabricated",
            "task_versions": {task_id: task_reports[task_id]["declared_versions"]
                              for task_id in task_reports},
        }
        report = {
            "scenario": f"E2E-{number:02d}",
            "test_node": f"python/tests/test_e2e_lineage_final.py::E2ELineageFinalTests::test_e2e{number:02d}_lineage",
            "status": "passed",
            "queue_event_sequence": causal,
            "tasks": task_reports,
            "versions": version_report,
            "memory_lineage": [item for item in lineage["memory_lineage"]
                               if item["task_id"] in task_ids],
            "causal_policy": "parent_message_id + parent_step_id + task/run/step UIDs; no separate causation_id exists",
            **(extra or {}),
        }
        report = self.primary._normalized(report)
        self.evidence.update(report)
        LINEAGE_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        path = LINEAGE_EVIDENCE_DIR / f"E2E-{number:02d}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                        encoding="utf-8")
        return report

    @staticmethod
    def _find_submit(queues: dict[str, list[dict]], queue: str, message_id: str) -> dict:
        for event in queues[queue]:
            message = event.get("message") or {}
            if event["event_type"] == "submit" and message.get("message_id") == message_id:
                return message
        raise AssertionError(f"missing submit {queue}/{message_id}")

    def test_e2e01_lineage_storage_query(self) -> None:
        record = self.store.append("knowledge", {
            "key": "e2e01-lineage", "frequency": 12,
        }, status="active", source="e2e01-lineage")

        def get_by_id(payload: dict) -> dict:
            found = self.store.get("knowledge", record["record_id"], record["record_version"])
            self.assertEqual(record["record_id"], found["record_id"])
            return {"record_id": found["record_id"], "coordinates": found["coordinates"]}

        def query_many(payload: dict) -> dict:
            found = self.store.get_many("knowledge", ["e2e01-lineage", "missing-e2e01"])
            self.assertIsNotNone(found["e2e01-lineage"])
            self.assertIsNone(found["missing-e2e01"])
            return {"queried": 2, "found": 1}

        self.handler("e2e01.get", get_by_id)
        self.handler("e2e01.many", query_many)
        task_id, _ = self.run_plan(1, [
            {"capability": "e2e01.get", "input": {}},
            {"capability": "e2e01.many", "input": {}},
        ], versions={"knowledge": str(record["record_version"])})
        self.finish_lineage(1, task_id, actual_versions={
            "knowledge": {"record_id": record["record_id"],
                          "record_version": record["record_version"]},
            "code": code_versions("storage"),
        })

    def test_e2e02_lineage_compaction(self) -> None:
        first = self.store.append("knowledge", {"key": "e2e02-k", "frequency": 1},
                                  status="active", source="v1")
        second = self.store.append("knowledge", {"key": "e2e02-k", "frequency": 2},
                                   status="active", source="v2", idempotency_key="e2e02-v2")
        self.store.append("knowledge", {"key": "e2e02-k", "frequency": 99},
                          status="pending_validation", source="pending")
        before = self.store.query("knowledge", logical_key="e2e02-k")["records"]

        def compact(payload: dict) -> dict:
            result = self.store.compact("knowledge")
            self.assertTrue(result["changed"])
            return {key: result[key] for key in (
                "compacted_records", "source_records", "default_keys", "originals_retained")}

        def query_after(payload: dict) -> dict:
            after = self.store.query("knowledge", logical_key="e2e02-k")["records"]
            self.assertEqual([row["record_id"] for row in before],
                             [row["record_id"] for row in after])
            self.assertEqual(second["record_id"], after[0]["record_id"])
            return {"default_record_id": after[0]["record_id"], "records": len(after)}

        self.handler("e2e02.compact", compact)
        self.handler("e2e02.query", query_after)
        task_id, _ = self.run_plan(2, [
            {"capability": "e2e02.compact", "input": {}},
            {"capability": "e2e02.query", "input": {}},
        ], versions={"knowledge": str(second["record_version"])})
        self.finish_lineage(2, task_id, actual_versions={
            "knowledge": {"record_id": second["record_id"],
                          "record_version": second["record_version"]},
            "code": code_versions("storage"),
        }, extra={"superseded_record_id": first["record_id"]})

    def test_e2e03_lineage_segmentation_and_stream(self) -> None:
        record = self.store.append("knowledge", {
            "key": "苹果", "frequency": 9, "language": "zh",
            "word_type": "word", "corpus_id": "e2e03-lineage",
        }, status="active")
        payload = {
            "text": "苹果", "storage": {"root": str(self.root)},
            "dictionary_refs": [{"record_id": record["record_id"],
                                 "version": record["record_version"]}],
        }

        def segment_once(step_input: dict) -> dict:
            result = segment(payload)
            self.assertEqual("苹果", result["tokens"][0]["text"])
            self.assertEqual(record["record_version"], result["tokens"][0]["record_version"])
            return {"tokens": result["tokens"], "warnings": result["warnings"]}

        def stream_compare(step_input: dict) -> dict:
            streamed = segment_stream({**payload, "text": ""}, ["苹果"])
            whole = segment(payload)
            self.assertEqual(whole["tokens"], streamed["tokens"])
            return {"token_count": len(streamed["tokens"]), "offsets": [
                [token["start"], token["end"]] for token in streamed["tokens"]]}

        self.handler("e2e03.segment", segment_once)
        self.handler("e2e03.stream", stream_compare)
        task_id, _ = self.run_plan(3, [
            {"capability": "e2e03.segment", "input": {}},
            {"capability": "e2e03.stream", "input": {}},
        ], versions={"knowledge": str(record["record_version"])})
        self.finish_lineage(3, task_id, actual_versions={
            "knowledge": {"record_id": record["record_id"],
                          "record_version": record["record_version"]},
            "code": code_versions("segmentation", "storage"),
        })

    def test_e2e05_lineage_external_receipt_resume(self) -> None:
        task_id, _ = self.submit_plan(5, [
            {"step_id": "external-1", "capability": "external.ai.request", "input": {}},
            {"step_id": "add-2", "capability": "add", "input": add_payload()},
        ])
        self.drain()
        waiting = self.engine.get_task(task_id)
        self.assertEqual("waiting_external", waiting["state"])
        effect = waiting["pending_effects"][0]
        receipt = {
            "task_id": task_id, "receipt_id": "e2e05-lineage-receipt",
            "effect_id": effect["effect_id"], "step_id": "external-1",
            "status": "success",
            "result": {"kind": "custom.result", "payload": {"answer": 42},
                       "result_version": "e2e05-receipt-v1"},
        }
        accepted = self.engine.receipt(receipt)
        self.assertTrue(accepted["applied"])
        self.assertEqual("queued", accepted["state"])
        self.drain(now=12)
        final = self.engine.get_task(task_id)
        self.assertEqual("succeeded", final["state"])
        self.assertEqual(["external-1", "add-2"], final["completed_steps"])
        before = len(self.store.query("memory", view="all", limit=0)["records"])
        duplicate = TaskEngine(self.root, now=12, step_handlers=self.handlers).receipt(receipt)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual(before, len(self.store.query("memory", view="all", limit=0)["records"]))
        late = self.engine.receipt({
            **receipt, "receipt_id": "e2e05-late-old-step",
            "step_id": "old-step", "result": {"kind": "custom.result", "payload": {"late": True}},
        })
        self.assertTrue(late["late"])
        self.assertFalse(late["applied"])
        self.assertEqual("succeeded", self.engine.get_task(task_id)["state"])
        self.assertEqual(before, len(self.store.query("memory", view="all", limit=0)["records"]))
        self.finish_lineage(5, task_id, expected_versions=None, actual_versions={
            "knowledge": UNKNOWN,
            "code": code_versions("task_engine"),
        }, extra={"duplicate_receipt": {"duplicate": True, "applied": False},
                  "receipt_result_version": "e2e05-receipt-v1"})

    def test_e2e06_lineage_retry_due_and_success(self) -> None:
        calls = []

        def flaky_operation(payload: dict) -> dict:
            calls.append(payload)
            if len(calls) == 1:
                raise StableError("EXTERNAL_TIMEOUT", "injected first timeout", "/e2e06")
            return {"attempt": len(calls), "value": 6}

        self.handler("e2e06.retry", flaky_operation)
        # The first attempt schedules a retry; drive the logical clock and
        # due/recovery path explicitly instead of requiring immediate success.
        task_id, _ = self.submit_plan(6, [
            {"capability": "e2e06.retry", "input": {"logical_operation": "bounded_retry"}},
        ], retry_policy={"base_backoff": 5, "max_backoff": 5, "max_attempts": 3})
        self.drain(now=11)
        delayed = self.engine.get_task(task_id)
        self.assertEqual("queued", delayed["state"])
        self.assertEqual(16, delayed["extensions"]["next_retry_at"])
        blocked = self.engine.execute_task(task_id, now=15)
        self.assertTrue(blocked["retry_delayed"])
        due = self.engine.retry_due(now=16, task_id=task_id)
        self.assertIn(task_id, due["task_ids"])
        completed = self.engine.execute_task(task_id, now=16)
        self.assertEqual("succeeded", completed["state"], completed.get("error"))
        self.assertEqual(2, len(calls))
        retries = self.engine.get_task(task_id)["extensions"]["retry_history"]
        self.assertEqual([5], [item["backoff"] for item in retries])
        duplicate = self.engine.execute_task(task_id, now=17)
        self.assertTrue(duplicate["duplicate"])
        self.finish_lineage(6, task_id, actual_versions={
            "code": code_versions("validation", "task_engine"),
        }, extra={"retry": {"attempts": 2, "backoff": 5, "due_logical_time": 16,
                            "early_execute_retry_delayed": True,
                            "duplicate_after_success": True}})

    def test_e2e08_lineage_spacetime_operations(self) -> None:
        def move_step(payload: dict) -> dict:
            return spacetime.move({"direction": "右", "coordinates": [0, 0, 0]})

        def intersect_step(payload: dict) -> dict:
            return spacetime.intersect({
                "side": "time",
                "a": {"time": {"dimension": 1, "cells": [1, 2, 3]}},
                "b": {"time": {"dimension": 1, "cells": [2, 3]}},
            })

        self.handler("e2e08.move", move_step)
        self.handler("e2e08.intersect", intersect_step)
        task_id, _ = self.run_plan(8, [
            {"capability": "e2e08.move", "input": {}},
            {"capability": "e2e08.intersect", "input": {}},
        ])
        self.finish_lineage(8, task_id, actual_versions={
            "rule": UNKNOWN,
            "code": code_versions("spacetime", "task_engine"),
        })

    def test_e2e09_lineage_multimodal_map_and_guard(self) -> None:
        mapped = []

        def map_modalities(payload: dict) -> dict:
            nonlocal mapped
            mapped = [adapters.multimodal_map(value) for value in (
                {"text": "甲乙", "tokens": [
                    {"text": "甲", "start": 0, "end": 1, "value": 2},
                    {"text": "乙", "start": 1, "end": 2, "value": 3}],
                 "time": {"dimension": 1}, "space": {"dimension": 1}},
                {"pixel_format": "matrix", "pixels": [[1, 2]], "time": {"dimension": 1}},
                {"samples": [4, 5], "time": {"dimension": 1}, "space": {"dimension": 1}},
                {"frames": [{"frame": 7, "regions": [{"x": 2, "y": 3, "value": 10}]}],
                 "time": {"dimension": 1}, "space": {"dimension": 2}},
            )]
            return {"modalities": len(mapped),
                    "units": [len(item["units"]) for item in mapped]}

        def guard_and_arithmetic(payload: dict) -> dict:
            guards = [spacetime.guard({"a": item["scene"], "b": item["scene"]})
                      for item in mapped]
            arithmetic = [adapters.multimodal_arithmetic(item, amount=2) for item in mapped]
            self.assertTrue(all(item["allowed"] for item in guards))
            self.assertTrue(all(item["operations_executed"]["arithmetic"] == 1
                                for item in arithmetic))
            return {"guards": len(guards), "arithmetic": len(arithmetic)}

        self.handler("e2e09.map", map_modalities)
        self.handler("e2e09.guard", guard_and_arithmetic)
        task_id, _ = self.run_plan(9, [
            {"capability": "e2e09.map", "input": {}},
            {"capability": "e2e09.guard", "input": {}},
        ], versions={"scene_schema": "six-element-v1"})
        self.finish_lineage(9, task_id, actual_versions={
            "code": code_versions("adapters", "spacetime", "task_engine"),
        })

    def test_e2e11_lineage_real_task_and_queue_views(self) -> None:
        def segment_operation(payload: dict) -> dict:
            return segment({"text": "苹果", "dictionary": [{"key": "苹果", "frequency": 9}]})

        self.handler("e2e11.segment", segment_operation)
        source_id, _ = self.run_plan(11, [
            {"capability": "e2e11.segment", "input": {}},
        ], task_id="task-e2e11-source")
        source_task = self.engine.get_task(source_id)
        source_queue = self.engine.queue_view("message_queue")

        def project_view(payload: dict) -> dict:
            task_view = adapters.task_view(payload["task"])
            self.assertTrue(task_view["can_view"] if "can_view" in task_view else True)
            self.assertIn("state", task_view)
            return {"state": task_view["state"], "waiting": task_view["waiting"],
                    "queue_count": payload["queue"]["count"]}

        self.handler("e2e11.view", project_view)
        view_id, _ = self.run_plan(11, [
            {"capability": "e2e11.view",
             "input": {"task": source_task, "queue": source_queue}},
        ], task_id="task-e2e11-view",
            versions={"view_schema": "host-view-v1"})
        actual_view = self.engine.task_view(source_id)
        self.assertEqual("succeeded", actual_view["state"])
        self.assertTrue(actual_view["history"])
        self.finish_lineage(11, [source_id, view_id], actual_versions={
            "code": code_versions("adapters", "segmentation", "task_engine"),
        }, extra={"viewed_task_id": source_id,
                  "queue_event_count": source_queue["event_seq"]})

    def test_e2e12_lineage_resource_and_common_vectors(self) -> None:
        record = self.store.append("knowledge", {"key": "苹果", "frequency": 9},
                                   status="active")
        request = {"capability": "segment",
                   "input": {"text": "苹果", "storage": {"root": str(self.root)}}}
        direct = self.engine.submit_task(request)
        self.assertEqual("succeeded", direct["state"])
        storage_view = self.store.query("knowledge", view="default")

        def cross_language_and_resource(payload: dict) -> dict:
            response = adapters.task_view(direct)
            request_id = "e2e12-lineage-direction"
            request_envelope = {
                "schema_version": "1.0.0", "id": request_id,
                "command": "direction.transform",
                "payload": {"direction": "上", "coordinates": [0, 0], "steps": 2},
            }
            python_response = handle_request(request_envelope)
            zig_response = cross_language.run_zig_json(request_envelope, timeout=30)
            self.assertEqual(python_response["payload"]["new_coordinates"],
                             zig_response["payload"]["new_coordinates"])
            report = resource_report.build_resource_report(
                direct["result"], storage_view, direct,
                usage={"peak_rss_bytes": 4096, "logical_io": 2},
                request=request, cache_entries=1,
            )
            repeated = resource_report.build_resource_report(
                direct["result"], storage_view, direct,
                usage={"peak_rss_bytes": 4096, "logical_io": 2},
                request=request, cache_entries=1,
            )
            self.assertEqual(report, repeated)
            self.assertEqual(1, report["task_total_steps"])
            return {"report_kind": report["kind"], "logical_io": report["logical_io"],
                    "task_state": response["state"]}

        self.handler("e2e12.resource", cross_language_and_resource)
        task_id, _ = self.run_plan(12, [
            {"capability": "e2e12.resource", "input": {}},
        ], versions={"knowledge": str(record["record_version"]),
                     "resource_report": "resource-report-v1"})
        self.finish_lineage(12, task_id, actual_versions={
            "knowledge": {"record_id": record["record_id"],
                          "record_version": record["record_version"]},
            "code": code_versions("resource_report", "segmentation", "cli",
                                  "task_engine"),
            "zig": {"binary": "superintelligence-zig",
                    "source_sha256": hashlib.sha256(
                        (ROOT / "zig" / "src" / "commands.zig").read_bytes()).hexdigest()},
        })

    def test_e2e14_lineage_pinned_logic_and_code_version(self) -> None:
        logic_root = self.root / "logic-src"
        logic_root.mkdir()
        source_v1 = logic_root / "lineage_v1.py"
        source_v2 = logic_root / "lineage_v2.py"
        source_v1.write_text(
            "VERSION='v1'\ndef main(context):\n"
            "    return {'value': context['value'], 'code_version': VERSION}\n",
            encoding="utf-8")
        source_v2.write_text(
            "VERSION='v2'\ndef main(context):\n"
            "    return {'value': context['value'] + 1, 'code_version': VERSION}\n",
            encoding="utf-8")
        registry = LogicRegistry(self.root / "logic-registry", trusted_roots=[logic_root])
        registry.register({
            "logic_id": "e2e14-lineage", "version": "1.0.0",
            "source_path": str(source_v1), "runtime": "python", "entrypoint": "main",
            "permissions": ["pure_compute"], "dependencies": [],
        })
        v2 = registry.register({
            "logic_id": "e2e14-lineage", "version": "2.0.0",
            "source_path": str(source_v2), "runtime": "python", "entrypoint": "main",
            "permissions": ["pure_compute"], "dependencies": [],
        })
        binding = {
            "registry_root": str(self.root / "logic-registry"),
            "name": "e2e14-lineage", "version": "2.0.0", "entrypoint": "main",
            "expected_sha256": v2["logic"]["source_sha256"],
        }
        self.engine = TaskEngine(
            self.root, now=10, step_handlers=self.handlers,
            logic_registry=registry, logic_trusted_roots=[logic_root],
        )
        self.primary.engine = self.engine
        task_id, _ = self.run_plan(14, [
            {"step_id": "logic-s1", "capability": "logic.execute",
             "input": {"value": 10, "logic_ref": binding}},
            {"step_id": "logic-s2", "capability": "logic.execute",
             "input": {"value": 20, "logic_ref": binding}},
        ], result_version="e2e14-result-v1",
            versions={"logic": "2.0.0", "code_sha256": v2["logic"]["source_sha256"]})
        task = self.engine.get_task(task_id)
        self.assertEqual([11, 21], [item["result"]["value"] for item in
                                    task["extensions"]["result_history"]])
        memory_rows = self.store.query("memory", view="all", limit=0)["records"]
        logic_memory = []
        for row in memory_rows:
            envelope = row["record"]
            extensions = envelope.get("extensions", {})
            if extensions.get("task_id") != task_id:
                continue
            self.assertEqual("2.0.0", extensions["logic_version"])
            self.assertEqual(v2["logic"]["source_sha256"],
                             extensions["logic"]["source_sha256"])
            logic_memory.append({
                "memory_id": envelope["id"], "step_id": extensions["step_id"],
                "logic_version": extensions["logic_version"],
                "source_sha256": extensions["logic"]["source_sha256"],
                "call_id": extensions["logic"]["call_id"],
            })
        self.assertEqual(2, len(logic_memory))
        self.finish_lineage(14, task_id, expected_versions={
            task_id: "e2e14-result-v1",
        }, actual_versions={
            "logic": {"logic_id": "e2e14-lineage", "version": "2.0.0"},
            "code": {"entrypoint": "main", "source_sha256": v2["logic"]["source_sha256"]},
        }, extra={"logic_memory_lineage": logic_memory})

    def test_e2e16_lineage_memory_append_and_lookup(self) -> None:
        memory_refs = []

        def append_scenario_memory(payload: dict) -> dict:
            current = self.current_task_from_disk("task-e2e16-lineage")
            envelope = {
                "schema_version": "1.0.0",
                "kind": "memory.lineage_probe",
                "id": "memory-e2e16-lineage",
                "payload": {"text": "换行\n与引号\"", "task_id": current["task_id"]},
                "extensions": {"task_id": current["task_id"],
                               "message_id": current["message_id"],
                               "step_id": "e2e16-step-1",
                               "run_id": current["extensions"]["run_id"]},
            }
            appended = self.store.append_memory(
                envelope, idempotency_key="e2e16-lineage-memory", source="e2e16")
            memory_refs.append(appended["memory_ref"])
            return {"received_seq": appended["memory_ref"]["received_seq"],
                    "coordinates": appended["memory_ref"]["coordinates"]}

        def read_scenario_memory(payload: dict) -> dict:
            stored = self.store.get_memory(seq=memory_refs[-1]["received_seq"])
            self.assertEqual("memory-e2e16-lineage", stored["envelope"]["id"])
            self.assertNotIn("key", stored["envelope"]["payload"])
            return {"memory_id": stored["envelope"]["id"],
                    "received_seq": stored["memory_ref"]["received_seq"]}

        self.handler("e2e16.append_memory", append_scenario_memory)
        self.handler("e2e16.read_memory", read_scenario_memory)
        task_id, _ = self.run_plan(16, [
            {"capability": "e2e16.append_memory", "input": {}},
            {"capability": "e2e16.read_memory", "input": {}},
        ], versions={"memory_schema": "memory-record-v1"})
        self.assertEqual(0, self.store.query("knowledge", logical_key="memory-e2e16")["count"])
        self.finish_lineage(16, task_id, actual_versions={
            "knowledge": UNKNOWN,
            "rule": UNKNOWN,
            "logic": UNKNOWN,
            "code": code_versions("storage", "segmentation"),
        }, extra={"scenario_memory_refs": memory_refs})

    def test_e2e17_lineage_reference_resolution_and_mapping(self) -> None:
        source = self.store.append("knowledge", {
            "key": "source-scene",
            "scene": {"time": {"dimension": 1},
                      "space": {"dimension": 1, "values": [5]}},
        }, record_id="v", version=3, status="active")
        target = self.store.append("knowledge", {
            "key": "target-scene",
            "scene": {"time": {"dimension": 1},
                      "space": {"dimension": 2, "shape": [1, 2], "values": [0, 0]}},
        }, record_id="B", version=7, status="active")

        def resolve_step(payload: dict) -> dict:
            task = self.current_task_from_disk("task-e2e17-lineage")
            resolved = adapters.resolve_references({
                "text": "把这个值加到第二项",
                "context_refs": ["memory://turn/e2e17-lineage"],
                "source_record_id": "v", "source_record_version": 3,
                "source_candidates": [{"record_id": "v", "record_version": 3,
                                        "current": True}],
                "target_candidates": [{"record_id": "B", "record_version": 7,
                                       "current": True}],
                "storage": {"root": str(self.root)},
                "task_id": task["task_id"], "step_id": task["step_id"],
                "message_id": task["message_id"],
                "run_id": task["extensions"]["run_id"],
            })
            self.assertFalse(resolved["must_clarify"])
            self.assertEqual(3, resolved["mapping"]["source_version"])
            self.assertEqual(7, resolved["mapping"]["target_version"])
            return {"mapping": resolved["mapping"], "memory_ref": resolved["memory_ref"]}

        def mapping_step(payload: dict) -> dict:
            resolved = adapters.resolve_references({
                "text": "把这个值加到第二项",
                "source_candidates": [{"record_id": "v", "record_version": 3,
                                        "current": True, "scene": {
                                            "time": {"dimension": 1},
                                            "space": {"dimension": 1, "values": [5]}}}],
                "target_candidates": [{"record_id": "B", "record_version": 7,
                                        "current": True, "scene": {
                                            "time": {"dimension": 1},
                                            "space": {"dimension": 2, "shape": [1, 2],
                                                      "values": [0, 0]}}}],
            })
            executed = spacetime.guard(resolved["resolution"]["execution"]["payload"],
                                       apply_mapping=True)
            self.assertEqual([0, 5], executed["result"]["space"]["values"])
            return {"modified_targets": executed["modified_targets"]}

        self.handler("e2e17.resolve", resolve_step)
        self.handler("e2e17.map", mapping_step)
        task_id, _ = self.run_plan(17, [
            {"capability": "e2e17.resolve", "input": {}},
            {"capability": "e2e17.map", "input": {}},
        ], versions={"source_record": "3", "target_record": "7"})
        audit = self.store.query("memory", view="all", limit=0)["records"]
        self.assertTrue(any(row["record"].get("kind") == "memory.reference_resolution"
                            for row in audit))
        self.finish_lineage(17, task_id, actual_versions={
            "knowledge": [
                {"record_id": source["record_id"], "record_version": 3},
                {"record_id": target["record_id"], "record_version": 7},
            ],
            "code": code_versions("adapters", "spacetime", "storage", "task_engine"),
        })

    def test_e2e20_lineage_correction_recompute_and_supersession(self) -> None:
        def compute(payload: dict) -> dict:
            return spacetime.execute_operation("add", payload, record=False)

        self.handler("e2e20.compute", compute)
        task_id, initial = self.run_plan(20, [
            {"capability": "e2e20.compute", "input": add_payload()},
        ])
        old_ref = initial["extensions"]["current_memory_ref"]
        correction = {
            "task_id": task_id, "problem_key": "wrong-b",
            "checkpoint_ref": "cp-e2e20-before",
            "input_patch": {"b": {"time": {"values": 10}},
                            "side": "time",
                            "a": {"time": {"dimension": 1, "values": 2}}},
            "correction": {"reason": "e2e20 lineage correction"},
        }
        accepted = self.engine.correct(correction)
        self.assertEqual(old_ref, accepted["correction"]["old_memory_ref"])
        # execute_task consumes the active correction and restores the patched
        # plan input for the selected step.
        recomputed = self.engine.execute_task(task_id, now=12)
        self.assertEqual("succeeded", recomputed["state"])
        self.assertEqual(12, recomputed["result"]["result_component"])
        self.assertEqual("recomputed", recomputed["correction_history"][0]["status"])
        self.assertEqual("superseded", recomputed["correction_history"][0]["old_memory_ref"]["status"])
        duplicate = self.engine.execute_task(task_id)
        self.assertTrue(duplicate["duplicate"])
        self.finish_lineage(20, task_id, actual_versions={
            "code": code_versions("task_engine", "spacetime"),
        }, extra={"correction": {"problem_key": "wrong-b", "result": 12,
                                 "old_memory_status": "superseded",
                                 "duplicate_after_recompute": True}})

    def test_e2e22_lineage_disk_shift_and_restore(self) -> None:
        records = [self.store.append("knowledge", {
            "key": f"e2e22-{index}", "frequency": value,
        }, status="active") for index, value in enumerate([5, 1, 3])]
        original_refs = [{
            "record_id": row["record_id"], "record_version": row["record_version"],
        } for row in records]

        def organize(payload: dict) -> dict:
            result = adapters.organize_shift({
                "root": str(self.root), "category": "knowledge", "mode": "lossless",
                "base": -10, "shift": 1,
                "records": [{"logical_key": "e2e22-group", "value": value,
                             "original_ref": ref}
                            for value, ref in zip([5, 1, 3], original_refs, strict=True)],
            })
            self.assertTrue(result["persisted"])
            return {"group_count": result["group_count"],
                    "value_count": result["value_count"]}

        def restore(payload: dict) -> dict:
            loaded = adapters.load_shift_groups(self.root, category="knowledge",
                                                logical_key="e2e22-group")
            values = loaded["groups"][0]["restored_values"]
            self.assertEqual([5, 1, 3], values)
            return {"restored": values, "manifest_sha256": loaded["manifest_sha256"]}

        self.handler("e2e22.organize", organize)
        self.handler("e2e22.restore", restore)
        task_id, _ = self.run_plan(22, [
            {"capability": "e2e22.organize", "input": {}},
            {"capability": "e2e22.restore", "input": {}},
        ], versions={"knowledge_records": ",".join(str(row["record_version"])
                                                   for row in records)})
        self.finish_lineage(22, task_id, actual_versions={
            "knowledge": original_refs,
            "code": code_versions("adapters", "storage", "task_engine"),
        })

    def test_e2e23_lineage_stream_and_category_indexes(self) -> None:
        knowledge = self.store.append("knowledge", {"key": "苹果", "frequency": 9},
                                      status="active")
        rule = self.store.append("rule", {"key": "rule-e2e23", "body": "deterministic"},
                                 status="active")
        logic = self.store.append("logic", {"key": "logic-e2e23", "body": "v1"},
                                  status="active")
        memory = self.store.append_memory({"kind": "test.e2e23", "id": "m-e2e23",
                                           "payload": {"ok": True}})

        def stream_step(payload: dict) -> dict:
            text = "苹果跨块词。"
            dictionary = [{"key": "苹果", "frequency": 9},
                          {"key": "跨块词", "frequency": 8}]
            streamed = segment_stream({"text": "", "dictionary": dictionary},
                                      ["苹果跨", "块词。"])
            whole = segment({"text": text, "dictionary": dictionary})
            self.assertEqual(whole["tokens"], streamed["tokens"])
            return {"tokens": [token["text"] for token in streamed["tokens"]],
                     "global_offsets": [[token["start"], token["end"]]
                                        for token in streamed["tokens"]]}

        def index_step(payload: dict) -> dict:
            counts = {}
            for category in ("knowledge", "rule", "logic"):
                counts[category] = self.store.query(category)["count"]
                self.assertTrue((self.root / f"{category}.index.json").is_file())
            self.store.get_memory(seq=memory["memory_ref"]["received_seq"])
            self.assertTrue((self.root / "memory.index.json").is_file())
            counts["memory"] = 1
            return counts

        self.handler("e2e23.stream", stream_step)
        self.handler("e2e23.index", index_step)
        task_id, _ = self.run_plan(23, [
            {"capability": "e2e23.stream", "input": {}},
            {"capability": "e2e23.index", "input": {}},
        ], versions={"knowledge": str(knowledge["record_version"]),
                      "rule": str(rule["record_version"]),
                      "logic": str(logic["record_version"])})
        self.finish_lineage(23, task_id, actual_versions={
            "knowledge": {"record_id": knowledge["record_id"],
                          "record_version": knowledge["record_version"]},
            "rule": {"record_id": rule["record_id"], "record_version": rule["record_version"]},
            "logic": {"record_id": logic["record_id"],
                      "record_version": logic["record_version"]},
            "code": code_versions("segmentation", "storage", "task_engine"),
        })

    def test_e2e24_lineage_prompt_render_and_candidate(self) -> None:
        entry = prompts.PROMPTS["PR-01"]
        variables = {
            "task_id": "task-e2e24-lineage", "run_id": "run-e2e24-lineage",
            "step_id": "e2e24-step-1", "user_input": "测试输入",
            "context_json": {}, "output_schema": {"type": "object"},
        }
        numeric_variables = {"attempt", "max_attempts", "max_subtasks", "max_items",
                             "max_context_records", "max_examples", "budget_steps"}
        for name in entry["variables"]:
            variables.setdefault(name, 2 if name in numeric_variables else "test")

        def render_step(payload: dict) -> dict:
            rendered = prompts.render({"prompt_id": "PR-01", "variables": variables})
            self.assertEqual(entry["version"], rendered["prompt_version"])
            self.assertEqual(0, rendered["unresolved_template_placeholders"])
            request = prompts.openai_request({"prompt_id": "PR-01", "variables": variables,
                                              "model": "test-model"})
            self.assertFalse(request["send"])
            self.assertFalse(request["model_called"])
            return {"prompt_id": rendered["prompt_id"],
                    "prompt_version": rendered["prompt_version"],
                    "model_called": request["model_called"]}

        def candidate_step(payload: dict) -> dict:
            candidate = prompts.validate_candidate({
                "kind": entry["output_kind"], "source": "model:test",
                "status": "pending_validation",
                "payload": {"resolutions": [], "questions": []},
            }, "PR-01")
            self.assertTrue(candidate["valid"], candidate.get("errors"))
            self.assertFalse(candidate["effective"])
            return {"valid": candidate["valid"], "effective": candidate["effective"]}

        self.handler("e2e24.prompt", render_step)
        self.handler("e2e24.candidate", candidate_step)
        task_id, _ = self.run_plan(24, [
            {"capability": "e2e24.prompt", "input": {}},
            {"capability": "e2e24.candidate", "input": {}},
        ], versions={"prompt": entry["version"]})
        self.finish_lineage(24, task_id, actual_versions={
            "rule": UNKNOWN,
            "prompt": {"prompt_id": "PR-01", "prompt_version": entry["version"]},
            "code": code_versions("prompts", "validation", "task_engine"),
        })


if __name__ == "__main__":
    unittest.main(verbosity=2)
