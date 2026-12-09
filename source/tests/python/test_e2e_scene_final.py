"""Deterministic closure probes for the remaining E2E scene capabilities.

This file intentionally does not modify the checked-in acceptance coverage
matrix.  Each test states which previously missing ``check`` it executes and
keeps common evidence/replay gates separate from blocked specification items.
"""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = ROOT / "python"
sys.path.insert(0, str(PYTHON_ROOT))
sys.path.insert(0, str(ROOT / "tests" / "python"))

from superintelligence import adapters, resource_report, spacetime  # noqa: E402
from superintelligence.cli import handle_request  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.segmentation import segment  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402
from test_cross_language import (  # noqa: E402
    normalize_observation,
    pointer_get,
    run_zig_json,
)


def add_payload(left: int, right: int) -> dict:
    """Build one valid same-dimensional integer add command."""
    return {
        "side": "time",
        "a": {"time": {"dimension": 1, "values": left}},
        "b": {"time": {"dimension": 1, "values": right}},
    }


class SceneFinalTests(unittest.TestCase):
    """Real execution for E2E-03/08/09/11/12/14/23 deterministic remainder."""

    def setUp(self) -> None:
        """Isolate every durable trajectory/task/resource observation."""
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def assert_stable_error(self, code: str, function, *args, **kwargs) -> StableError:
        """Execute a negative path and assert its stable public code."""
        with self.assertRaises(StableError) as caught:
            function(*args, **kwargs)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    def test_e2e03_sentence_previous_next_links(self) -> None:
        """Close sentence_previous_next_links through real segmentation."""
        text = "甲先放下苹果。然后拿起书！"
        result = segment({
            "text": text,
            "dictionary": [
                {"key": "甲", "frequency": 5, "pos": "名词"},
                {"key": "苹果", "frequency": 9, "pos": "名词"},
                {"key": "书", "frequency": 4, "pos": "名词"},
            ],
            "include_context": True,
        })
        self.assertEqual(2, len(result["sentences"]))
        self.assertEqual(len(result["tokens"]) - 1, len(result["links"]))
        self.assertTrue(any(link["relation"] == "cross_sentence_next" for link in result["links"]))
        cursor = 0
        for sentence in result["sentences"]:
            self.assertEqual(cursor, sentence["start_token_index"])
            self.assertEqual(text[sentence["start"]:sentence["end"]],
                             text[sentence["start"]:sentence["end"]])
            cursor = sentence["end_token_index"]
        for index, link in enumerate(result["links"]):
            self.assertEqual((index, index + 1),
                             (link["from_token_index"], link["to_token_index"]))
            self.assertTrue(link["directed"])
            self.assertFalse(link["semantic_dependency"])
        self.assertEqual(result, segment({
            "text": text,
            "dictionary": [
                {"key": "甲", "frequency": 5, "pos": "名词"},
                {"key": "苹果", "frequency": 9, "pos": "名词"},
                {"key": "书", "frequency": 4, "pos": "名词"},
            ],
            "include_context": True,
        }))

    def test_e2e08_pause_resume_cancel_budget_order_and_checkpoint(self) -> None:
        """Close pause_resume_order_and_bounds and checkpoint continuation."""
        store = spacetime.TrajectoryStore(self.root)
        steps = [
            {"step_id": "f1", "operation": "add", "payload": add_payload(1, 1)},
            {"step_id": "f2", "operation": "add", "payload": add_payload(2, 3)},
            {"step_id": "f3", "operation": "intersect", "payload": {
                "side": "time",
                "a": {"time": {"dimension": 1, "cells": [1, 2, 3]}},
                "b": {"time": {"dimension": 1, "cells": [2, 3]}},
            }},
            {"step_id": "f4", "operation": "move", "payload": {
                "direction": "右", "coordinates": [0, 0, 0],
            }},
        ]
        created = store.create_session(
            "ab-main", steps, max_steps=3,
            rule_versions={"dictionary": "dict-v1", "collision": "ordered-1d-v1"},
        )
        self.assertEqual("ready", created["status"])
        paused = store.pause_session("ab-main")
        self.assertEqual("paused", paused["status"])
        self.assertEqual(0, paused["cursor"])
        first = store.resume_session("ab-main", steps=2)
        self.assertEqual("paused", first["status"])
        self.assertEqual(2, first["cursor"])
        self.assertEqual(["f1", "f2"], first["completed_steps"])
        checkpoint = store.save_session_checkpoint("ab-main", "cp-after-f2")
        self.assertEqual(2, checkpoint["state"]["cursor"])
        resumed = store.resume_session("ab-main")
        self.assertEqual("budget_exhausted", resumed["status"])
        self.assertEqual(3, resumed["executed_step_count"])
        self.assertEqual("step_budget_exhausted", resumed["stopped_reason"])
        duplicate = store.resume_session("ab-main")
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        self.assertEqual(3, duplicate["executed_step_count"])

        # A separate session proves cancellation is terminal and idempotent.
        store.create_session("ab-cancel", steps)
        cancelled = store.cancel_session("ab-cancel", "operator_stop")
        self.assertEqual("cancelled", cancelled["status"])
        cancelled_again = store.cancel_session("ab-cancel")
        self.assertTrue(cancelled_again["duplicate"])
        self.assertFalse(store.resume_session("ab-cancel")["applied"])

        # Use a separate four-frame session for checkpoint rewind so its full
        # plan can finish.  The original branch is never truncated or rewritten.
        store.create_session(
            "ab-restore", steps, max_steps=4,
            rule_versions={"dictionary": "dict-v1", "collision": "ordered-1d-v1"},
        )
        store.resume_session("ab-restore", steps=2)
        store.save_session_checkpoint("ab-restore", "cp-restore-f2")
        restored = store.restore_session_checkpoint("cp-restore-f2", new_trajectory_id="ab-branch")
        self.assertEqual(2, restored["session"]["cursor"])
        branch = store.resume_session("ab-restore")
        self.assertEqual("completed", branch["status"])
        self.assertEqual(4, branch["executed_step_count"])
        self.assertEqual(["f1", "f2", "f3", "f4"], branch["completed_steps"])
        replay_main = store.replay("trajectory-ab-main")
        replay_branch = store.replay("ab-branch")
        self.assertEqual(3, replay_main["count"])
        self.assertEqual(2, replay_branch["count"])
        self.assertTrue(all(item["recomputed"] for item in replay_main["events"]))
        self.assertTrue(all(item["recomputed"] for item in replay_branch["events"]))
        for trajectory_id, replay in (("trajectory-ab-main", replay_main), ("ab-branch", replay_branch)):
            for event in replay["events"]:
                raw = next(raw for raw in store._events(trajectory_id)
                           if raw["sequence"] == event["sequence"])
                self.assertIn("frame", raw)
                self.assertIn("a", raw["frame"])
                self.assertIn("b", raw["frame"])
                self.assertIn("rule_versions", raw)
                self.assertTrue(raw["rule_versions"]["dictionary"])

        # Different explicit plan order yields a different auditable sequence;
        # no commutativity or unstated collision behavior is assumed.
        reversed_steps = [steps[1], steps[0], steps[2], steps[3]]
        store.create_session("ab-order", reversed_steps, max_steps=4)
        ordered = store.resume_session("ab-order")
        self.assertEqual("completed", ordered["status"])
        order_replay = store.replay("trajectory-ab-order")
        self.assertEqual(["f2", "f1", "f3", "f4"],
                         [event["frame"]["step_id"] for event in order_replay["events"]])
        high_dimensional = {
            "direction": "上", "dimension": 4,
            "coordinates": [0, 0, 0, 0],
        }
        self.assert_stable_error("SPEC_REQUIRED", spacetime.move, high_dimensional)

    def test_e2e09_four_modalities_exact_add_and_sources(self) -> None:
        """Close arithmetic_once_each for four already decoded inputs."""
        inputs = [
            {"text": "甲乙", "tokens": [
                {"text": "甲", "start": 0, "end": 1, "value": 2},
                {"text": "乙", "start": 1, "end": 2, "value": 3},
            ], "time": {"dimension": 1}, "space": {"dimension": 1}},
            {"pixel_format": "matrix", "pixels": [[1, 2]],
             "time": {"dimension": 1}},
            {"samples": [4, 5], "time": {"dimension": 1}, "space": {"dimension": 1}},
            {"frames": [{"frame": 7, "regions": [
                {"x": 2, "y": 3, "value": 10},
            ]}], "time": {"dimension": 1}, "space": {"dimension": 2}},
        ]
        expected = [[4, 5], [3, 4], [6, 7], [12]]
        for payload, expected_values in zip(inputs, expected):
            with self.subTest(modality=payload.keys()):
                mapped = adapters.multimodal_map(payload)
                result = adapters.multimodal_arithmetic(mapped, amount=2)
                self.assertEqual(expected_values, result["result_component"])
                self.assertEqual(1, result["operations_executed"]["arithmetic"])
                self.assertTrue(result["guard"]["allowed"])
                self.assertTrue(result["source_preserved"])
                self.assertEqual(len(expected_values), len(result["source_records"]))
                for source_record in result["source_records"]:
                    self.assertTrue(source_record["source"]["input_path"])
                    self.assertIn("/payload/", source_record["source"]["input_path"])
                    self.assertEqual(source_record["result_value"],
                                     source_record["input_value"] + 2)
                for unit in mapped["units"]:
                    self.assertEqual(6, unit["element_count"])
                    self.assertEqual(6, len(unit["six_elements"]))
                json.dumps(result, ensure_ascii=False, allow_nan=False)

        # Ordinary text without an explicit numeric value must not coerce nouns
        # or characters into operational numbers.
        text_only = adapters.multimodal_map({"text": "苹果"})
        self.assert_stable_error("NUMBER_INVALID", adapters.multimodal_arithmetic, text_only)
        # Float samples are not silently rounded into exact integer arithmetic.
        floats = adapters.multimodal_map({"samples": [0.1, 0.2]})
        self.assert_stable_error("NUMBER_INVALID", adapters.multimodal_arithmetic, floats)

    def test_e2e11_full_host_view_commands_and_event_order(self) -> None:
        """Close full_host_view_command_projection including preflight."""
        engine = TaskEngine(self.root, now=10)
        queued = engine.submit_task({
            "task_id": "task-view", "capability": "external.ai.request",
            "input": {}, "auto_execute": False, "now": 10,
        })
        task_id = queued["task_id"]
        full = engine.task_view(task_id, now=10)
        self.assertIn("task.execute", full["available_commands"])
        self.assertIn("task.cancel", full["available_commands"])
        self.assertTrue(full["command_descriptors"])
        self.assertEqual("state_and_retry_budget_eligible",
                         full["command_descriptors"][0]["reason"])
        self.assertIn("message_queue", full["queues"])
        queue = full["queues"]["message_queue"]
        self.assertEqual([event["event_seq"] for event in queue["events"]],
                         sorted(event["event_seq"] for event in queue["events"]))
        self.assertEqual("submit", queue["events"][0]["event_type"])
        validated = engine.validate_view_command(task_id, "task.execute", {
            "task_id": task_id, "now": 10,
        })
        self.assertTrue(validated["valid"])
        self.assert_stable_error("FIELD_REQUIRED", engine.validate_view_command,
                                 task_id, "task.execute", {})
        self.assert_stable_error("COMMAND_UNKNOWN", engine.validate_view_command,
                                 task_id, "task.delete", {})
        executed = engine.execute_task(task_id, now=11)
        self.assertEqual("waiting_external", executed["state"])
        waiting = engine.task_view(task_id, now=11)
        self.assertIn("task.receipt", waiting["available_commands"])
        effect_id = waiting["pending_effects"][0]["effect_id"]
        receipt_check = engine.validate_view_command(task_id, "task.receipt", {
            "task_id": task_id, "receipt_id": "view-receipt", "status": "success",
            "effect_id": effect_id,
        })
        self.assertTrue(receipt_check["valid"])
        self.assert_stable_error("EFFECT_UNKNOWN", engine.validate_view_command,
                                 task_id, "task.receipt", {
                                     "task_id": task_id, "receipt_id": "bad",
                                     "status": "success", "effect_id": "missing",
                                 })
        receipt = engine.receipt({
            "task_id": task_id, "receipt_id": "view-receipt",
            "effect_id": effect_id, "status": "success", "result": {"ok": True},
        })
        self.assertEqual("succeeded", receipt["state"])
        final = engine.task_view(task_id, now=12)
        self.assertIn("task.correct", final["available_commands"])
        self.assertNotIn("task.execute", final["available_commands"])
        self.assertEqual("succeeded", final["events"][-1]["to"])
        self.assertEqual([item["logical_sequence"] for item in final["history"]],
                         list(range(1, len(final["history"]) + 1)))
        adapted = adapters.task_view(final)
        self.assertFalse(adapted["can_correct"])
        self.assertTrue(adapted["correction_available"])
        segmented_task = engine.submit_task({
            "task_id": "task-view-segment", "capability": "segment",
            "input": {"text": "苹果", "dictionary": [{"key": "苹果", "frequency": 9}],
                      "include_context": True},
        })
        explanation_view = adapters.task_view(engine.task_view(segmented_task["task_id"]))
        self.assertIn("segmentation", explanation_view["explanations"])
        self.assertEqual("苹果", explanation_view["explanations"]["segmentation"]["tokens"][0]["text"])
        collision_task = engine.submit_task({
            "task_id": "task-view-collision", "capability": "penetrate",
            "input": {"layers": [{"dimension": 1, "cells": [1]}]},
        })
        collision_view = adapters.task_view(engine.task_view(collision_task["task_id"]))
        self.assertIn("collision", collision_view["explanations"])
        self.assertTrue(collision_view["explanations"]["collision"]["trajectory"])

        # A separate queue message exercises real claim/ack event projection
        # and message-state validation without exposing its lease token.
        message = engine.queue_submit("message_queue", {
            "message_type": "host.probe", "task_id": task_id,
            "payload": {"value": 1}, "idempotency_key": "view-probe",
        })
        claimed = engine.queue_claim("message_queue", now=12, limit=10)
        claimed_message = next(item for item in claimed["messages"]
                              if item["message_id"] == message["message_id"])
        queue_view = engine.queue_view("message_queue")
        projected = next(item for item in queue_view["messages"]
                         if item["message_id"] == message["message_id"])
        self.assertNotIn("lease_token", projected)
        self.assertIn("queue.ack", projected["available_commands"])
        self.assertTrue(engine.validate_queue_command("message_queue", "queue.ack", {
            "queue": "message_queue", "message_id": message["message_id"],
            "lease_token": claimed_message["lease_token"],
        })["valid"])
        self.assert_stable_error("MESSAGE_STATE_INVALID", engine.validate_queue_command,
                                 "message_queue", "queue.claim", {
                                     "queue": "message_queue",
                                     "message_id": message["message_id"],
                                 })
        engine.queue_ack("message_queue", message["message_id"],
                          claimed_message["lease_token"], {"ok": True})
        after_ack = engine.queue_view("message_queue")
        message_events = [event for event in after_ack["events"]
                          if event["message_id"] == message["message_id"]]
        self.assertEqual(["submit", "claim", "ack"],
                         [event["event_type"] for event in message_events])
        self.assertEqual([event["event_seq"] for event in message_events],
                         sorted(event["event_seq"] for event in message_events))
        json.dumps(final, ensure_ascii=False, sort_keys=True, allow_nan=False)
        json.dumps(after_ack, ensure_ascii=False, sort_keys=True, allow_nan=False)

        # A separate transient-failure task covers queued → retry wait → due →
        # running → succeeded in the same ordered host event model.
        retry_task = engine.submit_task({
            "task_id": "task-view-retry", "capability": "add",
            "input": add_payload(1, 2), "auto_execute": False,
            "retry_policy": {"base_backoff": 5, "max_backoff": 5, "max_attempts": 2},
        })
        with mock.patch("superintelligence.task_engine.execute_operation",
                        side_effect=StableError("STORAGE_IO_ERROR", "injected", "/io")):
            failed = engine.execute_task(retry_task["task_id"], now=20)
        self.assertEqual("queued", failed["state"])
        waiting_retry = engine.view_task(retry_task["task_id"])
        self.assertFalse(waiting_retry["retry_due"])
        self.assertIn("task.retry_due", waiting_retry["available_commands"])
        due = engine.retry_due(now=26, task_id=retry_task["task_id"])
        self.assertIn(retry_task["task_id"], due["task_ids"])
        completed_retry = engine.execute_task(retry_task["task_id"], now=26)
        self.assertEqual("succeeded", completed_retry["state"])
        retry_view = engine.view_task(retry_task["task_id"])
        event_types = [event["event_type"] for event in retry_view["events"]]
        self.assertIn("task.retry_scheduled", event_types)
        self.assertIn("task.retry_due", event_types)
        self.assertIn("task.state_transition", event_types)
        self.assertEqual("succeeded", retry_view["state"])
        self.assertTrue(all(event.get("task_id") == retry_task["task_id"]
                            for event in retry_view["events"]))

    def test_e2e12_reproducible_resource_report_and_common_vectors(self) -> None:
        """Close resource_step_io_report and compare all common vectors."""
        store = RecordStore(self.root)
        store.append("knowledge", {
            "key": "苹果", "frequency": 9, "language": "zh",
            "word_type": "word", "corpus_id": "e2e12",
        }, status="active")
        storage = store.query("knowledge", view="default")
        request = {
            "capability": "segment",
            "input": {"text": "苹果", "storage": {"root": str(self.root)}},
        }
        engine = TaskEngine(self.root, now=10)
        task = engine.submit_task(request)
        report = resource_report.build_resource_report(
            task["result"], storage, task,
            usage={"peak_rss_bytes": 4096, "logical_io": 2},
            request=request, cache_entries=1,
        )
        repeated = resource_report.build_resource_report(
            task["result"], storage, task,
            usage={"peak_rss_bytes": 4096, "logical_io": 2},
            request=request, cache_entries=1,
        )
        self.assertEqual(report, repeated)
        self.assertEqual("resource.report", report["kind"])
        self.assertEqual(2, report["logical_io"])
        self.assertEqual(1, report["storage_counts"]["query_count"])
        self.assertEqual(1, report["task_total_steps"])
        self.assertIsInstance(report["candidate_count"], int)
        self.assertEqual(4096, report["peak_rss_bytes"])
        self.assertEqual("caller_supplied:peak_rss_bytes",
                         report["host_memory"]["source"])
        self.assertFalse(report["status_size"]["is_process_memory"])
        limitation_codes = {item["code"] for item in report["limitations"]}
        self.assertIn("LOGICAL_IO_IS_NOT_SYSCALL_IO", limitation_codes)
        self.assertIn("RSS_IS_PROCESS_WIDE_AND_OPTIONAL", limitation_codes)
        self.assertIn("STATUS_SIZE_IS_SERIALIZED_VIEW", limitation_codes)
        rendered = resource_report.render_resource_report(report)
        self.assertEqual(rendered, resource_report.render_resource_report(repeated))

        vector_document = json.loads(
            (ROOT / "shared" / "vectors" / "core-v1.json").read_text(encoding="utf-8")
        )
        observations = {}
        for vector in vector_document["vectors"]:
            request_payload = vector["input"]
            request_id = vector["context"]["request_id"]
            python_response = handle_request({
                "schema_version": "1.0.0", "id": request_id,
                "command": request_payload["command"],
                "payload": copy.deepcopy(request_payload["payload"]),
            })
            zig_response = run_zig_json({
                "schema_version": "1.0.0", "id": request_id,
                "command": request_payload["command"],
                "payload": request_payload["payload"],
            }, timeout=30)
            normalization = vector["normalize"]
            observations[vector["id"]] = {
                "python": normalize_observation(python_response, normalization),
                "zig": normalize_observation(zig_response, normalization),
            }
        comparison = resource_report.compare_core_vectors(
            vector_document["vectors"], observations, float_tolerance=0.0,
        )
        self.assertEqual(len(vector_document["vectors"]), comparison["vector_count"])
        self.assertEqual(0, comparison["mismatch_count"], comparison["differences"])
        self.assertEqual(comparison, resource_report.compare_core_vectors(
            vector_document["vectors"], observations, float_tolerance=0.0,
        ))
        # The comparator itself must locate a deliberately introduced float
        # difference and keep integer comparisons exact.
        sample_id = vector_document["vectors"][0]["id"]
        changed = copy.deepcopy(observations)
        changed[sample_id]["python"]["result"]["text_length"] += 1
        changed[sample_id]["zig"]["result"]["text_length"] += 2
        located = resource_report.compare_core_vectors(
            vector_document["vectors"][:1], changed,
        )
        self.assertFalse(located["results"][0]["matched"])
        self.assertIn("path", located["results"][0]["first_difference"])
        float_vectors = [{"id": "float-demo", "compare_paths": ["/result/value"],
                          "tolerance": "declared_float_abs"}]
        float_observations = {"float-demo": {
            "python": {"result": {"value": 1.0}},
            "zig": {"result": {"value": 1.001}},
        }}
        self.assertFalse(resource_report.compare_core_vectors(
            float_vectors, float_observations, float_tolerance=0.0001,
        )["results"][0]["matched"])
        within = resource_report.compare_core_vectors(
            float_vectors, float_observations, float_tolerance=0.01,
        )
        self.assertTrue(within["results"][0]["matched"])
        self.assertEqual(0.01, within["float_tolerance"])

    def test_e2e14_existing_logic_task_suite_is_the_reuse_evidence(self) -> None:
        """Execute the existing task-checkpoint/v2 recompute tests directly."""
        import test_logic_task_p0

        names = [
            "test_v1_v2_switch_from_checkpoint_preserves_old_input_and_memory_lineage",
            "test_saved_checkpoint_snapshot_restores_then_recomputes_v2",
            "test_worker_impacted_later_steps_recompute_with_selected_v2",
        ]
        suite = unittest.TestSuite(
            test_logic_task_p0.LogicTaskTests(name) for name in names
        )
        result = unittest.TestResult()
        suite.run(result)
        self.assertTrue(result.wasSuccessful(), {
            "failures": [str(item) for item, _ in result.failures],
            "errors": [str(item) for item, _ in result.errors],
        })
        self.assertEqual(3, result.testsRun)

    def test_e2e23_language_candidates_provenance_and_clarification(self) -> None:
        """Close full_language_semantic_mapping without inventing six values."""
        text = "小明先放下苹果，然后拿起书，向右穿过木林，非常危险，持续3秒。"
        segmented = segment({
            "text": text,
            "dictionary": [
                {"key": key, "frequency": 5, "pos": pos}
                for key, pos in [
                    ("小明", "名词"), ("苹果", "名词"), ("书", "名词"),
                    ("木", "名词"), ("林", "名词"), ("先", "副词"),
                    ("然后", "连词"), ("右", "方位词"), ("非常", "副词"),
                ]
            ],
            "include_context": True,
        })
        mapped = adapters.map_language_scene({
            "text": text, "tokens": segmented["tokens"],
            "direction_role": "source_movement", "quantity_target": "time_range",
        })
        categories = {item["category"] for item in mapped["candidates"]}
        self.assertEqual({"order", "entity", "direction", "hierarchy", "degree", "quantity"},
                         categories)
        self.assertFalse(mapped["must_clarify"], mapped["questions"])
        self.assertEqual(6, mapped["element_count"])
        self.assertEqual(set(adapters.SIX_SLOTS), set(mapped["six_slots"]))
        for candidate in mapped["candidates"]:
            source = candidate["source"]
            self.assertEqual(text[source["start"]:source["end"]], source["text"])
            self.assertIsNotNone(source["rule_version"])
            self.assertIn("token_index", source)
            self.assertTrue(candidate["input_path"] if "input_path" in candidate else source["rule"])
        nouns = [item for item in mapped["entities"] if item["value"] in {"苹果", "书", "木", "林"}]
        self.assertTrue(nouns)
        for entity in nouns:
            self.assertFalse(entity["six_values_fabricated"])
        self.assertTrue(all(slot["value"] is None for name, slot in mapped["six_slots"].items()
                            if name != "time_range"))
        self.assertEqual(3, mapped["six_slots"]["time_range"]["value"])
        self.assertEqual("candidate_value", mapped["six_slots"]["time_range"]["status"])
        hierarchy = [item for item in mapped["candidates"] if item["category"] == "hierarchy"]
        self.assertEqual({"small", "same"}, {item["hierarchy"] for item in hierarchy})
        self.assertTrue(all(item["numeric_value"] is None for item in hierarchy))
        degree = next(item for item in mapped["candidates"] if item["category"] == "degree")
        self.assertIsNone(degree["multiplier"])

        ambiguous = adapters.map_language_scene({
            "text": "他向右走，持续3秒。",
            "tokens": [{"text": "向右", "start": 1, "end": 3}],
        })
        self.assertTrue(ambiguous["must_clarify"])
        self.assertTrue(any(item["field"] == "direction_role" for item in ambiguous["questions"]))
        self.assertTrue(any(item["field"] == "quantity_target" for item in ambiguous["questions"]))
        self.assertFalse(ambiguous["executable"])
        for question in ambiguous["questions"]:
            self.assertEqual("TARGET_AMBIGUOUS", question["code"])
            self.assertTrue(question["source"]["start"] < question["source"]["end"])

        # A confirmed explicit binding is the only path that fills another
        # operational slot here; it retains the exact source and rule version.
        explicit = adapters.map_language_scene({
            "text": "质量为7千克",
            "slot_bindings": [{"slot": "space_base", "value": 7,
                               "start": 3, "end": 4, "unit": "千克",
                               "rule_version": "confirmed-rule-v9"}],
        })
        self.assertEqual(7, explicit["six_slots"]["space_base"]["value"])
        self.assertEqual("confirmed-rule-v9",
                         explicit["six_slots"]["space_base"]["evidence"][0]["rule_version"])
        self.assert_stable_error("SIX_ELEMENT_COUNT_INVALID", adapters.map_language_scene, {
            "text": "甲", "slot_bindings": [{"slot": "seventh_value", "value": 1}],
        })


if __name__ == "__main__":
    unittest.main()
