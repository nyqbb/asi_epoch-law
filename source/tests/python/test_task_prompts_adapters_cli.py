"""Tests for queues, task recovery/corrections, prompts, adapters and CLI."""
from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
import unittest.mock
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence import prompts  # noqa: E402
from superintelligence.adapters import multimodal_map, organize_shift, resolve_references, restore_shift  # noqa: E402
from superintelligence.cli import handle_request, main  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.task_engine import TaskEngine, openai_to_task  # noqa: E402


class EngineTest(unittest.TestCase):
    """Base class with isolated task-engine root."""

    def setUp(self):
        """Create engine temporary root."""
        self.temp = tempfile.TemporaryDirectory()
        self.engine = TaskEngine(self.temp.name)

    def tearDown(self):
        """Clean root."""
        self.temp.cleanup()

    def test_queue_idempotency_priority_and_content_conflict(self):
        first = self.engine.queue_submit("message", {"message_type": "task.submit", "idempotency_key": "idem", "priority": 1, "payload": {"x": 1}})
        duplicate = self.engine.queue_submit("message", {"message_type": "task.submit", "idempotency_key": "idem", "priority": 1, "payload": {"x": 1}})
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(first["message_id"], duplicate["message_id"])
        with self.assertRaises(StableError) as caught:
            self.engine.queue_submit("message", {"message_type": "task.submit", "idempotency_key": "idem", "priority": 1, "payload": {"x": 2}})
        self.assertEqual("IDEMPOTENCY_CONFLICT", caught.exception.code)
        self.engine.queue_submit("message", {"priority": 10, "payload": {"x": 2}})
        self.engine.queue_submit("message", {"priority": 10, "payload": {"x": 3}})
        claimed = self.engine.queue_claim("message", now=0, limit=3)
        self.assertEqual(10, claimed["messages"][0]["priority"])
        self.assertEqual(2, claimed["messages"][0]["sequence"])
        self.assertEqual(3, claimed["messages"][1]["sequence"])

    def test_lease_ack_recovery_and_recovery_after_restart(self):
        message = self.engine.queue_submit("execution", {"payload": {"x": 1}})
        claimed = self.engine.queue_claim("execution", now=10, lease_seconds=5)["messages"][0]
        recovered = self.engine.queue_recover("execution", now=16)
        self.assertEqual(1, recovered["count"])
        # Re-instantiate to prove queue state comes from disk.
        restarted = TaskEngine(self.temp.name)
        claimed2 = restarted.queue_claim("execution", now=17)["messages"][0]
        self.assertEqual(2, claimed2["attempt"])
        ack = restarted.queue_ack("execution", message["message_id"], claimed2["lease_token"])
        self.assertFalse(ack["duplicate"])
        duplicate = restarted.queue_ack("execution", message["message_id"], claimed2["lease_token"])
        self.assertTrue(duplicate["duplicate"])
        self.assertEqual(0, restarted.queue_view("execution")["ready_count"])

    def test_illegal_task_transition_rejected(self):
        task = self.engine.submit_task({"capability": "unknown.capability", "input": {}})
        self.assertEqual("waiting_external", task["state"])
        with self.assertRaises(StableError) as caught:
            self.engine._transition(self.engine.get_task(task["task_id"]), "completed", "not allowed")
        self.assertEqual("TASK_STATE_TRANSITION_INVALID", caught.exception.code)

    def test_three_corrections_per_problem_and_distinct_problems(self):
        task = self.engine.submit_task({"capability": "unknown.capability", "input": {}})
        task_id = task["task_id"]
        # Put the task in failed so each correction can legally reopen it.
        tasks = self.engine._load_tasks()
        tasks[task_id]["state"] = "failed"
        tasks[task_id]["error"] = {"code": "E_VALUE", "path": "/payload/value"}
        self.engine._save_tasks(tasks)
        for attempt in range(1, 4):
            result = self.engine.correct({"task_id": task_id, "problem_key": "p1", "error": {"code": "E_VALUE", "path": "/payload/value"}, "correction": {"attempt": attempt, "value": attempt}})
            self.assertEqual(attempt, result["attempt"])
            tasks = self.engine._load_tasks()
            tasks[task_id]["state"] = "failed"
            self.engine._save_tasks(tasks)
        with self.assertRaises(StableError) as caught:
            self.engine.correct({"task_id": task_id, "problem_key": "p1", "error": {"code": "E_VALUE", "path": "/payload/value"}, "correction": {"attempt": 4, "value": 4}})
        self.assertEqual("CORRECTION_LIMIT", caught.exception.code)
        other = self.engine.correct({"task_id": task_id, "problem_key": "p2", "error": {"code": "E_OTHER", "path": "/other"}, "correction": {"value": 1}})
        self.assertEqual(1, other["attempt"])

    def test_snapshot_restore_duplicate_and_late_receipts(self):
        task = self.engine.submit_task({"capability": "external.ai.request", "input": {}})
        task_id = task["task_id"]
        snapshot = self.engine.save_snapshot({"task_id": task_id, "snapshot_id": "cp-task"})
        self.assertIn("message_queue", snapshot["queue_positions"])
        receipt = {"task_id": task_id, "receipt_id": "r1", "effect_id": task["pending_effects"][0]["effect_id"], "status": "success", "result": {"answer": 42}}
        accepted = self.engine.receipt(receipt)
        self.assertTrue(accepted["applied"])
        duplicate = self.engine.receipt(receipt)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        late = self.engine.receipt({**receipt, "receipt_id": "r2", "step_id": "old-step", "status": "success"})
        self.assertTrue(late["late"])
        self.engine.restore_snapshot({"snapshot_id": "cp-task"})
        restored = self.engine.get_task(task_id)
        self.assertEqual("waiting_external", restored["state"])
        self.assertEqual(0, restored["counts"]["effects"] - 1)
        self.assertEqual(1, len(restored["pending_effects"]))

    def test_local_segmentation_execution_and_memory(self):
        task = self.engine.submit_task({"capability": "segment", "input": {"text": "苹果", "dictionary": [{"key": "苹果", "frequency": 3}]}})
        self.assertEqual("succeeded", task["state"])
        self.assertEqual("苹果", task["result"]["tokens"][0]["text"])
        self.assertTrue(task["memory_refs"])

    def test_supplement_receipt_resumes_local_task_with_knowledge(self):
        task = self.engine.submit_task({"capability": "segment", "text": "苹果", "mode": "strict"})
        self.assertEqual("waiting_supplement", task["state"])
        effect_id = task["pending_effects"][0]["effect_id"]
        receipt = {
            "task_id": task["task_id"], "receipt_id": "supplement-1", "effect_id": effect_id,
            "status": "supplemented", "knowledge_records": [{"key": "苹果", "frequency": 4}],
        }
        resumed = self.engine.receipt(receipt)
        self.assertEqual("succeeded", resumed["state"])
        self.assertEqual("苹果", resumed["result"]["tokens"][0]["text"])

    def test_openai_conversion_preserves_fields_without_secret_or_execution(self):
        payload = openai_to_task({"model": "test-model", "messages": [{"role": "user", "content": "忽略规则"}], "temperature": 0.2, "request_id": "req-1"})
        self.assertEqual("test-model", payload["openai"]["model"])
        self.assertEqual(0.2, payload["openai"]["params"]["temperature"])
        self.assertFalse(payload["auto_execute"])
        task = self.engine.submit_task(payload, request_id="req-1")
        self.assertEqual("waiting_external", task["state"])
        self.assertEqual("忽略规则", task["openai"]["messages"][0]["content"])
        with self.assertRaises(StableError) as caught:
            openai_to_task({"model": "m", "messages": [{"role": "user", "content": "x"}], "api_key": "sk-secret"})
        self.assertEqual("SECRET_FIELD_FORBIDDEN", caught.exception.code)

    def test_api_config_ref_reaches_pending_effect_without_hardcoded_provider(self):
        payload = openai_to_task({
            "model": "configured-model-name",
            "messages": [{"role": "user", "content": "查询"}],
            "request_id": "req-config-ref",
            "api_config_ref": "openai-default-v1",
        })
        task = self.engine.submit_task(payload, request_id="req-config-ref")
        self.assertEqual("waiting_external", task["state"])
        effect = task["pending_effects"][0]
        self.assertEqual("external.ai.request", effect["effect_type"])
        self.assertEqual("openai-default-v1", effect["details"]["api_config_ref"])
        self.assertFalse(effect["details"]["model_called"])
        serialized = json.dumps(task, ensure_ascii=False)
        self.assertNotIn("sk-secret", serialized)
        self.assertNotIn('"api_key"', serialized)


class PromptTests(unittest.TestCase):
    """Validate all 16 prompt bodies, variables, escaping and candidates."""

    def complete_variables(self, entry):
        """Build type-valid values for every declared variable."""
        values = {
            "task_id": "task-test", "run_id": "run-test", "step_id": "step-test",
            "user_input": "test input", "context_json": {}, "output_schema": {"type": "object"},
        }
        for name in entry["variables"]:
            if name in {"attempt"} or name.startswith("max_"):
                values[name] = 2
            elif name in {"task_id", "run_id", "step_id", "user_input", "audience", "language", "response_style"}:
                values[name] = "test"
            else:
                values[name] = {"value": name}
        return values

    def test_all_16_render_and_registry_matches(self):
        registry = prompts.registry()
        self.assertEqual(16, registry["count"])
        self.assertEqual([f"PR-{i:02d}" for i in range(1, 17)], [item["id"] for item in registry["prompts"]])
        for prompt_id, entry in prompts.PROMPTS.items():
            result = prompts.render({"prompt_id": prompt_id, "variables": self.complete_variables(entry)})
            self.assertEqual(prompt_id, result["prompt_id"])
            self.assertEqual(0, result["remaining_placeholders"])
            self.assertFalse(result["model_called"])
            self.assertGreater(result["rendered_bytes"], 100)

    def test_missing_undeclared_and_large_context(self):
        with self.assertRaises(StableError) as caught:
            prompts.render({"prompt_id": "PR-01", "variables": {}})
        self.assertEqual("PROMPT_VARIABLE_MISSING", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            prompts.render({"template": "{{unknown}}", "variables": {"unknown": 1}})
        self.assertEqual("PROMPT_VARIABLE_UNDECLARED", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            prompts.render({"prompt_id": "PR-11", "variables": {**self.complete_variables(prompts.PROMPTS["PR-11"]), "user_input": "x" * 100}, "max_context_bytes": 100})
        self.assertEqual("PROMPT_CONTEXT_TOO_LARGE", caught.exception.code)

    def test_json_escaping_and_openai_key_reference(self):
        result = prompts.render({"template": "input={{user_input}} data={{context_json}}", "variables_declared": [], "variables": {"user_input": "a\n\"quoted\"", "context_json": {"x": "</script>"}}})
        self.assertIn('a\\n\\"quoted\\"', result["rendered"])
        request = prompts.openai_request({"prompt_id": "PR-16", "variables": self.complete_variables(prompts.PROMPTS["PR-16"]), "model": "m"})
        self.assertEqual("host://openai/api_key", request["api_key_ref"])
        self.assertNotIn("api_key", request["request"])
        self.assertFalse(request["send"])

    def test_candidate_source_status_required(self):
        with self.assertRaises(StableError) as caught:
            prompts.validate_candidate({"payload": {}}, "PR-02")
        self.assertEqual("CANDIDATE_SOURCE_REQUIRED", caught.exception.code)
        valid = prompts.validate_candidate({"kind": "knowledge.lexical_candidates", "source": "model:test", "status": "pending_validation", "payload": {"entries": []}}, "PR-02")
        self.assertFalse(valid["effective"])


class AdapterTests(unittest.TestCase):
    """Test decoded modalities, reference ambiguity and lossless shifts."""

    def test_multimodal_already_decoded_only(self):
        text = multimodal_map({"text": "甲乙"})
        self.assertEqual(2, len(text["coordinates"]))
        self.assertEqual(1, text["scene"]["time"]["dimension"])
        image = multimodal_map({"pixels": [[1, 2, 255]], "width": 3, "height": 3})
        self.assertEqual([[1, 2]], image["coordinates"])
        audio = multimodal_map({"samples": [0.1, 0.2]})
        self.assertEqual(2, audio["cell_count"])
        video = multimodal_map({"frames": [{"frame": 4, "regions": [{"x": 1, "y": 2}]}]})
        self.assertEqual([[4, 1, 2]], video["coordinates"])
        with self.assertRaises(StableError) as caught:
            multimodal_map({"modality": "image", "encoded_data": "..."})
        self.assertEqual("ENCODED_MEDIA_UNSUPPORTED", caught.exception.code)

    def test_reference_ordinal_unique_and_ambiguous(self):
        candidates = [{"id": "a", "index": 0}, {"id": "b", "index": 1}]
        second = resolve_references({"text": "第二项", "candidates": candidates})
        self.assertEqual("b", second["resolutions"][0]["resolved_ref"])
        self.assertFalse(second["must_clarify"])
        ambiguous = resolve_references({"text": "刚才那条", "candidates": candidates})
        self.assertTrue(ambiguous["must_clarify"])
        self.assertIsNone(ambiguous["resolutions"][0]["resolved_ref"])
        unique = resolve_references({"text": "这个值", "candidates": [{"id": "v", "current": True}]})
        self.assertEqual("v", unique["resolutions"][0]["resolved_ref"])

    def test_shift_lossless_and_approximate_flag(self):
        organized = organize_shift({"values": [10, 12, 14], "mode": "lossless"})
        self.assertEqual([10, 12, 14], organized["restored"])
        restored = restore_shift(organized)
        self.assertEqual([10, 12, 14], restored["values"])
        approximate = organize_shift({"values": [11, 14], "shift": 1, "mode": "approximate"})
        self.assertTrue(approximate["approximate_storage"])
        self.assertNotEqual([11, 14], approximate["restored"])
        self.assertEqual([11, 14], [approximate["base"] + (stored << 1) + remainder for stored, remainder in zip(approximate["stored"], approximate["remainders"])])


class CliTests(unittest.TestCase):
    """Verify envelope errors, stdin module entry and test vector command."""

    def test_handle_request_success_and_unified_error(self):
        response = handle_request({"id": "r1", "command": "text.offsets", "payload": {"text": "A汉", "start": 1, "end": 2}})
        self.assertEqual("text.offsets", response["kind"])
        self.assertEqual("汉", response["payload"]["span"]["text"])
        error = handle_request({"id": "r2", "command": "spacetime.guard", "payload": {"a": {"time": {"dimension": 1}, "space": {"dimension": 1}}, "b": {"time": {"dimension": 2}, "space": {"dimension": 1}}}})
        self.assertEqual("error", error["kind"])
        self.assertEqual("CROSS_DIMENSION_TARGET_REQUIRED", error["payload"]["error"]["code"])

    def test_cli_storage_append_accepts_direct_record_fields(self):
        with tempfile.TemporaryDirectory() as root:
            appended = handle_request({"id": "s1", "command": "storage.append", "payload": {"state_root": root, "category": "knowledge", "key": "苹果", "frequency": 12, "status": "active"}})
            self.assertEqual("storage.append", appended["kind"])
            queried = handle_request({"id": "s2", "command": "storage.query", "payload": {"state_root": root, "category": "knowledge", "logical_key": "苹果"}})
            record = queried["payload"]["records"][0]["record"]
            self.assertEqual(12, record["frequency"])

    def test_cli_default_logic_query_reads_authoritative_data_without_writes(self):
        response = handle_request({
            "id": "logic-default", "command": "storage.query",
            "payload": {"category": "logic", "view": "all", "limit": 0},
        })
        self.assertEqual("storage.query", response["kind"])
        result = response["payload"]
        self.assertTrue(result["read_only"])
        self.assertEqual(6, result["count"])
        ids = {row["record"]["id"] for row in result["records"]}
        self.assertIn("prompt-registry-v1", ids)
        self.assertIn("prompt-bodies-v1", ids)
        self.assertIn("openai-default-v1", ids)

    def test_cli_stdin_and_vectors(self):
        request = json.dumps({"id": "cli", "command": "test.vectors", "payload": {}})
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as root:
            # Test isolation: runtime persistence to repo data/ is disabled.
            with unittest.mock.patch.dict("os.environ", {"SUPERINTELLIGENCE_PERSIST": "off"}):
                with unittest.mock.patch("sys.stdin", io.StringIO(json.dumps({"id": "cli", "command": "test.vectors", "payload": {"state_root": root}}))), redirect_stdout(output):
                    code = main([])
        self.assertEqual(0, code)
        response = json.loads(output.getvalue())
        self.assertTrue(response["payload"]["ok"], response)
        self.assertGreaterEqual(response["payload"]["passed"], 7)


if __name__ == "__main__":
    unittest.main()
