"""Real CLI smoke tests for the P0 module-to-dispatch bindings.

Every requested command is executed through ``handle_request`` (and one through
``main``), so these tests exercise the request/response envelope and the real
underlying implementation rather than only the supported-command registry.
"""
from __future__ import annotations

import copy
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence.cli import handle_request, main  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402


class NewCommandCliTests(unittest.TestCase):
    """Shared helpers for isolated caller-owned roots."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def response(self, command: str, payload: dict, request_id: str | None = None) -> dict:
        """Execute one request and return the complete envelope."""
        return handle_request({
            "schema_version": "1.0.0",
            "id": request_id or f"req-{command}",
            "command": command,
            "payload": payload,
        })

    def ok(self, command: str, payload: dict, request_id: str | None = None) -> dict:
        """Assert a successful envelope and return its result payload."""
        response = self.response(command, payload, request_id)
        self.assertEqual(command, response["kind"], response)
        self.assertEqual("1.0.0", response["schema_version"])
        self.assertEqual(request_id or f"req-{command}", response["id"])
        self.assertEqual({"schema_version", "kind", "id", "payload", "extensions"}, set(response))
        return response["payload"]

    def error_code(self, command: str, payload: dict) -> str:
        """Assert the unified error envelope and return its stable code."""
        response = self.response(command, payload)
        self.assertEqual("error", response["kind"], response)
        return response["payload"]["error"]["code"]

    @staticmethod
    def add_input() -> dict:
        """Build a valid deterministic spacetime addition input."""
        return {
            "side": "time",
            "a": {"time": {"dimension": 1, "values": 2}},
            "b": {"time": {"dimension": 1, "values": 3}},
        }


class ConfigCommandTests(NewCommandCliTests):
    """Configuration normalization, validation and environment independence."""

    def test_normalize_and_validate_real_configs(self) -> None:
        normalized = self.ok("config.normalize", {
            "config": {"max_steps": 17, "cache_entries": 9},
        })
        self.assertEqual(17, normalized["max_steps"])
        self.assertEqual(9, normalized["page_cache_entries"])
        self.assertNotIn("cache_entries", normalized)

        valid = self.ok("config.validate", {"config": {"max_steps": 17}})
        self.assertTrue(valid["valid"])
        self.assertEqual(0, valid["error_count"])

        invalid = self.ok("config.validate", {"config": {"max_steps": 0}})
        self.assertFalse(invalid["valid"])
        self.assertEqual("MINIMUM", invalid["errors"][0]["code"])

        unknown = self.error_code("config.normalize", {"config": {"typo": 1}})
        self.assertEqual("FIELD_UNKNOWN", unknown)

    def test_direct_payload_and_environment_is_not_a_config_source(self) -> None:
        environment = {
            "API_KEY": "must-not-be-read",
            "SUPERINTELLIGENCE_MAX_STEPS": "1",
            "MAX_STEPS": "2",
        }
        with mock.patch.dict(os.environ, environment, clear=True):
            normalized = self.ok("config.normalize", {"max_steps": 23})
        self.assertEqual(23, normalized["max_steps"])
        self.assertNotIn("must-not-be-read", json.dumps(normalized))

        # The same mapping also works through the real stdin/JSON-argument CLI.
        # Test isolation: runtime persistence to repo data/ is disabled.
        output = io.StringIO()
        request = json.dumps({
            "id": "cli-config", "command": "config.normalize",
            "payload": {"value": {"max_steps": 24}},
        })
        with redirect_stdout(output), mock.patch.dict(os.environ, {"SUPERINTELLIGENCE_PERSIST": "off"}):
            exit_code = main([request])
        self.assertEqual(0, exit_code)
        response = json.loads(output.getvalue())
        self.assertEqual("cli-config", response["id"])
        self.assertEqual(24, response["payload"]["max_steps"])


class PreparationCommandTests(NewCommandCliTests):
    """Collection planning, full preparation and frozen run contexts."""

    def test_plan_prepare_create_verify_and_refresh_context(self) -> None:
        plan = self.ok("preparation.plan", {"capability": "segment"})
        self.assertEqual("segment", plan["capability"])
        self.assertTrue(plan["plan_sha256"])
        self.assertIn("knowledge:dictionary", {item["requirement_id"] for item in plan["knowledge"]})

        prepared = self.ok("preparation.prepare", {
            "capability": "segment",
            "input": {"text": "甲"},
        })
        self.assertEqual("segment", prepared["capability"])
        self.assertEqual("甲", prepared["slots"]["values"]["text"])
        self.assertIn(prepared["readiness"]["status"], {"ready", "degraded"})

        context = self.ok("preparation.context", {
            "action": "create", "prepared": prepared,
            "run_id": "run-cli", "task_id": "task-cli",
        })
        self.assertTrue(context["context_id"].startswith("context-"))
        self.assertEqual("run-cli", context["run_id"])

        verified = self.ok("preparation.context", {
            "action": "verify", "context": context,
        })
        self.assertTrue(verified["valid"])

        refreshed = self.ok("preparation.context", {
            "old_context": context, "new_prepared": prepared,
        })
        self.assertEqual(context["context_version"], refreshed["parent_context_version"])
        self.assertNotEqual(context["context_version"], refreshed["context_version"])

        tampered = copy.deepcopy(context)
        tampered["versions"]["plan_sha256"] = "changed"
        self.assertEqual(
            "RECORD_HASH_MISMATCH",
            self.error_code("preparation.context", {"action": "verify", "context": tampered}),
        )


class StorageCommandTests(NewCommandCliTests):
    """Compaction plus export/verify/import smoke test on real JSONL files."""

    def test_compact_snapshot_export_verify_and_import(self) -> None:
        source_root = self.base / "source-store"
        destination = self.base / "snapshot"
        restore_root = self.base / "restored-store"

        appended = self.ok("storage.append", {
            "state_root": str(source_root),
            "category": "knowledge",
            "record": {"key": "cli-k", "frequency": 7},
            "source": "cli-smoke", "status": "active",
        })
        self.assertTrue(appended["record_id"])

        compacted = self.ok("storage.compact", {
            "state_root": str(source_root), "category": "knowledge",
        })
        self.assertTrue(compacted["active"] if "active" in compacted else compacted["changed"])
        self.assertTrue(compacted["originals_retained"])

        status = self.ok("storage.compaction_status", {
            "state_root": str(source_root), "category": "knowledge",
        })
        self.assertTrue(status["active"])
        self.assertEqual("compacted_default", status["fallback"])

        exported = self.ok("storage.snapshot_export", {
            "state_root": str(source_root),
            "destination": str(destination),
            "category": "knowledge",
        })
        self.assertTrue(exported["complete"])
        self.assertGreaterEqual(exported["file_count"], 2)

        verified = self.ok("storage.snapshot_verify", {"source": str(destination)})
        self.assertTrue(verified["valid"])
        self.assertEqual(["knowledge"], verified["categories"])

        imported = self.ok("storage.snapshot_import", {
            "source": str(destination), "destination": str(restore_root),
        })
        self.assertTrue(imported["restored"])
        self.assertEqual(str(restore_root), imported["root"])

        queried = self.ok("storage.query", {
            "state_root": str(restore_root),
            "category": "knowledge",
            "logical_key": "cli-k",
        })
        self.assertEqual(1, len(queried["records"]))
        self.assertEqual(7, queried["records"][0]["record"]["frequency"])

        self.assertEqual(
            "STORAGE_CATEGORY_INVALID",
            self.error_code("storage.compact", {
                "state_root": str(source_root), "category": "not-a-category",
            }),
        )


class TaskAndResourceCommandTests(NewCommandCliTests):
    """Task retry/cancel/terminate controls and the deterministic resource view."""

    def test_retry_retry_due_cancel_terminate_and_report(self) -> None:
        root = self.base / "task-store"
        common = {"state_root": str(root), "input": self.add_input()}
        retry_task = self.ok("task.submit", {
            **common, "task_id": "task-retry", "capability": "add",
            "auto_execute": False, "now": 100,
            "retry_policy": {"base_backoff": 5, "max_attempts": 3},
        })
        cancel_task = self.ok("task.submit", {
            **common, "task_id": "task-cancel", "capability": "add",
            "auto_execute": False, "now": 100,
        })
        terminate_task = self.ok("task.submit", {
            **common, "task_id": "task-terminate", "capability": "add",
            "auto_execute": False, "now": 100,
        })
        self.assertEqual("queued", retry_task["state"])
        self.assertEqual("queued", cancel_task["state"])
        self.assertEqual("queued", terminate_task["state"])

        # Seed the durable failed/pretry state directly so this CLI smoke test
        # does not depend on execution internals outside the four commands.
        engine = TaskEngine(root)
        tasks = engine._load_tasks()
        retry_record = tasks["task-retry"]
        retry_record["state"] = "failed"
        retry_record["counts"]["total_steps"] = 1
        retry_record["error"] = {
            "code": "EXTERNAL_TIMEOUT", "message": "injected timeout",
            "path": "/injected", "retryable": True, "missing": [], "details": {},
        }
        engine._set_meta(retry_record, "attempt", 1)
        engine._set_meta(retry_record, "next_retry_at", 105)
        engine._save_tasks(tasks)

        retried = self.ok("task.retry", {
            "state_root": str(root), "task_id": "task-retry", "now": 105,
        })
        self.assertTrue(retried["applied"])
        self.assertTrue(retried["retry_scheduled"])

        due = self.ok("task.retry_due", {"state_root": str(root), "now": 105})
        self.assertIn("task-retry", due["task_ids"])
        self.assertGreaterEqual(due["count"], 1)

        cancelled = self.ok("task.cancel", {
            "state_root": str(root), "task_id": "task-cancel",
            "reason": "cli smoke cancel", "now": 106,
        })
        self.assertEqual("cancelled", cancelled["state"])
        self.assertTrue(cancelled["applied"])

        terminated = self.ok("task.terminate", {
            "state_root": str(root), "task_id": "task-terminate",
            "reason": "cli smoke terminate", "now": 106,
        })
        self.assertEqual("terminated", terminated["state"])
        self.assertTrue(terminated["applied"])

        report = self.ok("resource.report", {
            "state_root": str(root), "task_id": "task-retry",
            "storage_results": {
                "count": 1, "record_reads": 2,
                "jsonl_lines_scanned": 3, "index_used": True,
            },
            "usage": {"peak_rss_bytes": 4096, "logical_io": 7},
            "config": {"page_cache_entries": 128},
            "cache_entries": 2,
        })
        self.assertEqual(1, report["algorithm_counts"]["task_counts"]["total_steps"])
        self.assertEqual(4096, report["peak_rss_bytes"])
        self.assertTrue(report["host_memory"]["available"])
        self.assertEqual(7, report["logical_io"])
        self.assertEqual(1, report["storage_counts"]["query_count"])
        self.assertEqual(2, report["cache"]["entries"])
        self.assertEqual(128, report["cache"]["entry_limit"])
        self.assertTrue(report["deterministic_without_optional_host_usage"])

        explicit_task = self.ok("task.get", {
            "state_root": str(root), "task_id": "task-cancel",
        })
        self.assertEqual("cancelled", explicit_task["state"])
        self.assertEqual("terminated", terminated["state"])


class LogicCommandTests(NewCommandCliTests):
    """Registration/hash verification and explicit-trust-only invocation."""

    def test_register_verify_and_invoke_requires_payload_trust(self) -> None:
        source_root = self.base / "trusted-source"
        source_root.mkdir()
        source = source_root / "logic.py"
        source.write_text(
            "def main(context):\n"
            "    return {'answer': context['value'] + 2}\n",
            encoding="utf-8",
        )
        registry_root = self.base / "registry"
        common = {
            "state_root": str(registry_root),
            "source_root": str(source_root),
            "logic_id": "cli-demo",
            "version": "1.0.0",
        }

        registered = self.ok("logic.register", {
            **common, "source_path": str(source),
            "entrypoint": "main", "dependencies": [],
        })
        self.assertTrue(registered["registered"])
        self.assertFalse(registered["execution_loaded"])

        verified = self.ok("logic.verify", common)
        self.assertTrue(verified["verified"])
        self.assertEqual("main", verified["entrypoint"])

        denied = self.response("logic.invoke", {
            **common, "context": {"value": 40},
        })
        self.assertEqual("error", denied["kind"])
        self.assertEqual(
            "PATH_POLICY_INVALID", denied["payload"]["error"]["code"], denied,
        )
        self.assertFalse((registry_root / "calls.jsonl").exists())

        invoked = self.ok("logic.invoke", {
            **common,
            "context": {"value": 40},
            "trusted_roots": [str(source_root)],
            "call_id": "cli-call-1",
        })
        self.assertTrue(invoked["ok"])
        self.assertEqual({"answer": 42}, invoked["result"])
        self.assertEqual("cli-call-1", invoked["call_id"])


class ExistingCommandCompatibilityTests(NewCommandCliTests):
    """A small guard that old commands still use the same envelope and results."""

    def test_ping_and_text_offsets(self) -> None:
        ping = self.ok("ping", {})
        self.assertTrue(ping["pong"])
        self.assertIn("config.normalize", ping["supported_commands"])
        offsets = self.ok("text.offsets", {"text": "A汉", "start": 1, "end": 2})
        self.assertEqual("汉", offsets["span"]["text"])
        self.assertEqual(1, offsets["span"]["start"])
        self.assertEqual(2, offsets["span"]["end"])


if __name__ == "__main__":
    unittest.main()
