"""E2E-14 task-level logic pinning, checkpoint switch and recompute tests.

The tests use only local temporary files and benign registered Python source.
They do not call a model or access the network.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import unittest.mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence import logic_registry  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.logic_registry import LogicRegistry  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402


def source_v1() -> str:
    """Return a deterministic v1 function that echoes its input value."""
    return "VERSION='v1'\nCALLS=[]\ndef main(context):\n    CALLS.append(dict(context))\n    return {'version': VERSION, 'value': context['value']}\n"


def source_v2() -> str:
    """Return a deterministic v2 function with an observable new result."""
    return "VERSION='v2'\nCALLS=[]\ndef main(context):\n    CALLS.append(dict(context))\n    return {'version': VERSION, 'value': context['value'] + 1}\n"


class LogicTaskTests(unittest.TestCase):
    """Explicit five-field bindings and durable version-aware recomputation."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name)
        self.registry_root = self.base / "registry"
        self.tasks_root = self.base / "tasks"
        self.v1_source = self.base / "logic_v1.py"
        self.v2_source = self.base / "logic_v2.py"
        self.v1_source.write_bytes(source_v1().encode("utf-8"))
        self.v2_source.write_bytes(source_v2().encode("utf-8"))
        self.registry = LogicRegistry(self.registry_root, trusted_roots=[self.base])
        v1 = self.registry.register("demo", "1.0.0", self.v1_source, entrypoint="main")
        self.v1_hash = v1["logic"]["source_sha256"]
        self.v2_hash = None
        self.ref_v1 = {
            "registry_root": str(self.registry_root),
            "name": "demo",
            "version": "1.0.0",
            "entrypoint": "main",
            "expected_sha256": self.v1_hash,
        }
        self.ref_v2 = None
        self.engine = TaskEngine(self.tasks_root, logic_registry=self.registry)

    def register_v2(self) -> dict:
        """Register v2 only after the test has executed its v1 task."""
        v2 = self.registry.register("demo", "2.0.0", self.v2_source, entrypoint="main")
        self.v2_hash = v2["logic"]["source_sha256"]
        self.ref_v2 = {
            **self.ref_v1,
            "version": "2.0.0",
            "expected_sha256": self.v2_hash,
        }
        return self.ref_v2

    def tearDown(self):
        self.temporary.cleanup()

    def submit_v1(self, task_id: str = "task-logic-1", **extra):
        """Create and execute one v1 logic task through the generic API."""
        return self.engine.submit_task({
            "task_id": task_id,
            "capability": "logic.execute",
            "input": {"value": 10, "logic_ref": self.ref_v1},
            **extra,
        })

    def test_generic_submit_requires_and_verifies_complete_binding(self):
        """payload.logic_ref and input.logic_ref both reach strict verification."""
        first = self.submit_v1()
        self.assertEqual("succeeded", first["state"])
        self.assertEqual({"version": "v1", "value": 10}, first["result"])
        self.assertEqual(self.ref_v1, first["input"]["logic_ref"])
        checkpoint = first["step_checkpoints"]["step-1"]
        self.assertEqual("1.0.0", checkpoint["logic"]["version"])
        self.assertEqual(self.v1_hash, checkpoint["logic"]["source_sha256"])
        self.assertEqual("main", checkpoint["logic"]["entrypoint"])
        self.assertEqual(str(self.registry_root.resolve()), checkpoint["logic"]["registry_root"])

        second = self.engine.submit_task({
            "task_id": "task-logic-alias",
            "capability": "logic.execute",
            "input": {"value": 3},
            "logic_ref": self.ref_v1,
        })
        self.assertEqual("succeeded", second["state"])
        self.assertEqual(self.ref_v1, second["input"]["logic_ref"])

        # Create without auto-execution so the missing binding is rejected by
        # execution preflight rather than by task submission.
        created = self.engine.submit_task({
            "task_id": "missing-pin",
            "capability": "logic.execute",
            "input": {"value": 1},
            "auto_execute": False,
        })
        self.assertEqual("queued", created["state"])
        with self.assertRaises(StableError) as caught:
            self.engine.execute_task("missing-pin")
        self.assertEqual("FIELD_REQUIRED", caught.exception.code)
        self.assertEqual("logic_binding_required", caught.exception.details["reason"])
        self.assertEqual(0, self.engine.get_task("missing-pin")["counts"]["total_steps"])

    def test_execute_logic_task_strict_preflight_creates_nothing_for_bad_ref(self):
        """The strict API rejects unknown/tampered bindings before task creation."""
        unknown = {**self.ref_v1, "version": "9.9.9", "expected_sha256": "0" * 64}
        with unittest.mock.patch.object(logic_registry, "exec", side_effect=AssertionError("must not import")):
            with self.assertRaises(StableError) as caught:
                self.engine.execute_logic_task({
                    "task_id": "must-not-exist", "input": {"value": 1}, "logic_ref": unknown,
                })
        self.assertEqual("RECORD_NOT_FOUND", caught.exception.code)
        with self.assertRaises(StableError):
            self.engine.get_task("must-not-exist")
        self.assertEqual([], self.registry.calls("demo"))

        bad_hash = {**self.ref_v1, "expected_sha256": "0" * 64}
        with self.assertRaises(StableError) as caught:
            self.engine.execute_logic_task({"input": {"value": 1}, "logic_ref": bad_hash})
        self.assertEqual("RECORD_HASH_MISMATCH", caught.exception.code)
        self.assertEqual("source_hash_mismatch", caught.exception.details["reason"])
        tasks_path = self.tasks_root / "tasks.json"
        self.assertFalse(tasks_path.exists(), "invalid strict submission must not create task state")

    def test_v1_v2_switch_from_checkpoint_preserves_old_input_and_memory_lineage(self):
        """v2 recomputes without mutating the original v1 task input/context."""
        original = self.submit_v1()
        task_id = original["task_id"]
        old_ref = original["extensions"]["current_memory_ref"]
        old_input = json.loads(json.dumps(original["input"], sort_keys=True))
        old_memory = self.engine.store.get_memory(seq=old_ref["received_seq"])["envelope"]
        self.register_v2()
        self.registry.activate(
            "demo", "2.0.0", checkpoint_id="cp-before-v2",
            affected_steps=["step-2"], impact_scope={"recompute_from": "step-1"},
            task_id=task_id, run_id="run-test",
        )

        switched = self.engine.execute_logic_task({
            "task_id": task_id,
            "logic_ref": self.ref_v2,
            "checkpoint_ref": "cp-before-v2",
            "affected_steps": ["step-2"],
            "impact_scope": {"recompute_from": "step-1", "completed_results": []},
        })
        self.assertEqual("succeeded", switched["state"])
        self.assertEqual({"version": "v2", "value": 11}, switched["result"])
        self.assertEqual(old_input, switched["input"], "activation/recompute must not rewrite old input")
        self.assertEqual(self.ref_v1, switched["input"]["logic_ref"])
        self.assertEqual(2, switched["counts"]["total_steps"])
        self.assertEqual(1, switched["counts"]["recomputed_steps"])

        correction = switched["correction_history"][-1]
        self.assertEqual("recomputed", correction["status"])
        self.assertEqual("cp-before-v2", correction["checkpoint_ref"])
        self.assertEqual(["step-1", "step-2"], correction["affected_steps"])
        self.assertEqual("1.0.0", correction["old_logic"]["version"])
        self.assertEqual("2.0.0", correction["new_logic"]["version"])
        self.assertEqual(self.v1_hash, correction["old_logic"]["source_sha256"])
        self.assertEqual(self.v2_hash, correction["actual_logic"]["source_sha256"])
        self.assertEqual("main", correction["actual_logic"]["entrypoint"])
        self.assertEqual(old_ref["received_seq"], correction["old_memory_ref"]["received_seq"])
        self.assertEqual("superseded", correction["old_memory_ref"]["status"])

        checkpoint = switched["step_checkpoints"]["step-1"]
        self.assertEqual("2.0.0", checkpoint["logic_version"])
        self.assertEqual(self.v2_hash, checkpoint["logic_source_sha256"])
        self.assertEqual("cp-before-v2", checkpoint["checkpoint_ref"])
        self.assertEqual("recomputed", checkpoint["recompute"]["status"])
        self.assertEqual(["step-1", "step-2"], checkpoint["recompute"]["affected_steps"])
        self.assertEqual("step-1", checkpoint["recompute"]["impact_scope"]["recompute_from"])

        new_ref = switched["extensions"]["current_memory_ref"]
        self.assertNotEqual(old_ref["received_seq"], new_ref["received_seq"])
        new_memory = self.engine.store.get_memory(seq=new_ref["received_seq"])["envelope"]
        self.assertEqual("2.0.0", new_memory["extensions"]["logic_version"])
        self.assertEqual(self.v2_hash, new_memory["extensions"]["logic_sha256"])
        self.assertEqual(old_ref["received_seq"], new_memory["extensions"]["supersedes_memory_ref"]["received_seq"])
        self.assertEqual("1.0.0", new_memory["extensions"]["previous_logic"]["version"])
        invalidation_ref = correction["invalidation_memory_ref"]
        invalidation = self.engine.store.get_memory(seq=invalidation_ref["received_seq"])["envelope"]
        self.assertEqual("1.0.0", invalidation["payload"]["old_logic"]["version"])
        self.assertEqual("2.0.0", invalidation["payload"]["new_logic"]["version"])
        self.assertEqual(["step-1", "step-2"], invalidation["payload"]["affected_steps"])
        self.assertEqual(old_memory, self.engine.store.get_memory(seq=old_ref["received_seq"])["envelope"])

    def test_correct_with_v2_and_same_patch_forces_recompute(self):
        """A logic-only switch is a real change even when patch JSON is equal."""
        original = self.submit_v1()
        task_id = original["task_id"]
        self.register_v2()
        payload = {
            "task_id": task_id,
            "problem_key": "switch-to-v2",
            "checkpoint_ref": "cp-v1",
            "correction": {"reason": "same audit echo"},
            "logic_recompute": {
                "logic_ref": self.ref_v2,
                "affected_steps": ["step-1"],
                "impact_scope": {"mode": "version_switch"},
            },
        }
        queued = self.engine.correct(payload)
        self.assertEqual("queued", queued["state"])
        recomputed = TaskEngine(self.tasks_root, logic_registry=self.registry).execute_task(task_id)
        self.assertEqual("succeeded", recomputed["state"])
        self.assertEqual("v2", recomputed["result"]["version"])
        self.assertEqual("cp-v1", recomputed["correction_history"][-1]["checkpoint_ref"])

        # Repeating the identical correction without allow_repeat is still
        # detected as no improvement; the first switch itself was accepted.
        repeated = self.engine.correct(payload)
        self.assertFalse(repeated["accepted"])
        self.assertEqual("NO_IMPROVEMENT", repeated["reason"])

    def test_saved_checkpoint_snapshot_restores_then_recomputes_v2(self):
        """A restored queued correction retains its selected v2 binding."""
        original = self.submit_v1()
        task_id = original["task_id"]
        self.engine.save_snapshot({
            "task_id": task_id,
            "snapshot_id": "cp-v1-saved",
            "checkpoint_ref": "cp-v1-saved",
            "overwrite": True,
        })
        # Restore the succeeded checkpoint, then register v2 and its correction
        # before snapshotting the queued recompute.
        self.engine.restore_snapshot({"snapshot_id": "cp-v1-saved"})
        self.register_v2()
        self.engine.correct({
            "task_id": task_id,
            "problem_key": "restored-switch",
            "checkpoint_ref": "cp-restored",
            "logic_ref": self.ref_v2,
            "correction": {"reason": "restore-then-switch"},
        })
        self.engine.save_snapshot({
            "task_id": task_id,
            "snapshot_id": "queued-v2",
            "checkpoint_ref": "cp-restored",
            "overwrite": True,
        })
        restarted = TaskEngine(self.tasks_root, logic_registry=self.registry)
        restarted.restore_snapshot({"snapshot_id": "queued-v2"})
        result = TaskEngine(self.tasks_root, logic_registry=self.registry).execute_task(task_id)
        self.assertEqual("succeeded", result["state"])
        self.assertEqual("v2", result["result"]["version"])
        self.assertEqual("2.0.0", result["step_checkpoints"]["step-1"]["logic_version"])
        self.assertEqual("cp-restored", result["step_checkpoints"]["step-1"]["checkpoint_ref"])
        self.assertEqual(self.ref_v1, result["input"]["logic_ref"])

    def test_restored_unstarted_correction_uses_latest_explicit_selection(self):
        """The strict entry can replace v2 with v3 before execution starts."""
        original = self.submit_v1()
        task_id = original["task_id"]
        self.register_v2()
        self.engine.correct({
            "task_id": task_id,
            "problem_key": "queued-version-choice",
            "logic_ref": self.ref_v2,
            "correction": {"reason": "initially v2"},
        })
        v3_source = self.base / "logic_v3.py"
        v3_source.write_text(
            "VERSION='v3'\ndef main(context):\n    return {'version': VERSION, 'value': context['value'] + 3}\n",
            encoding="utf-8",
        )
        v3 = self.registry.register("demo", "3.0.0", v3_source)["logic"]
        ref_v3 = {**self.ref_v1, "version": "3.0.0", "expected_sha256": v3["source_sha256"]}
        result = TaskEngine(self.tasks_root, logic_registry=self.registry).execute_logic_task({
            "task_id": task_id, "logic_ref": ref_v3,
        })
        self.assertEqual("succeeded", result["state"])
        self.assertEqual("v3", result["result"]["version"])
        self.assertEqual("3.0.0", result["step_checkpoints"]["step-1"]["logic_version"])
        self.assertEqual(v3["source_sha256"], result["step_checkpoints"]["step-1"]["logic_source_sha256"])

    def test_duplicate_execution_and_same_v2_do_not_call_or_append_again(self):
        """Successful replays are idempotent after a versioned recompute."""
        original = self.submit_v1()
        task_id = original["task_id"]
        self.register_v2()
        self.engine.execute_logic_task({"task_id": task_id, "logic_ref": self.ref_v2})
        calls_after_switch = len(self.registry.calls("demo"))
        memory_lines = len((self.tasks_root / "memory.jsonl").read_text(encoding="utf-8").splitlines())
        steps = self.engine.get_task(task_id)["counts"]["total_steps"]

        duplicate = TaskEngine(self.tasks_root, logic_registry=self.registry).execute_task(task_id)
        self.assertTrue(duplicate["duplicate"])
        self.assertFalse(duplicate["applied"])
        same_v2 = self.engine.execute_logic_task({"task_id": task_id, "logic_ref": self.ref_v2})
        self.assertTrue(same_v2["duplicate"])
        self.assertFalse(same_v2["applied"])
        self.assertEqual(calls_after_switch, len(self.registry.calls("demo")))
        self.assertEqual(memory_lines, len((self.tasks_root / "memory.jsonl").read_text(encoding="utf-8").splitlines()))
        self.assertEqual(steps, same_v2["counts"]["total_steps"])
        self.assertEqual("v2", same_v2["result"]["version"])
        self.assertEqual("2.0.0", same_v2["step_checkpoints"]["step-1"]["logic_version"])

    def test_tampered_snapshot_unknown_version_and_wrong_entrypoint_never_execute(self):
        """Execution-time pin failures are stable, audited and code-free."""
        original = self.submit_v1()
        task_id = original["task_id"]
        snapshot = self.registry_root / "versions" / "demo" / "1.0.0.py"
        snapshot.write_text("VERSION='tampered'\ndef main(context):\n    raise AssertionError('executed')\n", encoding="utf-8")

        before_task = self.engine.get_task(task_id)
        with unittest.mock.patch.object(logic_registry, "exec", side_effect=AssertionError("must not import")):
            with self.assertRaises(StableError) as caught:
                self.engine.execute_task(task_id)
        self.assertEqual("RECORD_HASH_MISMATCH", caught.exception.code)
        self.assertEqual("source_hash_mismatch", caught.exception.details["reason"])
        after_task = self.engine.get_task(task_id)
        self.assertEqual(before_task["state"], after_task["state"])
        self.assertEqual(before_task["counts"], after_task["counts"])
        self.assertEqual(before_task["result"], after_task["result"])
        self.assertEqual([], [call for call in self.registry.calls("demo") if call["version"] == "1.0.0" and call["sequence"] > 1])

        # Restore exact bytes so the next cases exercise independent pin
        # failures rather than the already-tampered snapshot.
        snapshot.write_bytes(source_v1().encode("utf-8"))
        self.register_v2()
        unknown_ref = {**self.ref_v2, "version": "9.9.9"}
        with self.assertRaises(StableError) as caught:
            self.engine.correct({
                "task_id": task_id,
                "problem_key": "unknown-v9",
                "logic_ref": unknown_ref,
                "correction": {"reason": "must not reserve a step"},
            })
        self.assertEqual("RECORD_NOT_FOUND", caught.exception.code)
        self.assertEqual(0, self.engine.get_task(task_id)["counts"]["correction_attempts"])

        wrong_entrypoint = {**self.ref_v1, "entrypoint": "other"}
        with self.assertRaises(StableError) as caught:
            self.engine.execute_logic_task({"task_id": task_id, "logic_ref": wrong_entrypoint})
        self.assertEqual("RECORD_HASH_MISMATCH", caught.exception.code)
        self.assertEqual("/payload/logic_ref/entrypoint", caught.exception.path)
        self.assertEqual("main", caught.exception.details["expected"])
        self.assertEqual("other", caught.exception.details["actual"])
        self.assertEqual(1, self.engine.get_task(task_id)["counts"]["total_steps"])

    def test_worker_impacted_later_steps_recompute_with_selected_v2(self):
        """A switch rewinds affected checkpoints and propagates v2 by step."""
        submitted = self.engine.submit_task({
            "task_id": "task-seq-logic",
            "capability": "logic.execute",
            "input": {"steps": [
                {"step_id": "step-1", "capability": "logic.execute", "payload": {"value": 1}},
                {"step_id": "step-2", "capability": "logic.execute", "payload": {"value": 10}},
            ]},
            "logic_ref": self.ref_v1,
            "auto_execute": False,
        })
        task_id = submitted["task_id"]
        self.engine.worker_run_once("message_queue", now=1)
        self.engine.worker_run_once("execution_queue", now=1)  # decompose
        self.engine.worker_drain(now=2)
        before = self.engine.get_task(task_id)
        self.assertEqual("succeeded", before["state"])
        self.assertEqual(["step-1", "step-2"], before["completed_steps"])
        self.assertEqual(2, len(before["result_refs"]))

        self.register_v2()
        self.engine.correct({
            "task_id": task_id,
            "step_id": "step-1",
            "problem_key": "seq-switch-v2",
            "checkpoint_ref": "cp-seq",
            "logic_ref": self.ref_v2,
            "affected_steps": ["step-2"],
            "impact_scope": {"recompute_from": "step-1"},
            "correction": {"reason": "switch sequential pipeline"},
        })
        queued = self.engine.get_task(task_id)
        plan = queued["extensions"]["worker_plan"]
        self.assertEqual(0, plan["cursor"])
        self.assertTrue(plan["logic_recompute_pending"])
        self.assertEqual("pending_recompute", queued["step_checkpoints"]["step-2"]["status"])

        # First execute the correction for step-1, then drain the rewound
        # step messages.  The old acked messages cannot be reused as new runs.
        self.engine.execute_task(task_id)
        after_first = self.engine.get_task(task_id)
        self.assertEqual("2.0.0", after_first["step_checkpoints"]["step-1"]["logic_version"])
        self.engine.worker_drain(now=3)
        final = self.engine.get_task(task_id)
        self.assertEqual("succeeded", final["state"])
        self.assertEqual("2.0.0", final["step_checkpoints"]["step-1"]["logic_version"])
        self.assertEqual("2.0.0", final["step_checkpoints"]["step-2"]["logic_version"])
        self.assertNotEqual(
            final["step_checkpoints"]["step-1"]["result"],
            final["step_checkpoints"]["step-2"]["result"],
        )
        self.assertTrue(final["extensions"]["worker_plan"]["cursor"] >= 2)
        step2_corrections = [item for item in final["correction_history"] if item["step_id"] == "step-2"]
        self.assertTrue(step2_corrections)
        self.assertEqual("2.0.0", step2_corrections[-1]["actual_logic"]["version"])
        self.assertEqual("recomputed", final["extensions"]["logic_impact"]["target_status"])

    def test_activation_does_not_rewrite_old_task_or_context(self):
        """The active pointer affects only future calls without explicit pins."""
        original = self.submit_v1()
        before = self.engine.get_task(original["task_id"])
        before_manifest = self.registry.verify("demo", "1.0.0")
        self.register_v2()
        self.registry.activate("demo", "2.0.0", checkpoint_id="cp-active")
        after = self.engine.get_task(original["task_id"])
        self.assertEqual(before["input"], after["input"])
        self.assertEqual(before["result"], after["result"])
        self.assertEqual(before["step_checkpoints"], after["step_checkpoints"])
        self.assertEqual(before_manifest, self.registry.verify("demo", "1.0.0"))

        default_call = self.registry.invoke("demo", context={"value": 5})
        explicit_old = self.registry.invoke_binding(self.ref_v1, {"value": 5})
        self.assertEqual("2.0.0", default_call["logic_version"])
        self.assertEqual("1.0.0", explicit_old["logic_version"])
        self.assertEqual("v1", explicit_old["result"]["version"])


if __name__ == "__main__":
    unittest.main()
