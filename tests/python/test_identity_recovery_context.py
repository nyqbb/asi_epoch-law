"""Identity, receipt reconciliation and task event-suffix recovery tests.

These tests deliberately exercise the public TaskEngine/CLI surfaces and do
not alter validation, storage, schemas, inventory or E2E fixtures.
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
sys.path.insert(0, str(PYTHON_ROOT))

from superintelligence.contracts import StableError, canonical_json  # noqa: E402
from superintelligence.identifiers import (  # noqa: E402
    ID_VERSION,
    CanonicalIdGenerator,
    SeededRandom,
    canonical_id,
    parse_canonical_id,
)
from superintelligence.task_engine import fold_task_event_suffix  # noqa: E402


def external_task(engine: "TaskEngine", task_id: str) -> dict:  # noqa: F821
    return engine.submit_task({
        "task_id": task_id,
        "capability": "external.ai.request",
        "input": {},
        "auto_execute": True,
    })


def receipt_for(task: dict, receipt_id: str, status: str, **changes) -> dict:
    effect = task["pending_effects"][0]
    payload = {
        "task_id": task["task_id"],
        "receipt_id": receipt_id,
        "effect_id": effect["effect_id"],
        "step_id": task["step_id"],
        "status": status,
        "now": changes.pop("now", 1),
    }
    if status == "success":
        payload["result"] = {"kind": "custom.result", "payload": {"answer": 42}}
    elif status in {"failed", "cancelled", "unknown"}:
        payload["error"] = {
            "code": "EFFECT_RESULT_UNKNOWN" if status == "unknown" else "EXTERNAL_EFFECT_FAILED",
            "message": status,
            "path": "/host",
            "retryable": False,
        }
    payload.update(changes)
    return payload


class IdentityTests(unittest.TestCase):
    def test_versioned_ids_are_comparable_serializable_and_rollback_safe(self) -> None:
        first = canonical_id("task", now=100, sequence=1, host="host-a")
        same_tick = canonical_id("task", now=100, sequence=2, host="host-a")
        rolled_back = canonical_id("task", now=1, sequence=3, host="host-a")
        self.assertLess(first, same_tick)
        self.assertLess(rolled_back, first)  # time ordering is explicit, not uniqueness authority
        self.assertEqual(first, json.loads(canonical_json(first)))
        parsed = parse_canonical_id(first)
        self.assertEqual(ID_VERSION, parsed["version"])
        self.assertEqual("logical_tick", parsed["time_base_name"])
        self.assertEqual("host-a", parsed["host"])
        self.assertIsNone(parse_canonical_id("task-explicit"))

        generator = CanonicalIdGenerator(now=lambda: 100, host="host-a")
        generated = [generator.next("message"), generator.next("message")]
        generator._now = 1
        generated.append(generator.next("message"))
        self.assertEqual(3, len(set(generated)))
        self.assertEqual(1, generator.rollback_count)
        self.assertTrue(all(item.startswith(f"{ID_VERSION}:message:L:") for item in generated))

        unix_id = canonical_id("effect", now=1_700_000_000, microsecond=123456, sequence=9, host="h", time_base="unix")
        self.assertEqual("U", parse_canonical_id(unix_id)["time_base"])

    def test_explicit_ids_preserved_and_all_families_link(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = self.make_engine(root)
            explicit = engine.submit_task({
                "task_id": "business-task-1",
                "run_id": "run-business-1",
                "step_id": "step-business-1",
                "trajectory_id": "trajectory-business-1",
                "capability": "external.ai.request",
                "input": {},
            })
            stored = engine.get_task("business-task-1")
            identity = stored["extensions"]["identity"]
            self.assertEqual("business-task-1", explicit["task_id"])
            self.assertTrue(parse_canonical_id(identity["task_uid"]))
            self.assertEqual("run-business-1", identity["run_id"])
            self.assertTrue(parse_canonical_id(identity["run_uid"]))
            self.assertTrue(parse_canonical_id(identity["step_uid"]))
            self.assertTrue(parse_canonical_id(identity["trajectory_uid"]))
            effect = stored["pending_effects"][0]
            self.assertTrue(parse_canonical_id(effect["effect_id"]))
            self.assertEqual(identity["task_uid"], effect["details"]["task_uid"])
            self.assertEqual(identity["run_uid"], effect["details"]["run_uid"])
            self.assertEqual(identity["step_uid"], effect["details"]["step_uid"])
            self.assertEqual(stored["message_id"], effect["details"]["message_id"])
            self.assertTrue(effect["details"]["message_uid"])
            events = engine.task_events(stored["task_id"], include_states=False)
            self.assertTrue(events["events"])
            for event in events["events"]:
                self.assertEqual(stored["task_id"], event["task_id"])
                self.assertEqual(identity["task_uid"], event["task_uid"])
                self.assertEqual(identity["run_uid"], event["run_uid"])
                self.assertEqual(identity["step_uid"], event["step_uid"])
                self.assertEqual(identity["trajectory_uid"], event["trajectory_uid"])

            messages = engine.queue_view("execution_queue")["events"]
            decompose = next(item for item in messages if item["event_type"] == "submit")
            self.assertEqual(identity["task_uid"], decompose["task_uid"])
            self.assertEqual(identity["run_uid"], decompose["run_uid"])
            self.assertEqual(identity["step_uid"], decompose["step_uid"])
            self.assertTrue(decompose["message_uid"])

    def test_multi_step_uids_are_unique_across_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = IdentityTests.make_engine(root)
            payload = {
                "capability": "add", "input": {"steps": [
                    {"step_id": "one", "capability": "add", "input": {}},
                    {"step_id": "two", "capability": "add", "input": {}},
                ]}, "auto_execute": False,
            }
            first = engine.submit_task({**payload, "task_id": "multi-one"})
            second = engine.submit_task({**payload, "task_id": "multi-two"})
            for task_id in (first["task_id"], second["task_id"]):
                engine.worker_run_once("message_queue", now=0)
                engine.worker_run_once("execution_queue", now=0)
            uids = []
            messages = engine.queue_view("execution_queue", include_events=False)["messages"]
            for message in messages:
                if message.get("message_type") == "execution.step":
                    uids.append(message["step_uid"])
            self.assertEqual(4, len(uids))
            self.assertEqual(4, len(set(uids)))
            self.assertEqual(2, len({item["task_id"] for item in messages if item.get("message_type") == "execution.step"}))

    def test_explicit_duplicate_message_uid_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = IdentityTests.make_engine(root)
            first = engine.queue_submit("message", {"payload": {"x": 1}})
            with self.assertRaises(StableError) as caught:
                engine.queue_submit("message", {
                    "message_id": "different-business-id", "message_uid": first["message_uid"],
                    "payload": {"x": 2},
                })
            self.assertEqual("MESSAGE_ID_CONFLICT", caught.exception.code)

    def test_same_root_concurrent_same_id_conflicts_without_overwrite(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            first = self.make_engine(root).queue_submit("message", {
                "message_id": "shared-id", "payload": {"writer": "first"},
            })

            def submit(writer: int):
                engine = self.make_engine(root, host=f"writer-{writer}", now=100 - writer)
                try:
                    result = engine.queue_submit("message", {
                        "message_id": "race-id", "payload": {"writer": writer},
                    })
                    return "accepted", result["sequence"]
                except StableError as exc:
                    return exc.code, None

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = list(pool.map(submit, (1, 2)))
            self.assertEqual(1, sum(item[0] == "accepted" for item in outcomes), outcomes)
            self.assertEqual(1, sum(item[0] == "MESSAGE_ID_CONFLICT" for item in outcomes), outcomes)
            messages, _ = self.make_engine(root)._load_queue("message_queue")
            self.assertEqual("first", messages["shared-id"]["payload"]["writer"])
            self.assertEqual(2 if any(item[0] == "accepted" for item in outcomes) else 1, len(messages))
            self.assertTrue(first["message_uid"])

    @staticmethod
    def make_engine(root: str, **kwargs):
        from superintelligence.task_engine import TaskEngine
        kwargs.setdefault("now", 0)
        return TaskEngine(root, **kwargs)


class ReceiptRecoveryTests(unittest.TestCase):
    def test_unknown_is_query_pending_and_never_schedules_ordinary_retry(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = IdentityTests.make_engine(root, now=0)
            task = external_task(engine, "task-unknown")
            result = engine.receipt(receipt_for(task, "unknown-1", "unknown"))
            self.assertTrue(result["query_pending"])
            self.assertEqual("query_pending", result["reconciliation_status"])
            self.assertFalse(result["ordinary_retry"])
            self.assertIsNone(result["next_retry_at"])
            stored = engine.get_task(task["task_id"])
            self.assertEqual("query_pending", stored["extensions"]["reconciliation"]["status"])
            self.assertNotIn("task.execute", engine.task_view(task["task_id"])["available_commands"])
            self.assertIn("task.receipt", engine.task_view(task["task_id"])["available_commands"])
            self.assertIsNone(stored["extensions"]["next_retry_at"])
            self.assertEqual([], stored["extensions"].get("retry_history", []))
            executed = engine.execute_task(task["task_id"], now=100)
            self.assertTrue(executed["reconciliation_delayed"])
            self.assertFalse(executed["applied"])
            self.assertEqual(0, engine.queue_claim("execution_queue", now=100, limit=100)["count"])

            # A distinct success reconciles the same pending effect and clears
            # the recovery fence; repeated unknown delivery remains a duplicate.
            repeated = engine.receipt(receipt_for(task, "unknown-1", "unknown"))
            self.assertTrue(repeated["duplicate"])
            self.assertFalse(repeated["applied"])
            success = engine.receipt(receipt_for(task, "reconciled-success", "success"))
            self.assertEqual("succeeded", success["state"])
            self.assertIsNone(engine.get_task(task["task_id"])["extensions"]["reconciliation"])

    def test_definite_failure_clears_unknown_reconciliation_fence(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = IdentityTests.make_engine(root, now=0)
            task = external_task(engine, "task-unknown-then-failed")
            engine.receipt(receipt_for(task, "unknown-before-failure", "unknown"))
            failure = receipt_for(task, "definite-retryable-failure", "failed")
            failure["error"] = {
                "code": "EXTERNAL_TIMEOUT", "message": "definite timeout",
                "path": "/host", "retryable": True,
            }
            result = engine.receipt(failure)
            self.assertEqual("queued", result["state"])
            stored = engine.get_task(task["task_id"])
            self.assertIsNone(stored["extensions"]["reconciliation"])
            self.assertEqual(1, stored["extensions"]["attempt"])
            self.assertEqual(0, stored["extensions"]["retry_count"])
            self.assertEqual(2, stored["extensions"]["next_retry_at"])

    def test_cancel_confirmation_matches_operator_cancel_and_repeats_do_not_advance(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = IdentityTests.make_engine(root, now=0)
            task = external_task(engine, "task-cancel-receipt")
            confirmed = engine.receipt(receipt_for(task, "cancel-1", "cancelled"))
            self.assertEqual("cancelled", confirmed["state"])
            self.assertTrue(confirmed["cancellation_confirmed"])
            self.assertEqual("cancelled", confirmed["effect_status"])
            stored = engine.get_task(task["task_id"])
            self.assertEqual("cancelled", stored["state"])
            self.assertEqual("cancelled", stored["completed_effects"][-1]["status"])
            position = stored["extensions"]["event_position"]
            receipt_count = len(stored["receipts"])
            duplicate = engine.receipt(receipt_for(task, "cancel-1", "cancelled"))
            self.assertTrue(duplicate["duplicate"])
            self.assertFalse(duplicate["applied"])
            after = engine.get_task(task["task_id"])
            self.assertEqual(position, after["extensions"]["event_position"])
            self.assertEqual(receipt_count, len(after["receipts"]))

            operator_task = external_task(engine, "task-operator-cancel")
            operator = engine.cancel_task(operator_task["task_id"], now=2)
            self.assertEqual("cancelled", operator["state"])
            self.assertTrue(operator["cancellation_confirmed"])
            repeated = engine.cancel_task({"task_id": operator_task["task_id"], "now": 3})
            self.assertTrue(repeated["duplicate"])
            self.assertFalse(repeated["applied"])
            late_cancel = engine.receipt(receipt_for(operator_task, "late-cancel-confirm", "cancelled"))
            self.assertTrue(late_cancel["late"])
            self.assertFalse(late_cancel["applied"])
            self.assertTrue(late_cancel["cancellation_confirmed"])
            self.assertEqual("cancelled", late_cancel["confirmation_status"])
            late_success = engine.receipt(receipt_for(operator_task, "late-success", "success"))
            self.assertTrue(late_success["late"])
            self.assertFalse(late_success["applied"])
            self.assertEqual("cancelled", late_success["state"])

            # Explicit cancellation confirmation on a success-shaped receipt
            # also converges to the operator terminal state.
            success_cancel = external_task(engine, "task-success-cancel")
            via_success = engine.receipt(receipt_for(
                success_cancel, "cancel-success-shaped", "success",
                cancellation_confirmed=True, confirmation="cancel_confirmed",
            ))
            self.assertEqual("cancelled", via_success["state"])


class EventFoldTests(unittest.TestCase):
    def test_snapshot_suffix_restores_full_state_events_effects_and_result(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = IdentityTests.make_engine(root, now=0)
            task = external_task(engine, "task-fold")
            snapshot = engine.save_snapshot({"task_id": task["task_id"], "snapshot_id": "before-success"})
            snapshot_position = snapshot["event_position"]
            accepted = engine.receipt(receipt_for(task, "success-1", "success"))
            self.assertEqual("succeeded", accepted["state"])
            current = engine._load_tasks()[task["task_id"]]
            event_page = engine.task_events(task["task_id"], after_sequence=snapshot_position, include_states=True)
            self.assertTrue(event_page["events"])
            self.assertEqual(current["extensions"]["event_position"], event_page["position"])

            snapshot_doc = json.loads((Path(root) / "snapshots" / "before-success.json").read_text(encoding="utf-8"))
            folded = fold_task_event_suffix(snapshot_doc, event_page["events"])
            self.assertTrue(folded["ok"], folded)
            self.assertEqual(current["state"], folded["next_state"]["state"])
            self.assertEqual(current["result"], folded["next_state"]["result"])
            self.assertEqual(current["pending_effects"], folded["next_state"]["pending_effects"])
            self.assertEqual(current["completed_effects"], folded["next_state"]["completed_effects"])
            self.assertEqual(current["history"], folded["next_state"]["history"])
            self.assertEqual(current["receipts"], folded["next_state"]["receipts"])
            self.assertEqual(current["memory_refs"], folded["next_state"]["memory_refs"])
            self.assertEqual(current["counts"], folded["next_state"]["counts"])
            self.assertEqual(
                current["extensions"].get("operation_events", []),
                folded["next_state"]["extensions"].get("operation_events", []),
            )
            self.assertEqual(current["extensions"]["event_position"], folded["position"])
            self.assertEqual(current, folded["next_state"], "full persisted task including event_log must match")

            repeated = fold_task_event_suffix(snapshot_doc, [*event_page["events"], event_page["events"][-1]])
            self.assertTrue(repeated["ok"])
            self.assertEqual([event_page["events"][-1]["event_seq"]], repeated["duplicate_sequences"])
            self.assertEqual(folded["next_state"], repeated["next_state"])

            compared = engine.replay_task_events({
                "task_id": task["task_id"], "snapshot_id": "before-success",
                "compare_current": True,
            })
            self.assertTrue(compared["comparison"]["matches_current"], compared["comparison"])
            self.assertFalse((Path(root) / "events.jsonl").exists())
            self.assertFalse((Path(root) / "execution_events.jsonl").exists())

    def test_gap_and_out_of_order_are_classified_without_partial_advance(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = IdentityTests.make_engine(root, now=0)
            task = external_task(engine, "task-sequence")
            engine.cancel_task(task["task_id"], now=1)
            engine.receipt(receipt_for(task, "late-after-cancel", "success"))
            current = engine.get_task(task["task_id"])
            all_events = current["extensions"]["event_log"]
            self.assertGreaterEqual(len(all_events), 3)
            base = all_events[0]
            base_task = base["state"]
            snapshot = {
                "task": {**base_task, "extensions": {**base_task["extensions"], "event_log": [base], "event_position": 1}},
                "event_position": 1,
            }
            suffix = all_events[1:]
            gap = fold_task_event_suffix(snapshot, [suffix[-1]])
            self.assertFalse(gap["ok"])
            self.assertEqual("event_sequence_gap", gap["reason"])
            self.assertEqual(1, gap["position"])
            self.assertEqual([], gap["applied_event_seqs"])

            reordered = list(reversed(suffix))
            order = fold_task_event_suffix(snapshot, reordered)
            self.assertFalse(order["ok"])
            self.assertEqual("event_sequence_out_of_order", order["reason"])
            self.assertTrue(order["out_of_order_sequences"])
            self.assertEqual(1, order["position"])

            with self.assertRaises(StableError) as caught:
                fold_task_event_suffix(snapshot, [suffix[-1]], strict=True)
            self.assertEqual("CHECKPOINT_CORRUPT", caught.exception.code)
            self.assertEqual("event_sequence_gap", caught.exception.details["reason"])

    def test_cli_context_and_event_commands_do_not_expand_command_registry(self) -> None:
        from superintelligence.cli import dispatch
        with tempfile.TemporaryDirectory() as root:
            engine = IdentityTests.make_engine(root)
            task = external_task(engine, "task-cli-events")
            page = dispatch("task.events", {"state_root": root, "task_id": task["task_id"]})
            self.assertEqual(engine.get_task(task["task_id"])["extensions"]["event_position"], page["position"])
            described = dispatch("context.describe", {"state_root": root, "host": "cli-host"})
            self.assertEqual(ID_VERSION, described["id_version"])
            self.assertFalse(described["system_clock_reads"])
            self.assertFalse(described["global_random_reads"])
            replay = dispatch("task.replay", {
                "state_root": root, "task_id": task["task_id"], "compare_current": True,
            })
            self.assertTrue(replay["comparison"]["matches_current"])


class ControlledContextTests(unittest.TestCase):
    def test_strict_now_missing_only_for_mutations_and_seeded_random_replays(self) -> None:
        from superintelligence.task_engine import TaskEngine
        with tempfile.TemporaryDirectory() as root:
            strict = TaskEngine(root, now=None, strict_context=True)
            with self.assertRaises(StableError) as caught:
                strict.submit_task({"task_id": "strict-1", "capability": "add", "input": {}})
            self.assertEqual("MISSING_CONTEXT", caught.exception.code)
            self.assertEqual("now", caught.exception.details["source"])

            seeded = TaskEngine(root, now=0, strict_context=True, random_source="seed-7")
            task = external_task(seeded, "strict-query")
            self.assertEqual("waiting_external", task["state"])
            self.assertEqual(task["task_id"], seeded.get_task(task["task_id"])["task_id"])
            self.assertIn("logical_now", seeded.task_view(task["task_id"]))
            self.assertTrue(seeded.task_events(task["task_id"])["events"])

            sequence = TaskEngine(root, now=0, id_sequence=["only-id"], strict_context=True)
            sequence.queue_submit("message", {"payload": {"x": 1}})
            with self.assertRaises(StableError) as exhausted:
                sequence.queue_submit("message", {"payload": {"x": 2}})
            self.assertEqual("MISSING_CONTEXT", exhausted.exception.code)
            self.assertEqual("id_sequence", exhausted.exception.details["source"])

        compatibility = TaskEngine(root)
        self.assertEqual(0, compatibility._logical_now())

    def test_legacy_migration_uses_explicit_zero_and_content_derived_uids(self) -> None:
        from superintelligence.task_engine import TaskEngine
        with tempfile.TemporaryDirectory() as root:
            legacy = {
                "schema_version": "1.0.0", "task_id": "legacy-task", "root_task_id": "legacy-task",
                "state": "queued", "capability": "add", "input": {}, "history": [],
                "budget": {"max_corrections_per_problem": 3, "max_supplements": 3,
                           "max_external_effects": 3, "max_total_corrections": 9,
                           "max_recomputed_steps": 30, "max_steps": 100, "max_effects": 20},
                "counts": {"total_steps": 0, "effects": 0},
                "pending_effects": [], "completed_effects": [], "receipts": [],
                "memory_refs": [], "invalidated_memory_refs": [],
                "extensions": {},
            }
            Path(root, "tasks.json").write_text(canonical_json({"legacy-task": legacy}), encoding="utf-8")
            strict = TaskEngine(root, now=None, strict_context=True)
            first = strict.get_task("legacy-task")
            second = strict.get_task("legacy-task")
            self.assertTrue(first["extensions"]["task_uid"].startswith("cid-v1:task:L:"))
            self.assertEqual(first["extensions"]["task_uid"], second["extensions"]["task_uid"])
            self.assertEqual("run-legacy-task", first["extensions"]["run_id"])
            self.assertTrue(first["extensions"]["run_uid"])
            self.assertEqual([], first["extensions"]["event_log"])

    def test_seeded_random_adapter_is_reproducible_and_uses_no_global_random(self) -> None:
        left = SeededRandom("seed-42")
        right = SeededRandom("seed-42")
        self.assertEqual([left.random(), left.randint(1, 20), left.choice(["a", "b", "c"]), left.token(16)],
                         [right.random(), right.randint(1, 20), right.choice(["a", "b", "c"]), right.token(16)])
        self.assertNotEqual(SeededRandom("other").token(16), left.token(16))
        with self.assertRaises(StableError):
            SeededRandom("x").choice([])


if __name__ == "__main__":
    unittest.main()
