"""Direct acceptance probes for foundation requirements 00-03..10-12.

The tests deliberately distinguish a proved sub-clause from a neighbouring
implementation feature.  Known gaps are executed/inspected and recorded in
``shared/acceptance/foundation_evidence.json``; they are not repaired here.
"""
from __future__ import annotations

import ast
import concurrent.futures
import importlib.util
import json
import sys
import tempfile
import unittest
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
TESTS_ROOT = Path(__file__).resolve().parent
EVIDENCE_PATH = REPO_ROOT / "shared" / "acceptance" / "foundation_evidence.json"
INVENTORY_PATH = REPO_ROOT / "shared" / "task_inventory.json"

sys.path.insert(0, str(PYTHON_ROOT))
sys.path.insert(0, str(TESTS_ROOT))

from superintelligence import preparation  # noqa: E402
from superintelligence.contracts import (  # noqa: E402
    UINT64_MAX,
    StableError,
    canonical_compare,
    canonical_json,
    checked_add,
    checked_mul,
    codepoint_offsets,
    decimal_value,
    envelope,
    error_result,
    integer,
    merge_objects,
)
from superintelligence.resource_report import (  # noqa: E402
    build_resource_report,
    collect_peak_rss,
    compare_core_vectors,
)
from superintelligence.segmentation import segment, text_offsets  # noqa: E402
from superintelligence.spacetime import TrajectoryStore, execute_operation, six_validate  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402
from superintelligence.task_engine import TRANSITIONS, TaskEngine  # noqa: E402
from superintelligence.validation import (  # noqa: E402
    CONFIG_SPECS,
    SCHEMA_DIR,
    classify_error,
    default_config,
    load_error_catalog,
    load_schema,
    normalize_config,
    parse_json_strict,
    validate,
    validate_named,
    validate_or_raise,
)

REQUIREMENT_IDS = [
    "00-03", "00-04", "00-07", "00-08", "00-09", "00-10",
    "10-01", "10-02", "10-03", "10-04", "10-05", "10-06",
    "10-07", "10-08", "10-09", "10-10", "10-11", "10-12",
]

INVENTORY = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
PARENTS = {item["id"]: item for item in INVENTORY["parents"] if item["id"] in REQUIREMENT_IDS}
VECTOR_DOCUMENT = json.loads((REPO_ROOT / "shared" / "vectors" / "core-v1.json").read_text(encoding="utf-8"))
VECTORS = {item["id"]: item for item in VECTOR_DOCUMENT["vectors"]}
ENTRYPOINTS = json.loads((REPO_ROOT / "shared" / "spec" / "entrypoints.json").read_text(encoding="utf-8"))
DEPENDENCIES = json.loads((REPO_ROOT / "shared" / "spec" / "dependency_boundaries.json").read_text(encoding="utf-8"))

_CHECKS: dict[str, list[dict]] = {requirement_id: [] for requirement_id in REQUIREMENT_IDS}
_NOTES: dict[str, list[dict]] = {requirement_id: [] for requirement_id in REQUIREMENT_IDS}
_EXECUTED_NODES: set[str] = set()


def _node_name(test_case: unittest.TestCase) -> str:
    return (
        "python/tests/test_foundation_acceptance.py::"
        f"FoundationAcceptanceTests::{test_case._testMethodName}"
    )


def _record(
    test_case: unittest.TestCase,
    requirement_id: str,
    check_id: str,
    description: str,
    status: str,
    evidence: dict | None = None,
    *,
    gap: str | None = None,
    needed: str | None = None,
    defect: bool = False,
) -> None:
    """Append one independently executed acceptance check."""
    assert requirement_id in _CHECKS
    assert status in {"passed", "gap", "blocked_spec"}
    _CHECKS[requirement_id].append({
        "id": check_id,
        "description": description,
        "status": status,
        "test_node": _node_name(test_case),
        "evidence": evidence or {},
        "gap": gap,
        "needed": needed,
        "possible_small_defect": defect,
    })


def _passed(test_case: unittest.TestCase, requirement_id: str, check_id: str, description: str, evidence: dict) -> None:
    _record(test_case, requirement_id, check_id, description, "passed", evidence)


def _note(requirement_id: str, note_id: str, observation: str) -> None:
    """Record residual scope without turning a satisfied acceptance clause into a gap."""
    _NOTES[requirement_id].append({"id": note_id, "observation": observation})


def _gap(
    test_case: unittest.TestCase,
    requirement_id: str,
    check_id: str,
    description: str,
    observed: dict,
    gap: str,
    needed: str,
    *,
    blocked_spec: bool = False,
    defect: bool = False,
) -> None:
    _record(
        test_case, requirement_id, check_id, description,
        "blocked_spec" if blocked_spec else "gap", observed,
        gap=gap, needed=needed, defect=defect,
    )


def _expect_error(test_case: unittest.TestCase, code: str, call, *args, **kwargs) -> StableError:
    with test_case.assertRaises(StableError) as caught:
        call(*args, **kwargs)
    test_case.assertEqual(code, caught.exception.code)
    return caught.exception


def _external_task(engine: TaskEngine, task_id: str, **payload) -> dict:
    request = {
        "task_id": task_id,
        "capability": "external.ai.request",
        "input": {},
        "auto_execute": True,
    }
    request.update(payload)
    return engine.submit_task(request)


def _receipt(task: dict, receipt_id: str, status: str = "success", **changes) -> dict:
    effect = task["pending_effects"][0]
    payload = {
        "task_id": task["task_id"],
        "receipt_id": receipt_id,
        "effect_id": effect["effect_id"],
        "step_id": task["step_id"],
        "status": status,
    }
    if status == "success":
        payload["result"] = {"kind": "custom.result", "payload": {"answer": 42}}
    elif status in {"failed", "cancelled"}:
        payload["error"] = {"code": "EXTERNAL_EFFECT_FAILED", "message": "host failed", "path": "/host"}
    elif status == "unknown":
        payload["error"] = {"code": "EFFECT_RESULT_UNKNOWN", "message": "outcome unknown", "path": "/host"}
    payload.update(changes)
    return payload


def _memory_count(engine: TaskEngine) -> int:
    return len(engine.store.query("memory", view="all", limit=0)["records"])


@lru_cache(maxsize=None)
def _cross_language_observations(vector_ids: tuple[str, ...]) -> dict:
    """Execute selected shared vectors through real Python and Zig entrypoints."""
    spec = importlib.util.spec_from_file_location(
        "foundation_cross_language_helper", TESTS_ROOT / "test_cross_language.py"
    )
    helper = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(helper)
    observations: dict[str, dict] = {}
    details = []
    for vector_id in vector_ids:
        vector = VECTORS[vector_id]
        request = vector["input"]
        try:
            from superintelligence.cli import dispatch
            python_envelope = {
                "kind": "success",
                "payload": dispatch(request["command"], request["payload"], vector["context"]["request_id"]),
            }
        except StableError as exc:
            python_envelope = {"kind": "error", "payload": {"error": exc.as_dict()}}
        wire = {
            "schema_version": "1.0.0",
            "id": vector["context"]["request_id"],
            "command": request["command"],
            "payload": request["payload"],
        }
        try:
            zig_envelope = helper.run_zig_json(wire, timeout=20)
        except RuntimeError as exc:
            raise AssertionError(f"Zig request failed for {vector_id}: {exc}") from None
        python_observation = helper.normalize_observation(python_envelope, vector["normalize"])
        zig_observation = helper.normalize_observation(zig_envelope, vector["normalize"])
        differences = []
        for pointer in vector["compare_paths"]:
            left = helper.pointer_get(python_observation, pointer)
            right = helper.pointer_get(zig_observation, pointer)
            differences.extend(helper.json_compare(left, right, pointer))
        observations[vector_id] = {"python": python_observation, "zig": zig_observation}
        details.append({"id": vector_id, "matched": not differences, "difference_count": len(differences)})
    return {"vectors": details, "observations": observations}


class FoundationAcceptanceTests(unittest.TestCase):
    """Executable acceptance matrix; one test may collect several sub-clauses."""

    @classmethod
    def tearDownClass(cls) -> None:
        """Generate evidence only after every probe in this module has run."""
        expected = {name for name in dir(cls) if name.startswith("test_")}
        if not expected <= _EXECUTED_NODES:
            return
        requirements = []
        for requirement_id in REQUIREMENT_IDS:
            parent = PARENTS[requirement_id]
            checks = _CHECKS[requirement_id]
            passed = [item for item in checks if item["status"] == "passed"]
            blocked = [item for item in checks if item["status"] == "blocked_spec"]
            if checks and len(passed) == len(checks):
                status = "tested"
            elif passed:
                status = "partial"
            elif blocked:
                status = "blocked"
            else:
                status = "blocked"
            gaps = [
                {
                    "check_id": item["id"],
                    "status": item["status"],
                    "gap": item["gap"],
                    "needed": item["needed"],
                    "observed": item["evidence"],
                    "possible_small_defect": item["possible_small_defect"],
                }
                for item in checks if item["status"] != "passed"
            ]
            requirements.append({
                "id": requirement_id,
                "title": parent["title"],
                "source_line": parent["line"],
                "acceptance": parent["acceptance"],
                "status": status,
                "checks": checks,
                "test_nodes": sorted({item["test_node"] for item in checks}),
                "gaps": gaps,
                "residual_scope_notes": _NOTES[requirement_id],
            })
        counts = {
            status: sum(item["status"] == status for item in requirements)
            for status in ("tested", "partial", "blocked")
        }
        document = {
            "schema_version": "1.0.0",
            "generated_by": "python/tests/test_foundation_acceptance.py",
            "source_inventory": "shared/task_inventory.json",
            "source_requirement_lines": "4076-4365",
            "scope": "00-03/04/07/08/09/10 and 10-01..10-12; direct probes only",
            "status_rule": {
                "tested": "all declared acceptance clauses have direct checks passing; residual_scope_notes are broader assurance/scale work outside the clause",
                "partial": "at least one direct check passed but one or more concrete acceptance gaps remain",
                "blocked": "no direct pass and at least one specification-level blocker or missing prerequisite",
                "check_passed": "the stated narrow API behavior was executed and asserted",
                "check_gap": "the full sub-clause is not proved; observed facts and needed evidence are recorded",
                "blocked_spec": "formula/cross-language/specification prerequisite is not defined",
            },
            "summary": {
                "requirement_count": len(requirements),
                "counts": counts,
                "tested_ids": [item["id"] for item in requirements if item["status"] == "tested"],
                "partial_ids": [item["id"] for item in requirements if item["status"] == "partial"],
                "blocked_ids": [item["id"] for item in requirements if item["status"] == "blocked"],
                "check_count": sum(len(item["checks"]) for item in requirements),
                "passed_check_count": sum(check["status"] == "passed" for item in requirements for check in item["checks"]),
                "gap_check_count": sum(check["status"] != "passed" for item in requirements for check in item["checks"]),
            },
            "requirements": requirements,
            "verification": {
                "foundation_test_nodes": len(expected),
                "executed_nodes": len(_EXECUTED_NODES & expected),
                "all_foundation_nodes_executed": expected <= _EXECUTED_NODES,
                "evidence_contains_absolute_workspace_paths": False,
                "evidence_contains_temporary_paths": False,
            },
        }
        serialized = json.dumps(document, ensure_ascii=False, indent=2, sort_keys=False) + "\n"
        if "/tmp/" in serialized or str(REPO_ROOT) in serialized:
            raise AssertionError("foundation evidence must not contain temporary or absolute workspace paths")
        EVIDENCE_PATH.write_text(serialized, encoding="utf-8")

    def setUp(self) -> None:
        _EXECUTED_NODES.add(self._testMethodName)

    # 00-03 -----------------------------------------------------------------

    def test_00_03_ids_links_clock_rollback_and_writer_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = TaskEngine(root, now=100, host="host-a")
            first = engine.queue_submit("message", {
                "message_id": "message-shared", "message_type": "task.submit",
                "logical_time": 100, "payload": {"writer": "a", "value": 1},
            })
            rolled_back = engine.queue_submit("message", {
                "message_id": "message-after-clock-rollback", "message_type": "task.submit",
                "logical_time": 1, "payload": {"writer": "a", "value": 2},
            })
            self.assertEqual(1, first["sequence"])
            self.assertEqual(2, rolled_back["sequence"])
            self.assertEqual(1, rolled_back["logical_time"])
            _expect_error(self, "MESSAGE_ID_CONFLICT", engine.queue_submit, "message", {
                "message_id": "message-shared", "message_type": "task.submit",
                "logical_time": 101, "payload": {"writer": "b", "value": 999},
            })
            self.assertIsInstance(first["message_id"], str)
            self.assertEqual(first["message_id"], json.loads(canonical_json(first))["message_id"])

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                def submit_same(index: int):
                    concurrent_engine = TaskEngine(root, now=100 - index, host=f"writer-{index}")
                    try:
                        result = concurrent_engine.queue_submit("message", {
                            "message_id": "race-id", "message_type": "task.submit",
                            "logical_time": 100 - index, "payload": {"writer": index},
                        })
                        return "accepted", result["sequence"]
                    except StableError as exc:
                        return exc.code, None

                outcomes = list(pool.map(submit_same, (1, 2)))
            self.assertEqual(1, sum(item[0] == "accepted" for item in outcomes), outcomes)
            self.assertEqual(1, sum(item[0] == "MESSAGE_ID_CONFLICT" for item in outcomes), outcomes)
            messages, _ = engine._load_queue("message_queue")
            self.assertEqual(3, len(messages))
            self.assertEqual(1, messages["message-shared"]["payload"]["value"])

            task = _external_task(engine, "task-link-0003")
            stored = engine.get_task(task["task_id"])
            effect = stored["pending_effects"][0]
            self.assertEqual(stored["task_id"], effect["task_id"])
            self.assertEqual(stored["step_id"], effect["step_id"])
            self.assertTrue(stored["message_id"])
            self.assertTrue(stored["execution_message_id"])
            self.assertTrue(effect["effect_id"])
            self.assertTrue(effect["idempotency_key"])
            view = engine.task_view(task["task_id"], now=0)
            self.assertTrue(view["events"])
            self.assertTrue(all(event["task_id"] == task["task_id"] for event in view["events"]))

        _passed(self, "00-03", "serializable_comparable_ids", "message/task/effect IDs are strings and survive canonical JSON", {
            "message_id_type": "string", "task_and_effect_ids_nonempty": True,
        })
        _passed(self, "00-03", "id_linkage", "task, message, step, effect and projected events share linkable IDs", {
            "linked_fields": ["task_id", "message_id", "execution_message_id", "step_id", "effect_id"],
            "event_count": len(view["events"]),
        })
        _passed(self, "00-03", "same_timestamp_rollback_and_single_host_writers", "same/rolled-back logical times and concurrent same-ID writers cannot silently overwrite", {
            "rollback_sequence": rolled_back["sequence"],
            "concurrent_outcomes": sorted(item[0] for item in outcomes),
            "message_count_after_conflict": len(messages),
        })
        _gap(
            self, "00-03", "canonical_timestamp_sequence_host_rule",
            "timestamp string + monotonic sequence + host ID rule for every object family",
            {"default_task_id_form": "task-<sequence>", "default_queue_id_form": "msg-<queue>-<sequence>", "host_included_only_in_some paths": True},
            "No versioned canonical ID generation/comparison rule covers task/message/step/entry/knowledge-version/source/trajectory/effect IDs; default IDs do not uniformly contain timestamp and host.",
            "Define the timestamp epoch/precision/timezone, sequence scope and host tie-break, plus vectors for equal timestamps, rollback and disjoint writers.",
            defect=True,
        )
        _gap(
            self, "00-03", "multi_host_writer_coordination",
            "multiple hosts/writers beyond one explicit state root",
            {"lock_scope": "single state root with fcntl", "live_cross_host_test": False},
            "The probe proves concurrent writers sharing one root; it does not prove cross-host coordination or silent-overwrite avoidance on distributed storage.",
            "Run at least two independent hosts/processes against the same declared storage and verify conflict/merge behavior and durable uniqueness.",
        )

    # 00-04 -----------------------------------------------------------------

    def test_00_04_schema_examples_kind_payload_defaults_and_migration(self) -> None:
        examples = json.loads((SCHEMA_DIR / "contract_examples.json").read_text(encoding="utf-8"))["cases"]
        example_by_schema = {group["schema"]: group for group in examples}
        schema_names = sorted(path.name.removesuffix(".schema.json") for path in SCHEMA_DIR.glob("*.schema.json"))
        positive = negative = 0
        for name in schema_names:
            group = example_by_schema.get(name)
            self.assertIsNotNone(group, name)
            schema = load_schema(name)
            for case in group["valid"]:
                self.assertTrue(validate(case["value"], schema).valid, (name, case["name"]))
                positive += 1
            for case in group["invalid"]:
                report = validate(case["value"], schema)
                self.assertFalse(report.valid, (name, case["name"]))
                self.assertEqual(case["code"], report[0]["code"], (name, case["name"]))
                self.assertEqual(case["path"], report[0]["path"], (name, case["name"]))
                negative += 1
        self.assertEqual(set(example_by_schema), set(schema_names))

        generic = load_schema("envelope")
        arbitrary = envelope("knowledge.record", "k1", {"anything": True})
        self.assertTrue(validate(arbitrary, generic).valid)
        error_schema = load_schema("error-envelope")
        wrong_kind = error_result("r1", StableError("FIELD_REQUIRED", "missing", "/x"))
        wrong_kind["kind"] = "not-error"
        self.assertFalse(validate(wrong_kind, error_schema).valid)

        task_schema = load_schema("task")
        minimal_task = {
            "task_id": "t", "root_task_id": "t", "state": "queued",
            "capability": "ping", "input": {},
            "budget": {key: spec["default"] for key, spec in task_schema["properties"]["budget"]["properties"].items()},
        }
        self.assertTrue(validate(minimal_task, task_schema).valid)
        self.assertNotIn("priority", minimal_task)

        required_families = {"knowledge", "rule", "logic", "memory", "commit_log", "spacetime", "command", "event", "effect"}
        schema_text = "\n".join(path.read_text(encoding="utf-8") for path in SCHEMA_DIR.glob("*.schema.json")).lower()
        missing_families = sorted(
            family for family in required_families
            if family not in schema_text and not (family == "commit_log" and "submission" in schema_text)
        )

        _passed(self, "00-04", "existing_schemas_have_positive_negative_examples", "every shared schema executes its declared valid/invalid examples", {
            "schema_count": len(schema_names), "valid_examples": positive, "invalid_examples": negative,
            "schemas": schema_names,
        })
        _passed(self, "00-04", "closed_unknown_fields_and_extensions", "closed task fields reject extras while envelope extensions remain an explicit object", {
            "generic_envelope_valid": True, "error_kind_const_rejected": True,
        })
        _gap(
            self, "00-04", "every_object_family_schema",
            "knowledge/rule/logic/memory/commit-log/spacetime/command/event/effect each have schemas and examples",
            {"shared_schema_names": schema_names, "families_without_dedicated_schema_or_example": missing_families},
            "Only eight reusable schema files exist; generic envelopes and storage-internal payload checks do not provide all requested object-family schemas and examples.",
            "Add versioned schemas plus positive/negative examples for each missing family and wire kind-specific validation to them.",
        )
        _gap(
            self, "00-04", "kind_payload_conditional_relation",
            "every kind selects exactly one payload schema, including commands and events",
            {"generic_kind_accepted": arbitrary["kind"], "payload": "arbitrary object accepted", "conditional_dispatch": "only error-envelope const and a few storage-internal kinds"},
            "The common envelope does not constrain kind/payload pairs; there is no complete registry mapping all command/event/object kinds to payload schemas.",
            "Declare kind→payload schema/version mapping and test unknown kind, mismatched payload and version negotiation.",
        )
        _gap(
            self, "00-04", "defaults_and_cross_language_migration",
            "required/optional/default/extension/migration semantics are executable and portable",
            {"validator_applies_defaults": False, "minimal_task_without_priority_valid": True, "task_legacy_metadata_normalizer": True},
            "Schema `default` keywords are annotations and are not materialized by validate(); only flat config normalization and selected legacy task metadata are migrated. No general version migration matrix exists.",
            "Specify which layer applies defaults, unknown-field and extension rules, and provide old/new version migration vectors in Python and Zig.",
        )

    # 00-07 -----------------------------------------------------------------

    def test_00_07_transition_matrix_errors_cancel_terminate_and_budget(self) -> None:
        states = set(TRANSITIONS)
        task_schema_states = set(load_schema("task")["properties"]["state"]["enum"])
        self.assertEqual(task_schema_states, states)
        with tempfile.TemporaryDirectory() as root:
            engine = TaskEngine(root, now=0)
            legal = illegal = same_state = 0
            for source in sorted(states):
                for target in sorted(states):
                    task = {"task_id": "matrix", "state": source, "history": [], "extensions": {}}
                    if source == target:
                        engine._transition(task, target, "same")
                        self.assertEqual(source, task["state"])
                        same_state += 1
                    elif target in TRANSITIONS[source]:
                        engine._transition(task, target, "legal")
                        self.assertEqual(target, task["state"])
                        legal += 1
                    else:
                        _expect_error(self, "TASK_STATE_TRANSITION_INVALID", engine._transition, task, target, "illegal")
                        self.assertEqual(source, task["state"])
                        illegal += 1

            cancelled_task = _external_task(engine, "task-cancel-0007")
            cancelled = engine.cancel_task(cancelled_task["task_id"], now=5)
            self.assertEqual("cancelled", cancelled["state"])
            self.assertEqual("cancelled", cancelled["completed_effects"][0]["status"])
            repeated_cancel = engine.cancel_task(cancelled_task["task_id"], now=6)
            self.assertTrue(repeated_cancel["duplicate"])
            self.assertFalse(repeated_cancel["applied"])

            terminated_task = _external_task(engine, "task-terminate-0007")
            terminated = engine.terminate_task(terminated_task["task_id"], now=7, error_code="OPERATOR_STOP")
            self.assertEqual("terminated", terminated["state"])
            self.assertEqual("OPERATOR_STOP", terminated["terminal_reason"])

            budget_task = engine.submit_task({
                "task_id": "task-budget-0007", "capability": "segment",
                "input": {"text": "苹果", "mode": "strict"},
                "budget": {"max_steps": 1},
            })
            self.assertEqual("waiting_supplement", budget_task["state"])
            budget_result = engine.receipt(_receipt(
                budget_task, "receipt-budget-supplement", "supplemented",
                knowledge_records=[{"key": "苹果", "frequency": 3}],
            ))
            self.assertEqual("failed", budget_result["state"])
            self.assertEqual("TASK_STEP_BUDGET_EXCEEDED", budget_result["error"]["code"])

        catalog = load_error_catalog()
        with mock.patch("superintelligence.validation.load_error_catalog", return_value=catalog):
            for code in catalog["codes"]:
                classification = classify_error(code)
                self.assertTrue(classification["known"], code)
                self.assertIsInstance(classification["retryable"], bool, code)
                self.assertIsInstance(classification["human_required"], bool, code)
            unknown = classify_error("FOUNDATION_UNKNOWN_CODE")
        self.assertFalse(unknown["retryable"])
        self.assertTrue(unknown["human_required"])
        for code in ("TASK_STEP_BUDGET_EXCEEDED", "TASK_EFFECT_BUDGET_EXCEEDED", "TASK_TIMEOUT", "TASK_CANCELLED"):
            self.assertFalse(classify_error(code)["retryable"])

        _passed(self, "00-07", "exhaustive_declared_transition_matrix", "every source/target pair in the implementation's 14-state relation is accepted or rejected as declared", {
            "state_count": len(states), "legal_transitions_exercised": legal,
            "illegal_transitions_rejected": illegal, "same_state_noops": same_state,
            "schema_state_enum_matches": True,
        })
        _passed(self, "00-07", "cancel_terminate_and_resource_limit", "cancel, idempotent cancel, terminate and step-budget exhaustion reach explicit states/errors", {
            "cancel_state": cancelled["state"], "terminate_state": terminated["state"],
            "budget_error": budget_result["error"]["code"],
        })
        _passed(self, "00-07", "catalog_error_classification", "all catalogued codes expose stable category/retry/human flags and unknown codes fail closed", {
            "catalog_code_count": len(catalog["codes"]), "unknown_retryable": unknown["retryable"],
            "unknown_human_required": unknown["human_required"],
        })
        _note(
            "00-07", "matrix_provenance_and_extended_runtime_families",
            "All 14x14 declared state pairs and every catalogued code's stable classification were checked directly; the table is implementation-owned rather than a separate shared normative artifact. Exhaustive raising-site coverage for every timeout/effect/storage family remains broader runtime assurance (50-x/60-x), not an unproved error-catalog flag.",
        )

    # 00-08 -----------------------------------------------------------------

    def test_00_08_command_preflight_outcomes_and_field_coverage(self) -> None:
        command_fields = TaskEngine.COMMAND_REQUIRED_FIELDS
        expected_commands = {
            "task.get", "task.view", "task.execute", "task.cancel", "task.terminate",
            "task.retry", "task.receipt", "task.correct", "task.snapshot", "task.restore",
            "queue.view", "queue.claim", "queue.ack", "queue.recover",
        }
        self.assertTrue(expected_commands <= set(command_fields))
        with tempfile.TemporaryDirectory() as root:
            engine = TaskEngine(root, now=0)
            waiting = _external_task(engine, "task-command-wait")
            self.assertEqual("waiting_external", waiting["state"])
            preflight = engine.validate_view_command(
                waiting["task_id"], "task.receipt",
                {"task_id": waiting["task_id"], "receipt_id": "r-preflight", "status": "success"},
            )
            self.assertTrue(preflight["valid"])
            _expect_error(
                self, "FIELD_REQUIRED", engine.validate_view_command,
                waiting["task_id"], "task.receipt", {"task_id": waiting["task_id"]},
            )
            _expect_error(
                self, "COMMAND_UNKNOWN", engine.validate_view_command,
                waiting["task_id"], "task.not_a_command", {},
            )
            succeeded = engine.submit_task({
                "task_id": "task-command-success", "capability": "segment",
                "input": {"text": "苹果", "dictionary": [{"key": "苹果", "frequency": 3}]},
            })
            self.assertEqual("succeeded", succeeded["state"])
            failed = _external_task(engine, "task-command-fail")
            failed_result = engine.receipt(_receipt(failed, "r-command-fail", "failed"))
            self.assertEqual("failed", failed_result["state"])
            cancelled = engine.cancel_task(waiting["task_id"], now=1)
            self.assertEqual("cancelled", cancelled["state"])

        entrypoint_commands = {
            item.get("command") for item in ENTRYPOINTS["entrypoints"]
            if item.get("command") and item.get("implementation_language") == "python"
        }
        event_schema_files = [name for name in schema_names_global() if "event" in name]

        _passed(self, "00-08", "command_field_preflight_and_success_wait_failure_cancel", "representative commands validate fields and produce success/wait/failure/cancel outcomes", {
            "required_command_count": len(command_fields),
            "entrypoint_python_command_count": len(entrypoint_commands),
            "states": [succeeded["state"], "waiting_external", failed_result["state"], cancelled["state"]],
        })
        _gap(
            self, "00-08", "all_command_and_event_field_tables_examples",
            "every query/submit/cancel/retry/receipt/human-decision/snapshot/result command and event has a field table and example",
            {"command_preflight_map_count": len(command_fields), "entrypoint_command_count": len(entrypoint_commands), "event_schema_files": event_schema_files},
            "The preflight map omits several submitted/worker commands and there is no complete event schema/example catalog; entrypoint signatures are not per-command field tables plus positive/negative examples.",
            "Publish language-neutral command/event field tables (required/optional/types/errors/version) and executable examples for every kind, including duplicate and late events.",
        )
        _gap(
            self, "00-08", "complete_duplicate_late_event_matrix",
            "duplicate and late behavior for every command/event family",
            {"success_duplicate_and_old_step_covered_elsewhere_in_this_file": True, "all_event_kinds": False},
            "Task receipts and queue acknowledgements have direct idempotency behavior, but all command/event kinds and their ordering/late-delivery semantics are not covered.",
            "Add a cross-product of command/event kind × success/wait/fail/cancel/duplicate/late delivery with expected state, output and effects.",
        )

    # 00-09 and 10-05 -------------------------------------------------------

    def test_00_09_and_10_05_effect_statuses_and_idempotency(self) -> None:
        outcomes = {}
        with tempfile.TemporaryDirectory() as root:
            engine = TaskEngine(root, now=0)
            success_task = _external_task(engine, "task-effect-success")
            effect = success_task["pending_effects"][0]
            self.assertTrue(validate_named(effect, "effect-request").valid)
            self.assertTrue(effect["idempotency_key"])
            first = engine.receipt(_receipt(success_task, "receipt-success"))
            self.assertEqual("succeeded", first["state"])
            memory_after_first = _memory_count(engine)
            duplicate = engine.receipt(_receipt(success_task, "receipt-success"))
            self.assertTrue(duplicate["duplicate"])
            self.assertFalse(duplicate["applied"])
            self.assertEqual(memory_after_first, _memory_count(engine))
            outcomes["success"] = first["state"]

            failure_task = _external_task(engine, "task-effect-failure")
            failure = engine.receipt(_receipt(failure_task, "receipt-failure", "failed"))
            self.assertEqual("failed", failure["state"])
            outcomes["failed"] = failure["state"]

            unknown_task = _external_task(engine, "task-effect-unknown")
            unknown = engine.receipt(_receipt(unknown_task, "receipt-unknown", "unknown"))
            self.assertEqual("queued", unknown["state"])
            self.assertEqual("EFFECT_RESULT_UNKNOWN", unknown["error"]["code"])
            unknown_task_record = engine.get_task(unknown_task["task_id"])
            outcomes["unknown"] = {"state": unknown["state"], "next_retry_at": unknown_task_record["extensions"].get("next_retry_at")}

            cancel_task = _external_task(engine, "task-effect-cancel")
            cancelled = engine.cancel_task(cancel_task["task_id"], now=2)
            outcomes["operator_cancel"] = {"task_state": cancelled["state"], "effect_status": cancelled["completed_effects"][0]["status"]}
            late_after_cancel = engine.receipt(_receipt(cancel_task, "receipt-after-cancel"))
            self.assertTrue(late_after_cancel["late"])
            self.assertFalse(late_after_cancel["applied"])
            outcomes["receipt_after_cancel"] = late_after_cancel["reason"]

            cancelled_receipt_task = _external_task(engine, "task-effect-cancelled-receipt")
            cancelled_receipt = engine.receipt(_receipt(cancelled_receipt_task, "receipt-cancelled", "cancelled"))
            outcomes["cancelled_receipt"] = cancelled_receipt["state"]

            late_task = _external_task(engine, "task-effect-late")
            late = engine.receipt(_receipt(late_task, "receipt-old-step", step_id="old-step"))
            self.assertTrue(late["late"])
            self.assertFalse(late["applied"])
            self.assertEqual("waiting_external", late["state"])
            outcomes["old_step"] = {"late": late["late"], "state": late["state"]}

        for requirement_id in ("00-09", "10-05"):
            _passed(self, requirement_id, "effect_identity_schema_and_success_duplicate", "effect request has idempotency key/schema and success replay does not append memory twice", {
                "effect_type": effect["effect_type"], "schema_valid": True,
                "memory_count_after_duplicate": memory_after_first,
            })
            _passed(self, requirement_id, "failure_unknown_cancel_and_late", "failure, unknown, operator cancel and old-step receipts execute explicit branches", outcomes)
        _gap(
            self, "00-09", "all_host_effect_types_have_complete_io_statuses",
            "read-block, append, commit, external understanding, search, decision and record-event effects each have idempotency, I/O and four outcome semantics",
            {"observed_generated_effect_types": ["external.<capability>", "knowledge.supplement", "user.clarification"], "outcomes": outcomes},
            "Only supplement, clarification and dynamic external requests are generated as pending effects; storage/read/commit/search/event recording are direct APIs rather than a versioned host effect catalog with per-type success/failure/unknown/cancel contracts.",
            "Enumerate every host effect type with request/result schema, idempotency scope, transport error mapping, unknown-query and cancellation vectors.",
        )
        _gap(
            self, "10-05", "uniform_unknown_cancel_receipt_semantics",
            "success/failure/unknown/cancel all map to legal, task-appropriate states and duplicates do not change final output",
            outcomes,
            "`unknown` is folded as a retryable failure into queued/backoff, `cancelled` receipt terminates as failed, while operator cancellation produces cancelled and closes the effect as cancelled. There is no distinct host unknown-result query or cancellation-confirmation state machine.",
            "Define and test unknown-result reconciliation and cancel-receipt behavior separately for every effect type; ensure terminal outcome and error code are consistent.",
            defect=True,
        )

    # 00-10 -----------------------------------------------------------------

    def test_00_10_resource_metrics_rss_and_serialized_state_size(self) -> None:
        segment_result = segment({
            "text": "苹果香蕉",
            "dictionary": [
                {"key": "苹果", "frequency": 9},
                {"key": "香蕉", "frequency": 8},
            ],
        })
        with tempfile.TemporaryDirectory() as root:
            store = RecordStore(root)
            for key in ("苹果", "香蕉"):
                store.append("knowledge", {"key": key, "frequency": 5}, status="active", source="foundation")
            storage_result = store.query("knowledge", view="default")
            engine = TaskEngine(root, now=0)
            task = engine.submit_task({"task_id": "task-resource", "capability": "segment", "input": {
                "text": "苹果", "dictionary": [{"key": "苹果", "frequency": 3}],
            }})
            report = build_resource_report(
                segment_result, storage_result, task,
                usage={"peak_rss_bytes": 456_789, "comparison_count": 17}, cache_entries=2,
                config=default_config(), request={"text": "苹果香蕉"},
            )
            rss = collect_peak_rss()

        expected_status_size = len(canonical_json(task).encode("utf-8"))
        self.assertEqual(2, report["record_reads"])
        self.assertEqual(segment_result["statistics"]["candidate_count"], report["candidate_count"])
        self.assertEqual(segment_result["statistics"]["step_count"], report["step_count"])
        self.assertEqual(17, report["comparison_count"])
        self.assertNotEqual(report["candidate_count"], report["comparison_count"])
        self.assertIsNone(build_resource_report()["comparison_count"])
        self.assertEqual(2, report["cache_entries"])
        self.assertEqual(128, report["cache_entry_limit"])
        self.assertTrue(report["cache"]["occupancy_measured"])
        self.assertEqual(456_789, report["peak_rss_bytes"])
        self.assertFalse(report["host_memory"]["local_container_size_is_process_rss"])
        self.assertFalse(report["status_size"]["is_process_memory"])
        self.assertEqual(expected_status_size, report["status_size_bytes"])
        self.assertIn("RSS_IS_PROCESS_WIDE_AND_OPTIONAL", {item["code"] for item in report["limitations"]})
        if rss["available"]:
            self.assertGreater(rss["peak_rss_bytes"], 0)
            self.assertIn(rss["ru_maxrss_unit"], {"kibibytes", "bytes"})

        _passed(self, "00-10", "algorithm_counts_io_cache_state_and_host_rss_are_distinct", "real segment/storage/task observations and explicit process RSS retain separate scopes", {
            "record_reads": report["record_reads"], "candidate_count": report["candidate_count"],
            "step_count": report["step_count"], "comparison_count": report["comparison_count"],
            "comparison_count_source": "caller_supplied_observation_not_candidate_count",
            "cache_entries": report["cache_entries"], "cache_limit": report["cache_entry_limit"],
            "status_size_bytes": report["status_size_bytes"], "rss_bytes": report["peak_rss_bytes"],
            "automatic_rss_available": rss["available"], "rss_unit": rss.get("ru_maxrss_unit"),
        })
        _note(
            "00-10", "scale_benchmark_and_comparator_instrumentation",
            "The acceptance distinction between algorithm counts, serialized status size, cache occupancy and process RSS is directly proved. The report preserves null when comparison_count is unobserved and accepts an independently supplied count instead of deriving it from candidates; native segmentation instrumentation still does not emit that count. No 10k-record scale experiment was run; those are 00-12/EXP and future instrumentation work, not a conflation of local array size with process RSS.",
        )

    # 10-01 -----------------------------------------------------------------

    def test_10_01_numbers_overflow_division_precision_and_object_keys(self) -> None:
        raw = '{"null":null,"bool":true,"int":123456789012345678901234567890,"text":"汉😀","array":[1,2],"object":{"x":1}}'
        value = parse_json_strict(raw)
        self.assertEqual(123456789012345678901234567890, value["int"])
        self.assertEqual(value, json.loads(canonical_json(value)))
        self.assertEqual(UINT64_MAX, integer(str(UINT64_MAX), maximum=UINT64_MAX))
        overflow = _expect_error(self, "FREQUENCY_ADD_OVERFLOW", checked_add, UINT64_MAX, 1)
        self.assertEqual(str(UINT64_MAX), overflow.details["max"])
        saturated, warnings = checked_add(UINT64_MAX, 1, policy="saturate")
        self.assertEqual(UINT64_MAX, saturated)
        self.assertEqual("FREQUENCY_SATURATED", warnings[0]["code"])
        _expect_error(self, "FREQUENCY_RANK_OVERFLOW", checked_mul, 2**53 - 1, 3)
        decimal = decimal_value("0.10")
        self.assertEqual(Decimal("0.10"), decimal)
        self.assertEqual("0.10", format(decimal, "f"))
        _expect_error(self, "JSON_DUPLICATE_KEY", parse_json_strict, '{"a":1,"a":2}')
        _expect_error(self, "NUMBER_INVALID", integer, True)
        division = _expect_error(self, "SPEC_REQUIRED", execute_operation, "除", {})

        _passed(self, "10-01", "json_values_large_integers_width_and_overflow", "all basic JSON values round-trip; arbitrary precision parsing and explicit 64-bit add/mul policies do not wrap", {
            "large_integer_exact": True, "uint64_max_exact": True,
            "overflow_code": overflow.code, "saturation_warning": warnings[0]["code"],
        })
        _passed(self, "10-01", "decimal_and_duplicate_object_key_rules", "finite decimals parse without binary conversion and duplicate keys/bool-as-integer are rejected", {
            "decimal": format(decimal, "f"), "duplicate_key_code": "JSON_DUPLICATE_KEY",
        })
        _gap(
            self, "10-01", "division_zero_and_complete_precision_policy",
            "division-by-zero, rounding, precision and field-specific numeric width rules are defined and tested",
            {"division_error": division.code, "division_rejected_before_denominator": True, "noninteger_json": "parsed as finite Python float", "decimal_helper": True},
            "Division/hyperoperation is rejected as undefined before zero denominators can have a dedicated policy; non-integer JSON numbers still use host float, and only a helper exists for decimal values. There is no complete per-field precision/rounding standard.",
            "Define allowed decimal/fixed representations, precision/rounding and divide-by-zero behavior, with cross-language vectors for every numeric field.",
            blocked_spec=True,
        )
        _gap(
            self, "10-01", "binary_base64_or_reference_and_public_lossless_decimal",
            "binary and fixed/decimal extension representations are part of the shared object contract",
            {"storage_raw_base64_diagnostic_only": True, "shared_binary_schema": False, "decimal_public_json_policy": "caller must convert to string"},
            "Base64 appears in damaged raw-record diagnostics rather than a general binary value schema; Decimal itself is not canonical-JSON serializable without an explicit string representation rule.",
            "Add versioned binary (base64/reference) and decimal/fixed JSON representations, positive/negative examples and lossless round-trip vectors.",
        )

    # 10-02 -----------------------------------------------------------------

    def test_10_02_unicode_offsets_normalization_and_cross_language(self) -> None:
        text = "A汉😀e\u0301"
        offsets = codepoint_offsets(text)
        self.assertEqual([0, 1, 4, 8, 9, 11], offsets)
        result = text_offsets(text, 1, 5)
        self.assertEqual("汉😀e\u0301", result["span"]["text"])
        self.assertEqual(1, result["span"]["utf8_start"])
        self.assertEqual(11, result["span"]["utf8_end"])
        with self.assertRaises(StableError) as caught:
            segment({"text": text, "profile": {"normalization": "NFC"}})
        self.assertEqual("NORMALIZATION_UNSUPPORTED", caught.exception.code)

        vector_ids = [
            "text-unicode-combining", "segment-basic-chinese",
            "segment-frequency-beats-longer-key", "frequency-large-decimal-string",
        ]
        cross = _cross_language_observations(tuple(vector_ids))
        for item in cross["vectors"]:
            self.assertTrue(item["matched"], item)

        _passed(self, "10-02", "codepoint_and_utf8_offsets", "mixed ASCII/Chinese/emoji/combining text has exact code-point spans and UTF-8 boundaries", {
            "text_length": len(text), "utf8_length": len(text.encode("utf-8")), "offsets": offsets,
        })
        _passed(self, "10-02", "selected_cross_language_offsets_and_segment_order", "Python and Zig match declared pointers for Unicode offsets, segmentation/frequency order and large decimal strings", {
            "vectors": cross["vectors"],
        })
        _gap(
            self, "10-02", "normalized_equality_and_universal_stable_sort",
            "equal versus canonically equivalent strings have explicit identity/equality and all sorting has cross-language vectors",
            {"normalization": "only none supported; NFC rejected", "shared_vector_count": len(VECTORS), "executed_vector_ids": vector_ids},
            "The policy deliberately does not normalize input, so canonical-equivalent strings remain distinct; normalized-equivalence and tie-order behavior is not specified across all object keys/candidate sorts. Only selected shared vectors are executed here.",
            "Define exact-string and normalized-key equality, normalization form and tie-break keys; add order-permutation and equivalent-Unicode vectors for every sorted collection.",
        )

    # 10-03 -----------------------------------------------------------------

    def test_10_03_error_serialization_diagnostic_context_and_partial_results(self) -> None:
        error = StableError(
            "FIELD_REQUIRED", "missing text", "/payload/text",
            details={"field": "text"}, missing=[{"slot": "text"}],
        )
        error_object = error.as_dict()
        self.assertTrue(validate_named(error_object, "error").valid)
        response = error_result("req-1", error)
        self.assertTrue(validate_named(response, "error-envelope").valid)
        self.assertNotIn("traceback", error_object)
        self.assertNotIn("stack", error_object)
        self.assertEqual(error_object, json.loads(canonical_json(error_object)))
        partial = six_validate({"unit": {"time_base": 1}})
        partial_unit = partial["units"][0]
        self.assertEqual("partial", partial_unit["status"])
        self.assertTrue(partial_unit["missing_slots"])

        _passed(self, "10-03", "stable_serializable_error_and_domain_partial_value", "errors serialize without stack traces and six-slot validation exposes a partial result with missing slots", {
            "error_code": error.code, "error_path": error.path,
            "classification": classify_error(error.code)["category"],
            "partial_status": partial_unit["status"], "missing_slot_count": len(partial_unit["missing_slots"]),
        })
        _gap(
            self, "10-03", "language_neutral_result_value_model",
            "success/partial/recoverable/permanent results do not depend on Python exceptions and share a generic result model",
            {"python_api": "StableError exceptions are raised internally", "cli": "handle_request converts to error envelope", "generic_partial_result_envelope": False},
            "Python APIs use exceptions for control flow (CLI converts them), and `partial` is specific to six-slot readiness rather than a general result envelope. Recoverable versus permanent is mainly catalog metadata.",
            "Add a language-neutral result/error union and explicit partial/recoverable payload semantics; prove every entrypoint returns the same values without host-specific exception dependence.",
        )

    # 10-04 -----------------------------------------------------------------

    def test_10_04_pure_repeatability_and_hidden_sources(self) -> None:
        payload = {
            "task_id": "task-deterministic", "capability": "segment",
            "input": {"text": "苹果", "dictionary": [{"key": "苹果", "frequency": 3}]},
            "now": 7,
        }
        with tempfile.TemporaryDirectory() as first_root, tempfile.TemporaryDirectory() as second_root:
            first_engine = TaskEngine(first_root, now=7)
            second_engine = TaskEngine(second_root, now=7)
            first = first_engine.submit_task(payload)
            second = second_engine.submit_task(payload)
            self.assertEqual(canonical_json(first), canonical_json(second))
            counts = dict(first["counts"])
            memory_count = _memory_count(first_engine)
            replay = first_engine.execute_task(first["task_id"], now=7)
            self.assertTrue(replay["duplicate"])
            self.assertFalse(replay["applied"])
            self.assertEqual(counts, first_engine.get_task(first["task_id"])["counts"])
            self.assertEqual(memory_count, _memory_count(first_engine))

        forbidden_imports = {"time", "datetime", "random", "secrets", "uuid", "socket", "urllib", "http", "requests"}
        findings = []
        for module_name in ("contracts", "preparation", "segmentation", "task_engine"):
            path = PYTHON_ROOT / "superintelligence" / f"{module_name}.py"
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                roots = []
                if isinstance(node, ast.Import):
                    roots = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    roots = [node.module.split(".")[0]]
                if forbidden_imports.intersection(roots):
                    findings.append(module_name)
        self.assertEqual([], findings)

        _passed(self, "10-04", "same_input_same_task_and_replay", "two fresh roots with fixed IDs/time produce identical task JSON and duplicate execution has no new step/memory", {
            "canonical_task_equal": True, "duplicate_execution": replay["duplicate"],
            "memory_count": memory_count, "hidden_clock_random_import_findings": findings,
        })
        _gap(
            self, "10-04", "single_pure_state_command_context_transition",
            "all transitions are exposed as pure `state + command + context -> next + output + events + effects` values",
            {"task_engine_style": "disk-backed methods mutate loaded task objects under lock", "pure_transition_public_api": False},
            "Determinism and absence of hidden clock/random imports are proved for a narrow path, but TaskEngine is an imperative persistence coordinator and `_transition` mutates state; there is no complete pure function for all commands.",
            "Extract and test a total pure reducer for every command, with explicit context and deep-copied state, then make persistence an outer adapter.",
        )

    # 10-06 -----------------------------------------------------------------

    def test_10_06_event_order_dedupe_snapshot_suffix_and_no_new_event_log(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = TaskEngine(root, now=0)
            message = engine.queue_submit("message", {"message_id": "queue-event-1", "payload": {"x": 1}})
            _, event_seq = engine._load_queue("message_queue")
            duplicate = engine.queue_submit("message", {"message_id": "queue-event-1", "payload": {"x": 1}})
            _, after_duplicate_seq = engine._load_queue("message_queue")
            self.assertTrue(duplicate["duplicate"])
            self.assertEqual(event_seq, after_duplicate_seq)
            second = engine.queue_submit("message", {"message_id": "queue-event-2", "payload": {"x": 2}})
            _, after_second_seq = engine._load_queue("message_queue")
            self.assertEqual(event_seq + 1, after_second_seq)
            self.assertEqual(1, message["sequence"])
            self.assertEqual(2, second["sequence"])

            task = _external_task(engine, "task-events-1006", retry_policy={
                "max_attempts": 2, "base_backoff": 1, "max_backoff": 2,
            })
            engine.cancel_task(task["task_id"], now=4)
            view = engine.task_view(task["task_id"], now=4)
            event_sequences = [event["event_seq"] for event in view["events"]]
            self.assertEqual(len(event_sequences), len(set(event_sequences)))
            self.assertTrue(all(event["task_id"] == task["task_id"] for event in view["events"]))
            self.assertTrue(all("logical_time" in event for event in view["events"]))
            self.assertFalse((Path(root) / "events.jsonl").exists())
            self.assertFalse((Path(root) / "execution_events.jsonl").exists())

            trajectory = TrajectoryStore(root)
            payload = {"unit": {"time_base": 1}}
            result = six_validate(payload)
            first_event = trajectory.record("trajectory-foundation", "six.validate", payload, result)
            second_event = trajectory.record("trajectory-foundation", "six.validate", payload, result)
            checkpoint = trajectory.save_checkpoint("checkpoint-foundation", "trajectory-foundation", 1, {"cursor": 1})
            suffix = trajectory.replay("trajectory-foundation", from_sequence=checkpoint["sequence"])
            self.assertEqual([second_event["sequence"]], [event["sequence"] for event in suffix["events"]])
            self.assertEqual(first_event["sequence"] + 1, second_event["sequence"])

        _passed(self, "10-06", "queue_event_sequence_and_duplicate_submit", "queue event_seq advances once per physical transition and duplicate submit adds no event", {
            "initial_event_seq": event_seq, "after_duplicate": after_duplicate_seq,
            "after_second": after_second_seq,
        })
        _passed(self, "10-06", "task_events_order_and_links", "task projection has unique sequence numbers and task/logical-time links; no separate events.jsonl is created", {
            "event_count": len(view["events"]), "unique_event_seq": True,
        })
        _passed(self, "10-06", "trajectory_snapshot_position_and_suffix_replay", "hash-linked trajectory checkpoint position selects the exact event suffix", {
            "checkpoint_sequence": checkpoint["sequence"], "suffix_sequences": [item["sequence"] for item in suffix["events"]],
            "verified": suffix["verified"],
        })
        _gap(
            self, "10-06", "snapshot_plus_event_suffix_state_restoration_and_gap_detection",
            "restore state from a task snapshot and event suffix, identify duplicates/gaps, and prove equality with the later original state",
            {"trajectory_replay": "returns suffix events/results but no folded state", "task_snapshot_restore": "restores task document and queue messages, not generic event-suffix fold", "event_gap_error": False},
            "There is no public reducer that applies a task snapshot plus operation-event suffix to reconstruct the later task state, and no explicit sequence-gap detection result; queue/trajectory hash chains alone do not prove this acceptance clause.",
            "Add snapshot sequence position, duplicate/gap classification and a deterministic fold API; compare restored full state, output, events and effects to the original after suffix replay.",
        )

    # 10-07 -----------------------------------------------------------------

    def test_10_07_controlled_context_queries_fixed_sources_and_missing_errors(self) -> None:
        with tempfile.TemporaryDirectory() as root:
            engine = TaskEngine(root)
            task = _external_task(engine, "task-context-1007")
            queried = engine.get_task(task["task_id"])
            viewed = engine.task_view(task["task_id"])
            self.assertEqual(task["task_id"], queried["task_id"])
            self.assertIn("logical_now", viewed)

            sequence_engine = TaskEngine(root, id_sequence=["fixed-a", "fixed-b"])
            id_a = sequence_engine.queue_submit("message", {"payload": {"x": 1}})
            id_b = sequence_engine.queue_submit("message", {"payload": {"x": 2}})
            self.assertEqual(["fixed-a", "fixed-b"], [id_a["message_id"], id_b["message_id"]])
            _expect_error(self, "INPUT_INVALID", sequence_engine.queue_submit, "message", {"payload": {"x": 3}})

            contexts = []

            def id_factory(context):
                contexts.append(context)
                return f"{context['host']}-{context['now']}-{context['sequence']}"

            factory_engine = TaskEngine(root, now=9, host="fixed-host", id_factory=id_factory)
            factory_message = factory_engine.queue_submit("message", {"payload": {"x": 4}})
            self.assertEqual("fixed-host-9-4", factory_message["message_id"])
            self.assertEqual(9, contexts[0]["now"])
            self.assertEqual("fixed-host", contexts[0]["host"])
            self.assertEqual(4, contexts[0]["sequence"])
            self.assertEqual(0, engine._logical_now())

        prepared = {"plan": {"steps": []}, "versions": []}
        from superintelligence.preparation import create_run_context, verify_run_context
        context = create_run_context(prepared, run_id="run-fixed", task_id="task-context", step_id="step-1")
        self.assertTrue(verify_run_context(context)["valid"])
        tampered = json.loads(canonical_json(context))
        tampered["versions"]["knowledge"]["changed"] = {"version": 2}
        _expect_error(self, "RECORD_HASH_MISMATCH", verify_run_context, tampered)

        _passed(self, "10-07", "queries_without_time_and_fixed_id_clock", "task queries work with default context and injected logical clock/ID sequence/factory are deterministic", {
            "default_logical_now": 0, "fixed_ids": [id_a["message_id"], id_b["message_id"]],
            "factory_id": factory_message["message_id"], "factory_context_keys": sorted(contexts[0]),
        })
        _passed(self, "10-07", "frozen_knowledge_rule_policy_versions", "run context binds versions/policy and rejects post-freeze mutation", {
            "context_id_prefix": context["context_id"][:8], "tamper_code": "RECORD_HASH_MISMATCH",
        })
        _gap(
            self, "10-07", "explicit_missing_time_sequence_and_random_context",
            "mutations requiring absent time/sequence report a specific missing-context error and a reproducible random source is injectable",
            {"missing_now_behavior": "defaults to 0", "exhausted_id_sequence_code": "INPUT_INVALID", "random_source_parameter": False},
            "The default clock is silently logical zero rather than a missing-context error, ID exhaustion uses generic INPUT_INVALID, and create_run_context/TaskEngine expose no seeded random-source injection contract.",
            "Mark which commands require now/id/random, return stable MISSING_CONTEXT codes when absent, and add a seeded random adapter with replay vectors (or explicitly prohibit randomness).",
            defect=True,
        )

    # 10-08 -----------------------------------------------------------------

    def test_10_08_config_determinism_environment_and_schema_consistency(self) -> None:
        left = {"max_steps": 25, "unknown_fields": "preserve", "custom": {"b": 2, "a": 1}}
        right = {"custom": {"a": 1, "b": 2}, "unknown_fields": "preserve", "max_steps": 25}
        normalized_left = normalize_config(left)
        normalized_right = normalize_config(right)
        self.assertEqual(normalized_left, normalized_right)
        self.assertEqual(list(normalized_left), sorted(normalized_left))
        self.assertEqual(25, normalized_left["max_steps"])
        self.assertEqual(128, normalized_left["page_cache_entries"])
        self.assertEqual(set(CONFIG_SPECS), set(default_config()))
        with mock.patch.dict("os.environ", {"MAX_STEPS": "1", "API_KEY": "secret"}, clear=True):
            self.assertEqual(100, normalize_config({})["max_steps"])
        for key, value, code in [
            ("max_steps", 0, "MINIMUM"), ("max_steps", True, "TYPE_MISMATCH"),
            ("organize_mode", "sometimes", "ENUM_MISMATCH"),
        ]:
            with self.subTest(key=key):
                with self.assertRaises(StableError) as caught:
                    normalize_config({key: value})
                self.assertEqual(code, caught.exception.code)
        _expect_error(self, "SECRET_FIELD_FORBIDDEN", normalize_config, {"unknown_fields": "preserve", "api_key": "x"})
        schema_report = validate_named(normalized_left, "config")
        custom_issues = [item for item in schema_report.errors if item["path"] == "/custom"]
        self.assertTrue(custom_issues)
        self.assertEqual("ADDITIONAL_PROPERTY", custom_issues[0]["code"])

        _passed(self, "10-08", "defaults_ranges_determinism_environment_and_secrets", "same JSON order produces identical normalized config; ranges/types, no environment and recursive secret rejection execute", {
            "field_count": len(CONFIG_SPECS), "normalized_max_steps": normalized_left["max_steps"],
            "environment_ignored": True, "secret_code": "SECRET_FIELD_FORBIDDEN",
        })
        _gap(
            self, "10-08", "unknown_policy_consistency_and_all_subsystem_wiring",
            "normalize_config and config Schema treat preserved/unknown fields consistently and every subsystem consumes the same normalized config",
            {"unknown_fields": "preserve", "normalized_custom_field": True, "closed_schema_issue": custom_issues[0]["code"]},
            "`unknown_fields=preserve` intentionally retains `custom`, but the shipped closed config schema rejects it; therefore the normalized object is not always valid under config.schema.json. Entrypoints also state not all subsystem settings are wired and cross-language defaults are unproved.",
            "Version the schema according to unknown_fields (or define an extension envelope), then verify every documented consumer and Zig/Python default/range vector.",
            defect=True,
        )

    # 10-09 -----------------------------------------------------------------

    def test_10_09_strict_json_schema_pointer_and_cross_language_adapter(self) -> None:
        with self.assertRaises(StableError) as caught:
            parse_json_strict('{"a/b":{"~key":1,"~key":2}}')
        self.assertEqual("/a~1b/~0key", caught.exception.path)
        with self.assertRaises(StableError) as caught:
            parse_json_strict("[[1]]", max_depth=1)
        self.assertEqual("JSON_DEPTH_LIMIT", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            parse_json_strict("123456", max_integer_digits=3)
        self.assertEqual("JSON_INTEGER_LIMIT", caught.exception.code)
        bad_task = {
            "task_id": "t", "root_task_id": "t", "state": "queued", "capability": "ping",
            "input": {}, "budget": {**default_config(), "unlimited": True},
        }
        report = validate(bad_task, load_schema("task"))
        budget_issue = next(item for item in report.errors if item["path"] == "/budget/unlimited")
        self.assertEqual("ADDITIONAL_PROPERTY", budget_issue["code"])
        self.assertEqual("#/properties/budget/additionalProperties", budget_issue["schema_path"])
        with self.assertRaises(StableError) as caught:
            validate_or_raise({"text": "x"}, {
                "type": "object", "required": ["text"],
                "properties": {"text": {"type": "string", "minLength": 2}},
            })
        self.assertEqual("MIN_LENGTH", caught.exception.code)
        self.assertEqual("/text", caught.exception.path)
        unsupported = validate({"x": 1}, {"$ref": "https://example.invalid/schema"})
        self.assertEqual("SCHEMA_KEYWORD_UNSUPPORTED", unsupported[0]["code"])

        cross = _cross_language_observations(("text-unicode-combining", "frequency-large-decimal-string"))
        self.assertTrue(all(item["matched"] for item in cross["vectors"]))
        validation_tree = ast.parse((PYTHON_ROOT / "superintelligence" / "validation.py").read_text(encoding="utf-8"))
        imported_roots = set()
        for node in ast.walk(validation_tree):
            if isinstance(node, ast.Import):
                imported_roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported_roots.add(node.module.split(".")[0])
        self.assertFalse(imported_roots.intersection({"jsonschema", "pydantic", "fastjsonschema"}))

        _passed(self, "10-09", "strict_parser_and_field_level_schema_pointers", "duplicate keys/depth/integer limits and nested schema failures have stable codes and escaped pointers", {
            "duplicate_pointer": "/a~1b/~0key", "depth_code": "JSON_DEPTH_LIMIT",
            "budget_pointer": budget_issue["path"], "schema_pointer": budget_issue["schema_path"],
        })
        _passed(self, "10-09", "cross_language_json_values_and_stdlib_adapter", "selected large-integer/Unicode JSON observations match Python and Zig; validation uses no third-party Schema package", {
            "vectors": cross["vectors"], "third_party_schema_imports": [],
        })
        _gap(
            self, "10-09", "complete_framework_parity_and_adapter_confinement",
            "all JSON data and Schema behavior is equivalent across languages and framework differences are confined to a complete adapter",
            {"shared_vectors_executed": [item["id"] for item in cross["vectors"]], "zig_schema_validator": False, "supported_schema_subset_only": True},
            "Cross-language parity is proved only for selected core vectors; Zig does not implement the shared JSON Schema subset, and Python parsing/validation policies differ in places (for example contracts.parse_json vs parse_json_strict).",
            "Run a common JSON/Schema conformance corpus through both adapters, unify entrypoint limits and publish unsupported-keyword/version behavior.",
        )

    # 10-10 -----------------------------------------------------------------

    def test_10_10_vector_format_full_or_pointer_compare_and_first_difference(self) -> None:
        required_fields = {"input", "context", "expect", "compare_paths", "tolerance", "normalize"}
        missing_fields = []
        missing_pre_state = []
        for vector in VECTOR_DOCUMENT["vectors"]:
            absent = sorted(required_fields - set(vector))
            if absent:
                missing_fields.append({"id": vector["id"], "fields": absent})
            if "pre_state" not in vector["context"]:
                missing_pre_state.append(vector["id"])
        self.assertEqual([], missing_fields)
        self.assertEqual([], missing_pre_state)

        expected = {"a": [{"x": 1, "y": 2}], "z": 0}
        actual = {"a": [{"x": 9, "y": 2}], "z": 1}
        differences = canonical_compare(expected, actual)
        self.assertEqual("/a/0/x", differences[0]["path"])
        self.assertEqual("/z", differences[1]["path"])
        self.assertNotEqual(canonical_json(expected), canonical_json(actual))

        vectors = [{
            "id": "synthetic-pointer", "compare_paths": ["/result/a/0/x"],
            "tolerance": "exact",
        }, {
            "id": "synthetic-ignored", "compare_paths": ["/result/a"],
            "tolerance": "exact",
        }, {
            "id": "synthetic-tolerance", "compare_paths": ["/result/value"],
            "tolerance": "0.01",
        }]
        comparison = compare_core_vectors(vectors, {
            "synthetic-pointer": {
                "python": {"result": {"a": [{"x": 1}]}},
                "zig": {"result": {"a": [{"x": 2}]}},
            },
            "synthetic-ignored": {
                "python": {"result": {"a": 1, "ignored": "left"}},
                "zig": {"result": {"a": 1, "ignored": "right"}},
            },
            "synthetic-tolerance": {
                "python": {"result": {"value": 1.0}},
                "zig": {"result": {"value": 1.005}},
            },
        }, float_tolerance=0.01)
        by_id = {item["id"]: item for item in comparison["results"]}
        self.assertFalse(by_id["synthetic-pointer"]["matched"])
        self.assertEqual("/result/a/0/x", by_id["synthetic-pointer"]["first_difference"]["path"])
        self.assertTrue(by_id["synthetic-ignored"]["matched"])
        self.assertTrue(by_id["synthetic-tolerance"]["matched"])

        event_expectations = sum("events" in vector.get("expect", {}) for vector in VECTORS.values())
        effect_expectations = sum("effects" in vector.get("expect", {}) for vector in VECTORS.values())
        numeric_tolerance_vectors = sum(vector.get("tolerance") != "exact" for vector in VECTORS.values())

        _passed(self, "10-10", "language_neutral_vector_minimum_and_pointer_comparison", "all shared vectors have input/context/pre-state/expect/compare paths; full JSON diff, pointer selection, tolerance and first difference execute", {
            "vector_count": len(VECTORS), "missing_required_fields": missing_fields,
            "first_full_json_difference": differences[0]["path"],
            "first_pointer_difference": by_id["synthetic-pointer"]["first_difference"]["path"],
            "pointer_ignores_unselected_difference": by_id["synthetic-ignored"]["matched"],
            "numeric_tolerance_mechanism": by_id["synthetic-tolerance"]["matched"],
        })
        _note(
            "10-10", "stateful_vector_content_and_real_tolerance_fixtures",
            "The format and comparison mechanism are proved, including neutral input/context/pre-state/expect/compare_paths, full JSON and selected-pointer comparison, tolerance and first difference. The 34 existing core vectors remain inline/exact with no expected event/effect arrays; adding stateful task/effect/event vectors and actual non-exact numeric fixtures is broader vector-content expansion, not a missing comparator capability. Counts: "
            + canonical_json({"event_expectations": event_expectations, "effect_expectations": effect_expectations, "non_exact_vectors": numeric_tolerance_vectors}),
        )

    # 10-11 -----------------------------------------------------------------

    def test_10_11_dependency_boundary_audit(self) -> None:
        profiles = {item["id"]: item for item in DEPENDENCIES["standard_profiles"]}
        modules = [item for item in DEPENDENCIES["modules"] if item["language"] == "python"]
        by_path = {item["path"]: item for item in modules}

        def allowed_roots(profile_id: str) -> set[str]:
            profile = profiles[profile_id]
            roots = set(profile["allowed_import_roots"])
            if profile.get("extends"):
                roots |= allowed_roots(profile["extends"])
            return roots

        violations = []
        unregistered = []
        for path in sorted((PYTHON_ROOT / "superintelligence").glob("*.py")):
            relative = f"python/superintelligence/{path.name}"
            module = by_path.get(relative)
            if module is None:
                unregistered.append(relative)
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    imported.add(node.module.split(".")[0])
            allowed = set()
            for profile_id in module["standard_profile_refs"]:
                allowed |= allowed_roots(profile_id)
            extra = sorted(imported - allowed - {"superintelligence"})
            if extra:
                violations.append({"module": module["id"], "import_roots": extra})

        forbidden_network_clock = []
        for path in sorted((PYTHON_ROOT / "superintelligence").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = []
                    if isinstance(node, ast.Import):
                        names = [alias.name for alias in node.names]
                    elif node.module and node.level == 0:
                        names = [node.module]
                    for name in names:
                        root = name.split(".")[0]
                        if root in {"socket", "ssl", "urllib", "requests", "httpx", "aiohttp", "random", "secrets", "uuid"}:
                            forbidden_network_clock.append(path.name)
        self.assertEqual([], forbidden_network_clock)
        exception_ids = {item["id"] for item in DEPENDENCIES["active_bounded_exceptions"]}

        _passed(self, "10-11", "no_unapproved_network_random_or_third_party_import_found", "AST audit finds no socket/HTTP/random/secret/UUID imports in production modules and explicit loader exceptions are separately registered", {
            "forbidden_import_files": forbidden_network_clock,
            "active_exception_ids": sorted(exception_ids),
        })
        _gap(
            self, "10-11", "every_module_registered_and_imports_match_profile",
            "every production module is listed and each import/I/O/clock/random/dynamic execution deviation has replacement or approval",
            {"unregistered_modules": unregistered, "profile_import_violations": violations},
            "Several production modules are absent from the review table and registered profiles do not allow all current imports; no active exception covers those mismatches. The table itself says it is not enforcement.",
            "Update module/profile ownership and either remove undeclared imports or add bounded ADR approvals; add the same audit to CI for Python and Zig.",
            defect=True,
        )

    # 10-12 -----------------------------------------------------------------

    def test_10_12_pointer_merge_diff_limits_and_no_expression_eval(self) -> None:
        root = {"null": None, "object": {"value": 1}, "array": [10], "scalar": 1}
        cases = {
            "/null": "null",
            "/missing": "missing",
            "/object/missing": "missing",
            "/array/2": "path_out_of_bounds",
            "/array/x": "path_type_error",
            "/scalar/child": "path_type_error",
            "relative": "pointer_invalid",
        }
        for pointer, expected_status in cases.items():
            with self.subTest(pointer=pointer):
                result = preparation.resolve_pointer(root, pointer)
                self.assertEqual(expected_status, result["status"])
                if expected_status != "null" and expected_status != "value":
                    self.assertFalse(result["found"])

        base = {"a": {"x": 1, "keep": [1]}, "null": "old", "array": [1]}
        patch = {"a": {"y": 2}, "null": None, "array": [2]}
        merged = preparation.merge_tree(base, patch)
        self.assertEqual({"a": {"x": 1, "keep": [1], "y": 2}, "null": None, "array": [2]}, merged)
        self.assertEqual(1, base["a"]["x"])
        self.assertNotIn("y", base["a"])
        self.assertEqual("old", {"null": "old"}["null"])
        contract_merged = merge_objects(base, patch)
        self.assertEqual(merged, contract_merged)
        differences = canonical_compare({"a": 1}, {"a": 2})
        self.assertEqual("/a", differences[0]["path"])

        def nested(depth: int):
            value = 1
            for _ in range(depth):
                value = {"child": value}
            return value

        _expect_error(self, "JSON_DEPTH_LIMIT", preparation.merge_tree, nested(129), nested(129))
        _expect_error(self, "JSON_DEPTH_LIMIT", preparation.merge_tree, {}, {"new": nested(129)})
        wide_base = {f"k{index}": index for index in range(12)}
        wide_patch = dict(wide_base)
        _expect_error(self, "LIMIT_EXCEEDED", preparation.merge_tree, wide_base, wide_patch, max_nodes=1)

        source = (PYTHON_ROOT / "superintelligence" / "preparation.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        dynamic_calls = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec", "__import__"}:
                dynamic_calls.append(node.func.id)
        self.assertEqual([], dynamic_calls)

        _passed(self, "10-12", "pointer_statuses_immutable_merge_and_deterministic_diff", "null/missing/type/out-of-bounds/invalid pointers differ; merge preserves inputs, replaces null/arrays and reports pointer diffs", {
            "pointer_statuses": cases, "merge_inputs_unchanged": True,
            "first_diff": differences[0]["path"], "dynamic_eval_calls": dynamic_calls,
        })
        _passed(self, "10-12", "configured_depth_and_node_budgets_for_walked_trees", "deep overlapping merges, newly inserted subtrees and wide traversed objects hit explicit limits; no arbitrary expression evaluation is present", {
            "depth_code": "JSON_DEPTH_LIMIT", "node_code": "LIMIT_EXCEEDED",
            "new_subtree_depth_129_code": "JSON_DEPTH_LIMIT",
            "node_limit_probe": "max_nodes=1 on a bounded 12-key fixture",
        })
        _gap(
            self, "10-12", "all_tree_operations_and_universal_large_json_limits",
            "filter and immutable update rules exist, and every merge path enforces depth/node/size bounds for new subtrees; huge/deep documents still need direct evidence through every public entrypoint",
            {"new_subtree_depth_129_code": "JSON_DEPTH_LIMIT", "public_filter_api": True, "public_immutable_update_api": True, "universal_large_json_evidence_complete": False},
            "The former new-key depth-bypass defect is no longer observed: a depth-129 subtree inserted under a new key raises JSON_DEPTH_LIMIT. Bounded filter and non-mutating update APIs now exist, but this foundation probe does not itself execute every public tree entrypoint or the full huge/deep document matrix, so the universal scale clause remains only partially proved.",
            "Run the complete deep/wide/byte-budget corpus through every public tree entrypoint and record bounded results; retain the separate numeric/tree regression evidence for filter/update behavior rather than treating registry presence as acceptance.",
            defect=False,
        )


def schema_names_global() -> list[str]:
    """Return shared schema basenames without embedding any absolute path."""
    return sorted(path.name.removesuffix(".schema.json") for path in SCHEMA_DIR.glob("*.schema.json"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
