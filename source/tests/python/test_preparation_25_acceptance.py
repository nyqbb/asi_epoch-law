"""Acceptance probes for requirements 25-01 through 25-10.

The tests exercise the real preparation API and TaskEngine persistence path.
They intentionally distinguish a passed narrow check from a complete parent
requirement: known broad gaps (arbitrary table/tree round-trip and error /
checkpoint memory coverage) are recorded as ``gap`` instead of being promoted
to ``tested``.  Evidence is regenerated deterministically from these probes.
"""
from __future__ import annotations

import copy
import inspect
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence import adapters, cli, preparation, spacetime  # noqa: E402
from superintelligence.contracts import StableError, canonical_json  # noqa: E402
from superintelligence.logic_registry import LogicRegistry  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
EVIDENCE_PATH = REPO_ROOT / "shared" / "acceptance" / "preparation_25_evidence.json"
REQUIREMENT_LINES = {f"25-{index:02d}": 4624 + (index - 1) * 13 for index in range(1, 11)}
REQUIREMENT_TITLES = {
    "25-01": "本次执行收集清单",
    "25-02": "统一槽位填充与 JSON 树映射",
    "25-03": "新增记录全量索引、生效与显式使用",
    "25-04": "规则收集、排列与兼容校验",
    "25-05": "运行上下文与中途补充版本",
    "25-06": "运算就绪检查与缺失查询需求",
    "25-07": "代码型逻辑与实时版本管理",
    "25-08": "时间/空间维度元数据与一致性校验",
    "25-09": "记忆文件结果追加与回查",
    "25-10": "自然语言指定解析与目标消歧",
}
CHECKS: dict[str, list[dict[str, Any]]] = {key: [] for key in REQUIREMENT_LINES}


def _check(
    requirement_id: str,
    check_id: str,
    description: str,
    evidence: dict[str, Any],
    *,
    status: str = "passed",
    gap: str | None = None,
    needed: str | None = None,
) -> None:
    """Record one direct pass or an explicit uncovered acceptance clause."""
    frame = inspect.currentframe()
    caller = frame.f_back if frame is not None else None
    method = caller.f_code.co_name if caller is not None else "unknown"
    node = f"python/tests/test_preparation_25_acceptance.py::Preparation25AcceptanceTests::{method}"
    CHECKS[requirement_id].append({
        "id": check_id,
        "description": description,
        "status": status,
        "test_node": node,
        "evidence": evidence,
        "gap": gap,
        "needed": needed,
    })


def _scene(value: int, *, dimension: int = 1) -> dict[str, Any]:
    return {
        "dimension": dimension,
        "values": [value],
        "shape": [1] * dimension,
        "value_type": "integer",
        "unit": "abstract",
    }


def _spacetime_input() -> dict[str, Any]:
    return {"a": {"space": _scene(1)}, "b": {"space": _scene(2)}, "side": "space"}


def _rule(rule_id: str = "r1", **extra: Any) -> dict[str, Any]:
    return {
        "rule_id": rule_id,
        "version": "1",
        "layer": 1,
        "priority": 1,
        "scenario": "segment",
        "conditions": [{"op": "char_in", "chars": "甲"}],
        "actions": [{"op": "mark", "name": rule_id}],
        **extra,
    }


class BrokenStore:
    """Read double proving I/O failure is not absence."""

    def get_many(self, *args: Any, **kwargs: Any) -> Any:
        raise StableError("STORAGE_READ_FAILED", "simulated read failure", "/storage", retryable=True)

    def get(self, *args: Any, **kwargs: Any) -> Any:
        raise StableError("STORAGE_READ_FAILED", "simulated read failure", "/storage", retryable=True)


class ReadFailureStore:
    """Fail record reads while delegating task/memory persistence writes."""

    def __init__(self, delegate: RecordStore) -> None:
        self.delegate = delegate

    def __getattr__(self, name: str) -> Any:
        return getattr(self.delegate, name)

    def get_many(self, *args: Any, **kwargs: Any) -> Any:
        raise StableError("STORAGE_READ_FAILED", "simulated read failure", "/storage", retryable=True)

    def get(self, *args: Any, **kwargs: Any) -> Any:
        raise StableError("STORAGE_READ_FAILED", "simulated read failure", "/storage", retryable=True)


class Preparation25AcceptanceTests(unittest.TestCase):
    """Ten parent requirements, with honest partial markers for broad gaps."""

    @classmethod
    def setUpClass(cls) -> None:
        """Reset probes so an in-process repeated suite cannot duplicate evidence."""
        for checks in CHECKS.values():
            checks.clear()

    @classmethod
    def tearDownClass(cls) -> None:
        """Write deterministic per-requirement evidence after the probes."""
        requirements = []
        for number, source_line in REQUIREMENT_LINES.items():
            checks = CHECKS[number]
            passed = [item for item in checks if item["status"] == "passed"]
            gaps = [item for item in checks if item["status"] != "passed"]
            if passed and not gaps:
                status = "tested"
            elif passed:
                status = "partial"
            elif gaps:
                status = "blocked"
            else:
                status = "blocked"
                gaps = [{
                    "id": "no_direct_evidence",
                    "description": "no acceptance probe completed",
                    "status": "blocked",
                    "test_node": None,
                    "evidence": {},
                    "gap": "the test method did not reach its evidence marker",
                    "needed": "inspect the failing test and rerun the acceptance module",
                }]
            requirements.append({
                "id": number,
                "title": REQUIREMENT_TITLES[number],
                "source_line": source_line,
                "status": status,
                "checks": checks or gaps,
                "residual_gaps": [item["gap"] for item in gaps if item.get("gap")],
            })
        counts = {status: sum(item["status"] == status for item in requirements) for status in ("tested", "partial", "blocked")}
        document = {
            "schema_version": "1.0.0",
            "generated_by": "python/tests/test_preparation_25_acceptance.py",
            "source_requirement_lines": "4624-4752",
            "scope": "25-01..25-10; explicit TaskEngine opt-in for segment and spacetime.add; no storage/segmentation/adapter implementation changes",
            "status_rule": {
                "tested": "all checks recorded for this requirement in this evidence set passed; scope notes still exclude undefined/future capabilities",
                "partial": "at least one direct check passed and at least one concrete acceptance clause remains unproved",
                "blocked": "no direct pass or a specification prerequisite prevents acceptance",
            },
            "summary": {
                "requirement_count": 10,
                "counts": counts,
                "tested_ids": [item["id"] for item in requirements if item["status"] == "tested"],
                "partial_ids": [item["id"] for item in requirements if item["status"] == "partial"],
                "blocked_ids": [item["id"] for item in requirements if item["status"] == "blocked"],
                "check_count": sum(len(item["checks"]) for item in requirements),
                "passed_check_count": sum(check["status"] == "passed" for item in requirements for check in item["checks"]),
                "gap_check_count": sum(check["status"] != "passed" for item in requirements for check in item["checks"]),
            },
            "requirements": requirements,
        }
        EVIDENCE_PATH.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _engine(self) -> TaskEngine:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return TaskEngine(temporary.name)

    def _store(self) -> RecordStore:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return RecordStore(temporary.name)

    def test_25_01_manifest_exact_queries_and_failure_taxonomy(self) -> None:
        store = self._store()
        appended = store.append(
            "knowledge", {"key": "苹果", "frequency": 7},
            logical_key="苹果", version="1", status="active",
        )
        command = {
            "capability": "segment",
            "payload": {
                "text": "苹果",
                "requirements": [{
                    "requirement_id": "knowledge:apple", "kind": "dictionary",
                    "logical_key": "苹果", "required": True,
                }],
            },
        }
        first = preparation.build_collection_plan(command=command)
        second = preparation.build_collection_plan(command=copy.deepcopy(command))
        self.assertEqual(first["plan_sha256"], second["plan_sha256"])
        apple = next(item for item in first["requirements"] if item["requirement_id"] == "knowledge:apple")
        self.assertEqual(["苹果"], apple["query"]["keys"])
        collected = preparation.collect_records(first, store=store)
        self.assertEqual(appended["record_id"], collected["actual_versions"][0]["record_id"])
        self.assertFalse(collected["full_category_scan"])

        missing_plan = preparation.build_collection_plan("segment", requirements=[{
            "requirement_id": "knowledge:absent", "logical_key": "不存在", "required": True,
        }])
        absent = preparation.collect_records(missing_plan, store=store)["missing"][0]
        failed = preparation.collect_records(missing_plan, store=BrokenStore())["missing"][0]
        self.assertEqual("not_found", absent["reason"])
        self.assertEqual("read_failed", failed["reason"])
        self.assertTrue(failed["retryable"])

        pending = store.append(
            "knowledge", {"key": "待审", "frequency": 1},
            logical_key="待审", version="1", status="pending",
        )
        pending_plan = preparation.build_collection_plan("segment", requirements=[{
            "requirement_id": "knowledge:pending", "logical_key": "待审", "required": True,
        }])
        unverified = preparation.collect_records(pending_plan, store=store)["missing"][0]
        pinned_plan = preparation.build_collection_plan("segment", requirements=[{
            "requirement_id": "knowledge:pin", "record_id": pending["record_id"],
            "version": "999", "required": True,
        }])
        incompatible = preparation.collect_records(pinned_plan, store=store)["missing"][0]
        self.assertEqual("unverified", unverified["reason"])
        self.assertEqual("version_incompatible", incompatible["reason"])
        _check("25-01", "deterministic_exact_collection", "same command/version yields the same manifest and exact-key/ID queries", {
            "plan_sha256": first["plan_sha256"], "query_operation": apple["query"]["operation"],
            "full_category_scan": False,
        })
        _check("25-01", "absence_read_status_version_taxonomy", "not_found/read_failed/unverified/version_incompatible remain distinct", {
            "observed": [absent["reason"], failed["reason"], unverified["reason"], incompatible["reason"]],
            "read_failure_retryable": failed["retryable"],
        })

    def test_25_02_order_mapping_and_bounded_merge(self) -> None:
        records = [{"key": "甲", "frequency": index} for index in range(3)]
        filled = preparation.fill_slots([{
            "slot": "dictionary", "category": "knowledge", "kind": "dictionary",
            "pointer": "/", "target": "/knowledge/dictionary", "type": "array",
            "many": True, "required": False, "degrade_if_missing": True,
            "stage": "operation_required",
        }], record=records)
        self.assertEqual(records, filled["values"]["dictionary"])
        self.assertEqual(records, filled["tree"]["knowledge"]["dictionary"])
        self.assertEqual("operation_required", filled["slots"]["dictionary"]["stage"])

        definitions = [
            {"slot": "description", "pointer": "/description", "target": "/description", "stage": "description"},
            {"slot": "key", "pointer": "/key", "target": "/identity/key", "stage": "operation_required"},
            {"slot": "record_id", "pointer": "/record_id", "target": "/identity/record_id", "stage": "identify"},
        ]
        ordered = preparation.fill_slots(definitions, record={"record_id": "r1", "key": "甲"})
        self.assertEqual(["record_id", "key", "description"], ordered["fill_order"])

        base = {"a": {"keep": 1}, "null": "old"}
        patch = {"a": {"new": 2}, "null": None}
        before = copy.deepcopy(base)
        merged = preparation.merge_tree(base, patch)
        self.assertEqual({"a": {"keep": 1, "new": 2}, "null": None}, merged)
        self.assertEqual(before, base)
        with self.assertRaises(StableError) as caught:
            preparation.merge_tree({}, {"inserted": {"child": {"leaf": 1}}}, max_depth=2)
        self.assertEqual("JSON_DEPTH_LIMIT", caught.exception.code)
        _check("25-02", "batch_slots_stage_order_and_source", "batch values and stage order are preserved with source metadata", {
            "batch_count": len(filled["values"]["dictionary"]), "fill_order": ordered["fill_order"],
        })
        _check("25-02", "merge_tree_uses_shared_bounds", "newly inserted deep subtrees cannot bypass merge depth/node checks", {
            "null_replaces": True, "deep_insert_code": caught.exception.code, "inputs_unchanged": True,
        })
        _check(
            "25-02", "lossless_table_index_and_arbitrary_scene_roundtrip",
            "table/batch/index views and multidimensional scene trees need a complete round-trip vector",
            {"observed": "only batch dictionary and selected JSON pointers were probed"},
            status="gap",
            gap="No direct proof for every table/index representation or arbitrary time/space hierarchy; only declared slots and exact pointers are implemented.",
            needed="Add canonical table/index adapters and lossless multidimensional round-trip vectors without flattening scenes.",
        )

    def test_25_03_explicit_nondefault_does_not_change_default(self) -> None:
        store = self._store()
        active = store.append("knowledge", {"key": "苹果", "frequency": 9}, logical_key="苹果", version="1", status="active")
        pending = store.append("knowledge", {"key": "苹果", "frequency": 99}, logical_key="苹果", version="2", status="pending")
        prepared = preparation.prepare_execution(
            "segment", {"text": "苹果"}, store=store,
            explicit_refs={"knowledge:dictionary": {"record_id": pending["record_id"], "version": "2"}},
        )
        refs = [item for item in prepared["versions"] if item["requirement_id"] == "knowledge:dictionary"]
        self.assertEqual(pending["record_id"], refs[0]["record_id"])
        self.assertEqual("pending", refs[0]["validation_status"])
        self.assertTrue(refs[0]["explicit"])
        default = store.get_many("knowledge", ["苹果"])["苹果"]
        self.assertEqual(active["record_id"], default["record_id"])
        self.assertNotEqual(pending["record_id"], default["record_id"])
        e2e13 = json.loads((REPO_ROOT / "shared" / "acceptance" / "evidence" / "E2E-13.json").read_text(encoding="utf-8"))
        self.assertEqual([], e2e13["missing_checks"])
        _check("25-03", "explicit_pending_version_and_default_pointer", "explicit ID/version selects a nondefault record while the default pointer is unchanged", {
            "explicit_status": refs[0]["validation_status"], "default_record_id": default["record_id"],
        })
        _check("25-03", "existing_full_index_e2e", "all-status/corrupt history and explicit execution are covered by E2E-13", {
            "e2e13_missing_checks": e2e13["missing_checks"], "test_node": e2e13["test_node"],
        })

    def test_25_04_rule_order_required_missing_and_compatibility(self) -> None:
        rules = [_rule("b", priority=2), _rule("a", priority=2)]
        collected = preparation.collect_rules(rules, scenario="segment")
        self.assertEqual(["a", "b"], collected["rule_order"])
        again = preparation.collect_rules(copy.deepcopy(rules), scenario="segment")
        self.assertEqual(collected["ruleset_sha256"], again["ruleset_sha256"])
        missing = preparation.collect_rules([], required_layers=[1])
        self.assertEqual("rule_missing", missing["issues"][0]["reason"])
        with self.assertRaises(StableError) as unknown:
            preparation.collect_rules([{**_rule("bad"), "conditions": [{"op": "eval", "code": "1"}]}])
        self.assertEqual("RULE_SET_INVALID", unknown.exception.code)
        incompatible_document = {"dictionary_versions": ["7"], "layers": [{"layer": 1, "rules": [_rule()]}]}
        with self.assertRaises(StableError) as incompatible:
            preparation.collect_rules(incompatible_document, knowledge_versions={"dictionary": "8"})
        self.assertEqual("KNOWLEDGE_VERSION_INCOMPATIBLE", incompatible.exception.code)
        _check("25-04", "deterministic_order_and_required_missing", "layer/priority/scenario/ID ordering and missing required layers are explicit", {
            "rule_order": collected["rule_order"], "missing_reason": missing["issues"][0]["reason"],
        })
        _check("25-04", "unknown_operator_and_version_conflict", "scripts/unknown operators and incompatible knowledge versions fail stably", {
            "unknown_code": unknown.exception.code, "incompatible_code": incompatible.exception.code,
            "executed_arbitrary_code": False,
        })

    def test_25_05_context_refresh_progress_and_task_memory_lineage(self) -> None:
        def prepared(version: str, frequency: int) -> dict[str, Any]:
            return preparation.prepare_execution(
                "segment", {"text": "甲"},
                requirements=[{
                    "requirement_id": "knowledge:apple", "kind": "dictionary",
                    "logical_key": "苹果", "required": False,
                }],
                records={"knowledge:apple": {
                    "record_id": "r1", "record_version": version, "logical_key": "苹果",
                    "key": "苹果", "frequency": frequency,
                }},
            )

        first = preparation.create_run_context(prepared("1", 1), run_id="run-1", task_id="task-1")
        before = copy.deepcopy(first)
        refreshed = preparation.refresh_run_context(first, prepared("2", 2))
        self.assertEqual(before, first)
        self.assertEqual("1", first["versions"]["knowledge"]["knowledge:apple"]["version"])
        self.assertEqual("2", refreshed["versions"]["knowledge"]["knowledge:apple"]["version"])
        self.assertTrue(refreshed["recompute_required"])
        self.assertIn("segment", refreshed["recompute_steps"])
        progressed = preparation.record_run_progress(refreshed, "fill.dictionary", {"memory_id": "m1"})
        self.assertNotIn("fill.dictionary", refreshed["completed_steps"])
        self.assertIn("fill.dictionary", progressed["completed_steps"])

        engine = self._engine()
        created = engine.submit_task({
            "task_id": "task-prep-context",
            "capability": "segment",
            "input": {
                "text": "苹果", "mode": "strict", "use_preparation": True,
                "preparation": {"requirements": [{
                    "requirement_id": "knowledge:apple", "kind": "dictionary",
                    "logical_key": "苹果", "required": True,
                }]},
            },
        })
        self.assertEqual("waiting_supplement", created["state"])
        first_task_context = copy.deepcopy(engine.get_task("task-prep-context")["extensions"]["preparation"]["run_context"])
        effect_id = created["pending_effects"][0]["effect_id"]
        resumed = engine.receipt({
            "task_id": "task-prep-context", "receipt_id": "supplement-context",
            "effect_id": effect_id, "status": "supplemented",
            "knowledge_records": [{"key": "苹果", "frequency": 4}],
            "input_patch": {"rules": {"layers": [{"layer": 1, "rules": [_rule("supplement-rule")]}]}},
        })
        self.assertEqual("succeeded", resumed["state"])
        task = engine.get_task("task-prep-context")
        extensions = task["extensions"]
        contexts = extensions["preparation_contexts"]
        self.assertGreaterEqual(len(contexts), 3)
        self.assertEqual(first_task_context, contexts[0])
        self.assertNotEqual(first_task_context["context_version"], extensions["preparation"]["context_version"])
        apple_binding = extensions["preparation"]["run_context"]["versions"]["knowledge"]["knowledge:apple"]
        self.assertIsNotNone(apple_binding["content_hash"])
        refreshed_context = next(context for context in contexts if context.get("parent_context_version") == first_task_context["context_version"])
        self.assertTrue(refreshed_context["recompute_required"])
        self.assertIn("segment", refreshed_context["recompute_steps"])
        for context in contexts:
            self.assertTrue(preparation.verify_run_context(context)["valid"])
        self.assertEqual(extensions["preparation"]["context_version"], contexts[-1]["context_version"])
        current_preparation = extensions["preparation"]
        self.assertTrue(current_preparation["collection_manifest"]["plan_sha256"])
        self.assertIn("slots", current_preparation["slot_mapping"])
        self.assertIsInstance(current_preparation["rule_order"], list)
        self.assertEqual("degraded", current_preparation["readiness"]["status"])
        self.assertEqual(["supplement-rule"], current_preparation["rule_order"])
        self.assertTrue(current_preparation["run_context"]["binding_sha256"])
        result_ref = task["result_refs"][-1]["memory_ref"]
        memory_id = result_ref.get("memory_id") or result_ref["record_id"]
        stored = engine.store.get_memory(memory_id=memory_id)["envelope"]
        memory_context = stored["extensions"]["preparation"]["run_context"]
        self.assertIn(memory_context["context_version"], {item["context_version"] for item in contexts})
        self.assertEqual(memory_context["task_id"], "task-prep-context")
        trajectory_versions = set()
        for event in extensions.get("event_log", []):
            state = event.get("state") if isinstance(event, dict) else None
            if not isinstance(state, dict):
                continue
            prep = state.get("extensions", {}).get("preparation", {})
            if isinstance(prep, dict) and prep.get("context_version"):
                trajectory_versions.add(prep["context_version"])
        self.assertIn(contexts[0]["context_version"], trajectory_versions)
        self.assertIn(contexts[-1]["context_version"], trajectory_versions)
        _check("25-05", "immutable_old_context_and_recompute_steps", "updates derive a new context and precise affected/recompute steps; progress is append-only", {
            "old_version_preserved": first["versions"]["knowledge"]["knowledge:apple"]["version"],
            "new_version": refreshed["versions"]["knowledge"]["knowledge:apple"]["version"],
            "recompute_contains_segment": "segment" in refreshed["recompute_steps"],
        })
        _check("25-05", "task_context_history_and_memory_binding", "supplement receipt re-prepares, all historical contexts verify, and result memory carries the execution context", {
            "context_count": len(contexts), "all_contexts_valid": True,
            "memory_context_in_history": True, "task_id": memory_context["task_id"],
            "trajectory_context_versions_present": True,
        })
        _check(
            "25-05", "full_replay_reconstruction_from_trajectory_and_memory",
            "the complete execution process must be reconstructible from trajectory and memory records",
            {"observed": "context versions appear in durable event-log state frames and result memory"},
            status="gap",
            gap="Presence and hash verification of lineage were proved, but a full replay/reconstruction of the process from an initial snapshot plus trajectory/memory was not exercised.",
            needed="Add a snapshot/event-suffix/memory reconstruction assertion covering inputs, each context version, recomputation and final result.",
        )

    def test_25_06_gate_degraded_wait_user_read_failure_and_failed_version(self) -> None:
        engine = self._engine()
        waiting = engine.submit_task({
            "task_id": "task-prep-missing", "capability": "segment",
            "input": {"text": "苹果", "use_preparation": True, "preparation": {"requirements": [{
                "requirement_id": "knowledge:required", "logical_key": "必需", "required": True,
            }]}},
        })
        self.assertEqual("waiting_supplement", waiting["state"])
        self.assertIsNone(waiting["result"])
        self.assertTrue(waiting["error"]["missing"])
        waiting_task = engine.get_task("task-prep-missing")
        self.assertEqual(
            "waiting_supplement",
            waiting_task["extensions"]["preparation"]["run_context"]["readiness_status"],
        )
        self.assertEqual("knowledge.supplement", waiting["pending_effects"][0]["effect_type"])

        degraded = engine.submit_task({
            "task_id": "task-prep-degraded", "capability": "segment",
            "input": {
                "text": "苹果", "use_preparation": True,
                "dictionary": [{"key": "苹果", "frequency": 3}],
            },
        })
        self.assertEqual("succeeded", degraded["state"])
        degraded_prep = engine.get_task("task-prep-degraded")["extensions"]["preparation"]
        self.assertEqual("degraded", degraded_prep["status"])
        self.assertTrue(degraded_prep["execution_allowed"])

        dimension = engine.submit_task({
            "task_id": "task-prep-dimension", "capability": "spacetime.add",
            "input": {"a": {"space": {"values": [1]}}, "b": _spacetime_input()["b"], "side": "space", "use_preparation": True},
        })
        self.assertEqual("waiting_user", dimension["state"])
        self.assertEqual("user.clarification", dimension["pending_effects"][0]["effect_type"])

        failed_engine = self._engine()
        failed_engine.store = ReadFailureStore(failed_engine.store)
        read_failed = failed_engine.submit_task({
            "task_id": "task-prep-read", "capability": "segment",
            "input": {"text": "苹果", "use_preparation": True, "preparation": {"requirements": [{
                "requirement_id": "knowledge:read", "logical_key": "苹果", "required": True,
            }]}},
        })
        self.assertEqual("waiting_supplement", read_failed["state"])
        reasons = [query["reason"] for query in read_failed["error"]["missing"]]
        self.assertIn("read_failed", reasons)
        self.assertNotIn("not_found", reasons)

        store = self._store()
        pinned = store.append("knowledge", {"key": "苹果", "frequency": 1}, logical_key="苹果", version="1", status="active")
        version_engine = TaskEngine(str(store.root))
        version_failed = version_engine.submit_task({
            "task_id": "task-prep-version", "capability": "segment",
            "input": {"text": "苹果", "use_preparation": True, "preparation": {"explicit_refs": {
                "knowledge:dictionary": {"record_id": pinned["record_id"], "version": "999"},
            }}},
        })
        self.assertEqual("failed", version_failed["state"])
        self.assertEqual("KNOWLEDGE_VERSION_INCOMPATIBLE", version_failed["error"]["code"])
        _check("25-06", "required_gate_and_standard_queries", "required missing data stops before segment and exposes query records", {
            "state": "waiting_supplement", "missing_query_count": len(waiting["error"]["missing"]),
            "result_absent": waiting["result"] is None,
        })
        _check("25-06", "degraded_and_user_and_read_failure_routes", "optional absence degrades, unknown dimension waits for user, and I/O failure stays read_failed", {
            "degraded_state": degraded["state"], "degraded_status": degraded_prep["status"],
            "dimension_state": dimension["state"], "read_failure_reasons": reasons,
        })
        _check("25-06", "permanent_version_failure", "an explicit incompatible version terminates as failed rather than producing pseudo-success", {
            "state": version_failed["state"], "code": version_failed["error"]["code"],
        })

    def test_25_07_registry_version_hash_and_entrypoint_verification(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        source = root / "logic.py"
        source.write_text("def main(context):\n    return {'ok': True}\n", encoding="utf-8")
        registry = LogicRegistry(root / "registry")
        registered = registry.register("demo", "1.0.0", source)["logic"]
        fetched = registry.get("demo", "1.0.0")
        binding = {
            "registry_root": str(root / "registry"), "name": "demo", "version": "1.0.0",
            "entrypoint": "main", "expected_sha256": registered["source_sha256"],
        }
        verified = registry.verify_binding(binding)
        self.assertEqual(registered["source_sha256"], verified["binding"]["expected_sha256"])
        bad_hash = {**binding, "expected_sha256": "0" * 64}
        with self.assertRaises(StableError) as hash_error:
            registry.verify_binding(bad_hash)
        bad_entrypoint = {**binding, "entrypoint": "other"}
        with self.assertRaises(StableError) as entrypoint_error:
            registry.verify_binding(bad_entrypoint)
        self.assertEqual("RECORD_HASH_MISMATCH", hash_error.exception.code)
        self.assertEqual("source_hash_mismatch", hash_error.exception.details["reason"])
        self.assertEqual("entrypoint_mismatch", entrypoint_error.exception.details["reason"])
        _check("25-07", "version_hash_entrypoint_entry", "get and verify_binding pin the registered version, source hash and entrypoint without executing", {
            "version": fetched["version"], "entrypoint": fetched["entrypoint"],
            "hash_algorithm": fetched["hash_algorithm"], "bad_hash": hash_error.exception.code,
            "bad_entrypoint_reason": entrypoint_error.exception.details["reason"],
        })

    def test_25_08_dimension_metadata_and_existing_e2e(self) -> None:
        left = {"time": _scene(1, dimension=1), "space": _scene(1, dimension=2)}
        right = {"time": _scene(2, dimension=1), "space": _scene(2, dimension=2)}
        allowed = spacetime.guard({"a": left, "b": right})
        self.assertTrue(allowed["allowed"])
        prepared = preparation.prepare_execution("spacetime.add", {
            "a": left, "b": right, "side": "space", "use_preparation": True,
        })
        self.assertEqual("ready", prepared["readiness"]["status"], prepared["readiness"]["issues"])
        with self.assertRaises(StableError) as missing:
            spacetime.guard({"a": {"time": {"dimension": 1}}, "b": right})
        self.assertEqual("DIMENSION_MISSING", missing.exception.code)
        e2e15 = json.loads((REPO_ROOT / "shared" / "acceptance" / "evidence" / "E2E-15.json").read_text(encoding="utf-8"))
        self.assertEqual([], e2e15["missing_checks"])
        _check("25-08", "independent_time_space_dimensions", "time=1 and space=2 are independently declared and accepted", {
            "allowed": allowed["allowed"], "missing_dimension_code": missing.exception.code,
        })
        _check("25-08", "existing_dimension_and_cross_mapping_e2e", "dimensions, mismatch errors and explicit single-target mapping are covered by E2E-15", {
            "e2e15_missing_checks": e2e15["missing_checks"], "test_node": e2e15["test_node"],
        })

    def test_25_09_memory_result_lookup_and_not_default_knowledge(self) -> None:
        store = self._store()
        result = {"text": "甲\n乙", "tokens": [{"text": "甲\n乙", "start": 0, "end": 3}], "status": "ok"}
        envelope = {
            "schema_version": "1.0.0", "kind": "segment.result", "id": "mem-25-09",
            "payload": result, "extensions": {"source": "acceptance"},
        }
        appended = store.append_memory(envelope, strict_schema=True)
        ref = appended["memory_ref"]
        by_id = store.get_memory(memory_id="mem-25-09")
        by_seq = store.get_memory(seq=ref["received_seq"])
        self.assertEqual(envelope, by_id["envelope"])
        self.assertEqual(envelope, by_seq["envelope"])
        self.assertIn("memory_ref", appended)
        self.assertIsNone(store.get_many("knowledge", ["mem-25-09"])["mem-25-09"])
        _check("25-09", "original_result_jsonl_seq_id_and_isolation", "original segment result with a newline round-trips by memory ID and sequence and is not default knowledge", {
            "memory_id": "mem-25-09", "received_seq": ref["received_seq"],
            "original_payload_preserved": by_id["envelope"]["payload"] == result,
            "default_knowledge_hit": None,
        })
        _check(
            "25-09", "error_and_checkpoint_memory_coverage",
            "errors and configuration-permitted checkpoints must be appendable and retrievable in their original shapes",
            {"observed": "successful result memory and existing storage-level error validation were checked; TaskEngine error/checkpoint memory emission was not added"},
            status="gap",
            gap="The TaskEngine does not uniformly append waiting/terminal errors and checkpoints as memory rows; task checkpoints and event log are durable elsewhere.",
            needed="Define checkpoint opt-in policy and append/recovery behavior for error and checkpoint memory kinds, then assert seq/ID lookup and idempotent replay.",
        )

    def test_25_10_existing_adapter_unique_mapping_and_clarification(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        store = RecordStore(str(root))
        target_scene = {"space": {"dimension": 1, "values": [0, 0]}}
        store.append("knowledge", {"value": 5}, record_id="v", version="3", status="active")
        store.append("knowledge", {"target_scene": target_scene}, record_id="B", version="7", status="active")
        payload = {
            "text": "把这个值放到第二项",
            "memory": True,
            "state_root": str(root),
            "task_id": "task-25-10",
            "source_record": {"record_id": "v", "version": 3, "value": 5},
            "target_candidates": [{
                "record_id": "B", "version": 7, "current": True, "side": "space",
                "target_scene": {"space": {"dimension": 1, "values": [0, 0]}},
            }],
        }
        resolved = adapters.resolve_references(payload)
        self.assertFalse(resolved["must_clarify"], resolved["clarification_questions"])
        self.assertEqual("把这个值放到第二项", resolved["original_text"])
        self.assertEqual(["values", 1], resolved["mapping"]["target_path"])
        self.assertTrue(resolved["resolution"]["evidence"])
        self.assertTrue(resolved["automatic_memory_audit"])
        stored = RecordStore(str(root)).get_memory(memory_id=resolved["memory_ref"]["record_id"])
        self.assertEqual(resolved["original_text"], stored["envelope"]["payload"]["original_text"])
        ambiguous = adapters.resolve_references({
            "text": "把这个值放到第二项",
            "source_record": {"record_id": "v", "value": 5},
            "target_candidates": [{"record_id": "b1", "current": True}, {"record_id": "b2", "current": True}],
        })
        self.assertTrue(ambiguous["must_clarify"])
        self.assertIsNone(ambiguous["mapping"])
        _check("25-10", "unique_reference_provenance_mapping_and_memory", "deterministic ordinal resolution emits internal refs, original text/evidence/mapping and an audit memory", {
            "target_path": resolved["mapping"]["target_path"],
            "source_record_id": resolved["mapping"]["source_record_id"],
            "target_record_id": resolved["mapping"]["target_record_id"],
            "evidence": resolved["resolution"]["evidence"], "memory_roundtrip": True,
        })
        _check("25-10", "ambiguous_target_never_broadcasts", "multiple current targets return clarification and no mapping", {
            "must_clarify": ambiguous["must_clarify"], "mapping": ambiguous["mapping"],
        })

    def test_cli_preparation_aliases_and_progress_action(self) -> None:
        prepared = preparation.prepare_execution("segment", {"text": "甲", "dictionary": [{"key": "甲", "frequency": 1}]})
        planned = cli.dispatch("preparation.plan", {"capability": "segment", "requirements": [{"logical_key": "甲"}]})
        self.assertTrue(planned["plan_sha256"])
        context = preparation.create_run_context(prepared, completed_steps=["identify"])
        progressed = cli.dispatch("preparation.context", {
            "action": "progress", "old_context": context,
            "step_id": "collect.knowledge", "result_ref": {"memory_id": "m-cli"},
        })
        self.assertIn("collect.knowledge", progressed["completed_steps"])
        self.assertNotIn("collect.knowledge", context["completed_steps"])
        _check("25-05", "cli_preparation_progress", "preparation-only CLI exposes plan and append-only context progress", {
            "plan_sha256_present": True, "progress_action": "progress",
        })

    def test_default_execution_remains_legacy_without_opt_in(self) -> None:
        engine = self._engine()
        original = preparation.prepare_execution
        def forbidden(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("preparation must not run by default")
        preparation.prepare_execution = forbidden  # type: ignore[method-assign]
        try:
            task = engine.submit_task({"capability": "segment", "input": {
                "text": "苹果", "dictionary": [{"key": "苹果", "frequency": 2}],
            }})
        finally:
            preparation.prepare_execution = original  # type: ignore[method-assign]
        self.assertEqual("succeeded", task["state"])
        self.assertNotIn("preparation", engine.get_task(task["task_id"])["extensions"])

        opted = engine.submit_task({
            "capability": "segment", "input": {"text": "甲", "dictionary": [{"key": "甲", "frequency": 1}]},
            "prepare": True,
        })
        self.assertEqual("succeeded", opted["state"])
        self.assertTrue(engine.get_task(opted["task_id"])["extensions"]["preparation"]["enabled"])
        _check("25-06", "explicit_opt_in_and_legacy_default", "no preparation call occurs without a flag; payload.prepare=true enables it", {
            "legacy_state": task["state"], "legacy_preparation_extension": False,
            "opted_state": opted["state"],
        })


if __name__ == "__main__":
    unittest.main()
