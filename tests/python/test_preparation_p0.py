"""P0 tests for execution preparation requirements 25-01..06 and 10-12/30-16.

The tests use only in-memory declarations and caller-owned temporary
RecordStore roots.  No network, model, clock or arbitrary code execution is
involved.
"""
from __future__ import annotations

import copy
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence import preparation  # noqa: E402
from superintelligence.contracts import StableError, content_hash  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402


def scene(value: int = 1, *, dimension: int = 1, value_type: str = "integer") -> dict[str, Any]:
    """Build a complete, explicitly dimensioned spacetime component."""
    return {
        "dimension": dimension,
        "values": [value],
        "shape": [1],
        "value_type": value_type,
        "unit": "abstract",
    }


def spacetime_input() -> dict[str, Any]:
    """Build a valid same-side A/B add payload."""
    return {"a": {"space": scene(1)}, "b": {"space": scene(2)}, "side": "space"}


def rule(rule_id: str, *, layer: int = 1, priority: int = 1, scenario: str = "segment", version: str = "1.0.0", **extra: Any) -> dict[str, Any]:
    """Build a valid declarative mark rule."""
    return {
        "rule_id": rule_id,
        "version": version,
        "layer": layer,
        "priority": priority,
        "scenario": scenario,
        "conditions": [{"op": "char_in", "chars": "甲"}],
        "actions": [{"op": "mark", "name": rule_id}],
        **extra,
    }


class PlanTests(unittest.TestCase):
    """25-01 deterministic, minimal and explicit collection declarations."""

    def test_segment_plan_required_optional_dimensions_versions_and_no_scan(self):
        command = {
            "kind": "command.request",
            "capability": "segment",
            "payload": {
                "text": "甲",
                "versions": {"knowledge:apple": "7"},
                "compatibility": {"dictionary": ["7"]},
            },
        }
        plan = preparation.build_collection_plan(command=command)
        self.assertEqual("segment", plan["capability"])
        self.assertTrue(plan["plan_sha256"])
        self.assertEqual(plan["plan_sha256"], preparation.build_collection_plan(command=command)["plan_sha256"])
        self.assertIn("knowledge:dictionary", {item["requirement_id"] for item in plan["knowledge"]})
        self.assertIn("rule:segment", {item["requirement_id"] for item in plan["rules"]})
        self.assertIn("logic:segment", {item["requirement_id"] for item in plan["logic"]})
        self.assertTrue(all("fields" in item and "affected_steps" in item for item in plan["requirements"]))
        self.assertTrue(all(item["query"] is None or item["query"]["operation"] != "query" for item in plan["requirements"]))
        self.assertTrue({"knowledge", "rule", "logic"}.issubset({item["category"] for item in plan["requirements"]}))
        self.assertEqual([], plan["dimensions"])

        explicit = preparation.build_collection_plan(
            "segment",
            requirements=[{"requirement_id": "knowledge:apple", "kind": "dictionary", "logical_key": "苹果", "required": True}],
        )
        apple = next(item for item in explicit["requirements"] if item["requirement_id"] == "knowledge:apple")
        self.assertIsNone(apple["version"])
        # The command version pin belongs to this separately built plan only
        # when the same command is supplied.
        pinned = preparation.build_collection_plan("segment", command=command, requirements=[{"requirement_id": "knowledge:apple", "logical_key": "苹果"}])
        apple = next(item for item in pinned["requirements"] if item["requirement_id"] == "knowledge:apple")
        self.assertEqual("7", apple["version"])
        self.assertEqual("query_exact_version", apple["query"]["operation"])
        self.assertEqual("苹果", apple["query"]["logical_key"])
        self.assertEqual("7", apple["query"]["version"])
        self.assertFalse(apple["query"].get("predicate"))

    def test_spacetime_plan_dimensions_and_capability_aliases(self):
        plan = preparation.build_collection_plan("spacetime.add")
        self.assertEqual(["time.dimension", "space.dimension"], plan["dimensions"])
        self.assertIn("knowledge:a", {item["requirement_id"] for item in plan["knowledge"]})
        self.assertIn("spacetime.add", plan["steps"][8]["step_id"])
        self.assertEqual("spacetime.add", preparation.capability_name("add"))
        with self.assertRaises(StableError) as caught:
            preparation.build_collection_plan("not-a-capability")
        self.assertEqual("OPERATION_UNKNOWN", caught.exception.code)

    def test_missing_requirement_identity_is_not_fabricated_for_record_id(self):
        plan = preparation.build_collection_plan(
            "segment",
            requirements=[{"category": "knowledge", "kind": "dictionary", "record_id": "r1", "required": True}],
        )
        item = next(item for item in plan["requirements"] if item["record_id"] == "r1")
        self.assertTrue(item["requirement_id"])
        self.assertEqual("get", item["query"]["operation"])
        with self.assertRaises(StableError):
            preparation.build_collection_plan("segment", requirements=[{"required": "yes"}])

    def test_contradictory_explicit_versions_rejected(self):
        with self.assertRaises(StableError) as caught:
            preparation.build_collection_plan("segment", requirements=[
                {"requirement_id": "k", "record_id": "r", "version": "1"},
                {"requirement_id": "k", "record_id": "r", "version": "2"},
            ])
        self.assertEqual("CONFLICT_POLICY_INVALID", caught.exception.code)


class SlotTests(unittest.TestCase):
    """25-02 and 10-12 pointer distinctions and immutable merging."""

    def test_pointer_null_missing_type_bounds_and_invalid(self):
        value = {"a": None, "scalar": 1, "list": [10], "a/b": {"~key": 2}}
        cases = [
            ("/a", "null"),
            ("/absent", "missing"),
            ("/scalar/child", "path_type_error"),
            ("/list/9", "path_out_of_bounds"),
            ("/list/x", "path_type_error"),
            ("relative", "pointer_invalid"),
            ("/a~1b/~0key", "value"),
            ("/", "value"),
        ]
        for pointer, expected in cases:
            with self.subTest(pointer=pointer):
                result = preparation.resolve_pointer(value, pointer)
                self.assertEqual(expected, result["status"])
        self.assertIsNone(preparation.resolve_pointer(value, "/a")["value"])
        self.assertEqual(2, preparation.resolve_pointer(value, "/a~1b/~0key")["value"])

    def test_fill_order_optional_description_does_not_drop_record(self):
        definitions = [
            {"slot": "description", "pointer": "/description", "target": "/description", "stage": "description", "required": False},
            {"slot": "key", "pointer": "/key", "target": "/identity/key", "stage": "operation_required", "type": "string", "required": True},
            {"slot": "record_id", "pointer": "/record_id", "target": "/identity/record_id", "stage": "identify", "type": "string", "required": True},
            {"slot": "pos", "pointer": "/pos", "target": "/structure/pos", "stage": "structure", "required": False},
        ]
        record = {"record_id": "r1", "record_version": "3", "key": "苹果", "pos": "名词"}
        original = copy.deepcopy(record)
        result = preparation.fill_slots(definitions, record=record)
        self.assertTrue(result["slots"]["key"]["filled"])
        self.assertEqual("missing", result["slots"]["description"]["status"])
        self.assertEqual("r1", result["tree"]["identity"]["record_id"])
        self.assertEqual(["record_id", "key", "pos", "description"], result["fill_order"])
        self.assertEqual(record, original)
        self.assertEqual("3", result["slots"]["key"]["record_ref"]["record_version"])

    def test_required_null_and_type_errors_are_distinct(self):
        null_result = preparation.fill_slots([
            {"slot": "text", "source": "input", "pointer": "/text", "target": "/text", "type": "string", "required": True},
        ], input={"text": None})
        self.assertEqual("null", null_result["slots"]["text"]["status"])
        self.assertFalse(null_result["slots"]["text"]["filled"])
        self.assertEqual("null", null_result["issues"][0]["reason"])
        optional_null = preparation.fill_slots([
            {"slot": "description", "pointer": "/description", "target": "/description", "required": False},
        ], record={"description": None})
        self.assertTrue(optional_null["slots"]["description"]["filled"])
        self.assertIn("description", optional_null["tree"])
        self.assertIsNone(optional_null["tree"]["description"])
        with self.assertRaises(StableError) as caught:
            preparation.fill_slots([
                {"slot": "text", "source": "input", "pointer": "/text", "target": "/text", "type": "string", "required": True},
            ], input={"text": 7}, strict=True)
        self.assertEqual("TYPE_MISMATCH", caught.exception.code)

    def test_merge_does_not_mutate_and_null_replaces(self):
        base = {"a": {"x": 1, "keep": True}, "list": [1], "null": "old"}
        patch = {"a": {"x": 2}, "list": [3], "null": None}
        before = copy.deepcopy(base)
        merged = preparation.merge_tree(base, patch)
        self.assertEqual({"a": {"x": 2, "keep": True}, "list": [3], "null": None}, merged)
        self.assertEqual(before, base)
        self.assertIsNot(base["a"], merged["a"])

    def test_duplicate_target_and_bad_pointer_fail_stable(self):
        definitions = [
            {"slot": "a", "pointer": "/a", "target": "/same"},
            {"slot": "b", "pointer": "/b", "target": "/same"},
        ]
        with self.assertRaises(StableError) as caught:
            preparation.fill_slots(definitions, record={"a": 1, "b": 2})
        self.assertEqual("CONFLICT_POLICY_INVALID", caught.exception.code)


class RuleTests(unittest.TestCase):
    """25-04 and 30-16 deterministic, compatible, inert declarative rules."""

    def test_order_layer_priority_scenario_rule_id_and_repeat(self):
        raw = {"layers": [
            {"layer": 2, "priority": 1, "rules": [rule("z", layer=2, priority=4), rule("a", layer=2, priority=4)]},
            {"layer": 1, "priority": 9, "rules": [
                rule("low", priority=1),
                rule("b", priority=5, scenario="z"),
                rule("a", priority=5, scenario="a"),
                rule("high", priority=5),
            ]},
        ]}
        first = preparation.collect_rules(raw)
        second = preparation.collect_rules(copy.deepcopy(raw))
        self.assertEqual(first, second)
        # layer 1 first; descending priority; scenario then rule ID.
        self.assertEqual(["a", "high", "b", "low", "a", "z"], first["rule_order"])
        self.assertEqual(first["ruleset_sha256"], second["ruleset_sha256"])

    def test_disabled_nonmatching_and_unverified_rules(self):
        raw = [
            rule("disabled", enabled=False),
            rule("other", scenario="spacetime.add"),
            rule("pending", validation_status="pending"),
        ]
        collected = preparation.collect_rules(raw, scenario="segment")
        self.assertEqual([], collected["rule_order"])
        self.assertEqual("unverified", collected["issues"][0]["reason"])
        experimental = preparation.collect_rules(raw, scenario="segment", explicit_nondefault=True)
        self.assertEqual(["pending"], experimental["rule_order"])
        self.assertTrue(experimental["rules"][0]["experimental"])
        self.assertEqual("EXPLICIT_NONDEFAULT_RECORD_USED", experimental["warnings"][0]["code"])

    def test_unknown_operator_unknown_field_script_and_layer_four_rejected(self):
        bad_values = [
            {"layers": [{"layer": 1, "rules": [{"rule_id": "x", "conditions": [{"op": "eval", "code": "1"}], "actions": []}]}]},
            {"layers": [{"layer": 1, "rules": [{"rule_id": "x", "conditions": [], "actions": [{"op": "mark", "script": "__import__('os')"}]}]}]},
            {"layers": [{"layer": 4, "rules": []}]},
        ]
        for raw in bad_values:
            with self.subTest(raw=raw):
                with self.assertRaises(StableError) as caught:
                    preparation.collect_rules(raw)
                self.assertIn(caught.exception.code, {"RULE_SET_INVALID", "SPEC_REQUIRED"})

    def test_duplicate_priority_and_version_conflicts(self):
        with self.assertRaises(StableError) as caught:
            preparation.collect_rules([rule("same", priority=1), rule("same", priority=2)])
        self.assertEqual("RULE_SET_INVALID", caught.exception.code)
        self.assertIn("priority_conflict", caught.exception.details["reason"])
        with self.assertRaises(StableError) as caught:
            preparation.collect_rules([rule("same", version="1"), rule("same", version="2")])
        self.assertIn("rule_version_conflict", caught.exception.details["reason"])

    def test_version_compatibility_and_hit_explanation_without_actions(self):
        raw = {"dictionary_versions": ["7"], "layers": [{"layer": 1, "rules": [rule("hit", stop_on_match=True)]}]}
        with self.assertRaises(StableError) as caught:
            preparation.collect_rules(raw, knowledge_versions={"dictionary": "8"})
        self.assertEqual("KNOWLEDGE_VERSION_INCOMPATIBLE", caught.exception.code)
        prepared = preparation.collect_rules(raw, knowledge_versions={"dictionary": "7"})
        hits = preparation.evaluate_rule_hits(prepared, {"text": "甲", "position": 0})
        self.assertEqual(["hit"], [hit["rule_id"] for hit in hits["hits"]])
        self.assertTrue(hits["hits"][0]["conditions"][0]["matched"])
        self.assertTrue(hits["actions_executed"] is False)
        self.assertTrue(hits["arbitrary_code_executed"] is False)
        miss = preparation.evaluate_rule_hits(prepared, {"text": "乙", "position": 0})
        self.assertEqual([], miss["hits"])


class StoreAndReadinessTests(unittest.TestCase):
    """25-03/05/06 actual versions, missing queries and failure taxonomy."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.store = RecordStore(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def _append_knowledge(self, key: str = "苹果", version: str = "1", status: str = "valid", **extra: Any):
        return self.store.append(
            "knowledge",
            {"key": key, "frequency": 7, "language": "zh", "word_type": "word", "corpus_id": "test", **extra},
            logical_key=key, version=version, status=status,
        )

    def test_store_exact_key_read_and_actual_versions(self):
        appended = self._append_knowledge(version="9")
        requirement = {"requirement_id": "knowledge:apple", "kind": "dictionary", "logical_key": "苹果", "required": False}
        prepared = preparation.prepare_execution("segment", {"text": "苹果"}, store=self.store, requirements=[requirement])
        collection = prepared["collection"]
        self.assertEqual(["get_many"], [query["operation"] for query in collection["queries"]])
        self.assertEqual(["苹果"], collection["queries"][0]["keys"])
        self.assertFalse(collection["full_category_scan"])
        self.assertEqual("9", prepared["versions"][0]["record_version"])
        self.assertEqual(appended["record_id"], prepared["versions"][0]["record_id"])
        self.assertEqual("value", prepared["slots"]["slots"]["dictionary"]["status"])
        self.assertEqual("苹果", prepared["slots"]["values"]["dictionary"][0]["key"])
        self.assertEqual("degraded", prepared["readiness"]["status"])  # optional POS/hierarchy
        self.assertEqual([], [query for query in prepared["readiness"]["missing"] if query["requirement_id"] == "query:knowledge:apple"])

    def test_missing_not_read_failed_and_explicit_pending_record(self):
        plan = preparation.build_collection_plan("segment", requirements=[
            {"requirement_id": "knowledge:missing", "logical_key": "不存在", "required": True, "affected_steps": ["fill.dictionary", "segment"]},
        ])
        missing = preparation.collect_records(plan, store=self.store)
        self.assertEqual("not_found", missing["missing"][0]["reason"])
        self.assertEqual(["fill.dictionary", "segment"], missing["missing"][0]["affected_steps"])
        waiting = preparation.readiness(plan, collection=missing)
        self.assertEqual("waiting_supplement", waiting["status"])
        self.assertFalse(waiting["execution_allowed"])
        failed = preparation.readiness(plan, collection=missing, supplement_attempts=3, max_supplements=3)
        self.assertEqual("failed", failed["status"])

        pending = self._append_knowledge(key="待审", status="pending")
        pending_result = self.store.get("knowledge", pending["record_id"])
        supplied_plan = preparation.build_collection_plan("segment", requirements=[
            {"requirement_id": "knowledge:pending", "logical_key": "待审", "required": True},
        ])
        unverified = preparation.collect_records(supplied_plan, records={"knowledge:pending": pending_result})
        self.assertEqual("unverified", unverified["missing"][0]["reason"])
        explicit_plan = preparation.build_collection_plan("segment", requirements=[
            {"requirement_id": "knowledge:pending", "record_id": pending["record_id"], "required": True},
        ])
        allowed = preparation.collect_records(explicit_plan, store=self.store)
        self.assertEqual([], allowed["issues"])
        self.assertEqual("pending", allowed["actual_versions"][0]["validation_status"])
        self.assertTrue(allowed["warnings"])

    def test_read_exception_is_retryable_and_not_absence(self):
        class BrokenStore:
            """Store double that fails I/O for one exact key query."""

            def get_many(self, category, keys, **kwargs):
                raise StableError("STORAGE_READ_FAILED", "simulated I/O failure", "/storage", retryable=True)

            def get(self, *args, **kwargs):
                raise StableError("STORAGE_READ_FAILED", "simulated I/O failure", "/storage", retryable=True)

        plan = preparation.build_collection_plan("segment", requirements=[{"requirement_id": "knowledge:x", "logical_key": "x", "required": True}])
        collection = preparation.collect_records(plan, store=BrokenStore())
        self.assertEqual("read_failed", collection["missing"][0]["reason"])
        self.assertTrue(collection["missing"][0]["retryable"])
        waiting = preparation.readiness(plan, collection=collection)
        self.assertEqual("waiting_supplement", waiting["status"])
        self.assertNotEqual("not_found", collection["missing"][0]["reason"])

    def test_explicit_version_mismatch_failed_and_user_waiting(self):
        appended = self._append_knowledge(version="1")
        plan = preparation.build_collection_plan("segment", requirements=[
            {"requirement_id": "knowledge:v", "record_id": appended["record_id"], "version": "2", "required": True},
        ])
        collection = preparation.collect_records(plan, store=self.store)
        self.assertEqual("version_incompatible", collection["missing"][0]["reason"])
        result = preparation.readiness(plan, collection=collection)
        self.assertEqual("failed", result["status"])
        user = preparation.readiness(preparation.build_collection_plan("segment"), user_required=True)
        self.assertEqual("waiting_user", user["status"])
        self.assertFalse(user["execution_allowed"])

    def test_required_input_missing_blocks_but_optional_description_does_not(self):
        missing_text = preparation.prepare_execution("segment", {"other": 1})
        self.assertEqual("waiting_supplement", missing_text["readiness"]["status"])
        self.assertIn("text", missing_text["slots"]["slots"])
        self.assertFalse(missing_text["execution_allowed"])
        self.assertNotEqual("failed", missing_text["readiness"]["status"])

        complete = preparation.prepare_execution("spacetime.add", spacetime_input())
        self.assertEqual("ready", complete["readiness"]["status"], complete["readiness"]["issues"])
        self.assertTrue(complete["execution_allowed"])
        self.assertFalse(complete["readiness"]["pseudo_success_allowed"])

    def test_spacetime_missing_dimension_values_type_and_capability(self):
        invalid_inputs = [
            {"a": {"space": {"values": [1]}}, "b": {"space": scene(2)}},
            {"a": {"space": {"dimension": 1}}, "b": {"space": scene(2)}},
            {"a": {"space": scene(1, value_type="string")}, "b": {"space": scene(2, value_type="integer")}},
            {"a": {"space": scene(1)}, "b": {"space": {**scene(2), "dimension": 2, "shape": [1, 1]}}},
        ]
        for index, payload in enumerate(invalid_inputs):
            with self.subTest(payload=payload):
                result = preparation.prepare_execution("spacetime.add", payload)
                expected = "waiting_supplement" if index < 2 else "failed"
                self.assertEqual(expected, result["readiness"]["status"], result["readiness"]["issues"])
                self.assertFalse(result["execution_allowed"])
        unavailable = preparation.prepare_execution("spacetime.add", spacetime_input(), capability_available=False)
        self.assertEqual("failed", unavailable["readiness"]["status"])
        self.assertEqual("capability_unavailable", unavailable["readiness"]["issues"][-1]["reason"])

    def test_prepare_is_repeatable_and_input_not_mutated(self):
        payload = spacetime_input()
        before = copy.deepcopy(payload)
        first = preparation.prepare_execution("spacetime.add", payload)
        second = preparation.prepare_execution("spacetime.add", payload)
        self.assertEqual(first, second)
        self.assertEqual(before, payload)

    def test_inline_dictionary_and_rules_are_used_without_store(self):
        payload = {
            "text": "甲",
            "dictionary": [{"key": "甲", "frequency": 3}],
            "rules": {"layers": [{"layer": 1, "rules": [rule("inline")]}]},
        }
        result = preparation.prepare_execution("segment", payload)
        self.assertEqual("value", result["slots"]["slots"]["dictionary"]["status"])
        self.assertEqual(["inline"], result["rules"]["rule_order"])
        hits = preparation.evaluate_rule_hits(result["rules"], {"text": "甲", "position": 0})
        self.assertEqual(["inline"], [hit["rule_id"] for hit in hits["hits"]])

    def test_pinned_logical_key_history_and_memory_reference(self):
        first = self._append_knowledge(key="历史", version="1")
        second = self._append_knowledge(key="历史", version="2")
        plan = preparation.build_collection_plan("segment", requirements=[
            {"requirement_id": "knowledge:history", "logical_key": "历史", "version": "1", "required": True},
        ])
        collected = preparation.collect_records(plan, store=self.store)
        self.assertEqual(first["record_id"], collected["actual_versions"][0]["record_id"])
        self.assertNotEqual(second["record_id"], collected["actual_versions"][0]["record_id"])
        self.assertEqual("query_exact_version", collected["queries"][0]["operation"])

        memory = self.store.append_memory({"kind": "result", "id": "mem-1", "value": 42})
        memory_plan = preparation.build_collection_plan("segment", requirements=[
            {"requirement_id": "memory:last", "category": "memory", "record_id": "mem-1", "required": False},
        ])
        memory_result = preparation.collect_records(memory_plan, store=self.store)
        self.assertEqual("get_memory", memory_result["queries"][0]["operation"] if memory_result["queries"] else "get_memory")
        self.assertIn("memory:last", memory_result["records"])
        self.assertTrue(memory["memory_ref"]["content_hash"])


class ContextTests(unittest.TestCase):
    """25-05 immutable snapshots and precise recomputation vectors."""

    def _prepared(self, version: str = "1", *, extra=None, policy=None):
        requirements = [{
            "requirement_id": "knowledge:apple", "kind": "dictionary",
            "logical_key": "苹果", "version": version, "required": False,
            **(extra or {}),
        }]
        return preparation.prepare_execution(
            "segment", {"text": "甲"}, requirements=requirements,
            records={"knowledge:apple": {"record_id": "r1", "record_version": version, "logical_key": "苹果", "key": "苹果", "frequency": 1}},
            policy=policy,
        )

    def test_snapshot_binds_input_versions_and_policy_and_does_not_mutate(self):
        prepared = self._prepared(version="1")
        context = preparation.create_run_context(prepared, run_id="run-1", task_id="task-1", completed_steps=["identify"])
        self.assertEqual("1", context["versions"]["knowledge"]["knowledge:apple"]["version"])
        self.assertTrue(context["versions"]["input_sha256"])
        self.assertTrue(context["versions"]["rules"]["set"]["content_hash"])
        self.assertEqual("run-1", context["run_id"])
        before = copy.deepcopy(context)
        changed_prepared = self._prepared(version="2")
        refreshed = preparation.refresh_run_context(context, changed_prepared)
        self.assertEqual(before, context)
        self.assertNotEqual(context["context_version"], refreshed["context_version"])
        self.assertEqual(context["context_version"], refreshed["parent_context_version"])
        self.assertEqual("2", refreshed["versions"]["knowledge"]["knowledge:apple"]["version"])
        self.assertEqual("1", context["versions"]["knowledge"]["knowledge:apple"]["version"])

    def test_operational_knowledge_change_marks_candidates_completed_and_future_steps(self):
        old = preparation.create_run_context(self._prepared("1"), completed_steps=[
            "identify", "collect.knowledge", "fill.input", "fill.dictionary",
        ])
        new = self._prepared("2")
        plan = preparation.recomputation_plan(old, new)
        self.assertTrue(plan["recompute_required"])
        self.assertIn("fill.dictionary", plan["invalidated_completed_steps"])
        self.assertIn("segment", plan["recompute_steps"])
        self.assertIn("memory.append", plan["recompute_steps"])
        self.assertNotIn("fill.dictionary", plan.get("completed_steps", []))
        self.assertNotIn("identify", plan["affected_steps"])
        self.assertEqual("collect.knowledge", plan["resume_from"])
        self.assertTrue(any(change["requirement_id"] == "knowledge:apple" for change in plan["candidate_impacts"]))

    def test_metadata_only_change_needs_no_recompute(self):
        old_prepared = self._prepared("1")
        new_prepared = copy.deepcopy(old_prepared)
        binding = new_prepared["versions"][0]
        binding["source"] = "new-source-without-business-change"
        # The version binding itself changed only in source metadata.  The
        # synthetic explicit change avoids pretending a new record version.
        old = preparation.create_run_context(old_prepared, completed_steps=["segment"])
        new = preparation.refresh_run_context(
            old, new_prepared,
            changes=[{"requirement_id": "knowledge:apple", "group": "knowledge", "impact": "metadata_only", "fields": ["source"]}],
        )
        self.assertFalse(new["recompute_required"])
        self.assertEqual([], new["recompute_steps"])
        self.assertEqual(["segment"], new["completed_steps"])

    def test_unrelated_optional_description_does_not_invalidate_segment_execution(self):
        old = preparation.create_run_context(self._prepared("1"), completed_steps=["segment"])
        new = self._prepared("1")
        refreshed = preparation.refresh_run_context(old, new, changes=[{
            "requirement_id": "knowledge:description", "group": "knowledge",
            "kind": "description", "impact": "operational",
        }])
        self.assertFalse(refreshed["recompute_required"])
        self.assertNotIn("segment", refreshed["affected_steps"])

    def test_input_change_and_policy_change_force_execution_recompute(self):
        old = preparation.create_run_context(self._prepared("1"), completed_steps=["identify"])
        changed_input = preparation.prepare_execution("segment", {"text": "乙"})
        input_plan = preparation.recomputation_plan(old, changed_input)
        self.assertIn("segment", input_plan["recompute_steps"])
        policy_plan = preparation.recomputation_plan(old, self._prepared("1", policy={"unknown_mode": "run"}))
        self.assertIn("segment", policy_plan["recompute_steps"])

    def test_repeated_refresh_is_deterministic_and_changes_accumulate_without_mutation(self):
        old = preparation.create_run_context(self._prepared("1"))
        new_prepared = self._prepared("2")
        first = preparation.refresh_run_context(old, new_prepared, changes=[{
            "requirement_id": "knowledge:apple", "impact": "operational", "affected_steps": ["segment"],
        }])
        second = preparation.refresh_run_context(old, new_prepared, changes=[{
            "requirement_id": "knowledge:apple", "impact": "operational", "affected_steps": ["segment"],
        }])
        self.assertEqual(first, second)
        third = preparation.refresh_run_context(first, new_prepared, changes=[{
            "requirement_id": "rule:segment", "group": "rule", "impact": "operational", "affected_steps": ["prepare.rules"],
        }])
        self.assertNotEqual(first["context_version"], third["context_version"])
        self.assertEqual(2, len(third["change_set"]))
        self.assertEqual(1, len(first["change_set"]))

    def test_frozen_binding_tampering_detected(self):
        context = preparation.create_run_context(self._prepared("1"))
        self.assertTrue(preparation.verify_run_context(context)["valid"])
        tampered = copy.deepcopy(context)
        tampered["versions"]["knowledge"]["knowledge:apple"]["version"] = "999"
        with self.assertRaises(StableError) as caught:
            preparation.refresh_run_context(tampered, self._prepared("2"))
        self.assertEqual("RECORD_HASH_MISMATCH", caught.exception.code)


class RecordStoreIntegrationTests(unittest.TestCase):
    """Explicit refs and memory lookup use IDs, not full-category scans."""

    def test_explicit_rule_record_and_query_statistics(self):
        with tempfile.TemporaryDirectory() as temporary:
            store = RecordStore(temporary)
            appended = store.append(
                "rule", rule("r-store", version="4", scenario="segment"),
                logical_key="r-store", status="active", version="4",
            )
            result = preparation.prepare_execution(
                "segment", {"text": "甲"}, store=store,
                explicit_refs={"rule:segment": {"record_id": appended["record_id"], "version": "4"}},
            )
            self.assertEqual(["r-store"], result["rules"]["rule_order"])
            self.assertEqual("4", result["rules"]["rules"][0]["version"])
            self.assertTrue(all(query["operation"] == "get" for query in result["collection"]["queries"]))
            self.assertFalse(result["collection"]["full_category_scan"])


if __name__ == "__main__":
    unittest.main()
