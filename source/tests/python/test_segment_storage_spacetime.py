"""Deterministic tests for segmentation vectors, storage and spacetime."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError, checked_add, checked_mul  # noqa: E402
from superintelligence.segmentation import segment, text_offsets  # noqa: E402
from superintelligence.storage import RecordStore, merge_frequency_updates  # noqa: E402
from superintelligence import spacetime  # noqa: E402


def entry(key, frequency=10, **extra):
    """Build a comparable dictionary entry with complete metadata."""
    return {"key": key, "frequency": frequency, "language": "zh", "word_type": "word", "corpus_id": "test", **extra}


class SegmentVectors(unittest.TestCase):
    """Cover requested T01-T05, T08-T13, T19-T22 and T27-T30."""

    def assertCode(self, code, function, *args, **kwargs):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            function(*args, **kwargs)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    def test_t01_empty(self):
        result = segment({"text": ""})
        self.assertEqual([], result["tokens"])
        self.assertEqual([], result["sentences"])
        self.assertEqual(0, result["text_length"])

    def test_t02_punctuation_each_char(self):
        result = segment({"text": "？？！"})
        self.assertEqual(list("？？！"), [token["text"] for token in result["tokens"]])
        self.assertTrue(all(token["is_symbol"] for token in result["tokens"]))
        self.assertEqual([0, 1, 2], [token["start"] for token in result["tokens"]])

    def test_t03_basic_chinese(self):
        result = segment({"text": "小明吃苹果。", "dictionary": [entry("苹果")]})
        self.assertEqual("。", result["tokens"][-1]["text"])
        self.assertTrue(result["tokens"][-1]["is_symbol"])
        self.assertEqual("苹果", result["tokens"][-2]["text"])

    def test_t04_frequency_beats_longer(self):
        result = segment({"text": "苹果园", "dictionary": [entry("苹果", 120), entry("苹果园", 1)]})
        self.assertEqual(["苹果", "园"], [token["text"] for token in result["tokens"]])
        self.assertEqual("苹果", result["tokens"][0]["text"])

    def test_t05_stable_tiebreaks_and_input_order(self):
        forward = [entry("甲乙", 10, priority=2, rule_id="z"), entry("甲", 10, priority=2), entry("乙", 10)]
        result = segment({"text": "甲乙", "dictionary": forward})
        self.assertEqual("甲乙", result["tokens"][0]["text"])
        reordered = list(reversed(forward))
        result2 = segment({"text": "甲乙", "dictionary": reordered})
        self.assertEqual(result, result2)
        same_length = segment({"text": "甲", "dictionary": [entry("甲", 1, rule_id="b"), entry("甲", 1, rule_id="a")]})
        self.assertEqual("a", same_length["tokens"][0]["rule_refs"][0])

    def test_t06_path_score_required(self):
        self.assertCode("SPEC_REQUIRED", segment, {"text": "南京市长江大桥", "profile": {"ambiguity_mode": "path_score"}})

    def test_t07_backtrack_finds_complete_path(self):
        dictionary = [entry("ab", 100), entry("a", 1), entry("bc", 1)]
        result = segment({"text": "abc", "dictionary": dictionary, "profile": {"path_failure_policy": "strict"}, "return_options": {"trace": True}})
        self.assertEqual(["a", "bc"], [token["text"] for token in result["tokens"]])
        self.assertGreaterEqual(result["statistics"]["backtrack_count"], 1)
        self.assertTrue(any(event["decision"] == "backtrack" for event in result["trace"]))

    def test_t08_backtrack_exhausted(self):
        self.assertCode("BACKTRACK_EXHAUSTED", segment, {"text": "abc", "dictionary": [entry("ab", 1)], "profile": {"path_failure_policy": "strict"}})

    def test_t09_unknown_char(self):
        result = segment({"text": "甲"})
        token = result["tokens"][0]
        self.assertTrue(token["unknown"])
        self.assertIsNone(token["pos"])
        self.assertIn("UNKNOWN_CHARACTER", [warning["code"] for warning in result["warnings"]])

    def test_t10_unknown_run_stops_at_punctuation(self):
        result = segment({"text": "甲乙、丙丁", "profile": {"unknown_mode": "run"}})
        self.assertEqual(["甲乙", "、", "丙丁"], [token["text"] for token in result["tokens"]])

    def test_t11_new_word_candidates_pending_and_counted(self):
        result = segment({"text": "甲乙，甲乙", "profile": {"unknown_mode": "run"}})
        self.assertEqual(1, len(result["new_word_candidates"]))
        candidate = result["new_word_candidates"][0]
        self.assertEqual(2, candidate["count"])
        self.assertEqual("pending_review", candidate["status"])
        self.assertFalse(candidate["automatically_activated"])

    def test_t12_multiple_pos_not_silently_selected(self):
        result = segment({"text": "苹果", "dictionary": [entry("苹果", pos="名词", pos_candidates=["动词"])]})
        token = result["tokens"][0]
        self.assertIsNone(token["pos"])
        self.assertEqual(["名词", "动词"], token["pos_candidates"])
        self.assertEqual("ambiguous", token["pos_status"])

    def test_t13_missing_frequency_null_warns_zero(self):
        result = segment({"text": "苹果", "dictionary": [entry("苹果", None)]})
        token = result["tokens"][0]
        self.assertIsNone(token["frequency"])
        self.assertEqual(0, token["rank_frequency"])
        self.assertEqual("default_zero", token["frequency_source"])
        self.assertIn("FREQUENCY_MISSING_USE_DEFAULT", [warning["code"] for warning in result["warnings"]])

    def test_t14_missing_pos_hierarchy_warnings(self):
        result = segment({"text": "苹果", "dictionary": [entry("苹果", pos=None)], "return_options": {"hierarchy": True}})
        self.assertEqual("missing", result["tokens"][0]["hierarchy"]["status"])
        codes = {warning["code"] for warning in result["warnings"]}
        self.assertIn("POS_DATA_MISSING", codes)
        self.assertIn("HIERARCHY_PARTIAL", codes)

    def test_t19_exact_spans_unicode_newline_combining(self):
        text = "A汉😀\ne\u0301"
        result = segment({"text": text, "profile": {"unknown_mode": "run"}})
        offsets = text_offsets(text)
        cursor = 0
        for token in result["tokens"]:
            self.assertEqual(text[token["start"]:token["end"]], token["text"])
            self.assertEqual(offsets["offsets"][token["start"]], token["utf8_start"])
            self.assertEqual(offsets["offsets"][token["end"]], token["utf8_end"])
            self.assertEqual(cursor, token["start"])
            cursor = token["end"]
        self.assertEqual(len(text), cursor)

    def test_t20_order_symbols_no_semantic_links(self):
        result = segment({"text": "词一，词二/词三。", "dictionary": [entry("词一"), entry("词二"), entry("词三")]})
        self.assertEqual(list(range(len(result["tokens"]))), [token["index"] for token in result["tokens"]])
        for token in result["tokens"]:
            if token["text"] in {"，", "/", "。"}:
                self.assertTrue(token["is_symbol"])
        self.assertEqual([], result["links"])

    def test_t21_hierarchy_cycle_invalid_no_infinite_expansion(self):
        hierarchy = {"nodes": {"木": {"parent": "林"}, "林": {"parent": "木"}, "森": {"parent": "林"}}}
        result = segment({"text": "木林森", "dictionary": [entry("木"), entry("林"), entry("森")], "return_options": {"hierarchy": True}, "hierarchy": hierarchy})
        self.assertEqual(["invalid", "invalid", "invalid"], [token["hierarchy"]["status"] for token in result["tokens"]])

    def test_t22_repeat_is_identical(self):
        payload = {"text": "甲乙苹果，甲乙", "dictionary": [entry("苹果", 5), entry("甲乙", 8)], "profile": {"unknown_mode": "run"}, "return_options": {"trace": True, "hierarchy": True}}
        self.assertEqual(segment(payload), segment(payload))

    def test_t23_input_limit(self):
        self.assertCode("LIMIT_EXCEEDED", segment, {"text": "甲乙", "profile": {"max_text_chars": 1}})

    def test_t27_document_frequency_final_tokens_only(self):
        result = segment({"text": "苹果苹果", "dictionary": [entry("苹果", 3)]})
        self.assertEqual(2, result["statistics"]["document_frequency"]["苹果"])
        self.assertFalse(result["statistics"]["overlapping_substrings_counted"])
        self.assertFalse(result["statistics"]["document_frequency_affects_path"])

    def test_t28_add_and_mul_overflow_policies(self):
        maximum = 2**64 - 1
        with self.assertRaises(StableError) as caught:
            checked_add(maximum, 1, maximum=maximum)
        self.assertEqual("FREQUENCY_ADD_OVERFLOW", caught.exception.code)
        value, warnings = checked_add(maximum, 1, maximum=maximum, policy="saturate")
        self.assertEqual(maximum, value)
        self.assertEqual("FREQUENCY_SATURATED", warnings[0]["code"])
        with self.assertRaises(StableError) as caught:
            checked_mul(2**53 - 1, 2, maximum=2**53 - 1)
        self.assertEqual("FREQUENCY_RANK_OVERFLOW", caught.exception.code)
        value, warnings = checked_mul(2**53 - 1, 2, maximum=2**53 - 1, policy="saturate")
        self.assertEqual(2**53 - 1, value)
        self.assertEqual("FREQUENCY_RANK_SATURATED", warnings[0]["code"])

    def test_t29_inc_merge_distinguishes_last_and_accumulate(self):
        updates = [{"increment": 2}, {"increment": 3}]
        result = merge_frequency_updates(10, updates, mode="accumulate")
        self.assertEqual(15, result["frequency"])
        with self.assertRaises(StableError) as caught:
            merge_frequency_updates(2**64 - 1, [{"increment": 1}], mode="accumulate")
        self.assertEqual("FREQUENCY_ADD_OVERFLOW", caught.exception.code)
        self.assertEqual(99, merge_frequency_updates(1, [{"frequency": 5}, {"frequency": 99}], mode="last_value")["frequency"])

    def test_t30_huge_frequency_lossless_string(self):
        huge = 2**80 + 123
        result = segment({"text": "苹果", "dictionary": [entry("苹果", str(huge)), entry("苹果", 1)]})
        self.assertEqual(str(huge), result["tokens"][0]["rank_frequency"])
        self.assertEqual("苹果", result["tokens"][0]["text"])

    def test_t16_incompatible_snapshot_versions_rejected(self):
        payload = {
            "text": "苹果", "dictionary": [entry("苹果")],
            "knowledge_refs": {"dictionary_snapshot": "d1", "rules_snapshot": "r2", "compatibility": {"d1": ["r1"]}},
        }
        self.assertCode("KNOWLEDGE_VERSION_INCOMPATIBLE", segment, payload)

    def test_t26_cross_bucket_stable_degrade_and_error(self):
        zh = entry("甲乙", 100, language="zh", word_type="word", corpus_id="c1")
        en = entry("甲", 1, language="en", word_type="term", corpus_id="c2")
        result = segment({"text": "甲乙", "dictionary": [zh, en]})
        self.assertEqual("甲乙", result["tokens"][0]["text"])
        self.assertIn("FREQUENCY_BUCKET_DEGRADED", [warning["code"] for warning in result["warnings"]])
        self.assertCode("INCOMPARABLE_FREQUENCY", segment, {"text": "甲乙", "dictionary": [zh, en], "profile": {"cross_bucket_policy": "error"}})


class StorageTests(unittest.TestCase):
    """Verify retention, explicit reads, corrupt tails and memory newlines."""

    def setUp(self):
        """Create an isolated temporary store."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = self.temp.name
        self.store = RecordStore(self.root)

    def tearDown(self):
        """Remove temporary files."""
        self.temp.cleanup()

    def test_default_explicit_and_statuses(self):
        first = self.store.append("knowledge", {"key": "k", "frequency": 1}, status="valid", source="s1")
        pending = self.store.append("knowledge", {"key": "k", "frequency": 2}, status="pending_validation")
        quarantined = self.store.append("knowledge", {"key": "k", "frequency": 3}, status="quarantined")
        default = self.store.query("knowledge", logical_key="k")
        self.assertEqual(first["record_id"], default["records"][0]["record_id"])
        explicit = self.store.get("knowledge", pending["record_id"], pending["record_version"])
        self.assertEqual(2, explicit["record"]["payload"]["frequency"] if "payload" in explicit["record"] else explicit["record"]["frequency"])
        self.assertEqual(first["record_id"], self.store.query("knowledge", logical_key="k")["records"][0]["record_id"])
        self.store.get("knowledge", quarantined["record_id"])
        self.store.append("knowledge", {"key": "k", "frequency": 4}, status="active")
        self.assertEqual(4, self.store.query("knowledge", logical_key="k")["records"][0]["record"]["frequency"])
        all_records = self.store.query("knowledge", view="all", limit=0)
        self.assertEqual(4, len(all_records["records"]))

    def test_bad_tail_retained_and_index_rebuildable(self):
        good = self.store.append("knowledge", {"key": "stable", "frequency": 7}, status="valid")
        _, inc = self.store.category_paths("knowledge")
        with inc.open("ab") as handle:
            handle.write(b'{"key":"broken","frequency":')
        before = self.store.query("knowledge", include_corrupt=True)
        self.assertEqual(1, before["corrupt_count"])
        self.assertTrue(before["corrupt_records"][0]["raw_sha256"])
        after = self.store.append("knowledge", {"key": "stable", "frequency": 8}, status="valid")
        self.assertGreater(after["offset"], 0)
        defaults = self.store.query("knowledge")
        self.assertEqual(8, defaults["records"][0]["record"]["frequency"])
        rebuilt = self.store.rebuild_index("knowledge")
        self.assertEqual(3, rebuilt["indexes"]["knowledge"]["record_count"])
        index_path = Path(self.root) / "knowledge.index.json"
        self.assertTrue(index_path.exists())
        index_path.unlink()
        self.assertEqual(8, self.store.query("knowledge")["records"][0]["record"]["frequency"])
        self.assertEqual(good["logical_key"], "stable")

    def test_memory_append_get_by_seq_and_id(self):
        envelope = {"schema_version": "1.0.0", "kind": "test.result", "id": "mem-1", "payload": {"text": "原样\n保留", "nested": [1, {"a": True}]}, "extensions": {}}
        ref = self.store.append_memory(envelope)["memory_ref"]
        self.assertIn("offset", ref)
        by_seq = self.store.get_memory(seq=ref["received_seq"])
        by_id = self.store.get_memory(memory_id="mem-1")
        self.assertEqual(envelope, by_seq["envelope"])
        self.assertEqual(envelope, by_id["envelope"])
        _, memory_path = self.store.category_paths("memory")
        self.assertTrue(memory_path.read_bytes().endswith(b"\n"))

    def test_storage_dictionary_batch_and_explicit_nondefault(self):
        self.store.append("knowledge", {"key": "苹果", "frequency": 9, "language": "zh", "word_type": "word", "corpus_id": "c"}, status="active")
        pending = self.store.append("knowledge", {"key": "苹果", "frequency": 99, "language": "zh", "word_type": "word", "corpus_id": "c"}, status="pending_validation")
        default = segment({"text": "苹果", "storage": {"root": self.root}})
        self.assertEqual(9, default["tokens"][0]["dictionary_frequency"])
        explicit = segment({"text": "苹果", "storage": {"root": self.root}, "dictionary_refs": [{"record_id": pending["record_id"], "version": pending["record_version"]}]})
        self.assertEqual(99, explicit["tokens"][0]["dictionary_frequency"])
        self.assertEqual(pending["record_id"], explicit["tokens"][0]["record_id"])
        self.assertIn("EXPLICIT_NONDEFAULT_RECORD_USED", [warning["code"] for warning in explicit["warnings"]])
        self.assertEqual(9, segment({"text": "苹果", "storage": {"root": self.root}})["tokens"][0]["dictionary_frequency"])
        missing = self.store.get_many("knowledge", ["不存在", "苹果"])
        self.assertIsNone(missing["不存在"])
        self.assertIsNotNone(missing["苹果"])

    def test_submission_log_excludes_payload_and_secrets(self):
        self.store.append_submission({"accepted": True, "task_id": "t1", "message_id": "m1", "payload": {"secret": "do-not-store"}, "api_key": "sk-hidden"})
        raw = (Path(self.root) / "submissions.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("do-not-store", raw)
        self.assertNotIn("sk-hidden", raw)
        self.assertIn("t1", raw)


class SpacetimeTests(unittest.TestCase):
    """Test stable dimension errors and single-target cross-dimension behavior."""

    def assertCode(self, code, function, payload, *args):
        """Assert a stable spacetime error code."""
        with self.assertRaises(StableError) as caught:
            function(payload, *args)
        self.assertEqual(code, caught.exception.code)

    def test_six_fixed_order(self):
        result = spacetime.six_validate({"unit": {"time_base": 1}})
        self.assertEqual(6, result["element_count"])
        self.assertEqual(("time_base", "time_coefficient", "time_range", "space_base", "space_coefficient", "space_range"), tuple(result["fixed_elements"]))
        self.assertEqual(5, len(result["units"][0]["missing_slots"]))

    def test_independent_dimensions_and_missing(self):
        payload = {"a": {"time": {"dimension": 1}, "space": {"dimension": 2}}, "b": {"time": {"dimension": 1}, "space": {"dimension": 2}}}
        result = spacetime.guard(payload)
        self.assertTrue(result["allowed"])
        self.assertCode("DIMENSION_MISSING", spacetime.guard, {"a": {"time": {}, "space": {"dimension": 1}}, "b": {"time": {"dimension": 1}, "space": {"dimension": 1}}})
        self.assertCode("SHAPE_INCOMPATIBLE", spacetime.guard, {"a": {"time": {"dimension": 1, "shape": [1]}, "space": {"dimension": 1}}, "b": {"time": {"dimension": 1, "shape": [2]}, "space": {"dimension": 1}}})
        self.assertCode("VALUE_TYPE_MISMATCH", spacetime.guard, {"a": {"time": {"dimension": 1, "value_type": "int"}, "space": {"dimension": 1}}, "b": {"time": {"dimension": 1, "value_type": "string"}, "space": {"dimension": 1}}})

    def test_cross_dimension_only_one_target(self):
        payload = {
            "a": {"time": {"dimension": 1, "value_type": "int", "unit": "s", "values": 5}, "space": {"dimension": 1}},
            "b": {"time": {"dimension": 2, "shape": [2, 2], "value_type": "int", "unit": "s", "values": [[0, 0], [0, 0]]}, "space": {"dimension": 1}},
            "cross_dimension_mapping": {"side": "time", "target_path": "/values/0/1", "op": "add"},
        }
        self.assertCode("CROSS_DIMENSION_TARGET_REQUIRED", spacetime.guard, {**payload, "cross_dimension_mapping": None})
        result = spacetime.guard(payload, apply_mapping=True)
        self.assertEqual(2, result["result_dimension"])
        self.assertFalse(result["broadcast"])
        self.assertEqual("/values/0/1", result["target_path"])
        self.assertEqual([[0, 5], [0, 0]], result["result"]["time"]["values"])
        self.assertEqual(["/values/0/1"], result["modified_targets"])
        flat_payload = {
            **payload,
            "b": {"time": {"dimension": 1, "shape": [2], "value_type": "int", "unit": "s", "values": [0, 0]}, "space": {"dimension": 1}},
            "cross_dimension_mapping": {"side": "time", "target_path": [1], "op": "add"},
        }
        ordinal_result = spacetime.guard(flat_payload, apply_mapping=True)
        self.assertEqual([0, 5], ordinal_result["result"]["time"]["values"])

    def test_move_and_exact_add_bounds(self):
        moved = spacetime.move({"direction": "右", "coordinates": [2, 3], "steps": 4})
        self.assertEqual([6, 3], moved["new_coordinates"])
        self.assertCode("DIMENSION_MISMATCH", spacetime.move, {"direction": "+Z", "coordinates": [0, 0]})
        added = spacetime.add_subtract({"side": "time", "a": {"time": {"dimension": 1, "values": 2}}, "b": {"time": {"dimension": 1, "values": 3}}}, "add")
        self.assertEqual(5, added["result_component"])
        self.assertCode("SPACETIME_OVERFLOW", spacetime.add_subtract, {"side": "time", "max_value": 4, "a": {"time": {"dimension": 1, "values": 2}}, "b": {"time": {"dimension": 1, "values": 3}}}, "add")

    def test_undefined_hyperoperation_spec_required(self):
        self.assertCode("SPEC_REQUIRED", spacetime.add_subtract, {"op": "↑↑", "a": {}, "b": {}}, "↑↑")

    def test_1d_intersect_penetrate_merge_and_replay(self):
        a = {"time": {"dimension": 1, "interval": [0, 3], "values": [1, 1, 1]}}
        b = {"time": {"dimension": 1, "cells": [2, 3, 4]}}
        self.assertEqual([2], spacetime.intersect({"side": "time", "a": a, "b": b})["coordinates"])
        penetration = spacetime.penetrate({"layers": [{"dimension": 1, "cells": []}, {"dimension": 1, "cells": [7]}]})
        self.assertEqual("stop_on_hit", penetration["stopped_reason"])
        merged = spacetime.merge({"side": "time", "conflict_policy": "coexist", "a": {"time": {"dimension": 1, "cells": [0, 1, {"coordinate": 2, "value": "A"}]}}, "b": b})
        self.assertGreaterEqual(merged["conflict_count"], 1)
        with tempfile.TemporaryDirectory() as root:
            payload = {"side": "time", "a": a, "b": b, "state_root": root, "trajectory_id": "tr1"}
            result = spacetime.execute_operation("intersect", payload)
            self.assertIn("trajectory_event", result)
            replay = spacetime.TrajectoryStore(root).replay("tr1")
            self.assertEqual(1, replay["count"])
            checkpoint = spacetime.TrajectoryStore(root).save_checkpoint("cp1", "tr1", None, {"coordinates": result["coordinates"]})
            restored = spacetime.TrajectoryStore(root).restore_checkpoint("cp1")
            self.assertEqual(checkpoint["state"], restored["state"])


if __name__ == "__main__":
    unittest.main()
