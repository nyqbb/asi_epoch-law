"""Focused P0 regression vectors for segmentation boundaries and rules."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.segmentation import segment  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402


def entry(key: str, frequency: int = 5, **extra):
    """Build a fully comparable active dictionary entry."""
    return {
        "key": key,
        "frequency": frequency,
        "language": "zh",
        "word_type": "common",
        "corpus_id": "p0-test",
        **extra,
    }


def rule(rule_id: str, conditions, actions, *, layer: int = 1, priority: int = 100, **extra):
    """Build one enabled declarative rule."""
    return {
        "rule_id": rule_id,
        "layer": layer,
        "priority": priority,
        "enabled": True,
        "conditions": conditions,
        "actions": actions,
        **extra,
    }


def ruleset(*rules, layer: int = 1):
    """Wrap rules in the supported first-three-layer document."""
    return {"layers": [{"layer": layer, "enabled": True, "rules": list(rules)}]}


class SegmentationP0Tests(unittest.TestCase):
    """Cover boundary, unknown, new-word, snapshot and rule requirements."""

    def assert_code(self, code: str, payload):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            segment(payload)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    def test_dictionary_cannot_cross_symbol_and_positive_match_still_works(self):
        crossed = segment({
            "text": "甲，乙",
            "dictionary": [entry("甲乙", 100)],
            "profile": {"path_failure_policy": "unknown_fallback"},
        })
        self.assertEqual(["甲", "，", "乙"], [token["text"] for token in crossed["tokens"]])
        self.assertNotIn("dictionary", [token["origin"] for token in crossed["tokens"]])
        self.assert_code("BACKTRACK_EXHAUSTED", {
            "text": "甲，乙",
            "dictionary": [entry("甲乙", 100)],
            "profile": {"path_failure_policy": "strict"},
        })
        positive = segment({"text": "甲乙", "dictionary": [entry("甲乙", 100)]})
        self.assertEqual("dictionary", positive["tokens"][0]["origin"])

    def test_explicit_forced_boundary_rejects_crossing_dictionary_word(self):
        payload = {"text": "甲乙", "dictionary": [entry("甲乙", 100)], "forced_boundaries": [1]}
        result = segment(payload)
        self.assertEqual(["甲", "乙"], [token["text"] for token in result["tokens"]])
        self.assert_code("BACKTRACK_EXHAUSTED", {**payload, "profile": {"path_failure_policy": "strict"}})
        self.assert_code("NUMBER_OUT_OF_RANGE", {**payload, "forced_boundaries": [9]})

    def test_custom_symbol_is_forced_boundary(self):
        result = segment({
            "text": "甲a乙",
            "symbols": ["a"],
            "dictionary": [entry("甲a乙", 100), entry("甲", 10), entry("乙", 10)],
        })
        self.assertEqual(["甲", "a", "乙"], [token["text"] for token in result["tokens"]])
        self.assertTrue(result["tokens"][1]["is_symbol"])
        self.assertEqual("标点", result["tokens"][1]["pos"])

    def test_unknown_run_stops_at_known_word_and_sentence_boundary(self):
        result = segment({
            "text": "甲乙苹果丙丁。戊己",
            "dictionary": [entry("苹果", 20)],
            "profile": {"unknown_mode": "run"},
        })
        self.assertEqual(
            ["甲乙", "苹果", "丙丁", "。", "戊己"],
            [token["text"] for token in result["tokens"]],
        )
        self.assertEqual(
            ["unknown_run", "dictionary", "unknown_run", "symbol", "unknown_run"],
            [token["origin"] for token in result["tokens"]],
        )

    def test_unknown_run_stops_at_whitespace_and_control(self):
        result = segment({
            "text": "甲乙 丙丁\n戊己\x00庚辛",
            "profile": {"unknown_mode": "run"},
        })
        self.assertEqual(
            ["甲乙", " ", "丙丁", "\n", "戊己", "\x00", "庚辛"],
            [token["text"] for token in result["tokens"]],
        )
        by_text = {token["text"]: token for token in result["tokens"]}
        self.assertEqual("whitespace", by_text[" "]["char_category"])
        self.assertEqual("whitespace", by_text["\n"]["char_category"])
        self.assertEqual("control", by_text["\x00"]["char_category"])
        self.assertTrue(by_text[" "]["cut"])
        self.assertTrue(by_text["\x00"]["cut"])

    def test_unknown_origins_and_symbol_metadata(self):
        single = segment({"text": "甲"})["tokens"][0]
        self.assertEqual("single_char", single["origin"])
        self.assertTrue(single["unknown"])
        self.assertIsNone(single["pos"])
        run = segment({"text": "甲乙", "profile": {"unknown_mode": "run"}})["tokens"][0]
        self.assertEqual("unknown_run", run["origin"])
        self.assertTrue(run["unknown"])
        symbol = segment({"text": "？"})["tokens"][0]
        self.assertEqual("symbol", symbol["origin"])
        self.assertEqual("标点", symbol["pos"])
        self.assertTrue(symbol["cut"])
        self.assertTrue(symbol["is_symbol"])

    def test_new_word_id_positions_filtering_and_repeatability(self):
        payload = {"text": "甲乙 甲乙 丙！丁", "profile": {"unknown_mode": "run"}}
        first = segment(payload)
        second = segment(payload)
        self.assertEqual(first, second)
        self.assertEqual(1, len(first["new_word_candidates"]))
        group = next(item for item in first["new_word_candidates"] if item["text"] == "甲乙")
        self.assertTrue(group["candidate_id"].startswith("nw-"))
        self.assertEqual(group["candidate_id"], group["new_word_id"])
        self.assertEqual(2, group["count"])
        self.assertEqual(0, group["first_start"])
        self.assertEqual(2, group["first_end"])
        self.assertEqual(3, group["last_start"])
        self.assertEqual(5, group["last_end"])
        self.assertEqual([(0, 2), (3, 5)], [(item["start"], item["end"]) for item in group["occurrences"]])
        self.assertEqual("pending_review", group["status"])
        self.assertFalse(group["automatically_activated"])
        self.assertEqual("append.candidate", group["effect"])
        self.assertEqual(group["candidate_id"], group["effects"][0]["candidate_id"])
        self.assertEqual(group["candidate_id"], segment({"text": "甲乙", "profile": {"unknown_mode": "run"}})["new_word_candidates"][0]["candidate_id"])
        self.assertNotIn("丙", {item["text"] for item in first["new_word_candidates"]})
        self.assertNotIn("丁", {item["text"] for item in first["new_word_candidates"]})
        self.assertEqual([], segment({"text": "甲 ！", "profile": {"unknown_mode": "run"}})["new_word_candidates"])
        default_char = segment({"text": "甲乙"})
        self.assertEqual(["single_char", "single_char"], [token["origin"] for token in default_char["tokens"]])
        self.assertEqual(["甲乙"], [item["text"] for item in default_char["new_word_candidates"]])

    def test_unknown_fallback_preserves_unmatched_suffix(self):
        result = segment({"text": "abc", "dictionary": [entry("ab", 100)], "profile": {"path_failure_policy": "unknown_fallback"}})
        self.assertEqual(["ab", "c"], [token["text"] for token in result["tokens"]])
        self.assertEqual("dictionary", result["tokens"][0]["origin"])
        self.assertTrue(result["tokens"][1]["unknown"])
        self.assertEqual("single_char", result["tokens"][1]["origin"])
        self.assert_code("BACKTRACK_EXHAUSTED", {"text": "abc", "dictionary": [entry("ab", 100)], "profile": {"path_failure_policy": "strict"}})

    def test_inline_nondefault_records_excluded_until_explicit_opt_in(self):
        for status in ("pending_validation", "quarantined"):
            with self.subTest(status=status):
                pending = entry("苹果", 99, status=status)
                excluded = segment({"text": "苹果", "dictionary": [pending]})
                self.assertNotEqual("dictionary", excluded["tokens"][0]["origin"])
                self.assertIn("NONDEFAULT_RECORD_EXCLUDED", [item["code"] for item in excluded["warnings"]])
                allowed = segment({"text": "苹果", "dictionary": [pending], "allow_nondefault_records": True})
                self.assertEqual("dictionary", allowed["tokens"][0]["origin"])
                self.assertEqual(99, allowed["tokens"][0]["dictionary_frequency"])
                self.assertIn("EXPLICIT_NONDEFAULT_RECORD_USED", [item["code"] for item in allowed["warnings"]])

    def test_storage_all_does_not_activate_pending_and_explicit_ref_warns(self):
        with tempfile.TemporaryDirectory() as root:
            store = RecordStore(root)
            store.append("knowledge", entry("苹果", 9), status="active", source="test")
            pending = store.append("knowledge", entry("香蕉", 99), status="quarantined", source="test")
            payload = {"text": "苹果香蕉", "storage": {"root": root}, "profile": {"unknown_mode": "run"}}
            normal = segment(payload)
            self.assertEqual(["苹果", "香蕉"], [token["text"] for token in normal["tokens"]])
            self.assertEqual(9, normal["tokens"][0]["dictionary_frequency"])
            self.assertEqual("unknown_run", normal["tokens"][1]["origin"])

            all_view = segment({**payload, "storage": {"root": root, "view": "all"}})
            self.assertEqual("unknown_run", all_view["tokens"][1]["origin"])
            self.assertIn("NONDEFAULT_RECORD_VIEW_RESTRICTED", [item["code"] for item in all_view["warnings"]])

            explicit = segment({
                "text": "香蕉",
                "storage": {"root": root},
                "dictionary_refs": [{"record_id": pending["record_id"], "version": pending["record_version"]}],
            })
            self.assertEqual(99, explicit["tokens"][0]["dictionary_frequency"])
            self.assertEqual("quarantined", explicit["tokens"][0]["validation_status"])
            self.assertIn("EXPLICIT_NONDEFAULT_RECORD_USED", [item["code"] for item in explicit["warnings"]])

            bulk_allowed = segment({
                **payload,
                "storage": {"root": root, "view": "all", "allow_nondefault_records": True},
            })
            self.assertEqual(99, next(token for token in bulk_allowed["tokens"] if token["text"] == "香蕉")["dictionary_frequency"])
            self.assertIn("EXPLICIT_NONDEFAULT_RECORD_USED", [item["code"] for item in bulk_allowed["warnings"]])

    def test_instruction_and_five_element_rules_work_without_dictionary_in_strict_mode(self):
        instruction = ruleset(rule("layer1.instruction", [{"op": "text_in", "values": ["执行"]}], [{"op": "add_candidate", "length": 2, "word_type": "instruction", "pos": "动词"}]))
        result = segment({"text": "执行", "mode": "strict", "rules": instruction})
        token = result["tokens"][0]
        self.assertEqual("rule", token["origin"])
        self.assertEqual("instruction", token["word_type"])
        self.assertEqual(["layer1.instruction"], token["rule_refs"])
        self.assertEqual("动词", token["pos"])
        self.assertEqual("layer1.instruction", result["rule_hits"][0]["rule_id"])
        self.assertEqual(0, result["rule_hits"][0]["start"])

        five = ruleset(rule("layer2.wood", [{"op": "char_in", "chars": ["木"]}], [{"op": "add_candidate", "length": 1, "word_type": "five_element"}], layer=2), layer=2)
        wood = segment({"text": "木", "mode": "strict", "rules": five})
        self.assertEqual("rule", wood["tokens"][0]["origin"])
        self.assertEqual("five_element", wood["tokens"][0]["word_type"])

    def test_at_start_at_end_and_match_range_execute(self):
        conditions = ruleset(
            rule("start", [{"op": "at_start"}], [{"op": "add_candidate", "length": 1}]),
            rule("end", [{"op": "at_end"}], [{"op": "add_candidate", "length": 1}]),
            rule("range", [{"op": "match_range", "range": [1, 2]}], [{"op": "add_candidate", "length": 1}]),
        )
        result = segment({"text": "甲乙", "rules": conditions})
        self.assertEqual([0, 1, 1], [hit["start"] for hit in result["rule_hits"]])
        self.assertEqual(["start", "end", "range"], [hit["rule_id"] for hit in result["rule_hits"]])
        self.assert_code("RULE_SET_INVALID", {"text": "甲乙", "rules": ruleset(rule("bad", [{"op": "match_range", "range": [0, 99]}], [{"op": "add_candidate", "length": 1}]))})
        self.assert_code("RULE_SET_INVALID", {"text": "甲乙", "rules": ruleset(rule("bad", [{"op": "match_range", "start": 2, "end": 1}], [{"op": "add_candidate", "length": 1}]))})

    def test_stop_on_match_prevents_later_rule_hits(self):
        stopped = ruleset(
            rule("high", [{"op": "char_in", "chars": ["木"]}], [{"op": "mark", "mark": "confirmed"}], stop_on_match=True),
            rule("low", [{"op": "char_in", "chars": ["木"]}], [{"op": "add_candidate", "length": 1}], layer=2),
        )
        result = segment({"text": "木", "rules": stopped})
        self.assertEqual(["high"], [hit["rule_id"] for hit in result["rule_hits"]])
        self.assertTrue(result["rule_hits"][0]["stop_on_match"])
        self.assertIn("confirmed", result["tokens"][0]["marks"])

        continued = segment({"text": "木", "rules": ruleset(
            rule("high", [{"op": "char_in", "chars": ["木"]}], [{"op": "mark", "mark": "first"}]),
            rule("low", [{"op": "char_in", "chars": ["木"]}], [{"op": "mark", "mark": "second"}], layer=2),
        )})
        self.assertEqual({"high", "low"}, {hit["rule_id"] for hit in continued["rule_hits"]})

    def test_unknown_operator_action_and_layer_rejected(self):
        self.assert_code("RULE_SET_INVALID", {"text": "甲", "rules": ruleset(rule("bad", [{"op": "eval", "code": "x"}], [{"op": "mark", "mark": "x"}]))})
        self.assert_code("RULE_SET_INVALID", {"text": "甲", "rules": ruleset(rule("bad", [], [{"op": "shell", "command": "echo"}]))})
        with self.assertRaises(StableError) as caught:
            segment({"text": "甲", "rules": {"layers": [{"layer": 4, "rules": []}]}})
        self.assertEqual("SPEC_REQUIRED", caught.exception.code)

    def test_rule_candidate_and_boundary_out_of_bounds_rejected(self):
        self.assert_code("RULE_CANDIDATE_OUT_OF_BOUNDS", {"text": "甲", "rules": ruleset(rule("bad", [], [{"op": "add_candidate", "length": 2}]))})
        self.assert_code("RULE_CANDIDATE_OUT_OF_BOUNDS", {"text": "甲，", "rules": ruleset(rule("bad", [{"op": "at_start"}], [{"op": "add_candidate", "length": 2}]))})
        self.assert_code("RULE_BOUNDARY_OUT_OF_BOUNDS", {"text": "甲", "rules": ruleset(rule("bad", [], [{"op": "boundary", "length": 2}]))})

    def test_cut_and_mark_actions_affect_real_path(self):
        cut_rules = ruleset(rule("cut", [{"op": "char_in", "chars": ["甲"]}], [{"op": "cut"}]))
        cut_result = segment({"text": "甲乙", "dictionary": [entry("甲乙", 100)], "rules": cut_rules})
        self.assertEqual(["甲", "乙"], [token["text"] for token in cut_result["tokens"]])
        self.assertNotEqual("dictionary", cut_result["tokens"][0]["origin"])

        mark_rules = ruleset(rule("mark", [{"op": "at_start"}], [{"op": "mark", "mark": "directive"}]))
        mark_result = segment({"text": "甲", "dictionary": [entry("甲")], "rules": mark_rules})
        self.assertEqual("dictionary", mark_result["tokens"][0]["origin"])
        self.assertEqual(["directive"], mark_result["tokens"][0]["marks"])

    def test_rule_match_budget_is_bounded_and_repeatable(self):
        rules = ruleset(rule("all", [], [{"op": "mark", "mark": "hit"}]))
        payload = {"text": "甲乙", "rules": rules, "profile": {"max_rule_matches": 1}}
        self.assert_code("LIMIT_EXCEEDED", payload)
        repeated = {"text": "木", "rules": ruleset(rule("wood", [{"op": "char_in", "chars": ["木"]}], [{"op": "add_candidate", "length": 1}]))}
        self.assertEqual(segment(repeated), segment(repeated))


if __name__ == "__main__":
    unittest.main()
