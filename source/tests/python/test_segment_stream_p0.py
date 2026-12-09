"""P0 streaming segmentation vectors and whole-text differential checks.

The annotations below are fixture-local and derive only from the explicit
TEST_DICTIONARY.  They are not claims about a production Chinese dictionary.
"""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.cli import handle_request, main  # noqa: E402
from superintelligence.contracts import StableError, codepoint_offsets  # noqa: E402
from superintelligence.segmentation import segment, segment_stream  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402


def entry(key: str, frequency: int = 50, **extra):
    """Build a fully comparable fixture dictionary record."""
    return {
        "key": key,
        "frequency": frequency,
        "language": "zh",
        "word_type": "test",
        "corpus_id": "segment-stream-p0",
        **extra,
    }


TEST_DICTIONARY = [
    entry("小明", 100, pos="代词"),
    entry("吃", 80, pos="动词"),
    entry("苹果", 90, pos="名词"),
    entry("南京市", 100, pos="名词"),
    entry("长江大桥", 100, pos="名词"),
    entry("南京", 60, pos="名词"),
    entry("市长", 60, pos="名词"),
    entry("江大桥", 1),
    entry("结婚", 100, pos="动词"),
    entry("的", 100, pos="助词"),
    entry("和", 100, pos="连词"),
    entry("尚未", 100, pos="副词"),
    entry("未婚", 40, pos="形容词"),
    entry("中英", 30),
    entry("abc", 70),
    entry("ABC", 70),
    entry("123", 70),
    entry("个", 50, pos="量词"),
    entry("月", 50, pos="名词"),
    entry("已知词", 100),
    entry("跨块词", 100),
    entry("甲乙", 100),
]

CORE_FIELDS = (
    "index", "token_id", "text", "start", "end", "length",
    "utf8_start", "utf8_end", "is_symbol", "unknown", "origin",
    "rule_refs", "cut", "char_category", "frequency",
    "dictionary_frequency", "rank_frequency", "frequency_source",
    "frequency_status", "language", "word_type", "corpus_id",
    "record_id", "record_version", "validation_status",
    "pos", "pos_candidates", "pos_status", "marks",
)


def core(token):
    """Select the fields that must match whole-text segmentation."""
    return {key: token[key] for key in CORE_FIELDS if key in token}


def tokens_of(result):
    """Return compact token annotations for failure messages."""
    return [token["text"] for token in result["tokens"]]


def payload_for(text: str, *, unknown_mode: str = "run", **overrides):
    """Build a deterministic request without production knowledge assumptions."""
    payload = {
        "text": text,
        "dictionary": list(TEST_DICTIONARY),
        "profile": {"unknown_mode": unknown_mode},
        "return_options": {"new_words": False, "trace": False, "statistics": True},
    }
    payload.update(overrides)
    return payload


class AnnotatedCorpusTests(unittest.TestCase):
    """Eight required corpus groups with hand-declared expected units."""

    CASES = [
        {
            "id": "SEG-STREAM-01-xiaoming",
            "text": "小明吃苹果。",
            "expected": ["小明", "吃", "苹果", "。"],
            "origins": ["dictionary", "dictionary", "dictionary", "symbol"],
        },
        {
            "id": "SEG-STREAM-02-nanjing",
            "text": "南京市长江大桥",
            "expected": ["南京市", "长江大桥"],
            "origins": ["dictionary", "dictionary"],
        },
        {
            "id": "SEG-STREAM-03-marriage",
            "text": "结婚的和尚未结婚的",
            "expected": ["结婚", "的", "和", "尚未", "结婚", "的"],
            "origins": ["dictionary"] * 6,
        },
        {
            "id": "SEG-STREAM-04-mixed-whitespace",
            "text": "abc 123 个\n中英",
            "expected": ["abc", " ", "123", " ", "个", "\n", "中英"],
            "origins": ["dictionary", "single_char", "dictionary", "single_char", "dictionary", "single_char", "dictionary"],
        },
        {
            "id": "SEG-STREAM-05-punctuation",
            "text": "？！……“引号”",
            "expected": ["？", "！", "…", "…", "“", "引号", "”"],
            "origins": ["symbol", "symbol", "symbol", "symbol", "symbol", "unknown_run", "symbol"],
        },
        {
            "id": "SEG-STREAM-06-oov-empty-single",
            "text": "未登录部件",
            "expected": ["未登录部件"],
            "origins": ["unknown_run"],
            "extra_cases": [("", []), ("甲", ["甲"])],
        },
        {
            "id": "SEG-STREAM-07-emoji-combining",
            "text": "😀e\u0301A",
            "expected": ["😀", "e\u0301A"],
            "origins": ["single_char", "unknown_run"],
        },
        {
            "id": "SEG-STREAM-08-cross-sentence",
            "text": "已知词。未知句！跨块词",
            "expected": ["已知词", "。", "未知句", "！", "跨块词"],
            "origins": ["dictionary", "symbol", "unknown_run", "symbol", "dictionary"],
        },
    ]

    def test_required_annotated_cases_and_offsets(self):
        """Check expected units/origins plus global code-point/UTF-8 spans."""
        for case in self.CASES:
            with self.subTest(case=case["id"]):
                text = case["text"]
                payload = payload_for(text)
                whole = segment(payload)
                self.assertEqual(case["expected"], tokens_of(whole))
                self.assertEqual(case["origins"], [token["origin"] for token in whole["tokens"]])
                streamed = segment_stream(payload, list(text))
                self.assertEqual(case["expected"], tokens_of(streamed))
                self.assertEqual(case["origins"], [token["origin"] for token in streamed["tokens"]])
                self.assertEqual([core(token) for token in whole["tokens"]], [core(token) for token in streamed["tokens"]])
                table = codepoint_offsets(text)
                cursor = 0
                for index, token in enumerate(streamed["tokens"]):
                    self.assertEqual(index, token["index"])
                    self.assertEqual(cursor, token["start"])
                    self.assertEqual(token["end"], token["start"] + token["length"])
                    self.assertEqual(text[token["start"]:token["end"]], token["text"])
                    self.assertEqual(table[token["start"]], token["utf8_start"])
                    self.assertEqual(table[token["end"]], token["utf8_end"])
                    cursor = token["end"]
                self.assertEqual(len(text), cursor)
                self.assertEqual(table[-1], streamed["utf8_length"])
                self.assertEqual(len(text), streamed["text_length"])
                self.assertIsNone(streamed["text"])
                self.assertTrue(streamed["text_omitted"])
                self.assertEqual([], streamed["links"])
                self.assertEqual([], streamed["sentences"])

    def test_empty_and_single_character_boundaries(self):
        """Empty input emits no token; a lone unknown char is preserved."""
        empty = segment_stream(payload_for(""), [])
        self.assertEqual([], empty["tokens"])
        self.assertEqual(0, empty["text_length"])
        self.assertEqual(0, empty["utf8_length"])
        single = segment_stream(payload_for("甲"), ["甲"])
        self.assertEqual(["甲"], tokens_of(single))
        self.assertEqual("single_char", single["tokens"][0]["origin"])
        self.assertEqual(0, single["tokens"][0]["start"])
        self.assertEqual(3, single["tokens"][0]["utf8_end"])


class StreamMechanicsTests(unittest.TestCase):
    """Chunk invariance, iterator consumption, errors and trace statistics."""

    def assert_same_core(self, text: str, chunks, *, unknown_mode="run", dictionary=None, profile=None):
        """Compare streamed tokens with whole-text tokens under one config."""
        profile_value = {"unknown_mode": unknown_mode, **(profile or {})}
        payload = payload_for(text, unknown_mode=unknown_mode, dictionary=dictionary or TEST_DICTIONARY, profile=profile_value)
        whole = segment(payload)
        streamed = segment_stream(payload, chunks)
        self.assertEqual([core(token) for token in whole["tokens"]], [core(token) for token in streamed["tokens"]])
        self.assertEqual(whole["warnings"], streamed["warnings"])
        self.assertEqual(whole["new_word_candidates"], streamed["new_word_candidates"])
        return whole, streamed

    def test_every_two_chunk_split_including_unicode_middle(self):
        """Every split, including between surrogate code points' Python chars, is stable."""
        texts = [
            "小明吃苹果。南京市长江大桥",
            "结婚的和尚未结婚的",
            "abc 123\n中英，未知词！",
            "😀e\u0301A𠀀",
            "已知词未知跨块词",
        ]
        for text in texts:
            whole = None
            for cut in range(len(text) + 1):
                with self.subTest(text=text, cut=cut):
                    payload = payload_for(text)
                    if whole is None:
                        whole = segment(payload)
                    streamed = segment_stream(payload, [text[:cut], text[cut:]])
                    self.assertEqual([core(token) for token in whole["tokens"]], [core(token) for token in streamed["tokens"]])

    def test_one_byte_like_codepoint_chunks_and_empty_chunks(self):
        """One-code-point chunks and interleaved empty blocks do not duplicate input."""
        text = "😀甲e\u0301跨块词。abc"
        chunks = []
        for char in text:
            chunks.extend(["", char])
        chunks.append("")
        whole, streamed = self.assert_same_core(text, chunks)
        self.assertEqual(2 * len(text) + 1, streamed["stream"]["chunk_count"])
        self.assertEqual(len(text), streamed["stream"]["nonempty_chunk_count"])
        self.assertEqual(len(text) + 1, streamed["stream"]["empty_chunk_count"])
        self.assertEqual(len(text), streamed["statistics"]["scanned_chars"])
        self.assertEqual(whole["utf8_length"], streamed["statistics"]["scanned_utf8"])

    def test_huge_block_and_long_unknown_run_are_bounded_after_flush(self):
        """A huge single block works; many small blocks do not retain the whole run."""
        long_text = "未" * 2000
        whole, streamed = self.assert_same_core(
            long_text, [long_text],
            profile={"max_text_chars": 5000, "max_pending_chars": 64},
        )
        self.assertEqual(1, len(streamed["tokens"]))
        self.assertEqual("unknown_run", streamed["tokens"][0]["origin"])
        self.assertGreater(streamed["stream"]["pending_peak_chars"], 1900)

        chunks = ["未"] * 2000
        _, streamed = self.assert_same_core(
            long_text, chunks,
            profile={"max_text_chars": 5000, "max_pending_chars": 64},
        )
        self.assertLessEqual(streamed["stream"]["pending_peak_chars"], 66)
        self.assertGreater(streamed["stream"]["flush_count"], 10)
        self.assertEqual(2000, streamed["tokens"][0]["end"])

    def test_wrong_chunk_types_and_invalid_iterator_are_stable_errors(self):
        """Reject non-string blocks and non-iterable chunk collections."""
        for chunks, index in [([1], 0), (["甲", "乙".encode("utf-8")], 1), ([None], 0)]:
            with self.subTest(chunks=chunks):
                with self.assertRaises(StableError) as caught:
                    segment_stream({}, chunks)
                self.assertEqual("TEXT_INVALID", caught.exception.code)
                self.assertEqual(f"/payload/chunks/{index}", caught.exception.path)
        with self.assertRaises(StableError) as caught:
            segment_stream({}, 123)
        self.assertEqual("INPUT_INVALID", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            segment_stream({}, "甲")
        self.assertEqual("TEXT_INVALID", caught.exception.code)

    def test_max_text_chars_counts_chunks_before_concatenation(self):
        """The total source limit is enforced incrementally, not after joining."""
        payload = payload_for("", profile={"max_text_chars": 3})
        with self.assertRaises(StableError) as caught:
            segment_stream(payload, ["甲", "乙", "丙", "丁"])
        self.assertEqual("LIMIT_EXCEEDED", caught.exception.code)
        self.assertEqual(4, caught.exception.details["text_length"])

    def test_cross_chunk_new_word_is_not_activated(self):
        """A new word spanning blocks becomes one pending candidate with global spans."""
        payload = payload_for("甲乙丙丁", dictionary=[], return_options={"new_words": True})
        whole = segment({**payload, "text": "甲乙丙丁"})
        streamed = segment_stream(payload, ["甲乙", "丙丁"])
        self.assertEqual([core(token) for token in whole["tokens"]], [core(token) for token in streamed["tokens"]])
        self.assertEqual(whole["new_word_candidates"], streamed["new_word_candidates"])
        candidate = streamed["new_word_candidates"][0]
        self.assertEqual("甲乙丙丁", candidate["text"])
        self.assertEqual(0, candidate["first_start"])
        self.assertEqual(4, candidate["last_end"])
        self.assertEqual([0], candidate["token_indexes"])
        self.assertEqual("pending_review", candidate["status"])
        self.assertFalse(candidate["automatically_activated"])

    def test_known_word_appears_in_later_chunk(self):
        """A future dictionary word changes only unresolved input, not invented entries."""
        text = "子丑跨块词寅"
        dictionary = [entry("跨块词", 100)]
        _, streamed = self.assert_same_core(text, ["子丑跨", "块词寅"], dictionary=dictionary)
        self.assertEqual(["子丑", "跨块词", "寅"], tokens_of(streamed))
        self.assertEqual("dictionary", streamed["tokens"][1]["origin"])
        self.assertEqual((2, 5), (streamed["tokens"][1]["start"], streamed["tokens"][1]["end"]))

    def test_iterator_is_lazy_and_can_be_consumed_once(self):
        """No full-source join or second iteration is required."""
        events = []

        def source():
            for chunk in ["小明", "吃苹果", "。"]:
                events.append(f"yield:{chunk}")
                yield chunk
                events.append(f"resume:{chunk}")

        result = segment_stream(payload_for(""), source())
        self.assertEqual(["小明", "吃", "苹果", "。"], tokens_of(result))
        self.assertIn("yield:小明", events)
        self.assertIn("resume:小明", events)
        self.assertEqual(3, result["stream"]["chunk_count"])

    def test_trace_levels_do_not_change_tokens(self):
        """off/summary/decision/debug differ only in explanation data."""
        text = "结婚的和尚未结婚的"
        baseline = None
        traces = {}
        for level in ["off", "summary", "decision", "debug"]:
            payload = payload_for(text, profile={"trace_level": level}, return_options={"trace": True, "new_words": False})
            result = segment_stream(payload, ["结婚的", "和尚未", "结婚的"])
            signature = [core(token) for token in result["tokens"]]
            if baseline is None:
                baseline = signature
            self.assertEqual(baseline, signature)
            traces[level] = result.get("trace")
            self.assertEqual(level, result["stream"]["trace_level"])
        self.assertNotIn("trace", segment_stream(payload_for(text, profile={"trace_level": "off"}, return_options={"trace": True}), [text]))
        self.assertEqual(1, len(traces["summary"]))
        self.assertTrue(any(event.get("decision") == "select" for event in traces["decision"]))
        self.assertTrue(any(event.get("stage") == "flush" for event in traces["debug"]))

    def test_cli_segment_stream_accepts_chunk_array(self):
        """The only added command is dispatched through the normal envelope."""
        request = {
            "schema_version": "1.0.0",
            "id": "stream-1",
            "command": "segment.stream",
            "payload": payload_for("", chunks=["小明", "吃苹果。"]),
        }
        response = handle_request(request)
        self.assertEqual("segment.stream", response["kind"])
        self.assertEqual(["小明", "吃", "苹果", "。"], tokens_of(response["payload"]))
        output = io.StringIO()
        # Test isolation: runtime persistence to repo data/ is disabled.
        with redirect_stdout(output), mock.patch.dict(os.environ, {"SUPERINTELLIGENCE_PERSIST": "off"}):
            code = main([json.dumps(request, ensure_ascii=False)])
        self.assertEqual(0, code)
        self.assertEqual("segment.stream", json.loads(output.getvalue())["kind"])


class StreamRuleAndRecoveryTests(unittest.TestCase):
    """Rules, strict backtracking and storage retain whole-text semantics."""

    @staticmethod
    def rule(rule_id, conditions, actions, *, layer=1, **extra):
        return {
            "rule_id": rule_id, "layer": layer, "priority": 100,
            "enabled": True, "conditions": conditions, "actions": actions, **extra,
        }

    @staticmethod
    def ruleset(*rules):
        return {"layers": [{"layer": 1, "enabled": True, "rules": list(rules)}]}

    def assert_same_result(self, payload, text, chunks):
        """Compare complete token/warning/rule-hit structures, not just text."""
        whole = segment({**payload, "text": text})
        streamed = segment_stream(payload, chunks)
        self.assertEqual(whole["tokens"], streamed["tokens"])
        self.assertEqual(whole["warnings"], streamed["warnings"])
        self.assertEqual(whole.get("rule_hits", []), streamed.get("rule_hits", []))
        self.assertEqual(whole["new_word_candidates"], streamed["new_word_candidates"])
        return whole, streamed

    def test_global_rule_positions_and_cross_chunk_literal(self):
        """at_start/at_end/range use global positions; text_in may span chunks."""
        rules = self.ruleset(
            self.rule("start", [{"op": "at_start"}], [{"op": "mark", "mark": "begin"}]),
            self.rule("end", [{"op": "at_end"}], [{"op": "add_candidate", "length": 1}]),
            self.rule("range", [{"op": "match_range", "range": [1, 2]}], [{"op": "add_candidate", "length": 1}]),
            self.rule("literal", [{"op": "text_in", "values": ["执行"]}], [{"op": "add_candidate", "length": 2, "pos": "动词"}]),
        )
        payload = {
            "rules": rules, "mode": "strict",
            "return_options": {"trace": True, "new_words": True},
        }
        for text, chunks in [("甲乙", ["甲", "乙"]), ("执行", ["执", "行"]), ("执行甲乙", ["执", "行甲", "乙"])]:
            with self.subTest(text=text):
                self.assert_same_result(payload, text, chunks)

    def test_cut_and_mark_rules_survive_chunk_boundaries(self):
        """A cut at a block edge prevents dictionary crossing and preserves marks."""
        rules = self.ruleset(
            self.rule("cut", [{"op": "char_in", "chars": ["甲"]}], [{"op": "cut"}]),
            self.rule("mark", [{"op": "char_in", "chars": ["甲"]}], [{"op": "mark", "mark": "checked"}]),
        )
        payload = {
            "dictionary": [entry("甲乙", 100)], "rules": rules,
            "return_options": {"new_words": False},
        }
        whole, streamed = self.assert_same_result(payload, "甲乙", ["甲", "乙"])
        self.assertEqual(["甲", "乙"], tokens_of(streamed))
        self.assertEqual(["checked"], streamed["tokens"][0]["marks"])
        self.assertTrue(whole["tokens"][0]["cut"])

    def test_strict_backtrack_finds_future_path_and_final_error_matches(self):
        """Strict mode waits for future input and reports the same terminal failure."""
        dictionary = [entry("ab", 100), entry("a", 1), entry("bc", 1)]
        payload = {
            "dictionary": dictionary,
            "profile": {"path_failure_policy": "strict"},
            "return_options": {"new_words": False, "pos": False},
        }
        _, streamed = self.assert_same_result(payload, "abc", ["a", "b", "c"])
        self.assertEqual(["a", "bc"], tokens_of(streamed))
        self.assertGreaterEqual(streamed["statistics"]["backtrack_count"], 1)

        bad_payload = {**payload, "dictionary": [entry("ab", 100)]}
        with self.assertRaises(StableError) as whole_error:
            segment({**bad_payload, "text": "abc"})
        with self.assertRaises(StableError) as stream_error:
            segment_stream(bad_payload, ["a", "b", "c"])
        self.assertEqual(whole_error.exception.code, stream_error.exception.code)

    def test_storage_snapshot_matches_inline_token_core(self):
        """Storage loading is one snapshot query and keeps global offsets."""
        with tempfile.TemporaryDirectory() as root:
            store = RecordStore(root)
            for key in ["苹果", "香蕉", "跨块词"]:
                store.append("knowledge", entry(key, pos="名词"), status="active", source="test")
            payload = {
                "storage": {"root": root},
                "profile": {"unknown_mode": "run"},
                "return_options": {"new_words": False},
            }
            whole, streamed = self.assert_same_result(payload, "苹果香蕉跨块词", ["苹果", "香蕉", "跨块词"])
            self.assertGreaterEqual(streamed["statistics"]["query_count"], 1)
            self.assertLessEqual(streamed["statistics"]["query_count"], 3)
            self.assertEqual([(0, 2), (2, 4), (4, 7)], [(t["start"], t["end"]) for t in streamed["tokens"]])
            self.assertTrue(all(token["record_id"] for token in streamed["tokens"]))
            self.assertEqual(whole["tokens"], streamed["tokens"])

    def test_cli_error_envelope_for_bad_stream_chunk(self):
        """Errors from the iterator use the existing stable error envelope."""
        response = handle_request({
            "id": "stream-error", "command": "segment.stream",
            "payload": {"chunks": ["甲", 3]},
        })
        self.assertEqual("error", response["kind"])
        self.assertEqual("TEXT_INVALID", response["payload"]["error"]["code"])
        self.assertEqual("/payload/chunks/1", response["payload"]["error"]["path"])


if __name__ == "__main__":
    unittest.main()
