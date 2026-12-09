"""10-02 text offsets, query-key normalization and deterministic set order.

The tests distinguish exact source strings from explicitly normalized query
keys.  They do not enable source rewriting or grapheme-cluster segmentation.
"""
from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence.contracts import StableError, canonical_json, codepoint_offsets  # noqa: E402
from superintelligence.segmentation import (  # noqa: E402
    Candidate,
    build_query_map,
    normalized_string_set,
    segment,
    segment_stream,
    stable_unique_strings,
    text_offsets,
)

VECTOR_PATH = REPO_ROOT / "shared" / "vectors" / "text-normalization-v1.json"
POLICY = {"form": "NFC", "casefold": True, "width": True, "whitespace": "collapse"}


def entry(key: str, frequency: int = 5, **extra):
    """Build a comparable dictionary record with explicit source metadata."""
    return {
        "key": key,
        "frequency": frequency,
        "language": "und",
        "word_type": "common",
        "corpus_id": "normalization-10-02",
        **extra,
    }


def compact(result):
    """Project source-span facts while retaining query-key trace fields."""
    return [
        {
            "text": token["text"],
            "start": token["start"],
            "end": token["end"],
            "length": token["length"],
            "utf8_start": token["utf8_start"],
            "utf8_end": token["utf8_end"],
            "origin": token["origin"],
            "query_key": token.get("query_key"),
            "query_span": token.get("query_span"),
            "dictionary_key": token.get("dictionary_key"),
        }
        for token in result["tokens"]
    ]


class TextNormalizationTests(unittest.TestCase):
    """Executable reusable vectors and API-level equivalence checks."""

    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(VECTOR_PATH.read_text(encoding="utf-8"))

    def test_shared_language_neutral_vectors_and_exact_offsets(self):
        self.assertGreaterEqual(len(self.document["vectors"]), 6)
        ids = [vector["id"] for vector in self.document["vectors"]]
        self.assertEqual(len(ids), len(set(ids)))
        for vector in self.document["vectors"]:
            with self.subTest(vector=vector["id"]):
                text = vector["text"]
                expected = vector["expected"]
                observed = text_offsets(
                    text, vector["start"], vector["end"],
                    query_key_normalization=vector["normalization"],
                )
                self.assertEqual(len(text), expected["text_length"])
                self.assertEqual(len(text.encode("utf-8")), expected["utf8_length"])
                self.assertEqual(codepoint_offsets(text), expected["offsets"])
                self.assertEqual(expected["text_length"], observed["text_length"])
                self.assertEqual(expected["utf8_length"], observed["utf8_length"])
                self.assertEqual(expected["offsets"], observed["offsets"])
                self.assertEqual(expected["span_text"], observed["span"]["text"])
                self.assertEqual(expected["span_length"], observed["span"]["length"])
                self.assertEqual(expected["utf8_start"], observed["span"]["utf8_start"])
                self.assertEqual(expected["utf8_end"], observed["span"]["utf8_end"])
                self.assertEqual(vector["start"], observed["span"]["start"])
                self.assertEqual(vector["end"], observed["span"]["end"])
                query = observed["query_key"]
                self.assertEqual(expected["normalized_text"], query["normalized_text"])
                span = query["span"]
                self.assertEqual(expected["query_start"], span["query_start"])
                self.assertEqual(expected["query_end"], span["query_end"])
                self.assertEqual(expected["mapped_source_start"], span["mapped_source_start"])
                self.assertEqual(expected["mapped_source_end"], span["mapped_source_end"])
                self.assertTrue(span["byte_offsets_unchanged"])
                self.assertFalse(query["grapheme_cluster_mode"])
                for index, row in enumerate(query["mapping"]):
                    self.assertEqual([index, index + 1], [row["query_start"], row["query_end"]])
                    self.assertLessEqual(row["source_start"], row["source_end"])

                if "match_key" in expected:
                    query_map = build_query_map(text, vector["normalization"])
                    matched = query_map.match(0, expected["match_key"])
                    self.assertIsNotNone(matched)
                    self.assertEqual(expected["match_source_start"], matched[0])
                    self.assertEqual(expected["match_source_end"], matched[1])
                    self.assertEqual(
                        text[matched[0]:matched[1]],
                        vector["text"][expected["match_source_start"]:expected["match_source_end"]],
                    )

        for case in self.document["string_set_cases"]:
            with self.subTest(normalization=case["normalization"]):
                actual = normalized_string_set(case["values"], case["normalization"])
                self.assertEqual(case["expected"], actual)
                self.assertEqual(actual, normalized_string_set(reversed(case["values"]), case["normalization"]))

    def test_default_none_keeps_exact_strings_and_legacy_offset_shape(self):
        composed = "é"
        decomposed = "e\u0301"
        self.assertNotEqual(composed, decomposed)
        self.assertEqual([decomposed, composed], stable_unique_strings([decomposed, composed, decomposed]))
        result = text_offsets(decomposed, 0, 2)
        self.assertEqual("e\u0301", result["span"]["text"])
        self.assertEqual(2, result["span"]["length"])
        self.assertNotIn("query_key", result)
        self.assertNotIn("text", result)
        with self.assertRaises(StableError) as caught:
            segment({"text": composed, "profile": {"normalization": "NFC"}})
        self.assertEqual("NORMALIZATION_UNSUPPORTED", caught.exception.code)

        exact = segment({"text": decomposed, "dictionary": [entry(composed)]})
        self.assertNotEqual("dictionary", exact["tokens"][0]["origin"])
        equivalent = segment({
            "text": decomposed,
            "dictionary": [entry(composed)],
            "profile": {"query_key_normalization": "NFC"},
        })
        self.assertEqual("dictionary", equivalent["tokens"][0]["origin"])
        self.assertEqual(decomposed, equivalent["tokens"][0]["text"])
        self.assertEqual((0, 2), (equivalent["tokens"][0]["start"], equivalent["tokens"][0]["end"]))
        self.assertNotIn("query_key_normalization", exact)
        self.assertIn("query_key_normalization", equivalent)

    def test_case_fullwidth_whitespace_keys_preserve_source_ranges(self):
        text = "ＡB\r\n  C"
        dictionary = [entry("ab c", 9)]
        result = segment({"text": text, "dictionary": dictionary, "profile": {"query_key_normalization": POLICY}})
        # The first normalized key is atomic only through B; the dictionary
        # phrase cannot cross whitespace because symbols/cuts still apply.
        self.assertNotEqual("dictionary", result["tokens"][0]["origin"])
        self.assertEqual(list(text), [token["text"] for token in result["tokens"]])
        self.assertEqual([(index, index + 1) for index in range(len(text))], [(t["start"], t["end"]) for t in result["tokens"]])

        single = segment({
            "text": "Ａ",
            "dictionary": [entry("a")],
            "profile": {"query_key_normalization": POLICY},
        })
        token = single["tokens"][0]
        self.assertEqual("dictionary", token["origin"])
        self.assertEqual("Ａ", token["text"])
        self.assertEqual("a", token["query_key"])
        self.assertEqual("a", token["dictionary_key"])
        self.assertEqual((0, 1), (token["start"], token["end"]))
        self.assertEqual((0, 3), (token["utf8_start"], token["utf8_end"]))

        whitespace_map = build_query_map("A \r\n\t B", POLICY)
        self.assertEqual("a b", whitespace_map.normalized_text)
        self.assertEqual((1, 6), whitespace_map.source_span(1, 2))
        self.assertEqual((1, 2), whitespace_map.query_span(2, 4))

        trimmed = build_query_map("  A  ", {"casefold": True, "trim": True})
        self.assertEqual("a", trimmed.normalized_text)
        self.assertEqual((0, 5), trimmed.source_span(0, 1))
        self.assertEqual((0, 0), trimmed.query_span(0, 2))
        self.assertEqual((1, 1), trimmed.query_span(3, 5))

    def test_crlf_offsets_and_streaming_match_whole_text(self):
        text = "A\r\nB"
        offsets = text_offsets(text, 1, 3, query_key_normalization=POLICY)
        self.assertEqual("\r\n", offsets["span"]["text"])
        self.assertEqual([0, 1, 2, 3, 4], offsets["offsets"])
        self.assertEqual((1, 3), (offsets["span"]["utf8_start"], offsets["span"]["utf8_end"]))

        payload = {
            "text": text,
            "dictionary": [entry("A"), entry("B")],
            "profile": {"query_key_normalization": POLICY},
            "return_options": {"new_words": False},
        }
        whole = segment(payload)
        streamed = segment_stream({**payload, "text": None, "chunks": ["A\r", "\nB"]})
        self.assertEqual(compact(whole), compact(streamed))
        self.assertEqual(whole["tokens"], streamed["tokens"])
        self.assertEqual((1, 2), (whole["tokens"][1]["start"], whole["tokens"][1]["end"]))
        self.assertEqual("\r", whole["tokens"][1]["text"])
        self.assertEqual((2, 3), (whole["tokens"][2]["start"], whole["tokens"][2]["end"]))
        self.assertEqual("\n", whole["tokens"][2]["text"])
        self.assertFalse(streamed["stream"]["incremental_commit"])

    def test_emoji_and_combining_are_codepoint_units_not_graphemes(self):
        text = "e\u0301😀‍👩‍👧‍👦"
        result = segment({"text": text, "profile": {"query_key_normalization": "NFC"}})
        self.assertEqual(len(text), result["text_length"])
        self.assertEqual((0, 1), (result["tokens"][0]["start"], result["tokens"][0]["end"]))
        self.assertEqual((1, 2), (result["tokens"][1]["start"], result["tokens"][1]["end"]))
        self.assertEqual("e", result["tokens"][0]["text"])
        self.assertEqual("\u0301", result["tokens"][1]["text"])
        emoji_starts = [index for index, token in enumerate(result["tokens"]) if token["text"] == "😀"]
        self.assertEqual([2], emoji_starts)
        self.assertTrue(all(token["end"] == token["start"] + 1 for token in result["tokens"]))
        self.assertEqual(
            [(token["start"], token["end"]) for token in result["tokens"]],
            [(index, index + 1) for index in range(len(text))],
        )

    def test_atomic_expansions_and_arabic_reuse(self):
        german = build_query_map("ß", {"casefold": True})
        self.assertEqual("ss", german.normalized_text)
        self.assertIsNone(german.match(0, "s"))
        self.assertEqual((0, 1, 0, 2), german.match(0, "ss"))
        arabic = build_query_map("ﻻ", "NFKC")
        self.assertEqual("لا", arabic.normalized_text)
        self.assertIsNone(arabic.match(0, "ل"))
        self.assertEqual((0, 1, 0, 2), arabic.match(0, "لا"))

    def test_permutation_independent_ties_duplicates_and_repeatability(self):
        records = [
            entry("苹果", 5, rule_id="z", source="source-z", record_id="r-z"),
            entry("苹果", 5, rule_id="a", source="source-a", record_id="r-a"),
            entry("苹果", 5, rule_id="same", record_id="same"),
            entry("苹果", 5, rule_id="same", record_id="same"),
        ]
        payload = {
            "text": "苹果",
            "dictionary": records,
            "profile": {"trace_level": "debug"},
            "return_options": {"trace": True},
        }
        first = segment(payload)
        second = segment(copy.deepcopy(payload))
        reversed_result = segment({**payload, "dictionary": list(reversed(records))})
        self.assertEqual(first, second)
        self.assertEqual(compact(first), compact(reversed_result))
        self.assertEqual(["a"], first["tokens"][0]["rule_refs"])
        self.assertEqual(1, first["statistics"]["duplicate_candidate_count"])
        self.assertEqual(first["statistics"]["duplicate_candidate_count"], reversed_result["statistics"]["duplicate_candidate_count"])
        trace_keys = [event["sort_key"] for event in first["trace"] if event.get("stage") == "select" and event.get("position") == 0]
        self.assertTrue(trace_keys)
        self.assertEqual(trace_keys, [event["sort_key"] for event in reversed_result["trace"] if event.get("stage") == "select" and event.get("position") == 0])
        self.assertEqual(canonical_json(first), canonical_json(second))

        # Equal exact strings under none remain distinct from canonically
        # equivalent strings only when no policy is requested.
        values = ["e\u0301", "é", "e\u0301", "é"]
        self.assertEqual(2, len(normalized_string_set(values, "none")))
        self.assertEqual(1, len(normalized_string_set(values, "NFC")))

    def test_candidate_sort_key_total_and_hash_independent(self):
        common = dict(start=0, end=1, length=1, rank_frequency=0, missing_frequency=True, priority=0, entry_index=0)
        left = Candidate(text="a", frequency=None, rule_id="r", **common)
        right = Candidate(text="a", frequency=None, rule_id="r", **common)
        self.assertEqual(left.sort_key(True), right.sort_key(True))
        right.record_id = "record"
        self.assertLess(left.sort_key(True), right.sort_key(True))
        self.assertNotIn("hash", json.dumps(left.sort_key(True)))

    def test_invalid_policy_uses_stable_error(self):
        for policy in ("NFX", {"form": "NFC", "unknown": True}, {"casefold": "yes"}):
            with self.subTest(policy=policy):
                with self.assertRaises(StableError) as caught:
                    text_offsets("a", query_key_normalization=policy)
                self.assertEqual("NORMALIZATION_UNSUPPORTED", caught.exception.code)


if __name__ == "__main__":
    unittest.main()
