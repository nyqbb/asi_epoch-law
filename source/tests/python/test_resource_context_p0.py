"""P0 tests for resource accounting and optional sentence/context links."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError, canonical_json, codepoint_offsets  # noqa: E402
from superintelligence.resource_report import (  # noqa: E402
    build_resource_report,
    collect_peak_rss,
    render_resource_report,
    resource_report,
)
from superintelligence.segmentation import segment, segment_stream  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402
from superintelligence.validation import default_config  # noqa: E402


def dictionary_entry(key: str, frequency: int = 5) -> dict:
    """Build a complete comparable test dictionary entry."""
    return {
        "key": key,
        "frequency": frequency,
        "language": "zh",
        "word_type": "test",
        "corpus_id": "resource-context-p0",
    }


class ResourceReportP0Tests(unittest.TestCase):
    """Use actual segment/storage/task observations, not guessed memory."""

    def test_real_query_task_and_segment_metrics_are_deterministic(self):
        with tempfile.TemporaryDirectory() as root:
            store = RecordStore(root)
            for key in ("苹果", "香蕉"):
                store.append("knowledge", dictionary_entry(key, 9), status="active", source="test")
            storage = store.query("knowledge", view="default")
            self.assertTrue(storage["index_used"])
            self.assertEqual(2, storage["record_reads"])
            self.assertEqual(2, storage["scanned_lines"])

            engine = TaskEngine(root, now=0)
            request = {
                "capability": "segment",
                "input": {
                    "text": "苹果香蕉。",
                    "dictionary": [dictionary_entry("苹果", 9), dictionary_entry("香蕉", 8)],
                    "include_context": True,
                },
            }
            task = engine.submit_task(request)
            self.assertEqual("succeeded", task["state"])
            segment_result = task["result"]
            self.assertEqual(1, segment_result["statistics"]["sentence_count"])
            self.assertEqual(1, task["counts"]["total_steps"])

            report = build_resource_report(
                segment_result,
                storage,
                task,
                usage={"peak_rss_bytes": 456_789},
                request=request,
                cache_entries=2,
                config=default_config(),
            )
            self.assertEqual("resource.report", report["kind"])
            self.assertEqual(1, report["logical_io"])
            self.assertEqual(2, report["record_reads"])
            self.assertEqual(2, report["scanned_lines"])
            self.assertEqual(0, report["jsonl_lines_scanned"])
            self.assertTrue(report["index_used"])
            self.assertTrue(report["all_index_used"])
            self.assertEqual(segment_result["statistics"]["candidate_count"], report["candidate_count"])
            self.assertEqual(segment_result["statistics"]["step_count"], report["step_count"])
            self.assertEqual(segment_result["statistics"]["backtrack_count"], report["backtrack_count"])
            self.assertEqual(1, report["task_total_steps"])
            self.assertEqual(0, report["task_recomputed_steps"])
            self.assertEqual(2, report["cache_entries"])
            self.assertEqual(128, report["cache_entry_limit"])
            self.assertTrue(report["cache"]["occupancy_measured"])
            self.assertFalse(report["cache"]["entry_limit"] == report["cache_entries"])
            self.assertEqual(456_789, report["peak_rss_bytes"])
            self.assertFalse(report["host_memory"]["local_container_size_is_process_rss"])

            expected_status_size = len(canonical_json(task).encode("utf-8"))
            self.assertEqual(expected_status_size, report["status_size_bytes"])
            self.assertEqual(expected_status_size, report["status_size"]["estimated_bytes"])
            self.assertEqual("canonical_json_utf8_byte_length", report["status_size"]["measurement"])
            self.assertFalse(report["status_size"]["is_process_memory"])

            self.assertEqual(request, report["reproduction"]["parameters"])
            self.assertIsNotNone(report["reproduction"]["request_sha256"])
            codes = {item["code"] for item in report["limitations"]}
            self.assertIn("LOGICAL_IO_IS_NOT_SYSCALL_IO", codes)
            self.assertIn("STATUS_SIZE_IS_SERIALIZED_VIEW", codes)
            self.assertIn("RSS_IS_PROCESS_WIDE_AND_OPTIONAL", codes)
            self.assertIn("CACHE_LIMIT_IS_NOT_CACHE_OCCUPANCY", codes)

            repeated = resource_report(
                segment=segment_result,
                storage=storage,
                task=task,
                resource_usage={"peak_rss_bytes": 456_789},
                reproduce=request,
                cache_entries=2,
                config=default_config(),
            )
            self.assertEqual(report, repeated)
            self.assertEqual(render_resource_report(report), render_resource_report(repeated))
            self.assertEqual(report["sources"]["source_sha256"]["segment"], report["reproduction"]["source_sha256"]["segment"])

    def test_empty_and_zero_observations_keep_distinct_semantics(self):
        empty = build_resource_report()
        self.assertIsNone(empty["logical_io"])
        self.assertIsNone(empty["scanned_lines"])
        self.assertIsNone(empty["record_reads"])
        self.assertIsNone(empty["candidate_count"])
        self.assertIsNone(empty["step_count"])
        self.assertIsNone(empty["task_total_steps"])
        self.assertIsNone(empty["cache_entries"])
        self.assertIsNone(empty["status_size_bytes"])
        self.assertIsNone(empty["peak_rss_bytes"])
        self.assertFalse(empty["host_memory"]["available"])
        self.assertEqual(0, empty["storage_counts"]["query_count"])
        self.assertIsNone(empty["index_used"])
        self.assertIsInstance(canonical_json(empty), str)

        with tempfile.TemporaryDirectory() as root:
            query = RecordStore(root).query("knowledge")
        zero = build_resource_report(storage_results=query)
        self.assertTrue(query["index_used"])
        self.assertEqual(0, zero["scanned_lines"])
        self.assertEqual(0, zero["record_reads"])
        self.assertEqual(0, zero["jsonl_lines_scanned"])
        self.assertEqual(1, zero["logical_io"])
        self.assertTrue(zero["index_used"])

        counts_only = build_resource_report(task_result={"total_steps": 3, "recomputed_steps": 1})
        self.assertEqual(3, counts_only["task_total_steps"])
        self.assertEqual(1, counts_only["task_recomputed_steps"])
        self.assertIsNone(counts_only["status_size_bytes"])

        with self.assertRaises(StableError) as caught:
            build_resource_report(storage_results={"record_reads": -1})
        self.assertEqual("INPUT_INVALID", caught.exception.code)
        with self.assertRaises(StableError):
            build_resource_report(cache_entries=1.5)

    @unittest.skipUnless(sys.platform != "win32", "resource module semantics are Unix-specific")
    def test_optional_process_rss_is_explicitly_scoped(self):
        usage = collect_peak_rss()
        self.assertEqual("python:resource", usage["source"].split(".")[0])
        self.assertIn("peak_rss_bytes", usage)
        if usage["available"]:
            self.assertIsInstance(usage["peak_rss_bytes"], int)
            self.assertGreater(usage["peak_rss_bytes"], 0)
            self.assertIn(usage["ru_maxrss_unit"], {"kibibytes", "bytes"})

        report = build_resource_report(usage={"peak_rss_kib": 12})
        self.assertEqual(12 * 1024, report["peak_rss_bytes"])
        self.assertIn("caller_supplied", report["host_memory"]["source"])
        self.assertFalse(report["status_size"]["is_process_memory"])


class SentenceContextP0Tests(unittest.TestCase):
    """Check deterministic text spans and adjacent-only ordering links."""

    def test_opt_in_and_independent_return_options_keep_tokens_unchanged(self):
        payload = {"text": "甲。乙！", "dictionary": [dictionary_entry("甲"), dictionary_entry("乙")]}
        baseline = segment(payload)
        self.assertEqual([], baseline["sentences"])
        self.assertEqual([], baseline["links"])
        self.assertEqual(0, baseline["statistics"]["sentence_count"])

        enabled = segment({**payload, "include_context": True})
        self.assertEqual(baseline["tokens"], enabled["tokens"])
        self.assertEqual(2, len(enabled["sentences"]))
        self.assertEqual(len(enabled["tokens"]) - 1, len(enabled["links"]))
        self.assertEqual(2, enabled["statistics"]["sentence_count"])

        links_only = segment({
            **payload,
            "return_options": {"sentences": False, "links": True, "new_words": False},
        })
        self.assertEqual([], links_only["sentences"])
        self.assertEqual(0, links_only["statistics"]["sentence_count"])
        self.assertEqual(len(enabled["tokens"]) - 1, len(links_only["links"]))
        self.assertEqual(
            [link["same_sentence"] for link in enabled["links"]],
            [link["same_sentence"] for link in links_only["links"]],
        )
        self.assertTrue(all(link["from_sentence_id"] is None for link in links_only["links"]))
        self.assertTrue(all(link["relation"] in {"same_sentence_next", "cross_sentence_next"} for link in links_only["links"]))

        sentences_only = segment({
            **payload,
            "return_options": {"sentences": True, "links": False, "new_words": False},
        })
        self.assertEqual(2, len(sentences_only["sentences"]))
        self.assertEqual([], sentences_only["links"])

        with self.assertRaises(StableError) as caught:
            segment({**payload, "include_context": "yes"})
        self.assertEqual("POLICY_INVALID", caught.exception.code)
        with self.assertRaises(StableError):
            segment({**payload, "return_options": {"sentences": 1}})

    def test_punctuation_emoji_offsets_and_adjacent_link_invariants(self):
        text = "😀甲。？”乙！\n丙…丁"
        result = segment({"text": text, "include_context": True, "return_options": {"new_words": False}})
        expected_sentence_texts = ["😀甲。？”", "乙！\n", "丙…丁"]
        self.assertEqual(expected_sentence_texts, [text[s["start"]:s["end"]] for s in result["sentences"]])
        self.assertEqual(["punctuation:。", "punctuation:！", "end_of_input"], [s["reason"] for s in result["sentences"]])
        table = codepoint_offsets(text)
        token_count = len(result["tokens"])
        cursor = 0
        for sentence_index, sentence in enumerate(result["sentences"]):
            self.assertEqual(f"s{sentence_index + 1}", sentence["sentence_id"])
            self.assertEqual(sentence_index, sentence["sentence_index"])
            self.assertEqual(cursor, sentence["start_token_index"])
            self.assertLess(sentence["start_token_index"], sentence["end_token_index"])
            self.assertEqual(sentence["end_token_index"] - sentence["start_token_index"], sentence["token_count"])
            self.assertEqual(sentence["end"] - sentence["start"], sentence["length"])
            self.assertEqual(table[sentence["start"]], sentence["utf8_start"])
            self.assertEqual(table[sentence["end"]], sentence["utf8_end"])
            self.assertTrue(sentence["end"] > sentence["start"])
            cursor = sentence["end_token_index"]
        self.assertEqual(token_count, cursor)

        self.assertEqual(token_count - 1, len(result["links"]))
        for index, link in enumerate(result["links"]):
            self.assertEqual(index, link["link_index"])
            self.assertEqual((index, index + 1), (link["from_token_index"], link["to_token_index"]))
            self.assertEqual(result["tokens"][index]["token_id"], link["from_token_id"])
            self.assertEqual(result["tokens"][index + 1]["token_id"], link["to_token_id"])
            self.assertTrue(link["directed"])
            self.assertFalse(link["semantic_dependency"])
            self.assertEqual("before_after", link["order"])
            same = link["from_sentence_id"] == link["to_sentence_id"]
            self.assertEqual(same, link["same_sentence"])
            self.assertEqual("same_sentence_next" if same else "cross_sentence_next", link["relation"])
        cross = [link for link in result["links"] if not link["same_sentence"]]
        self.assertEqual(2, len(cross))

        punctuation_only = segment({"text": "。！？", "include_context": True})
        self.assertEqual(1, len(punctuation_only["sentences"]))
        self.assertEqual((0, 3), (punctuation_only["sentences"][0]["start_token_index"], punctuation_only["sentences"][0]["end_token_index"]))
        self.assertEqual(2, len(punctuation_only["links"]))

        empty = segment({"text": "", "include_context": True})
        self.assertEqual([], empty["sentences"])
        self.assertEqual([], empty["links"])
        self.assertEqual(0, empty["statistics"]["sentence_count"])

        ascii_period = segment({"text": "a.b", "include_context": True})
        self.assertEqual(1, len(ascii_period["sentences"]))
        self.assertEqual("end_of_input", ascii_period["sentences"][0]["reason"])

        crlf = segment({"text": "甲\r\n乙", "include_context": True})
        self.assertEqual(["甲\r\n", "乙"], [text_value for text_value in [
            "甲\r\n乙"[s["start"]:s["end"]] for s in crlf["sentences"]
        ]])

    def test_every_stream_split_has_global_sentence_numbers_and_same_offsets(self):
        text = "😀甲。？”乙！\n丙…丁"
        payload = {
            "dictionary": [dictionary_entry("甲"), dictionary_entry("乙"), dictionary_entry("丙"), dictionary_entry("丁")],
            "include_context": True,
            "return_options": {"new_words": False},
        }
        whole = segment({**payload, "text": text})
        for cut in range(len(text) + 1):
            with self.subTest(cut=cut):
                streamed = segment_stream({**payload, "text": ""}, [text[:cut], text[cut:]])
                self.assertEqual(whole["tokens"], streamed["tokens"])
                self.assertEqual(whole["sentences"], streamed["sentences"])
                self.assertEqual(whole["links"], streamed["links"])
                self.assertEqual([s["sentence_id"] for s in whole["sentences"]], [s["sentence_id"] for s in streamed["sentences"]])

        chunks = []
        for char in text:
            chunks.extend(["", char])
        streamed = segment_stream({**payload, "text": ""}, chunks)
        self.assertEqual(whole["sentences"], streamed["sentences"])
        self.assertEqual(whole["links"], streamed["links"])
        self.assertEqual(3, len(streamed["sentences"]))
        self.assertEqual(list(range(len(streamed["tokens"]) - 1)), [link["link_index"] for link in streamed["links"]])

    def test_explicit_and_rule_boundaries_but_not_plain_cut_create_sentences(self):
        forced = segment({"text": "甲乙丙", "forced_boundaries": [1], "include_context": True})
        self.assertEqual(["甲", "乙丙"], ["甲乙丙"[s["start"]:s["end"]] for s in forced["sentences"]])
        self.assertEqual("explicit_boundary", forced["sentences"][0]["reason"])
        forced_stream = segment_stream({"text": "", "forced_boundaries": [1], "include_context": True}, ["甲", "乙丙"])
        self.assertEqual(forced["sentences"], forced_stream["sentences"])
        self.assertEqual(forced["links"], forced_stream["links"])

        sentence_rule = {
            "rule_id": "confirmed-boundary",
            "layer": 1,
            "enabled": True,
            "conditions": [{"op": "char_in", "chars": ["甲"]}],
            "actions": [{"op": "boundary", "length": 1, "boundary": "sentence"}],
        }
        rules = {"layers": [{"layer": 1, "enabled": True, "rules": [sentence_rule]}]}
        ruled = segment({
            "text": "甲乙", "rules": rules, "include_context": True,
            "return_options": {"rule_hits": False, "new_words": False},
        })
        self.assertEqual(2, len(ruled["sentences"]))
        self.assertEqual("rule:confirmed-boundary", ruled["sentences"][0]["reason"])
        ruled_stream = segment_stream({"text": "", "rules": rules, "include_context": True}, ["甲", "乙"])
        self.assertEqual(ruled["sentences"], ruled_stream["sentences"])
        self.assertEqual(ruled["links"], ruled_stream["links"])

        cut_rule = {
            "rule_id": "plain-cut", "layer": 1, "enabled": True,
            "conditions": [{"op": "char_in", "chars": ["甲"]}],
            "actions": [{"op": "cut"}],
        }
        cut_result = segment({
            "text": "甲乙", "rules": {"layers": [{"layer": 1, "rules": [cut_rule]}]},
            "include_context": True,
        })
        self.assertEqual(["甲", "乙"], [token["text"] for token in cut_result["tokens"]])
        self.assertEqual(1, len(cut_result["sentences"]))
        self.assertEqual("end_of_input", cut_result["sentences"][0]["reason"])


if __name__ == "__main__":
    unittest.main()
