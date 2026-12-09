"""20-08 batch read planning: coordinates, ordering, budgets and logical I/O.

These tests use only temporary stores and the public storage/read seams.
``pread`` counts here are logical calls through the injectable byte reader,
not operating-system syscalls, physical blocks or an ``.inode`` claim.
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402


class CountingReader:
    """Count source JSONL reads while delegating to bounded positional reads."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def __call__(self, path: Path, offset: int, length: int) -> bytes:
        with path.open("rb") as handle:
            handle.seek(offset)
            data = handle.read(length)
        if path.suffix == ".jsonl" or path.name.endswith(".inc") or ".compacted." in path.name:
            self.calls.append({
                "file": path.name,
                "offset": offset,
                "length": length,
                "actual": len(data),
            })
        return data

    def source_calls(self, file_name: str | None = None) -> list[dict]:
        if file_name is None:
            return list(self.calls)
        return [call for call in self.calls if call["file"] == file_name]


class BatchRead2008Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.reader = CountingReader()
        self.store = RecordStore(
            self.root, reader=self.reader, page_cache_entries=128,
        )

    def append(self, key: str, value: int | None = None, **kwargs) -> dict:
        return self.store.append(
            "knowledge",
            {"key": key, "value": value if value is not None else key},
            status="active", source="batch-20-08", **kwargs,
        )

    def individual_get(self, row: dict) -> dict:
        return self.store.get(
            "knowledge", row["record_id"], row["record_version"],
        )

    def coordinate(self, reference: dict) -> dict:
        """Return index coordinates without populating the payload LRU."""
        index = self.store._ensure_index("knowledge")
        return next(
            item for item in index["records"]
            if item.get("record_id") == reference["record_id"]
        )

    def test_interleaved_duplicates_missing_order_and_get_equivalence(self) -> None:
        for key in ("a", "b", "c"):
            self.append(key)
        requested = ["c", "a", "missing", "b", "a", "c"]
        batch = self.store.get_many("knowledge", requested, observe_reads=True)

        self.assertEqual(["c", "a", "missing", "b"], list(batch))
        self.assertIsNone(batch["missing"])
        self.assertEqual(6, batch.read_plan["requested_keys"])
        self.assertEqual(4, batch.read_plan["unique_requested_keys"])
        self.assertEqual(2, batch.read_plan["duplicate_requested_keys"])
        self.assertEqual(
            ["c", "a", "missing", "b"], batch.read_plan["result_key_order"],
        )
        self.assertEqual(["missing"], batch.read_plan["missing_keys"])
        self.assertEqual({"c", "a", "b"}, set(batch.read_plan["found_keys"]))

        for key in ("c", "a", "b"):
            row = batch[key]
            self.assertEqual(row["record"], self.individual_get(row)["record"])
            self.assertEqual(row, self.individual_get(row))

        observed = batch.observed()
        self.assertEqual(dict(batch), observed["records"])
        self.assertEqual(batch.read_plan, observed["read_plan"])
        self.assertEqual(1, batch["logical_io"])
        self.assertEqual(1, batch["logical_io_counts"]["batch_operations"])
        self.assertEqual(3, batch["logical_io_counts"]["record_reads"])
        self.assertEqual(3, batch["logical_io_counts"]["unique_coordinates"])

        # A real requested key wins over the diagnostic alias; attributes do
        # not change the mapping's keys or values.
        special = self.store.get_many("knowledge", ["read_plan", "a"])
        self.assertIsNone(special["read_plan"])
        self.assertIn("merged_ranges", special.read_plan)
        self.assertIn("read_plan", dict(special))

    def test_adjacent_ranges_sort_and_one_logical_pread(self) -> None:
        first = self.coordinate(self.append("a"))
        second = self.coordinate(self.append("b"))
        third = self.coordinate(self.append("c"))
        self.reader.calls.clear()

        batch = self.store.get_many(
            "knowledge", ["c", "a", "b"], observe_reads=True,
            max_gap_bytes=0, read_block_bytes=1,
        )
        plan = batch.read_plan
        self.assertEqual(3, plan["selected_records"])
        self.assertEqual(3, plan["unique_coordinates"])
        self.assertEqual(0, plan["duplicate_coordinates"])
        self.assertEqual(1, plan["estimated_pread_calls"])
        self.assertEqual(1, plan["actual_pread_calls"])
        self.assertEqual(1, len(plan["merged_ranges"]))

        merged = plan["merged_ranges"][0]
        self.assertEqual(first["offset"], merged["offset"])
        self.assertEqual(third["end_offset"], merged["end_offset"])
        self.assertEqual(third["end_offset"] - first["offset"], merged["length"])
        self.assertEqual(0, merged["gap_bytes"])
        self.assertEqual(
            [(first["offset"], first["end_offset"]),
             (second["offset"], second["end_offset"]),
             (third["offset"], third["end_offset"])],
            [(item["offset"], item["end_offset"]) for item in plan["original_coordinates"]],
        )
        self.assertEqual(
            [(first["offset"], third["end_offset"] - first["offset"])],
            [(call["offset"], call["length"]) for call in self.reader.source_calls()],
        )
        self.assertEqual(plan["actual_bytes"], plan["record_bytes"])
        self.assertEqual(1, batch.read_effects["record_calls"])
        self.assertEqual(plan["actual_bytes"], batch.read_effects["record_bytes"])
        self.assertFalse(plan["binary_inode_claimed"])

    def test_gap_budget_splits_unselected_bytes_and_limits_source_reads(self) -> None:
        first = self.coordinate(self.append("a", 1))
        self.append("unselected", 2)
        last = self.coordinate(self.append("c", 3))
        self.reader.calls.clear()

        separate = self.store.get_many(
            "knowledge", ["c", "a"], observe_reads=True,
            max_gap_bytes=0, read_block_bytes=1,
        )
        self.assertEqual(2, separate.read_plan["actual_pread_calls"])
        self.assertEqual(2, len(separate.read_plan["merged_ranges"]))
        self.assertTrue(separate.read_plan["fallback_used"])
        self.assertIn(
            "gap_or_logical_block_budget",
            [item["code"] for item in separate.read_plan["fallback_reasons"]],
        )
        self.assertEqual(
            [(first["offset"], first["end_offset"] - first["offset"]),
             (last["offset"], last["end_offset"] - last["offset"])],
            [(call["offset"], call["length"]) for call in self.reader.source_calls()],
        )
        self.assertLess(separate.read_plan["actual_bytes"], last["end_offset"] - first["offset"])

        self.store.cache.invalidate(("knowledge", "record"))
        self.reader.calls.clear()
        merged = self.store.get_many(
            "knowledge", ["a", "c"], observe_reads=True,
            max_gap_bytes=last["offset"] - first["end_offset"],
            read_block_bytes=1,
        )
        self.assertEqual(1, merged.read_plan["actual_pread_calls"])
        self.assertEqual(last["end_offset"] - first["offset"], merged.read_plan["actual_bytes"])
        self.assertEqual(1, merged["a"]["record"]["value"])
        self.assertEqual(3, merged["c"]["record"]["value"])

    def test_coalesced_plan_reduces_calls_against_per_record_baseline(self) -> None:
        for key in ("a", "b", "c"):
            self.append(key)
        self.store.cache.invalidate(("knowledge", "record"))
        baseline = self.store.get_many(
            "knowledge", ["c", "a", "b"], observe_reads=True,
            coalesce_reads=False,
        )
        self.assertEqual(3, baseline.read_plan["actual_pread_calls"])
        self.assertEqual(3, baseline.read_effects["record_calls"])
        self.assertEqual(0, len(baseline.read_plan["merged_ranges"]))

        self.store.cache.invalidate(("knowledge", "record"))
        coalesced = self.store.get_many(
            "knowledge", ["c", "a", "b"], observe_reads=True,
        )
        self.assertEqual(1, coalesced.read_plan["actual_pread_calls"])
        self.assertEqual(1, coalesced.read_effects["record_calls"])
        self.assertGreater(
            coalesced.read_plan["actual_saved_pread_calls"], 0,
        )
        self.assertEqual(
            [baseline[key] for key in ("c", "a", "b")],
            [coalesced[key] for key in ("c", "a", "b")],
        )

    def test_duplicate_coordinate_is_read_and_parsed_once(self) -> None:
        appended = self.append("same", 11)
        index = self.store._ensure_index("knowledge")
        entry = next(
            item for item in index["records"]
            if item.get("record_id") == appended["record_id"]
        )
        file_map = self.store._file_map("knowledge")
        effects = {
            "version": 1, "reader": "test", "calls": 0, "bytes": 0,
            "index_calls": 0, "index_bytes": 0,
            "record_calls": 0, "record_bytes": 0,
            "record_cache_requests": 0, "record_cache_hits": 0,
            "record_cache_misses": 0, "record_cache_inserts": 0,
            "index_cache_hits": 0, "index_cache_misses": 0,
            "integrity_calls": 0, "integrity_bytes": 0,
            "stream_calls": 0, "stream_bytes": 0,
            "nodes": [], "fallbacks": 0, "faults": [],
        }
        items, plan = self.store._read_indexed_batch(
            "knowledge", [entry, entry], file_map=file_map,
            read_effects=effects, source_token=None, cache_scope="index",
            limits={
                "max_batch_keys": 10, "max_read_bytes": 10_000,
                "max_range_bytes": 10_000, "max_gap_bytes": 0,
                "max_pread_calls": None, "read_block_bytes": 1,
            },
        )
        self.assertEqual(2, len(items))
        self.assertEqual(items[0]["record"], items[1]["record"])
        self.assertEqual(2, plan["selected_records"])
        self.assertEqual(1, plan["unique_coordinates"])
        self.assertEqual(1, plan["deduplicated_coordinates"])
        self.assertEqual(1, plan["duplicate_coordinates"])
        self.assertEqual(1, plan["actual_pread_calls"])
        self.assertEqual(1, effects["record_calls"])

    def test_main_and_inc_are_independently_sorted_and_read(self) -> None:
        main_path, inc_path = self.store.category_paths("knowledge")
        first = self.append("main-a", 1)
        main_bytes = inc_path.read_bytes()
        main_path.write_bytes(main_bytes)
        inc_path.unlink()
        self.store.rebuild_index("knowledge")
        second = self.append("inc-b", 2)
        third = self.append("inc-c", 3)
        self.reader.calls.clear()

        batch = self.store.get_many(
            "knowledge", ["inc-c", "main-a", "inc-b"], observe_reads=True,
        )
        self.assertEqual(
            ["inc-c", "main-a", "inc-b"], list(batch),
            "request order must not follow physical file/offset order",
        )
        self.assertEqual(2, batch.read_plan["actual_pread_calls"])
        files = [item["file"] for item in batch.read_plan["merged_ranges"]]
        self.assertEqual(sorted(files), files)
        self.assertEqual({"knowledge.jsonl", "knowledge.inc"}, set(files))
        for file_name in set(files):
            ranges = [
                item for item in batch.read_plan["merged_ranges"]
                if item["file"] == file_name
            ]
            self.assertEqual(ranges, sorted(ranges, key=lambda item: (item["offset"], item["end_offset"])))

        self.assertEqual(first["record"]["value"], batch["main-a"]["record"]["value"])
        self.assertEqual(second["record"]["value"], batch["inc-b"]["record"]["value"])
        self.assertEqual(third["record"]["value"], batch["inc-c"]["record"]["value"])

    def test_cache_hits_avoid_source_reads_and_source_append_invalidates_old_value(self) -> None:
        old = self.append("k", 1)
        self.append("between", 99)
        self.append("other", 2)
        self.store.cache.invalidate(("knowledge", "record"))
        cold = self.store.get_many(
            "knowledge", ["other", "k", "k"], observe_reads=True,
            max_gap_bytes=0, read_block_bytes=1,
        )
        self.assertEqual(2, cold.read_plan["actual_pread_calls"])
        self.assertEqual(0, cold.read_plan["cache_hits"])
        self.assertEqual(2, cold.read_plan["cache_misses"])

        self.reader.calls.clear()
        warm = self.store.get_many(
            "knowledge", ["k", "other", "k"], observe_reads=True,
        )
        self.assertEqual([], self.reader.source_calls())
        self.assertEqual(0, warm.read_plan["actual_pread_calls"])
        self.assertEqual(0, warm.read_plan["actual_bytes"])
        self.assertEqual(2, warm.read_plan["cache_hits"])
        self.assertEqual(2, warm.read_effects["record_cache_hits"])
        self.assertEqual(2, warm.logical_io_counts["record_cache_hits"])
        self.assertEqual(old["record"]["value"], warm["k"]["record"]["value"])

        new = self.append("k", 3)
        changed = self.store.get_many(
            "knowledge", ["k"], observe_reads=True, verify_content=True,
        )
        self.assertEqual(new["record_id"], changed["k"]["record_id"])
        self.assertEqual(3, changed["k"]["record"]["value"])
        self.assertNotEqual(old["record_id"], changed["k"]["record_id"])
        self.assertEqual(0, changed.read_plan["cache_hits"])
        self.assertGreaterEqual(changed.read_plan["actual_pread_calls"], 1)

    def test_default_all_and_explicit_version_query_match_individual_get(self) -> None:
        old = self.append("versioned", 1, record_id="rid-v1", version="v1")
        pending = self.store.append(
            "knowledge", {"key": "versioned", "value": 2},
            status="pending_validation", source="batch-20-08",
            record_id="rid-v2", version="v2",
        )
        active = self.append("other", 3)

        default = self.store.get_many("knowledge", ["versioned", "other"])
        self.assertEqual(active["record_id"], default["other"]["record_id"])
        self.assertNotEqual(pending["record_id"], default["versioned"]["record_id"])
        self.assertEqual(1, default["versioned"]["record"]["value"])

        all_rows = self.store.query(
            "knowledge", logical_key="versioned", view="all", limit=0,
            observe_reads=True,
        )
        self.assertEqual(2, all_rows["count"])
        self.assertEqual(1, all_rows["read_plan"]["actual_pread_calls"])
        by_id = {row["record_id"]: row for row in all_rows["records"]}
        self.assertEqual(old["record_id"], by_id["rid-v1"]["record_id"])
        self.assertEqual(pending["record_id"], by_id["rid-v2"]["record_id"])

        for ref in (old, pending):
            explicit = self.store.query(
                "knowledge", record_id=ref["record_id"],
                version=ref["record_version"], view="explicit", limit=0,
                observe_reads=True,
            )
            self.assertEqual(1, explicit["count"])
            self.assertEqual(
                self.individual_get(by_id[ref["record_id"]]),
                explicit["records"][0],
            )

    def test_budget_errors_happen_before_payload_reads(self) -> None:
        for key in ("a", "b", "c"):
            self.append(key)
        self.store._ensure_index("knowledge")
        self.reader.calls.clear()

        with self.assertRaises(StableError) as caught:
            self.store.get_many("knowledge", None, max_batch_keys=2)
        self.assertEqual("LIMIT_EXCEEDED", caught.exception.code)
        self.assertEqual(3, caught.exception.details["selected_records"])
        self.assertEqual([], self.reader.source_calls())

        with self.assertRaises(StableError) as caught:
            self.store.get_many("knowledge", ["a", "b"], max_read_bytes=1)
        self.assertEqual("LIMIT_EXCEEDED", caught.exception.code)
        self.assertGreater(caught.exception.details["estimated_bytes"], 1)
        self.assertEqual([], self.reader.source_calls())

        with self.assertRaises(StableError) as caught:
            self.store.get_many(
                "knowledge", ["a", "c"], max_gap_bytes=0,
                read_block_bytes=1, max_pread_calls=1,
            )
        self.assertEqual("LIMIT_EXCEEDED", caught.exception.code)
        self.assertEqual(2, caught.exception.details["estimated_pread_calls"])
        self.assertEqual([], self.reader.source_calls())

        with self.assertRaises(StableError) as caught:
            self.store.get_many("knowledge", ["a"], max_batch_keys=0)
        self.assertEqual("NUMBER_OUT_OF_RANGE", caught.exception.code)

        with self.assertRaises(StableError) as caught:
            self.store.get_many("knowledge", 123)
        self.assertEqual("INPUT_INVALID", caught.exception.code)

    def test_small_range_budget_chunks_large_records_without_full_file_read(self) -> None:
        payload = "x" * 4096
        first = self.coordinate(self.append("large-a", payload))
        second = self.coordinate(self.append("large-b", payload))
        self.store._ensure_index("knowledge")
        self.reader.calls.clear()

        batch = self.store.get_many(
            "knowledge", ["large-b", "large-a"], observe_reads=True,
            max_range_bytes=128, max_read_bytes=100_000,
            max_gap_bytes=0, read_block_bytes=1,
        )
        self.assertEqual(payload, batch["large-a"]["record"]["value"])
        self.assertEqual(payload, batch["large-b"]["record"]["value"])
        self.assertTrue(all(
            call["length"] <= 128 for call in self.reader.source_calls()
        ))
        self.assertTrue(all(
            item["estimated_pread_calls"] >= 2
            for item in batch.read_plan["merged_ranges"]
        ))
        self.assertTrue(all(
            item["oversize_record_chunked"]
            for item in batch.read_plan["merged_ranges"]
        ))
        self.assertEqual(
            batch.read_plan["estimated_pread_calls"],
            batch.read_plan["actual_pread_calls"],
        )
        self.assertLess(
            batch.read_plan["actual_bytes"],
            first["end_offset"] + second["end_offset"],
            "only the two record spans are read, never a whole-file allocation",
        )

    def test_query_opt_in_plan_and_missing_key_zero_record_io(self) -> None:
        self.append("a")
        self.append("b")
        missing = self.store.query(
            "knowledge", logical_key="absent", observe_reads=True,
        )
        self.assertEqual(0, missing["count"])
        self.assertEqual(0, missing["read_effects"]["record_calls"])
        self.assertEqual(0, missing["read_plan"]["actual_pread_calls"])
        self.assertEqual([], missing["read_plan"]["merged_ranges"])

        full = self.store.query(
            "knowledge", observe_reads=True, limit=0, coalesce_reads=True,
        )
        self.assertEqual(2, full["count"])
        self.assertEqual(1, full["read_plan"]["actual_pread_calls"])
        self.assertEqual(1, full["read_plan"]["logical_io"])
        self.assertEqual(2, full["read_plan"]["logical_io_counts"]["record_reads"])
        self.assertEqual(1, full["read_plan"]["logical_io_counts"]["actual_pread_calls"])
        unobserved = self.store.query("knowledge", logical_key="a")
        self.assertNotIn("read_plan", unobserved)

    def test_payload_io_failure_is_retryable_and_never_missing(self) -> None:
        self.append("a")
        self.store._ensure_index("knowledge")
        original_read_at = self.store._read_at

        def fail_payload(path, offset, length, **kwargs):
            if kwargs.get("purpose") == "record":
                raise OSError("injected physical read failure")
            return original_read_at(path, offset, length, **kwargs)

        with mock.patch.object(self.store, "_read_at", side_effect=fail_payload):
            with self.assertRaises(StableError) as caught:
                self.store.get_many("knowledge", ["a"])
        self.assertEqual("STORAGE_READ_FAILED", caught.exception.code)
        self.assertTrue(caught.exception.retryable)
        self.assertFalse(caught.exception.details["missing_key_semantics"])

    def test_stream_fallback_is_explicit_and_not_reported_as_zero_io(self) -> None:
        appended = self.append("a", 7)
        index = self.store._ensure_index("knowledge")
        entry = next(
            item for item in index["records"]
            if item.get("record_id") == appended["record_id"]
        )
        original_hash = entry["raw_sha256"]
        entry["raw_sha256"] = "0" * 64
        original_batch = self.store._read_indexed_batch

        def corrupt_once(*args, **kwargs):
            # Force the normal indexed path to observe an invalid coordinate;
            # the public get_many recovery must stream authoritative JSONL.
            entries = args[1]
            if entries and entries[0] is entry:
                raise _index_unusable("RECORD_HASH_MISMATCH")
            return original_batch(*args, **kwargs)

        with mock.patch.object(
            self.store, "_ensure_index", return_value=index,
        ), mock.patch.object(
            self.store, "_read_indexed_batch", side_effect=corrupt_once,
        ), mock.patch.object(
            self.store, "_rebuild_index_unlocked", return_value=index,
        ):
            result = self.store.get_many(
                "knowledge", ["a"], observe_reads=True,
            )
        self.assertEqual(7, result["a"]["record"]["value"])
        self.assertTrue(result.read_plan["fallback_used"])
        self.assertEqual("full_jsonl_stream_fallback", result.read_plan["mode"])
        self.assertGreater(result.read_plan["actual_bytes"], 0)
        self.assertGreater(result.logical_io_counts["stream_calls"], 0)
        self.assertIn(
            "index_coordinate_unusable_stream_fallback",
            [item["code"] for item in result.read_plan["fallback_reasons"]],
        )
        # The synthetic mutation never touches source bytes or the real index.
        self.assertEqual("0" * 64, entry["raw_sha256"])
        self.assertNotEqual(original_hash, entry["raw_sha256"])


def _index_unusable(code: str):
    # Import lazily to keep the test's public imports focused; this internal
    # exception is intentionally only used to inject a coordinate race.
    from superintelligence.storage import _IndexUnusable
    return _IndexUnusable(code)


if __name__ == "__main__":
    unittest.main(verbosity=2)
