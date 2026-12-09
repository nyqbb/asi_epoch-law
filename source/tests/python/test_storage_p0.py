"""P0 storage recovery, indexed coordinates and persistent idempotency tests.

These tests deliberately exercise ``RecordStore`` without the segmentation
pipeline.  The JSON ``.index.json`` files here are derived metadata snapshots;
no binary ``.inode`` encoding or compaction behavior is assumed.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError, canonical_json  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402


class StorageP0Tests(unittest.TestCase):
    """Cover index acceleration/recovery and durable append deduplication."""

    def setUp(self):
        """Create an isolated store and remember its incremental path."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = RecordStore(self.root)
        _, self.inc = self.store.category_paths("knowledge")
        self.index = self.root / "knowledge.index.json"

    def tearDown(self):
        """Remove all temporary records and derived indexes."""
        self.temp.cleanup()

    def _line_count(self) -> int:
        """Return physical newline records without decoding the JSONL file."""
        return self.inc.read_bytes().count(b"\n") if self.inc.exists() else 0

    def _raw_line(self, result: dict) -> bytes:
        """Read exactly the byte range described by an append/query result."""
        with self.inc.open("rb") as handle:
            handle.seek(result["offset"])
            return handle.read(result["end_offset"] - result["offset"])

    def test_valid_index_uses_coordinates_without_jsonl_stream_scan(self):
        """Valid metadata avoids full scans and reads only returned records."""
        first = self.store.append(
            "knowledge", {"key": "a", "frequency": 1}, status="valid", source="s1"
        )
        pending = self.store.append(
            "knowledge", {"key": "a", "frequency": 2}, status="pending_validation", source="s2"
        )
        other = self.store.append(
            "knowledge", {"key": "b", "frequency": 3}, status="active", source="s1"
        )
        self.assertTrue(self.store.query("knowledge")["index_used"])
        self.assertTrue(self.index.exists())

        # A valid snapshot must not call the whole-file streaming iterator.
        with mock.patch.object(
            RecordStore, "iter_raw", side_effect=AssertionError("unexpected full JSONL scan")
        ), mock.patch.object(
            RecordStore, "_read_indexed_record", wraps=self.store._read_indexed_record
        ) as read_indexed:
            explicit = self.store.get("knowledge", pending["record_id"], pending["record_version"])
            self.assertEqual(2, explicit["record"]["frequency"])
            self.assertEqual(1, read_indexed.call_count)
            entry = read_indexed.call_args.args[1]
            self.assertEqual(pending["offset"], entry["offset"])
            self.assertEqual(explicit["end_offset"], entry["end_offset"])
            self.assertEqual(explicit["end_offset"] - explicit["offset"], entry["length"])
            self.assertEqual(
                ["inc", explicit["offset"], explicit["end_offset"]], entry["coordinates"]
            )

            default = self.store.query("knowledge")
            self.assertEqual({"a", "b"}, {row["logical_key"] for row in default["records"]})
            self.assertEqual(2, default["record_reads"])
            self.assertTrue(default["index_used"])

            many = self.store.get_many("knowledge", ["a", "missing"])
            self.assertIsNotNone(many["a"])
            self.assertIsNone(many["missing"])

        for result in (first, pending, other):
            queried = self.store.get("knowledge", result["record_id"])
            raw = self._raw_line(queried)
            self.assertEqual(queried["end_offset"] - queried["offset"], len(raw))
            self.assertEqual(queried["raw_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(result["offset"], queried["offset"])
            self.assertEqual(queried["end_offset"] - queried["offset"], queried["length"])
            self.assertEqual(
                ["inc", queried["offset"], queried["end_offset"]], queried["coordinates"]
            )

    def test_missing_corrupt_and_stale_indexes_rebuild_with_bad_tail(self):
        """Every unusable snapshot is rebuilt; damaged bytes are never deleted."""
        good = self.store.append("knowledge", {"key": "stable", "value": 7}, status="valid")
        with self.inc.open("ab") as handle:
            handle.write(b'{"key":"broken","value":')
        bad_offset = self.inc.stat().st_size - len(b'{"key":"broken","value":')
        baseline = self.store.query("knowledge", include_corrupt=True)
        self.assertEqual(1, baseline["corrupt_count"])
        bad = baseline["corrupt_records"][0]
        self.assertEqual(bad_offset, bad["offset"])
        self.assertFalse(bad["complete_line"])
        self.assertEqual(bad["raw_bytes"], bad["end_offset"] - bad["offset"])
        bad_bytes = self.inc.read_bytes()[bad["offset"]:bad["end_offset"]]

        # Delete a valid index: automatic recovery produces equivalent output.
        self.index.unlink()
        recovered = self.store.query("knowledge", include_corrupt=True)
        self.assertTrue(recovered["index_used"])
        self.assertEqual(baseline["records"], recovered["records"])
        self.assertEqual(baseline["corrupt_records"], recovered["corrupt_records"])
        self.assertTrue(self.index.exists())
        snapshot = json.loads(self.index.read_text(encoding="utf-8"))
        self.assertEqual(2, snapshot["record_count"])
        self.assertEqual(1, snapshot["corrupt_count"])
        self.assertEqual("inc", snapshot["records"][1]["file_role"])

        # Corrupt both JSON and coordinates/checksums in separate rounds.
        for damaged_text in ("{not json", canonical_json({**snapshot, "record_count": 999})):
            self.index.write_text(damaged_text, encoding="utf-8")
            healed = self.store.query("knowledge", include_corrupt=True)
            self.assertEqual(baseline["corrupt_records"], healed["corrupt_records"])
            self.assertEqual(good["record_id"], healed["records"][0]["record_id"])
            self.assertTrue(self.index.exists())
            rebuilt = json.loads(self.index.read_text(encoding="utf-8"))
            self.assertEqual(2, rebuilt["record_count"])

        # A source append makes the old snapshot stale before the next query.
        updated = self.store.append("knowledge", {"key": "stable", "value": 8}, status="active")
        stale_recovered = self.store.query("knowledge", logical_key="stable")
        self.assertEqual(8, stale_recovered["records"][0]["record"]["value"])
        self.assertEqual(updated["record_id"], stale_recovered["records"][0]["record_id"])
        self.assertEqual(3, json.loads(self.index.read_text(encoding="utf-8"))["record_count"])
        self.assertEqual(bad_bytes, self.inc.read_bytes()[bad["offset"]:bad["end_offset"]])

        # Appending after the bad tail inserts a boundary without removing it.
        after = self.store.append("knowledge", {"key": "stable", "value": 9}, status="active")
        self.assertGreater(after["offset"], bad["end_offset"])
        final = self.store.query("knowledge", include_corrupt=True)
        self.assertEqual(9, final["records"][0]["record"]["value"])
        self.assertEqual(1, final["corrupt_count"])
        self.assertIn(bad_bytes, self.inc.read_bytes())

    def test_default_history_and_explicit_views_match_streaming(self):
        """Indexed selection preserves status filtering and explicit nondefault use."""
        v1 = self.store.append("knowledge", {"key": "k", "value": 1}, status="valid", source="s1")
        pending = self.store.append("knowledge", {"key": "k", "value": 2}, status="pending_validation", source="s2")
        quarantined = self.store.append("knowledge", {"key": "k", "value": 3}, status="quarantined", source="s3")
        rejected = self.store.append("knowledge", {"key": "k", "value": 4}, status="rejected", source="s4")
        active = self.store.append("knowledge", {"key": "k", "value": 5}, status="active", source="s5")
        other = self.store.append("knowledge", {"key": "other", "value": 6}, status="pending_validation")

        before = self.store.query("knowledge")
        explicit = self.store.get("knowledge", pending["record_id"], pending["record_version"])
        self.assertEqual(2, explicit["record"]["value"])
        self.assertEqual(pending["offset"], explicit["offset"])
        self.assertEqual(before, self.store.query("knowledge"))

        cases = [
            {"view": "default"},
            {"view": "all", "limit": 0},
            {"view": "explicit", "record_id": quarantined["record_id"], "limit": 0},
            {"view": "explicit", "record_id": rejected["record_id"], "limit": 0},
            {"view": "all", "status": "pending_validation", "limit": 0},
            {"view": "all", "source": "s5", "limit": 0},
            {"logical_key": "missing"},
        ]
        for options in cases:
            with self.subTest(options=options):
                indexed = self.store.query("knowledge", **options)
                streamed = self.store._query_streaming("knowledge", **{
                    "logical_key": options.get("logical_key"),
                    "record_id": options.get("record_id"),
                    "version": options.get("version"),
                    "source": options.get("source"),
                    "status": options.get("status"),
                    "view": options.get("view", "default"),
                    "include_corrupt": options.get("include_corrupt", False),
                    "limit": options.get("limit", 1000),
                })
                self.assertTrue(indexed["index_used"])
                self.assertEqual(streamed["records"], indexed["records"])
                self.assertEqual(streamed["corrupt_records"], indexed["corrupt_records"])
                self.assertEqual(0, indexed["jsonl_lines_scanned"])
                self.assertEqual(streamed["scanned_lines"], indexed["scanned_lines"])
                self.assertEqual(streamed["default_pointer_changed"], indexed["default_pointer_changed"])

        self.assertEqual([active["record_id"]], [row["record_id"] for row in before["records"] if row["logical_key"] == "k"])
        all_history = self.store.query("knowledge", view="all", limit=0)
        self.assertEqual(6, all_history["count"])
        by_id = {row["record_id"]: row for row in all_history["records"]}
        for appended in (v1, pending, quarantined, rejected, active, other):
            self.assertIn(appended["record_id"], by_id)

    def test_idempotency_survives_restart_and_conflict_appends_nothing(self):
        """Identical requests replay the first coordinate; changed content conflicts."""
        record = {"key": "idem", "frequency": 11, "nested": {"x": [1, 2]}}
        first = self.store.append(
            "knowledge", record, status="valid", source="api", idempotency_key="restart-key"
        )
        self.assertEqual(1, self._line_count())
        raw_before = self.inc.read_bytes()
        self.assertNotIn(b"restart-key", raw_before)

        # Use a fresh interpreter, not merely a new object, to prove that no
        # in-process idempotency cache is involved.
        code = """
import json, sys
from superintelligence.storage import RecordStore
root, record_json = sys.argv[1], sys.argv[2]
result = RecordStore(root).append(
    "knowledge", json.loads(record_json), status="valid", source="api",
    idempotency_key="restart-key",
)
print(json.dumps(result, ensure_ascii=False, sort_keys=True))
"""
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "python")}
        completed = subprocess.run(
            [sys.executable, "-c", code, str(self.root), json.dumps(record, ensure_ascii=False)],
            cwd=self.root,
            env=env,
            text=True,
            capture_output=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(0, completed.returncode, completed.stderr)
        second = json.loads(completed.stdout)
        self.assertEqual(first, second)
        for field in ("record_id", "record_version", "received_seq", "offset", "content_hash"):
            self.assertEqual(first[field], second[field], field)
        original = self.store.get("knowledge", first["record_id"])["record"]
        self.assertEqual(record, original["original_record"])
        self.assertEqual(raw_before, self.inc.read_bytes())
        self.assertEqual(1, self._line_count())

        # Returning the complete normalized envelope as the retry input must
        # not make allocated sequence metadata look like new content.
        stored_envelope = self.store.get("knowledge", first["record_id"])["record"]
        envelope_retry = RecordStore(self.root).append(
            "knowledge", stored_envelope, idempotency_key="restart-key"
        )
        self.assertEqual(first, envelope_retry)
        self.assertEqual(first["offset"], envelope_retry["offset"])
        self.assertEqual(raw_before, self.inc.read_bytes())

        conflicts = []
        for _ in range(2):
            with self.assertRaises(StableError) as caught:
                RecordStore(self.root).append(
                    "knowledge",
                    {**record, "frequency": 12},
                    status="valid",
                    source="api",
                    idempotency_key="restart-key",
                )
            self.assertEqual("IDEMPOTENCY_CONFLICT", caught.exception.code)
            self.assertEqual(first["record_id"], caught.exception.details["record_id"])
            self.assertEqual(first["offset"], caught.exception.details["offset"])
            conflicts.append(caught.exception.details)
        self.assertEqual(conflicts[0], conflicts[1])
        self.assertEqual(raw_before, self.inc.read_bytes())
        self.assertEqual(1, self._line_count())

        # The same content under another key is a distinct append.
        other_key = RecordStore(self.root).append(
            "knowledge", record, status="valid", source="api", idempotency_key="different-key"
        )
        self.assertNotEqual(first["record_id"], other_key["record_id"])
        self.assertEqual(2, self._line_count())
        history = RecordStore(self.root).query("knowledge", view="all", limit=0)
        self.assertEqual(2, history["count"])

    def test_append_streams_instead_of_using_metadata_scan(self):
        """Append's sequence/idempotency path never invokes the list-based scan."""
        for index in range(4):
            self.store.append("knowledge", {"key": f"k{index}", "value": index})
        with mock.patch.object(
            RecordStore, "_scan", side_effect=AssertionError("append must not collect index entries")
        ):
            appended = self.store.append("knowledge", {"key": "stream", "value": 1})
        self.assertEqual(5, appended["received_seq"])

        # Exercise the idempotent path independently with the same guard.
        self.store.append("knowledge", {"key": "idem-stream"}, idempotency_key="idem-stream")
        with mock.patch.object(
            RecordStore, "_scan", side_effect=AssertionError("idempotency lookup must stream")
        ), mock.patch.object(
            RecordStore, "next_seq", side_effect=AssertionError("idempotency pass owns sequence")
        ):
            duplicate = self.store.append(
                "knowledge", {"key": "idem-stream"}, idempotency_key="idem-stream"
            )
        self.assertEqual(duplicate["received_seq"], 6)
        self.assertEqual(1, self._line_count() - 5)


class ChineseBusinessStoreTests(unittest.TestCase):
    """Read the authoritative Chinese layout without creating runtime files."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def _entry(word: str, status: str = "pending_validation", enabled: bool = False) -> dict:
        return {
            word: {
                "schema_version": "1.0.0",
                "kind": "dictionary.entry",
                "status": status,
                "payload": {
                    "key": word,
                    "display_text": word,
                    "frequency": 0,
                    "frequency_source": "missing",
                    "flags": {"known": False, "enabled": enabled, "new_word": False},
                },
                "extensions": {"content_hash": "a" * 64, "validation_status": status},
            }
        }

    def _write_pair(self, main_records: list[dict], inc_records: list[dict] | None = None) -> None:
        for stem, records in (("数据", main_records), ("数据.inc", inc_records or [])):
            path = self.root / (stem if stem.endswith(".inc") else stem + ".json")
            with path.open("w", encoding="utf-8", newline="\n") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")

    def test_jsonl_word_keys_coordinates_and_main_inc_precedence(self):
        from superintelligence.business_store import BusinessRecordStore

        self._write_pair([self._entry("木", "valid", True)], [self._entry("林")])
        store = BusinessRecordStore(self.root)
        result = store.query("knowledge", logical_key="林", view="all")
        self.assertEqual(1, result["count"])
        row = result["records"][0]
        self.assertEqual("林", row["logical_key"])
        self.assertIsNone(row["record_id"])
        self.assertEqual("数据.inc", row["file"])
        self.assertEqual(1, row["line"])
        self.assertEqual(0, row["offset"])
        self.assertEqual(row["end_offset"] - row["offset"], row["length"])
        self.assertEqual("pending_validation", row["validation_status"])
        self.assertNotIn("logical_key", row["record"])
        # Pending/disabled records do not silently enter the default view.
        self.assertEqual(0, store.query("knowledge", logical_key="林")["count"])
        self.assertEqual(1, store.query("knowledge", logical_key="木")["count"])
        batch = store.get_many("knowledge", ["林", "木"], view="all")
        self.assertEqual({"林", "木"}, set(batch.keys()))
        self.assertEqual([], batch.read_plan["missing_keys"])
        self.assertFalse(batch.read_plan["binary_inode_claimed"])

    def test_business_root_write_guard_and_real_layout(self):
        from superintelligence.business_store import (
            BUSINESS_DATA_ROOT,
            BusinessRecordStore,
            ensure_writable_runtime_root,
            is_business_data_root,
            open_store,
        )

        self.assertTrue(is_business_data_root(BUSINESS_DATA_ROOT))
        with self.assertRaises(StableError) as caught:
            ensure_writable_runtime_root(BUSINESS_DATA_ROOT)
        self.assertEqual("STORAGE_ROOT_INVALID", caught.exception.code)
        with self.assertRaises(StableError):
            BusinessRecordStore(BUSINESS_DATA_ROOT).append("knowledge", {})
        self.assertIsInstance(open_store(BUSINESS_DATA_ROOT), BusinessRecordStore)
        files = sorted(path.name for path in BUSINESS_DATA_ROOT.iterdir())
        self.assertEqual(15, len(files), files)
        for stem in ("数据", "规则", "逻辑", "记忆", "日志"):
            for suffix in (".json", ".inc", ".inode"):
                self.assertIn(stem + suffix, files)
        # Small authoritative files are fully readable in unit tests.
        logic = BusinessRecordStore(BUSINESS_DATA_ROOT).query("logic", view="all", limit=0)
        self.assertEqual(6, logic["count"])
        rule = BusinessRecordStore(BUSINESS_DATA_ROOT).query("rule", view="all", limit=0)
        self.assertEqual(1, rule["count"])
        # No English index/lock/runtime artifacts were introduced by queries.
        after = sorted(path.name for path in BUSINESS_DATA_ROOT.iterdir())
        self.assertEqual(files, after)


if __name__ == "__main__":
    unittest.main()
