"""Focused closure probes for E2E-01/02/16/22 storage capabilities.

These tests exercise real JSONL coordinates, derived JSON metadata, snapshot
import/export, crash-window recovery and the JSON shift-group sidecar.  They
do not modify acceptance coverage files and do not claim a binary ``.inode``
format or field-level schemas that are not present in the repository.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence import spacetime  # noqa: E402
from superintelligence.adapters import (  # noqa: E402
    load_shift_groups,
    organize_shift,
    restore_shift,
)
from superintelligence.contracts import StableError, canonical_json  # noqa: E402
from superintelligence.segmentation import segment  # noqa: E402
from superintelligence.storage import INDEX_VERSION, RecordStore  # noqa: E402


class StorageFinalTestBase(unittest.TestCase):
    """Isolated disk root for every test."""

    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.store = RecordStore(self.root)

    def envelope(self, kind: str, memory_id: str, payload: dict) -> dict:
        """Build a schema-complete original memory envelope."""
        return {
            "schema_version": "1.0.0",
            "kind": kind,
            "id": memory_id,
            "payload": payload,
            "extensions": {"test": "e2e-storage-final"},
        }


class E2E01IndexReadEffectsTests(StorageFinalTestBase):
    def test_first_char_hash_trie_injected_reader_and_coordinate_equivalence(self):
        originals = {
            "苹果": {"key": "苹果", "frequency": 12},
            "苹果派": {"key": "苹果派", "frequency": 4},
            "香蕉": {"key": "香蕉", "frequency": 7},
            "a": {"key": "a", "frequency": 1},
        }
        appended = {
            key: self.store.append("knowledge", value, status="active", source="e2e01")
            for key, value in originals.items()
        }
        self.store.query("knowledge", limit=0)
        index = json.loads((self.root / "knowledge.index.json").read_text(encoding="utf-8"))
        self.assertEqual(INDEX_VERSION, index["index_version"])
        self.assertIn("苹", index["key_index"]["roots"])
        self.assertEqual("first_codepoint_then_sha256_hex_trie_v1", index["key_index"]["scheme"])

        reads: list[dict] = []

        def accounting_reader(path: Path, offset: int, length: int) -> bytes:
            reads.append({"path": path.name, "offset": offset, "length": length})
            with path.open("rb") as handle:
                handle.seek(offset)
                return handle.read(length)

        observed_store = RecordStore(self.root, reader=accounting_reader)
        result = observed_store.query(
            "knowledge", logical_key="苹果", observe_reads=True,
        )
        self.assertEqual(1, result["count"])
        self.assertEqual(appended["苹果"]["record_id"], result["records"][0]["record_id"])
        effects = result["read_effects"]
        self.assertGreaterEqual(effects["index_calls"], 1)
        self.assertEqual(1, effects["record_calls"])
        self.assertGreater(effects["index_bytes"], 0)
        self.assertGreater(effects["record_bytes"], 0)
        self.assertEqual(0, effects["stream_calls"])
        self.assertEqual(0, result["jsonl_lines_scanned"])
        self.assertTrue(result["read_plan"]["first_char_lookup"])
        self.assertFalse(result["read_plan"]["binary_inode_claimed"])
        self.assertEqual(9, len(effects["nodes"]))
        self.assertTrue(all(node["found"] for node in effects["nodes"]))
        self.assertTrue(any(read["offset"] == appended["苹果"]["offset"] for read in reads))

        missing = observed_store.query("knowledge", logical_key="不存在", observe_reads=True)
        self.assertEqual(0, missing["count"])
        self.assertEqual(0, missing["read_effects"]["record_calls"])
        self.assertFalse(missing["read_effects"]["nodes"][0]["found"])

        # Every explicit coordinate read returns exactly the original record
        # bytes and hash; the index never substitutes an in-memory payload.
        explicit = observed_store.get(
            "knowledge", appended["苹果"]["record_id"], appended["苹果"]["record_version"],
        )
        raw_path = self.root / explicit["file"]
        with raw_path.open("rb") as handle:
            handle.seek(explicit["offset"])
            raw = handle.read(explicit["end_offset"] - explicit["offset"])
        self.assertEqual(explicit["raw_sha256"], hashlib.sha256(raw).hexdigest())
        self.assertEqual(originals["苹果"], explicit["record"]["original_record"])

    def test_trie_tamper_falls_back_to_verified_streaming(self):
        first = self.store.append("knowledge", {"key": "苹果", "value": 1}, status="active")
        baseline = self.store.query("knowledge", logical_key="苹果")
        index_path = self.root / "knowledge.index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        # Valid outer digest but incorrect trie: semantic validation rejects it.
        index["key_index"]["roots"]["苹"]["children"] = {}
        index["index_sha256"] = RecordStore._index_digest(
            index["files"], index["records"], index["default"], index["key_index"]
        )
        index_path.write_text(canonical_json(index), encoding="utf-8")
        healed = self.store.query("knowledge", logical_key="苹果", observe_reads=True)
        self.assertEqual(first["record_id"], healed["records"][0]["record_id"])
        self.assertEqual(baseline["records"][0]["record"], healed["records"][0]["record"])
        self.assertEqual(0, healed["read_effects"]["fallbacks"])
        self.assertGreaterEqual(healed["read_effects"]["index_calls"], 2)
        rebuilt = json.loads(index_path.read_text(encoding="utf-8"))
        self.assertNotEqual({}, rebuilt["key_index"]["roots"]["苹"]["children"])


class E2E02CompactionSnapshotTests(StorageFinalTestBase):
    def test_compact_merge_dedup_and_snapshot_restore_query_equivalence(self):
        first = self.store.append(
            "knowledge", {"key": "k", "frequency": 1}, status="active",
            source="v1", record_id="k-v1", version="1",
        )
        second = self.store.append(
            "knowledge", {"key": "k", "frequency": 2}, status="active",
            source="v2", idempotency_key="update-2",
        )
        duplicate = self.store.append(
            "knowledge", {"key": "k", "frequency": 2}, status="active",
            source="v2", idempotency_key="update-2",
        )
        self.assertEqual(second["record_id"], duplicate["record_id"])
        pending = self.store.append(
            "knowledge", {"key": "k", "frequency": 99},
            status="pending_validation", source="pending",
        )
        other = self.store.append(
            "knowledge", {"key": "other", "frequency": 5}, status="valid",
        )
        with (self.root / "knowledge.inc").open("ab") as handle:
            handle.write(b'{"key":"k","frequency":')

        options = [
            {},
            {"logical_key": "k"},
            {"view": "all", "limit": 0, "include_corrupt": True},
            {"view": "explicit", "record_id": pending["record_id"], "limit": 0},
            {"view": "raw", "limit": 0},
            {"source": "v2", "view": "all", "limit": 0},
            {"status": "pending_validation", "view": "all", "limit": 0},
        ]
        before = [self.store.query("knowledge", **option) for option in options]
        many_before = self.store.get_many("knowledge", ["k", "other", "missing"])
        original_main = (self.root / "knowledge.jsonl").read_bytes() if (self.root / "knowledge.jsonl").exists() else b""
        original_inc = (self.root / "knowledge.inc").read_bytes()

        compacted = self.store.compact("knowledge")
        self.assertEqual(2, compacted["default_keys"])
        self.assertEqual(2, compacted["compacted_records"])
        self.assertGreater(compacted["source_records"], compacted["compacted_records"])
        self.assertTrue(compacted["originals_retained"])
        after = [self.store.query("knowledge", **option) for option in options]
        for name, expected, actual in zip([str(option) for option in options], before, after, strict=True):
            with self.subTest(query=name):
                self.assertEqual(expected["records"], actual["records"])
                self.assertEqual(expected["corrupt_records"], actual["corrupt_records"])
        self.assertEqual(many_before, self.store.get_many("knowledge", ["k", "other", "missing"]))
        self.assertEqual(second["record_id"], self.store.query("knowledge", logical_key="k")["records"][0]["record_id"])
        self.assertEqual(original_main, (self.root / "knowledge.jsonl").read_bytes() if (self.root / "knowledge.jsonl").exists() else b"")
        self.assertEqual(original_inc, (self.root / "knowledge.inc").read_bytes())
        self.assertFalse(self.store.compact("knowledge")["changed"])

        snapshot = self.root / "snapshot"
        exported = self.store.export_snapshot(snapshot, "knowledge")
        self.assertTrue(exported["complete"])
        self.assertTrue(RecordStore.verify_snapshot(snapshot)["valid"])
        restored_root = self.root / "restored"
        restored = RecordStore.import_snapshot(snapshot, restored_root)
        restored_results = [restored.query("knowledge", **option) for option in options]
        for expected, actual in zip(after, restored_results, strict=True):
            self.assertEqual(expected["records"], actual["records"])
            self.assertEqual(expected["corrupt_records"], actual["corrupt_records"])
        self.assertEqual(many_before, restored.get_many("knowledge", ["k", "other", "missing"]))
        self.assertEqual(
            self.store.get("knowledge", first["record_id"], "1")["record"],
            restored.get("knowledge", first["record_id"], "1")["record"],
        )
        self.assertEqual(
            self.store.get("knowledge", pending["record_id"], pending["record_version"])["record"],
            restored.get("knowledge", pending["record_id"], pending["record_version"])["record"],
        )
        self.assertEqual(other["record_id"], restored.query("knowledge", logical_key="other")["records"][0]["record_id"])


class E2E16MemoryRecoverySchemaTests(StorageFinalTestBase):
    def test_unknown_write_error_then_idempotent_recovery_without_duplicate(self):
        envelope = self.envelope("segment.result", "mem-crash", {"text": "a\nb", "tokens": []})
        real_append_line = RecordStore._append_line
        injected = {"fail": True}

        def crash_after_write(path: Path, line: str) -> int:
            offset = real_append_line(path, line)
            if injected["fail"]:
                injected["fail"] = False
                raise OSError("simulated lost fsync acknowledgement after write")
            return offset

        with mock.patch.object(RecordStore, "_append_line", side_effect=crash_after_write):
            with self.assertRaises(StableError) as caught:
                self.store.append_memory(
                    envelope, idempotency_key="crash-key", source="e2e16",
                )
        error = caught.exception
        self.assertEqual("STORAGE_IO_ERROR", error.code)
        self.assertTrue(error.details["outcome_unknown"])
        self.assertTrue(error.details["may_have_appended"])
        self.assertNotIn("memory_ref", error.as_dict())
        self.assertEqual(1, len(self.store.query("memory", view="all", limit=0)["records"]))

        recovered = RecordStore(self.root).append_memory(
            envelope, idempotency_key="crash-key", recover=True, source="e2e16",
        )
        self.assertTrue(recovered["recovered"])
        self.assertTrue(recovered["duplicate"])
        self.assertTrue(recovered["memory_ref"]["recovered_after_unknown_write"])
        self.assertFalse(recovered["memory_ref"]["write_performed"])
        self.assertTrue(recovered["memory_ref"]["coordinates"])
        self.assertEqual(envelope, self.store.get_memory(
            seq=recovered["memory_ref"]["received_seq"],
        )["envelope"])
        raw = (self.root / "memory.jsonl").read_bytes()
        replay = RecordStore(self.root).append_memory(
            envelope, idempotency_key="crash-key", source="e2e16",
        )
        self.assertTrue(replay["duplicate"])
        self.assertTrue(replay["memory_ref"]["idempotent_replay"])
        self.assertEqual(raw, (self.root / "memory.jsonl").read_bytes())
        self.assertEqual(1, len(self.store.query("memory", view="all", limit=0)["records"]))

    def test_recover_without_key_by_content_and_conflict_does_not_append(self):
        envelope = self.envelope("spacetime.result", "mem-no-key", {"result": {"values": [1]}})
        with mock.patch.object(RecordStore, "_append_line", side_effect=OSError("write unknown")):
            with self.assertRaises(StableError) as caught:
                self.store.append_memory(envelope)
        self.assertTrue(caught.exception.details["outcome_unknown"])
        # This injected failure happens before any bytes; recovery finds none
        # and therefore may perform the first real append exactly once.
        result = self.store.append_memory(envelope, recover=True)
        self.assertFalse(result["recovered"])
        self.assertEqual(1, len(self.store.query("memory", view="all", limit=0)["records"]))

        keyed = self.envelope("task.result", "mem-idem", {"answer": 1})
        self.store.append_memory(keyed, idempotency_key="same")
        before = (self.root / "memory.jsonl").read_bytes()
        with self.assertRaises(StableError) as caught:
            self.store.append_memory(
                {**keyed, "payload": {"answer": 2}}, idempotency_key="same",
            )
        self.assertEqual("IDEMPOTENCY_CONFLICT", caught.exception.code)
        self.assertEqual(before, (self.root / "memory.jsonl").read_bytes())

    def test_kind_specific_schema_validation_and_explicit_legacy_tail_policy(self):
        segment_result = segment({"text": "苹果", "dictionary": [
            {"key": "苹果", "frequency": 9},
        ]})
        segment_envelope = self.envelope("segment.result", "schema-segment", segment_result)
        accepted = self.store.append_memory(segment_envelope, strict_schema=True)
        self.assertEqual("segment.result.payload.v1", accepted["schema_validation"]["schema"])
        self.assertTrue(accepted["schema_validation"]["complete_result_schema"])

        scene = {"time": {"dimension": 1, "values": [1]}, "space": {"dimension": 1, "values": [2]}}
        spacetime_result = spacetime.add_subtract(
            {"a": scene, "b": scene, "side": "time"}, "add",
        )
        space_envelope = self.envelope("spacetime.result", "schema-space", spacetime_result)
        accepted_space = self.store.append_memory(space_envelope, strict_schema=True)
        self.assertEqual("spacetime.result.payload.v1", accepted_space["schema_validation"]["schema"])

        stable_error = StableError("E2E_TEST", "known error", "/payload/text", details={"x": 1}).as_dict()
        error_envelope = self.envelope("error", "schema-error", {"error": stable_error})
        accepted_error = self.store.append_memory(error_envelope, strict_schema=True)
        self.assertEqual("error-envelope", accepted_error["schema_validation"]["schema"])

        invalid_segment = self.envelope("segment.result", "bad-segment", {"text": "x"})
        with self.assertRaises(StableError) as caught:
            self.store.append_memory(invalid_segment, strict_schema=True)
        self.assertEqual("SCHEMA_VALIDATION_FAILED", caught.exception.code)
        self.assertEqual("/payload/tokens", caught.exception.path)
        self.assertEqual(3, len(self.store.query("memory", view="all", limit=0)["records"]))

        legacy = {"kind": "error", "id": "legacy-error", "payload": {
            "error": {"code": "LEGACY", "message": "old partial error"},
        }}
        legacy_result = self.store.append_memory(legacy)
        self.assertTrue(legacy_result["schema_validation"]["legacy_partial_error"])
        self.assertFalse(legacy_result["schema_validation"]["complete_result_schema"])
        with self.assertRaises(StableError) as strict:
            self.store.append_memory({**legacy, "id": "strict-legacy"}, strict_schema=True)
        self.assertEqual("SCHEMA_VALIDATION_FAILED", strict.exception.code)
        self.assertIn("/payload/error/retryable", [issue["path"] for issue in strict.exception.details["issues"]])

        # Damaged tails may consume physical sequence numbers.  The policy is
        # explicit and does not claim gap-free sequences.
        with (self.root / "memory.jsonl").open("ab") as handle:
            handle.write(b'{"half":')
        after = self.store.append_memory(self.envelope("task.result", "after-tail", {"ok": True}))
        self.assertFalse(after["contiguous_after_damage"])
        self.assertIn("gap-free", after["limitation"])
        self.assertGreater(after["memory_ref"]["received_seq"], 3)
        self.assertEqual(after["memory_ref"]["received_seq"], self.store.get_memory(
            seq=after["memory_ref"]["received_seq"],
        )["memory_ref"]["received_seq"])


class E2E22DiskShiftTests(StorageFinalTestBase):
    def _append_records(self) -> list[dict]:
        values = [-5, -1, 3, 2**80 + 3]
        refs = []
        for index, value in enumerate(values):
            result = self.store.append(
                "knowledge", {"key": "group-a", "frequency": value, "ordinal": index},
                status="active", source=f"shift-{index}",
            )
            stored = self.store.get("knowledge", result["record_id"], result["record_version"])
            refs.append({
                "record_id": result["record_id"],
                "record_version": result["record_version"],
                "coordinates": stored["coordinates"],
                "offset": stored["offset"],
            })
        return refs

    def test_grouped_persistence_signed_negative_outliers_and_original_refs(self):
        refs = self._append_records()
        before = self.store.query("knowledge")
        organized = organize_shift({
            "root": self.root,
            "category": "knowledge",
            "records": [
                {
                    "logical_key": "group-a",
                    "value": value,
                    "original_ref": ref,
                }
                for value, ref in zip([-5, -1, 3, 2**80 + 3], refs, strict=True)
            ],
            "mode": "lossless",
            "base": -10,
            "shift": 1,
        })
        self.assertTrue(organized["persisted"])
        self.assertEqual(1, organized["group_count"])
        self.assertEqual(4, organized["value_count"])
        group = organized["groups"][0]
        self.assertEqual(-10, group["base"])
        self.assertEqual(1, group["shift"])
        self.assertEqual(1, group["mask"])
        self.assertEqual([-5, -1, 3, 2**80 + 3], group["original_values"])
        self.assertEqual(refs, group["original_refs"])
        self.assertEqual([2, 4, 6, 2**79 + 6], group["stored"])
        self.assertEqual([1, 1, 1, 1], group["remainders"])
        self.assertEqual([-5, -1, 3, 2**80 + 3], restore_shift(group)["values"])
        self.assertEqual([], group["negative_deltas"])
        self.assertFalse(any(value < 0 for value in group["stored"]))

        loaded = load_shift_groups(self.root, category="knowledge", logical_key="group-a")
        self.assertEqual(1, loaded["count"])
        self.assertEqual([-5, -1, 3, 2**80 + 3], loaded["groups"][0]["restored_values"])
        self.assertTrue((self.root / "shift-groups.json").is_file())
        self.assertEqual(before["records"], self.store.query("knowledge")["records"])
        manifest = json.loads((self.root / "shift-groups.json").read_text(encoding="utf-8"))
        self.assertEqual(group["base"], manifest["groups"][0]["base"])
        self.assertEqual(group["shift"], manifest["groups"][0]["shift"])
        self.assertEqual(group["width"], manifest["groups"][0]["width"])
        self.assertEqual(group["mask"], manifest["groups"][0]["mask"])

        # A base above the minimum must not wrap negative deltas.
        negative = organize_shift({"values": [-10, -5, 3], "base": 0, "shift": 1})
        self.assertEqual([-10, -5, 3], negative["restored"])
        self.assertTrue(negative["negative_deltas"])
        self.assertEqual([-5, -3, 1], negative["stored"])
        self.assertEqual([0, 1, 1], negative["remainders"])

        approximate = organize_shift({
            "values": [11, 14], "shift": 1, "mode": "approximate",
            "original_refs": ["r1", "r2"],
        })
        self.assertEqual([11, 13], approximate["restored"])
        self.assertEqual([11, 14], restore_shift({**approximate, "exact": True})["values"])
        self.assertEqual(["r1", "r2"], approximate["original_refs"])

    def test_legacy_v2_index_and_pre_shift_snapshot_compatibility(self):
        appended = self.store.append(
            "knowledge", {"key": "legacy", "value": 11}, status="active",
        )
        self.store.query("knowledge", limit=0)
        index_path = self.root / "knowledge.index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))
        index.pop("key_index")
        index["index_version"] = 2
        index["index_sha256"] = RecordStore._index_digest(
            index["files"], index["records"], index["default"]
        )
        index_path.write_text(canonical_json(index), encoding="utf-8")
        legacy = self.store._read_usable_index("knowledge")
        self.assertIsNotNone(legacy)
        self.assertEqual(2, legacy["index_version"])
        queried = self.store.query("knowledge", logical_key="legacy")
        self.assertEqual(appended["record_id"], queried["records"][0]["record_id"])
        self.assertEqual(INDEX_VERSION, json.loads(index_path.read_text(encoding="utf-8"))["index_version"])

        old_snapshot = self.root / "old-snapshot"
        self.store.export_snapshot(old_snapshot)
        organize_shift({"root": self.root, "groups": [{
            "category": "knowledge", "logical_key": "legacy", "values": [11],
        }]})
        self.assertTrue((self.root / "shift-groups.json").is_file())
        self.store.restore_snapshot(old_snapshot, overwrite=True)
        self.assertFalse((self.root / "shift-groups.json").exists())
        restored = self.store.query("knowledge", logical_key="legacy")
        self.assertEqual(appended["record_id"], restored["records"][0]["record_id"])
        self.assertEqual(11, restored["records"][0]["record"]["original_record"]["value"])

    def test_snapshot_compatibility_and_failed_commit_rollback(self):
        refs = self._append_records()
        before = self.store.query("knowledge", logical_key="group-a")
        first = organize_shift({
            "root": self.root, "groups": [{
                "category": "knowledge", "logical_key": "group-a",
                "values": [-5, -1, 3], "shift": 1,
                "original_refs": refs[:3],
            }],
        })
        self.assertTrue(first["persisted"])
        old_raw = (self.root / "shift-groups.json").read_bytes()

        snapshot = self.root / "shift-snapshot"
        exported = self.store.export_snapshot(snapshot)
        self.assertTrue(exported["complete"])
        self.assertTrue(any(item["path"] == "shift-groups.json" for item in json.loads(
            (snapshot / "snapshot.manifest.json").read_text(encoding="utf-8")
        )["files"]))
        restored_root = self.root / "restored"
        restored_store = RecordStore.import_snapshot(snapshot, restored_root)
        self.assertEqual(
            before["records"], restored_store.query("knowledge", logical_key="group-a")["records"],
        )
        restored_groups = load_shift_groups(restored_root)
        self.assertEqual(1, restored_groups["count"])
        self.assertEqual([-5, -1, 3], restored_groups["groups"][0]["restored_values"])

        # Inject a validation failure after the new manifest has been published.
        # The old sidecar bytes and original default query must be restored.
        with mock.patch.object(
            RecordStore, "query", side_effect=StableError("STORAGE_READ_FAILED", "injected post-commit verification failure", "/"),
        ):
            with self.assertRaises(StableError) as caught:
                organize_shift({
                    "root": self.root, "groups": [{
                        "category": "knowledge", "logical_key": "group-a",
                        "values": [7, 9], "shift": 1,
                    }],
                })
        self.assertEqual("STORAGE_READ_FAILED", caught.exception.code)
        self.assertEqual(old_raw, (self.root / "shift-groups.json").read_bytes())
        self.assertEqual(first["manifest_sha256"], load_shift_groups(self.root)["manifest_sha256"])
        self.assertEqual(before["records"], self.store.query("knowledge", logical_key="group-a")["records"])

        # Tampering with the authenticated sidecar is reported, not ignored.
        manifest_path = self.root / "shift-groups.json"
        tampered = json.loads(manifest_path.read_text(encoding="utf-8"))
        tampered["groups"][0]["base"] = 999
        manifest_path.write_text(canonical_json(tampered) + "\n", encoding="utf-8")
        with self.assertRaises(StableError) as corrupt:
            load_shift_groups(self.root)
        self.assertEqual("RECORD_HASH_MISMATCH", corrupt.exception.code)


if __name__ == "__main__":
    unittest.main()
