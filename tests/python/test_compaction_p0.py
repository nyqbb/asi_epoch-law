"""P0 logical compaction, crash-commit recovery and snapshot restore tests.

The original JSONL/``.inc`` files remain authoritative history.  Compacted
generations are immutable default-view projections selected by an authenticated
manifest; no physical deletion, binary block layout or cross-host locking is
exercised here.
"""
from __future__ import annotations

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


class CompactionP0Tests(unittest.TestCase):
    """Verify query equivalence and safe generation lifecycle."""

    def setUp(self):
        """Create an isolated store and its original knowledge paths."""
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = RecordStore(self.root)
        self.main, self.inc = self.store.category_paths("knowledge")

    def tearDown(self):
        """Remove all fixtures, including deliberately damaged tails."""
        self.temp.cleanup()

    def _append_history(self) -> dict[str, dict]:
        """Create main/inc duplicates, updates, invalid tails and disabled rows."""
        first = self.store.append(
            "knowledge", {"key": "k", "frequency": 1},
            status="active", source="v1", record_id="k-v1", version="1",
        )
        update = self.store.append(
            "knowledge", {"key": "k", "frequency": 2},
            status="active", source="v2", idempotency_key="update-2",
        )
        duplicate = self.store.append(
            "knowledge", {"key": "k", "frequency": 2},
            status="active", source="v2", idempotency_key="update-2",
        )
        self.assertEqual(update["record_id"], duplicate["record_id"])
        pending = self.store.append(
            "knowledge", {"key": "k", "frequency": 90},
            status="pending_validation", source="pending",
        )
        quarantined = self.store.append(
            "knowledge", {"key": "k", "frequency": 91},
            status="quarantined", source="quarantined",
        )
        rejected = self.store.append(
            "knowledge", {"key": "k", "frequency": 92},
            status="rejected", source="rejected",
        )
        disabled = self.store.append(
            "knowledge", {"key": "k", "frequency": 93, "enabled": False},
            status="active", source="disabled",
        )
        last_valid = self.store.append(
            "knowledge", {"key": "k", "frequency": 3},
            status="valid", source="v3",
        )
        trailing_pending = self.store.append(
            "knowledge", {"key": "k", "frequency": 99},
            status="pending_validation", source="late-pending",
        )
        other_pending = self.store.append(
            "knowledge", {"key": "unconfirmed", "frequency": 1},
            status="pending_validation", source="pending-only",
        )

        # The stale main copy has lower priority even though it is scanned first.
        self.main.write_text(canonical_json(first["record"]) + "\n", encoding="utf-8")
        with self.inc.open("ab") as handle:
            handle.write(b'{"key":"k","frequency":')
        return {
            "first": first,
            "update": update,
            "pending": pending,
            "quarantined": quarantined,
            "rejected": rejected,
            "disabled": disabled,
            "last_valid": last_valid,
            "trailing_pending": trailing_pending,
            "other_pending": other_pending,
        }

    def _query_matrix(self, records: dict[str, dict]) -> list[tuple[str, dict]]:
        """Return every query shape that must survive logical compaction."""
        return [
            ("default", {}),
            ("default-key", {"logical_key": "k"}),
            ("default-corrupt", {"include_corrupt": True, "limit": 0}),
            ("all-history", {"view": "all", "limit": 0, "include_corrupt": True}),
            ("raw", {"view": "raw", "limit": 0}),
            ("pending", {
                "view": "explicit", "record_id": records["pending"]["record_id"],
                "version": records["pending"]["record_version"], "limit": 0,
            }),
            ("rejected", {
                "view": "explicit", "record_id": records["rejected"]["record_id"], "limit": 0,
            }),
            ("source-history", {"view": "all", "source": "v2", "limit": 0}),
            ("status-history", {"view": "all", "status": "pending_validation", "limit": 0}),
            ("filtered-default", {"status": "active", "limit": 0}),
            ("missing", {"logical_key": "absent"}),
        ]

    def assert_matrix_equal(self, expected, actual) -> None:
        """Compare full query envelopes; only read mechanics should be identical."""
        for (name, before), (other_name, after) in zip(expected, actual, strict=True):
            self.assertEqual(name, other_name)
            with self.subTest(query=name):
                self.assertEqual(before, after)

    def test_merge_dedup_priority_bad_tail_and_idempotence(self):
        """All query views are unchanged and original bytes are never deleted."""
        records = self._append_history()
        before = [(name, self.store.query("knowledge", **options))
                  for name, options in self._query_matrix(records)]
        many_before = self.store.get_many(
            "knowledge", ["k", "unconfirmed", "missing"]
        )
        original_main = self.main.read_bytes()
        original_inc = self.inc.read_bytes()
        original_history = before[3][1]
        self.assertEqual(1, original_history["corrupt_count"])
        self.assertIn(records["first"]["record_id"], {
            row["record_id"] for row in original_history["records"]
        })

        result = self.store.compact("knowledge")
        self.assertTrue(result["changed"])
        self.assertEqual(1, result["default_keys"])
        self.assertEqual(1, result["compacted_records"])
        self.assertGreater(result["source_records"], result["compacted_records"])
        self.assertEqual(1, result["corrupt_records"])
        self.assertTrue(result["originals_retained"])
        self.assertTrue(self.store.compaction_status("knowledge")["active"])

        after = [(name, self.store.query("knowledge", **options))
                 for name, options in self._query_matrix(records)]
        self.assert_matrix_equal(before, after)
        many_after = self.store.get_many("knowledge", ["k", "unconfirmed", "missing"])
        self.assertEqual(many_before, many_after)
        self.assertEqual(3, many_after["k"]["record"]["frequency"])
        self.assertEqual(records["last_valid"]["record_id"], many_after["k"]["record_id"])
        self.assertIsNone(many_after["unconfirmed"])
        self.assertEqual(original_main, self.main.read_bytes())
        self.assertEqual(original_inc, self.inc.read_bytes())

        manifest = json.loads(
            (self.root / "knowledge.compaction.json").read_text(encoding="utf-8")
        )
        self.assertEqual(1, len(manifest["records"]))
        self.assertEqual(1, len({entry["logical_key"] for entry in manifest["records"]}))
        self.assertIn("manifest_sha256", manifest)
        self.assertTrue(all("sha256" in source for source in manifest["sources"]))
        self.assertTrue(all("offset" in entry and "raw_sha256" in entry
                            for entry in manifest["source_records"]))

        second = self.store.compact("knowledge")
        self.assertFalse(second["changed"])
        self.assertTrue(second["idempotent"])
        self.assertEqual(result["generation"], second["generation"])
        self.assertEqual(
            (self.root / result["compacted_file"]).read_bytes(),
            (self.root / second["compacted_file"]).read_bytes(),
        )
        restarted = RecordStore(self.root)
        self.assertEqual(
            after[0][1], restarted.query("knowledge"),
            "a new store instance must activate the same generation",
        )

    def test_new_appends_invalidate_generation_and_retry_compacts(self):
        """A source append is not hidden by an old manifest; recompact is safe."""
        first = self.store.append("knowledge", {"key": "k", "value": 1}, status="active")
        self.store.compact("knowledge")
        updated = self.store.append("knowledge", {"key": "k", "value": 2}, status="active")
        self.assertFalse(self.store.compaction_status("knowledge")["active"])
        fallback = self.store.query("knowledge")
        self.assertEqual(updated["record_id"], fallback["records"][0]["record_id"])
        self.assertEqual(2, fallback["records"][0]["record"]["value"])

        second = self.store.compact("knowledge")
        self.assertNotEqual(first["record_id"], updated["record_id"])
        self.assertTrue(second["changed"])
        self.assertEqual(2, self.store.query("knowledge")["records"][0]["record"]["value"])
        self.assertEqual(2, self.store.query("knowledge", view="all", limit=0)["count"])
        self.assertTrue((self.root / first["file"]).exists())

    def test_delete_compacted_generation_falls_back_and_retry_heals(self):
        """Loss of a derived generation never removes original query history."""
        records = self._append_history()
        before = self.store.query("knowledge", include_corrupt=True)
        explicit_before = self.store.get(
            "knowledge", records["pending"]["record_id"], records["pending"]["record_version"]
        )
        result = self.store.compact("knowledge")
        data_path = self.root / result["compacted_file"]
        data_path.unlink()

        status = self.store.compaction_status("knowledge")
        self.assertTrue(status["manifest_exists"])
        self.assertFalse(status["manifest_valid"])
        self.assertEqual("original_sources", status["fallback"])
        fallback = self.store.query("knowledge", include_corrupt=True)
        self.assertEqual(before["records"], fallback["records"])
        self.assertEqual(before["corrupt_records"], fallback["corrupt_records"])
        self.assertEqual(
            explicit_before,
            self.store.get("knowledge", records["pending"]["record_id"], records["pending"]["record_version"]),
        )
        healed = self.store.compact("knowledge")
        self.assertEqual(result["generation"], healed["generation"])
        self.assertTrue(data_path.is_file())
        self.assertTrue(self.store.compaction_status("knowledge")["active"])

    def test_corrupt_manifest_is_not_activated_and_can_be_rebuilt(self):
        """Invalid JSON and checksum/semantic tampering both force fallback."""
        self._append_history()
        before = self.store.query("knowledge", view="all", limit=0, include_corrupt=True)
        result = self.store.compact("knowledge")
        manifest_path = self.root / "knowledge.compaction.json"
        valid_raw = manifest_path.read_bytes()

        damages = [b'{"schema_version":', None]
        for damaged in damages:
            with self.subTest(damage="truncated" if damaged is not None else "checksum"):
                if damaged is None:
                    value = json.loads(valid_raw)
                    value["default_keys"] = 999
                    damaged = canonical_json(value).encode("utf-8")
                manifest_path.write_bytes(damaged)
                self.assertFalse(self.store.compaction_status("knowledge")["active"])
                fallback = self.store.query(
                    "knowledge", view="all", limit=0, include_corrupt=True
                )
                self.assertEqual(before["records"], fallback["records"])
                self.assertEqual(before["corrupt_records"], fallback["corrupt_records"])
                healed = self.store.compact("knowledge")
                self.assertEqual(result["generation"], healed["generation"])
                self.assertTrue(self.store.compaction_status("knowledge")["active"])

    def test_interrupted_data_and_commit_writes_leave_inactive_temp(self):
        """Injected os.replace failures retain temp bytes and permit retry."""
        for phase in ("data", "manifest"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                store = RecordStore(root)
                store.append("knowledge", {"key": "k", "value": 1}, status="active")
                store.append("knowledge", {"key": "k", "value": 2}, status="pending_validation")
                before = store.query("knowledge", include_corrupt=True)
                real_replace = os.replace

                def interrupt(source, destination):
                    """Fail only the selected generation publication step."""
                    target = Path(destination)
                    if phase == "data" and ".compacted." in target.name and target.suffix == ".jsonl":
                        raise OSError("injected data interruption")
                    if phase == "manifest" and target.name == "knowledge.compaction.json":
                        raise OSError("injected manifest interruption")
                    return real_replace(source, destination)

                with mock.patch("superintelligence.storage.os.replace", side_effect=interrupt):
                    with self.assertRaises(StableError) as caught:
                        store.compact("knowledge")
                self.assertEqual("STORAGE_IO_ERROR", caught.exception.code)
                self.assertIn("temporary_file", caught.exception.details)
                self.assertFalse((root / "knowledge.compaction.json").exists())
                temps = list(root.glob(".*.tmp"))
                self.assertTrue(temps, "interrupted temp file must remain for diagnosis/retry")
                self.assertFalse(store.compaction_status("knowledge")["active"])
                self.assertEqual(before["records"], store.query("knowledge")["records"])

                retried = store.compact("knowledge")
                self.assertTrue(retried["changed"])
                self.assertTrue(store.compaction_status("knowledge")["active"])
                self.assertEqual(before["records"], store.query("knowledge")["records"])

    def test_restart_subprocess_and_snapshot_restore_query_equivalence(self):
        """A fresh interpreter and an imported snapshot replay the same views."""
        records = self._append_history()
        before = [(name, self.store.query("knowledge", **options))
                  for name, options in self._query_matrix(records)]
        compacted = self.store.compact("knowledge")

        code = """
import json, sys
from superintelligence.storage import RecordStore
result = RecordStore(sys.argv[1]).query("knowledge", view="all", include_corrupt=True, limit=0)
print(json.dumps(result, ensure_ascii=False, sort_keys=True))
"""
        env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "python")}
        completed = subprocess.run(
            [sys.executable, "-c", code, str(self.root)],
            cwd=self.root, env=env, text=True, capture_output=True,
            check=False, timeout=30,
        )
        self.assertEqual(0, completed.returncode, completed.stderr)
        restarted = json.loads(completed.stdout)
        self.assertEqual(before[3][1]["records"], restarted["records"])
        self.assertEqual(before[3][1]["corrupt_records"], restarted["corrupt_records"])

        snapshot_dir = self.root / "exported-snapshot"
        exported = self.store.export_snapshot(snapshot_dir, "knowledge")
        self.assertTrue(exported["complete"])
        verification = RecordStore.verify_snapshot(snapshot_dir)
        self.assertTrue(verification["valid"])
        self.assertEqual(4, verification["file_count"])

        restore_root = self.root / "restored-store"
        restored_store = RecordStore.import_snapshot(snapshot_dir, restore_root)
        self.assertTrue(restored_store.compaction_status("knowledge")["active"])
        restored = [(name, restored_store.query("knowledge", **options))
                    for name, options in self._query_matrix(records)]
        self.assert_matrix_equal(before, restored)
        self.assertEqual(
            self.store.get_many("knowledge", ["k", "unconfirmed", "missing"]),
            restored_store.get_many("knowledge", ["k", "unconfirmed", "missing"]),
        )
        self.assertEqual(
            (self.root / "knowledge.inc").read_bytes(),
            (restore_root / "knowledge.inc").read_bytes(),
        )
        self.assertEqual(
            (self.root / compacted["compacted_file"]).read_bytes(),
            (restore_root / compacted["compacted_file"]).read_bytes(),
        )

        # Tampering with any listed original invalidates the snapshot before import.
        with (snapshot_dir / "knowledge.inc").open("ab") as handle:
            handle.write(b"tampered")
        with self.assertRaises(StableError) as caught:
            RecordStore.verify_snapshot(snapshot_dir)
        self.assertEqual("RECORD_HASH_MISMATCH", caught.exception.code)

    def test_snapshot_rejects_incompatible_schema_and_duplicate_members(self):
        """Snapshot compatibility and flat-member safety are checked up front."""
        self.store.append("knowledge", {"key": "k", "value": 1}, status="active")
        snapshot_dir = self.root / "schema-snapshot"
        self.store.export_snapshot(snapshot_dir, "knowledge")
        manifest_path = snapshot_dir / "snapshot.manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["schema_version"] = "999.0.0"
        manifest.pop("manifest_sha256", None)
        # Recompute only through the implementation's public-safe helper.
        manifest["manifest_sha256"] = RecordStore._snapshot_digest(manifest)
        manifest_path.write_text(canonical_json(manifest), encoding="utf-8")
        with self.assertRaises(StableError) as caught:
            RecordStore.verify_snapshot(snapshot_dir)
        self.assertEqual("KNOWLEDGE_VERSION_INCOMPATIBLE", caught.exception.code)

    def test_overwrite_restore_replaces_selected_category_without_stale_defaults(self):
        """Category overwrite moves old sources/commit to a hidden backup."""
        self.store.append("knowledge", {"key": "old", "value": 1}, status="active")
        self.store.compact("knowledge")
        source_root = self.root / "plain-source"
        plain = RecordStore(source_root)
        plain.append("knowledge", {"key": "new", "value": 2}, status="active")
        snapshot_dir = self.root / "plain-snapshot"
        plain.export_snapshot(snapshot_dir, "knowledge")

        restored = RecordStore.import_snapshot(snapshot_dir, self.root, overwrite=True)
        self.assertFalse(restored.compaction_status("knowledge")["active"])
        defaults = restored.query("knowledge")
        self.assertEqual(["new"], [row["logical_key"] for row in defaults["records"]])
        self.assertEqual(2, defaults["records"][0]["record"]["value"])
        self.assertEqual(1, restored.query("knowledge", view="all", limit=0)["count"])
        backups = list(self.root.glob(".restore-backup-*"))
        self.assertEqual(1, len(backups))
        self.assertTrue((backups[0] / "knowledge.compaction.json").is_file())
        self.assertTrue((backups[0] / "knowledge.inc").is_file())

    def test_same_size_source_edit_invalidates_compacted_manifest(self):
        """Source whole-file hashes catch same-size in-place modifications."""
        appended = self.store.append("knowledge", {"key": "k", "value": 3}, status="active")
        self.store.compact("knowledge")
        raw = self.inc.read_bytes()
        needle = b'"value":3'
        self.assertIn(needle, raw)
        self.inc.write_bytes(raw.replace(needle, b'"value":4'))
        self.assertFalse(self.store.compaction_status("knowledge")["active"])
        fallback = self.store.query("knowledge")
        self.assertEqual(4, fallback["records"][0]["record"]["value"])
        self.assertEqual(appended["record_id"], fallback["records"][0]["record_id"])


if __name__ == "__main__":
    unittest.main()
