"""Requirement 20-09: bounded deterministic derived-read cache state machine.

The tests cover the standalone LRU and its RecordStore integration.  Cached
items are derived parsed records only; authoritative bytes, version selection
and index metadata remain on disk.
"""
from __future__ import annotations

import concurrent.futures
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.storage import BoundedReadCache, RecordStore  # noqa: E402


class BoundedCacheStateMachineTests(unittest.TestCase):
    """Exercise capacity, LRU order, expiry, invalidation and determinism."""

    def test_capacity_zero_one_and_two(self):
        disabled = BoundedReadCache(0)
        self.assertFalse(disabled.enabled)
        disabled.put(("k", "a"), {"v": 1})
        self.assertIsNone(disabled.get(("k", "a")))
        self.assertEqual(0, len(disabled))
        self.assertEqual(0, disabled.stats()["entries"])
        self.assertEqual("disabled", disabled.stats()["state"])
        self.assertEqual("disabled", disabled.stats()["last_event"])
        self.assertEqual(1, disabled.stats()["disabled_reads"])
        self.assertEqual(0, disabled.invalidate())

        one = BoundedReadCache(1)
        one.put(("k", "a"), 1)
        self.assertEqual(1, len(one))
        self.assertEqual(1, one.get(("k", "a")))
        one.put(("k", "b"), 2)
        self.assertIsNone(one.get(("k", "a")))
        self.assertEqual(2, one.get(("k", "b")))
        self.assertEqual(1, one.stats()["evictions"])

        two = BoundedReadCache(2)
        two.put(("k", "a"), 1)
        two.put(("k", "b"), 2)
        two.put(("k", "c"), 3)
        self.assertEqual(2, len(two))
        self.assertIsNone(two.get(("k", "a")))
        self.assertEqual({"b", "c"}, {key[1] for key in two.keys()})
        self.assertEqual(1, two.stats()["evictions"])
        self.assertLessEqual(two.stats()["entries"], 2)

    def test_lru_hit_refreshes_and_operation_sequence_is_deterministic(self):
        def run(cache: BoundedReadCache) -> list[str]:
            cache.put(("knowledge", "a"), "a")
            cache.put(("knowledge", "b"), "b")
            self.assertEqual("a", cache.get(("knowledge", "a")))
            cache.put(("knowledge", "c"), "c")
            missing_b = cache.get(("knowledge", "b"))
            hit_c = cache.get(("knowledge", "c"))
            cache.put(("rule", "d"), "d")
            return [
                [key[1] for key in cache.keys()],
                missing_b,
                hit_c,
                cache.stats()["recent_evictions"],
            ]

        first = BoundedReadCache(2)
        second = BoundedReadCache(2)
        first_result = run(first)
        second_result = run(second)
        self.assertEqual(first_result, second_result)
        self.assertIsNone(first_result[1])
        self.assertEqual("c", first_result[2])
        # a was recently read, so b was evicted by c; c is then recently used
        # and d evicts a (the least recently used remaining key).
        self.assertEqual(["c", "d"], first_result[0])
        self.assertGreater(first.stats()["hits"], 0)
        self.assertGreater(first.stats()["misses"], 0)

    def test_expire_invalidate_source_token_and_defensive_clones(self):
        cache = BoundedReadCache(3)
        value = {"nested": {"value": 1}}
        cache.put(("knowledge", "record", "a"), value, source_token=("s", 1))
        value["nested"]["value"] = 99
        cached = cache.get(("knowledge", "record", "a"), source_token=("s", 1))
        self.assertEqual(1, cached["nested"]["value"])
        cached["nested"]["value"] = 100
        self.assertEqual(1, cache.get(("knowledge", "record", "a"))["nested"]["value"])

        self.assertIsNone(cache.get(("knowledge", "record", "a"), source_token=("s", 2)))
        self.assertEqual(0, len(cache))
        self.assertEqual(1, cache.stats()["source_changes"])
        self.assertEqual(1, cache.stats()["expirations"])

        cache.put(("knowledge", "record", "a"), 1)
        cache.put(("knowledge", "record", "b"), 2)
        cache.put(("rule", "record", "c"), 3)
        self.assertEqual(2, cache.invalidate(("knowledge",)))
        self.assertIsNone(cache.get(("knowledge", "record", "b")))
        self.assertEqual(3, cache.get(("rule", "record", "c")))
        self.assertEqual(1, cache.clear())
        self.assertEqual(0, len(cache))
        cache.put(("rule", "record", "d"), 4)
        self.assertEqual(1, cache.mark_source_changed(("rule",)))
        self.assertEqual(0, len(cache))

        cache.put(("x",), 1)
        sequence = cache.stats()["last_sequence"]
        self.assertEqual(1, cache.expire(before_sequence=sequence + 1))
        self.assertEqual(0, len(cache))

    def test_invalid_capacity_uses_existing_number_errors(self):
        for value in (-1, 100_001, True, 1.5, None):
            with self.subTest(value=value):
                with self.assertRaises(StableError) as caught:
                    BoundedReadCache(value)
                self.assertIn(caught.exception.code, {"NUMBER_INVALID", "NUMBER_OUT_OF_RANGE"})


class RecordStoreCacheIntegrationTests(unittest.TestCase):
    """Verify real query IO, source invalidation and view equivalence."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.store = RecordStore(self.root, page_cache_entries=8)

    def tearDown(self):
        self.temporary.cleanup()

    def append(self, key: str, value: int, *, status: str = "active", record_id: str | None = None):
        return self.store.append(
            "knowledge", {"key": key, "value": value},
            status=status, source="cache-test", record_id=record_id,
        )

    @staticmethod
    def comparable(result: dict) -> dict:
        """Remove per-operation cache/accounting fields from a query result."""
        ignored = {"read_effects", "read_plan", "record_cache_hits",
                   "record_cache_misses", "index_cache_hits", "index_cache_misses",
                   "cache_entries", "cache_enabled"}
        return {key: copy.deepcopy(value) for key, value in result.items() if key not in ignored}

    def test_explicit_config_zero_disables_and_alias_is_accepted(self):
        disabled = RecordStore(self.root, config={"page_cache_entries": 0})
        self.assertEqual(0, disabled.cache.capacity)
        self.assertFalse(disabled.cache_stats()["enabled"])
        self.append("a", 1)
        first = disabled.query("knowledge", observe_reads=True)
        second = disabled.query("knowledge", observe_reads=True)
        self.assertEqual(1, first["read_effects"]["record_calls"])
        self.assertEqual(1, second["read_effects"]["record_calls"])
        self.assertEqual(0, second["record_cache_hits"])
        self.assertEqual(0, len(disabled.cache))

        configured = RecordStore(self.root, config={"cache_entries": 2})
        self.assertEqual(2, configured.cache.capacity)
        explicit = RecordStore(self.root, page_cache_entries=3, config={"page_cache_entries": 3})
        self.assertEqual(3, explicit.cache.capacity)
        with self.assertRaises(StableError) as caught:
            RecordStore(self.root, page_cache_entries=1, config={"page_cache_entries": 2})
        self.assertEqual("CONFIG_ALIAS_CONFLICT", caught.exception.code)

    def test_repeated_query_reduces_record_pread_but_not_record_reads(self):
        for index in range(3):
            self.append(f"k{index}", index + 1)
        cold = self.store.query("knowledge", observe_reads=True)
        self.assertEqual(3, cold["record_reads"])
        self.assertEqual(3, cold["read_effects"]["record_calls"])
        self.assertEqual(0, cold["record_cache_hits"])
        self.assertEqual(3, cold["record_cache_misses"])

        warm = self.store.query("knowledge", observe_reads=True)
        self.assertEqual(self.comparable(cold), self.comparable(warm))
        # record_reads remains the number of selected logical rows, as before;
        # physical record calls/bytes are what the cache reduces.
        self.assertEqual(3, warm["record_reads"])
        self.assertEqual(3, warm["record_cache_hits"])
        self.assertEqual(0, warm["read_effects"]["record_calls"])
        self.assertEqual(0, warm["read_effects"]["record_bytes"])
        self.assertEqual(3, warm["read_effects"]["record_cache_requests"])
        record_entries = [key for key in self.store.cache.keys() if key[1] == "record"]
        self.assertEqual(3, len(record_entries))

        # Returned values are copies, not aliases of cached payloads.
        warm["records"][0]["record"]["value"] = 999
        third = self.store.query("knowledge", observe_reads=True)
        self.assertEqual([1, 2, 3], [row["record"]["value"] for row in third["records"]])
        self.assertEqual(3, third["record_cache_hits"])

        stats = self.store.cache_stats()
        self.assertLessEqual(stats["entries"], 8)
        self.assertEqual(3, sum(
            key[1] == "record" and key[2] == "index"
            for key in self.store.cache.keys()
        ))
        self.assertGreaterEqual(stats["hits"], 6)
        self.assertFalse(stats["authoritative"])

    def test_index_pages_are_bounded_and_cached_separately_from_records(self):
        for index in range(140):
            self.append(f"k{index}", index + 1)
        cold = self.store.query("knowledge", logical_key="k0", observe_reads=True)
        self.assertGreater(
            (self.root / "knowledge.index.json").stat().st_size, 65_536,
            "fixture should exercise multi-page index caching",
        )
        self.assertGreaterEqual(cold["read_effects"]["index_calls"], 1)
        self.assertGreaterEqual(cold["index_cache_misses"], 1)
        self.assertTrue(any(key[1] == "page" for key in self.store.cache.keys()))
        page_entries = [key for key in self.store.cache.keys() if key[1] == "page"]
        for key in page_entries:
            self.assertLessEqual(key[4], 65_536)

        warm = self.store.query("knowledge", logical_key="k0", observe_reads=True)
        self.assertGreaterEqual(warm["index_cache_hits"], 1)
        self.assertEqual(0, warm["read_effects"]["index_calls"])
        self.assertEqual(cold["records"], warm["records"])
        self.assertLessEqual(len(self.store.cache), 8)

        # A rebuilt index invalidates old page tokens and can be read again.
        self.store.rebuild_index("knowledge")
        healed = self.store.query("knowledge", logical_key="k0", observe_reads=True)
        self.assertEqual(cold["records"], healed["records"])
        self.assertGreaterEqual(healed["read_effects"]["index_calls"], 1)

    def test_capacity_one_and_two_in_real_lookup_sequence(self):
        one = RecordStore(self.root, page_cache_entries=1)
        self.append("a", 1)
        self.append("b", 2)
        one.query("knowledge", logical_key="a", observe_reads=True)
        again_a = one.query("knowledge", logical_key="a", observe_reads=True)
        self.assertEqual(1, again_a["record_cache_hits"])
        self.assertEqual(0, again_a["read_effects"]["record_calls"])
        one.query("knowledge", logical_key="b", observe_reads=True)
        a_after_b = one.query("knowledge", logical_key="a", observe_reads=True)
        self.assertEqual(0, a_after_b["record_cache_hits"])
        self.assertEqual(1, a_after_b["read_effects"]["record_calls"])
        self.assertEqual(1, len(one.cache))
        self.assertGreaterEqual(one.cache_stats()["evictions"], 2)

    def test_views_match_streaming_across_cached_queries(self):
        first = self.append("k", 1, status="valid", record_id="v1")
        pending = self.append("k", 2, status="pending_validation", record_id="v2")
        self.append("k", 3, status="rejected", record_id="v3")
        active = self.append("k", 4, status="active", record_id="v4")
        self.append("other", 5, status="active", record_id="other")

        cases = [
            {"view": "default"},
            {"view": "default", "logical_key": "k"},
            {"view": "all", "limit": 0},
            {"view": "all", "status": "pending_validation", "limit": 0},
            {"view": "explicit", "record_id": pending["record_id"], "limit": 0},
            {"view": "explicit", "record_id": first["record_id"], "version": first["record_version"], "limit": 0},
            {"view": "raw", "include_corrupt": True, "limit": 0},
            {"logical_key": "missing"},
        ]
        for options in cases:
            with self.subTest(options=options):
                cold = self.store.query("knowledge", observe_reads=True, **options)
                warm = self.store.query("knowledge", observe_reads=True, **options)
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
                self.assertEqual(streamed["records"], cold["records"])
                self.assertEqual(streamed["records"], warm["records"])
                self.assertEqual(streamed["corrupt_records"], warm["corrupt_records"])
                self.assertEqual(cold["view"], warm["view"])

        # Explicit/history reads do not change the default winner.
        default = self.store.query("knowledge", logical_key="k")
        self.assertEqual(active["record_id"], default["records"][0]["record_id"])
        self.assertEqual(4, default["records"][0]["record"]["value"])
        self.assertEqual(pending["record_id"], self.store.get(
            "knowledge", pending["record_id"], pending["record_version"],
        )["record_id"])

        many = self.store.get_many("knowledge", ["k", "missing"])
        self.assertEqual(4, many["k"]["record"]["value"])
        self.assertIsNone(many["missing"])

    def test_append_rebuild_compact_and_manual_invalidation(self):
        old = self.append("k", 1)
        before = self.store.query("knowledge", logical_key="k", observe_reads=True)
        self.assertEqual(1, before["records"][0]["record"]["value"])
        self.store.query("knowledge", logical_key="k", observe_reads=True)

        updated = self.append("k", 2)
        after_append = self.store.query("knowledge", logical_key="k", observe_reads=True)
        self.assertEqual(updated["record_id"], after_append["records"][0]["record_id"])
        self.assertEqual(2, after_append["records"][0]["record"]["value"])
        self.assertGreaterEqual(self.store.cache_stats()["source_changes"], 1)

        # Rebuild while cached entries exist; explicit history remains readable.
        all_before = self.store.query("knowledge", view="all", limit=0, observe_reads=True)
        self.store.rebuild_index("knowledge")
        rebuilt = self.store.query("knowledge", view="all", limit=0, observe_reads=True)
        self.assertEqual(all_before["records"], rebuilt["records"])
        self.assertEqual(2, rebuilt["count"])
        self.assertEqual(old["record_id"], self.store.get("knowledge", old["record_id"])["record_id"])

        self.store.invalidate_cache("knowledge")
        self.assertEqual(0, len(self.store.cache))
        self.store.query("knowledge", logical_key="k")
        self.assertGreater(self.store.invalidate_cache("knowledge"), 0)
        self.store.expire_cache()
        self.assertEqual(0, len(self.store.cache))

        # Compaction changes the physical default source, not logical views.
        default_before = self.store.query("knowledge", observe_reads=True)
        history_before = self.store.query("knowledge", view="all", limit=0)
        summary = self.store.compact("knowledge")
        self.assertTrue(summary["changed"])
        default_after = self.store.query("knowledge", observe_reads=True)
        history_after = self.store.query("knowledge", view="all", limit=0)
        self.assertEqual(default_before["records"], default_after["records"])
        self.assertEqual(history_before["records"], history_after["records"])
        # observe_reads deliberately skips compaction in the existing reader,
        # so perform a normal default query to exercise the compacted scope.
        compacted = self.store.query("knowledge", logical_key="k")
        self.assertEqual(2, compacted["records"][0]["record"]["value"])
        self.assertTrue(any(
            key[2] == "compacted" for key in self.store.cache.keys()
        ))
        self.assertGreaterEqual(self.store.cache_stats()["invalidations"], 1)

    def test_external_process_append_is_observed_without_shared_memory(self):
        self.append("a", 1)
        self.store.query("knowledge", logical_key="a")
        other = RecordStore(self.root, page_cache_entries=0)
        other.append("knowledge", {"key": "a", "value": 2}, status="active")
        result = self.store.query("knowledge", logical_key="a", observe_reads=True)
        self.assertEqual(2, result["records"][0]["record"]["value"])
        self.assertEqual(0, result["record_cache_hits"])
        self.assertGreaterEqual(self.store.cache_stats()["source_changes"], 1)

    def test_same_size_tamper_and_verify_content(self):
        appended = self.append("k", 1)
        path = self.root / "knowledge.inc"
        original_stat = path.stat()
        self.store.query("knowledge", logical_key="k", observe_reads=True)
        raw = path.read_bytes()
        self.assertIn(b'"value":1', raw)
        tampered = raw.replace(b'"value":1', b'"value":2')
        self.assertEqual(len(raw), len(tampered))
        path.write_bytes(tampered)
        # Restore mtime to make size+mtime insufficient; ctime/inode and the
        # content fingerprint transition still force correctness.
        os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
        changed = self.store.query("knowledge", logical_key="k", observe_reads=True)
        self.assertEqual(2, changed["records"][0]["record"]["value"])

        # A second same-size rewrite with all stat results frozen is invisible
        # to cheap stat identity, but verify_content hashes actual bytes.
        self.store.query("knowledge", logical_key="k", observe_reads=True)
        raw = path.read_bytes()
        tampered_again = raw.replace(b'"value":2', b'"value":3')
        self.assertEqual(len(raw), len(tampered_again))
        frozen_states = {
            state["file_role"]: state
            for state in self.store._source_manifest("knowledge")
        }

        def frozen_identity(file_role: str, source_path: Path):
            return copy.deepcopy(frozen_states[file_role])

        path.write_bytes(tampered_again)
        with mock.patch.object(RecordStore, "_file_state", side_effect=frozen_identity):
            verified = self.store.query(
                "knowledge", logical_key="k", observe_reads=True,
                verify_content=True,
            )
        self.assertEqual(3, verified["records"][0]["record"]["value"])

    def test_concurrent_reads_keep_capacity_and_consistent_values(self):
        for index in range(4):
            self.append(f"k{index}", index + 1)

        def read(index: int):
            result = self.store.query(
                "knowledge", logical_key=f"k{index % 4}", observe_reads=True,
            )
            return result["records"][0]["record"]["value"]

        changes_before = self.store.cache_stats()["source_changes"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as executor:
            values = list(executor.map(read, range(24)))
        self.assertEqual([index % 4 + 1 for index in range(24)], values)
        self.assertLessEqual(len(self.store.cache), 8)
        stats = self.store.cache_stats()
        self.assertGreater(stats["hits"] + stats["misses"], 0)
        self.assertEqual(changes_before, stats["source_changes"])

    def test_restart_does_not_inherit_memory(self):
        self.append("a", 1)
        self.store.query("knowledge", logical_key="a")
        self.assertGreater(len(self.store.cache), 0)
        reopened = RecordStore(self.root, page_cache_entries=8)
        self.assertEqual(0, len(reopened.cache))
        self.assertEqual(0, reopened.cache_stats()["hits"])
        result = reopened.query("knowledge", logical_key="a", observe_reads=True)
        self.assertEqual(0, result["record_cache_hits"])
        self.assertEqual(1, result["read_effects"]["record_calls"])

        code = """
import json, sys
from superintelligence.storage import RecordStore
store = RecordStore(sys.argv[1], page_cache_entries=8)
before = store.cache_stats()
result = store.query("knowledge", logical_key="a", observe_reads=True)
print(json.dumps({"before_entries": before["entries"],
                  "before_hits": before["hits"],
                  "calls": result["read_effects"]["record_calls"],
                  "value": result["records"][0]["record"]["value"]}))
"""
        env = dict(os.environ)
        python_path = str(Path(__file__).resolve().parents[2] / "python")
        env["PYTHONPATH"] = python_path + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        completed = subprocess.run(
            [sys.executable, "-c", code, str(self.root)],
            cwd=str(Path(__file__).resolve().parents[2]),
            env=env, capture_output=True, text=True, timeout=60, check=False,
        )
        self.assertEqual(0, completed.returncode, completed.stderr)
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
        self.assertEqual(0, payload["before_entries"])
        self.assertEqual(0, payload["before_hits"])
        self.assertEqual(1, payload["calls"])
        self.assertEqual(1, payload["value"])


if __name__ == "__main__":
    unittest.main()
