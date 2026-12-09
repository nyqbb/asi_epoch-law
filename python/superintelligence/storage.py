"""Append-only JSONL records, rebuildable JSON indexes and result memory.

The four logical categories are ``knowledge``, ``rule``, ``logic`` and
``memory``.  Knowledge/rule/logic use a main JSONL file plus an ``.inc``
buffer.  Every physical line is retained.  Invalid UTF-8/JSON and truncated
tails receive raw-record index entries and are excluded from the default
view; they are not deleted or silently repaired.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import os
import shutil
import tempfile
import threading
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterator

from .contracts import (
    SCHEMA_VERSION,
    StableError,
    canonical_json,
    checked_add,
    content_hash,
    integer,
    parse_json,
)
from .file_lock import exclusive_file_lock
from . import paths
from .util import clone
from .validation import load_schema, normalize_config, validate, validate_named, validate_or_raise, validate_value

CATEGORIES = ("knowledge", "rule", "logic", "memory")
DEFAULT_ACTIVE_STATUSES = {"valid", "active"}
EXPLICIT_STATUSES = {
    "pending",
    "pending_validation",
    "valid",
    "active",
    "quarantined",
    "rejected",
}
REPO_ROOT = paths.home()
BUSINESS_DATA_ROOT = paths.data_root()
# Runtime queues/memory must never create English JSONL/index files in the
# authoritative five-group Chinese data layout.
DEFAULT_ROOT = paths.state_root()
# Version 3 adds a derived logical-key trie and byte-read effect statistics.
# It remains a JSON metadata index; no binary ``.inode`` format is claimed.
INDEX_VERSION = 3
COMPACTION_MANIFEST_VERSION = 1
SNAPSHOT_MANIFEST_VERSION = 1
LEGACY_INDEX_VERSIONS = {2}
INDEX_FANOUT = 16
INDEX_MAX_DEPTH = 8
INDEX_PAGE_BYTES = 65_536
READ_EFFECT_VERSION = 1
BATCH_READ_PLAN_VERSION = 1
# This is a logical coalescing block, not a claim about the host filesystem's
# block/allocation size or about a binary ``.inode`` layout.
BATCH_READ_BLOCK_BYTES = 65_536
BATCH_READ_MAX_KEYS = 100_000
BATCH_READ_MAX_BYTES = 64 * 1024 * 1024
BATCH_READ_MAX_RANGE_BYTES = 1024 * 1024
BATCH_READ_MAX_GAP_BYTES = BATCH_READ_BLOCK_BYTES
MEMORY_SEQUENCE_POLICY = {
    "counter": "physical_records_across_main_file",
    "contiguous_after_damage": False,
    "limitation": "damaged/unterminated tails may consume a sequence; lookup and monotonicity are guaranteed, gap-free numbering is not",
}
SUBMISSION_POLICY = {
    "format": "submissions.jsonl",
    "lookup": "streaming_allowlisted_filter_v1_no_separate_index",
    "retention": "append_only_no_automatic_expiry; caller-managed archival/deletion outside this API",
    "capacity": "write failures with ENOSPC map to STORAGE_CAPACITY_EXHAUSTED; never truncate a fact to make room",
    "query_limit_default": 1000,
    "query_limit_maximum": 100_000,
    "timestamps": "caller-injected logical committed_at; null when the caller does not supply one; no host clock read",
    "payload": "never stores task input, output, model parameters, free-form error text or raw idempotency keys",
}


class _IndexUnusable(Exception):
    """Internal signal that a derived index failed validation or a coordinate."""

    def __init__(
        self,
        code: str = "INDEX_COORDINATE_INVALID",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.details = details or {}


class BoundedReadCache:
    """Deterministic, thread-safe LRU for small derived read values.

    Keys are tuples and values are cloned on both write and read.  Every
    insertion/update/hit advances a local sequence; OrderedDict access order
    and that sequence make eviction reproducible for the same operation
    sequence.  A source token may be attached to an entry and checked on read.

    This is process-local memory only.  It never uses shared memory and a new
    process always starts empty.  Cached values are derived copies and are
    never used as authoritative write sources.
    """

    def __init__(self, capacity: int = 128) -> None:
        capacity = integer(
            capacity, name="page_cache_entries", path="/page_cache_entries",
            minimum=0, maximum=100_000,
        )
        self.capacity = capacity
        self._enabled = capacity > 0
        self._entries: OrderedDict[tuple[Any, ...], tuple[int, Any]] = OrderedDict()
        self._tokens: dict[tuple[Any, ...], tuple[Any, ...] | None] = {}
        self._lock = threading.RLock()
        self._clock = 0
        self._peak = 0
        self._last_event = "initialized"
        self._eviction_order: list[str] = []
        self._stats: dict[str, Any] = {
            "hits": 0,
            "misses": 0,
            "inserts": 0,
            "updates": 0,
            "evictions": 0,
            "invalidations": 0,
            "expirations": 0,
            "source_changes": 0,
            "disabled_reads": 0,
        }

    @property
    def enabled(self) -> bool:
        """Return whether this instance can retain entries."""
        return self._enabled

    def _next_sequence(self) -> int:
        self._clock += 1
        return self._clock

    def get(self, key: tuple[Any, ...], *, source_token: tuple[Any, ...] | None = None) -> Any:
        """Return a cloned value, or ``None`` for miss/expiry/source change.

        ``None`` is not a stored value in the storage integration.  A supplied
        source token must equal the token captured at insertion; a mismatch
        removes only that entry and records both a source change and a miss.
        """
        with self._lock:
            if not self._enabled:
                self._stats["disabled_reads"] += 1
                self._last_event = "disabled"
                return None
            entry = self._entries.get(key)
            if entry is None:
                self._stats["misses"] += 1
                self._last_event = "miss"
                return None
            if source_token is not None and self._tokens.get(key) != source_token:
                self._remove(key)
                self._stats["expirations"] += 1
                self._stats["source_changes"] += 1
                self._stats["misses"] += 1
                self._last_event = "expired_source_change"
                return None
            _, value = entry
            sequence = self._next_sequence()
            self._entries[key] = (sequence, value)
            self._entries.move_to_end(key)
            self._stats["hits"] += 1
            self._last_event = "hit"
            return clone(value)

    def put(
        self,
        key: tuple[Any, ...],
        value: Any,
        *,
        source_token: tuple[Any, ...] | None = None,
    ) -> None:
        """Insert/update a value and evict the least recently used entry."""
        with self._lock:
            if not self._enabled:
                self._last_event = "disabled"
                return
            sequence = self._next_sequence()
            if key in self._entries:
                self._entries[key] = (sequence, clone(value))
                self._entries.move_to_end(key)
                self._stats["updates"] += 1
                self._last_event = "update"
            else:
                self._entries[key] = (sequence, clone(value))
                self._stats["inserts"] += 1
                self._last_event = "insert"
            self._tokens[key] = source_token
            self._peak = max(self._peak, len(self._entries))
            while len(self._entries) > self.capacity:
                evicted_key, _ = self._entries.popitem(last=False)
                self._tokens.pop(evicted_key, None)
                self._stats["evictions"] += 1
                self._last_event = "evict"
                self._eviction_order.append(self._key_name(evicted_key))
                # Keep diagnostic history bounded independently of key count.
                if len(self._eviction_order) > 32:
                    del self._eviction_order[:-32]

    def _remove(self, key: tuple[Any, ...]) -> None:
        self._entries.pop(key, None)
        self._tokens.pop(key, None)

    def _matching(self, prefix: tuple[Any, ...] | None) -> list[tuple[Any, ...]]:
        if prefix is None:
            return list(self._entries)
        return [key for key in self._entries if key[:len(prefix)] == prefix]

    def invalidate(self, prefix: tuple[Any, ...] | None = None) -> int:
        """Remove entries matching a key prefix and return the removed count."""
        with self._lock:
            if not self._enabled:
                return 0
            matches = self._matching(prefix)
            for key in matches:
                self._remove(key)
            self._stats["invalidations"] += len(matches)
            self._last_event = "invalidate" if matches else self._last_event
            return len(matches)

    def expire(self, *, before_sequence: int | None = None) -> int:
        """Expire all entries, or entries last accessed before a sequence."""
        with self._lock:
            if not self._enabled:
                return 0
            if before_sequence is None:
                stale = list(self._entries)
            else:
                stale = [
                    key for key, (sequence, _) in self._entries.items()
                    if sequence < before_sequence
                ]
            for key in stale:
                self._remove(key)
            self._stats["expirations"] += len(stale)
            self._last_event = "expire" if stale else self._last_event
            return len(stale)

    def mark_source_changed(self, prefix: tuple[Any, ...] | None = None) -> int:
        """Invalidate a source scope and count the detected transition."""
        with self._lock:
            self._stats["source_changes"] += 1
            return self.invalidate(prefix)

    def clear(self) -> int:
        """Clear memory without resetting cumulative counters."""
        return self.invalidate()

    def keys(self) -> list[tuple[Any, ...]]:
        """Return keys from least to most recently used for diagnostics/tests."""
        with self._lock:
            return list(self._entries)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def stats(self) -> dict[str, Any]:
        """Return a deterministic snapshot including actual occupancy."""
        with self._lock:
            total = self._stats["hits"] + self._stats["misses"]
            serialized_bytes = 0
            for key, (_, value) in self._entries.items():
                try:
                    serialized_bytes += len(canonical_json(key).encode("utf-8"))
                    serialized_bytes += len(canonical_json(value).encode("utf-8"))
                except StableError:
                    # Generic cache callers may retain non-JSON Python values;
                    # report only measurable entries and mark the estimate.
                    continue
            return {
                "enabled": self._enabled,
                "state": "active" if self._enabled else "disabled",
                "policy": "lru_sequence_tiebreak",
                "capacity": self.capacity,
                "size": len(self._entries),
                "entries": len(self._entries),
                "occupancy": len(self._entries),
                "disabled": not self._enabled,
                "last_event": self._last_event,
                "peak_entries": self._peak,
                "serialized_key_value_bytes": serialized_bytes,
                "serialized_bytes_scope": "canonical_json_utf8_of_current_keys_and_values_not_python_heap",
                "last_sequence": self._clock,
                "lookups": total,
                "hit_rate": (self._stats["hits"] / total) if total else 0.0,
                **self._stats,
                "keys": [self._key_name(key) for key in self._entries],
                "recent_evictions": list(self._eviction_order),
                "source_identity": "size_mtime_ns_ctime_ns_inode_device;sha256_on_same_size_transition_or_verify_content",
                "memory_scope": "process_local_no_shared_memory",
                "restart_reuses_memory": False,
                "authoritative": False,
            }

    @staticmethod
    def _key_name(key: tuple[Any, ...]) -> str:
        """Render stable category/kind/coordinate fields, not record payloads."""
        return ":".join(str(part) for part in key[:5])


def _sha256(raw: bytes) -> str:
    """Hash exact on-disk bytes, including a damaged record."""
    return hashlib.sha256(raw).hexdigest()


def _status_of(record: dict[str, Any]) -> str:
    """Read a validation status from top-level or nested payload metadata."""
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    status = record.get("validation_status", record.get("status", payload.get("validation_status", payload.get("status", "pending_validation"))))
    return str(status)


def _logical_key_of(record: dict[str, Any]) -> str | None:
    """Derive the logical key without inventing one for corrupt records."""
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    value = record.get("logical_key", record.get("key", payload.get("logical_key", payload.get("key", payload.get("display_text")))))
    return str(value) if value is not None and value != "" else None


def _record_id_of(record: dict[str, Any], category: str | None = None) -> str | None:
    """Read the stable record ID from an envelope or a flat record."""
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    value = record.get("record_id", record.get("id", payload.get("record_id", payload.get("id"))))
    if category == "memory" and (value is None or value == ""):
        value = record.get("memory_id", payload.get("memory_id"))
    return str(value) if value is not None and value != "" else None


def _version_of(record: dict[str, Any]) -> str:
    """Normalize version values to strings for exact explicit lookup."""
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    value = record.get("record_version", record.get("version", payload.get("record_version", payload.get("version", 1))))
    return str(value) if value is not None else "1"


def _enabled(record: dict[str, Any]) -> bool:
    """Return whether a parseable record is allowed in the default view."""
    if record.get("enabled") is False:
        return False
    flags = record.get("flags")
    if isinstance(flags, dict) and flags.get("enabled") is False:
        return False
    payload = record.get("payload")
    if isinstance(payload, dict):
        if payload.get("enabled") is False:
            return False
        flags = payload.get("flags")
        if isinstance(flags, dict) and flags.get("enabled") is False:
            return False
    return True


def _idempotency_hash(key: str) -> str:
    """Hash an idempotency key before placing it in a JSONL record."""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _new_read_effects(reader_name: str = "pread") -> dict[str, Any]:
    """Create deterministic byte-reader accounting for one query operation."""
    return {
        "version": READ_EFFECT_VERSION,
        "reader": reader_name,
        "calls": 0,
        "bytes": 0,
        "index_calls": 0,
        "index_bytes": 0,
        "record_calls": 0,
        "record_bytes": 0,
        "record_cache_requests": 0,
        "record_cache_hits": 0,
        "record_cache_misses": 0,
        "record_cache_inserts": 0,
        "index_cache_hits": 0,
        "index_cache_misses": 0,
        "integrity_calls": 0,
        "integrity_bytes": 0,
        "stream_calls": 0,
        "stream_bytes": 0,
        "nodes": [],
        "fallbacks": 0,
        "faults": [],
    }


def _account_read(
    effects: dict[str, Any] | None,
    *,
    purpose: str,
    length: int,
) -> None:
    """Accumulate one physical read without exposing host file descriptors."""
    if effects is None:
        return
    effects["calls"] += 1
    effects["bytes"] += length
    if purpose in {"index", "record", "integrity", "stream"}:
        effects[f"{purpose}_calls"] += 1
        effects[f"{purpose}_bytes"] += length


class BatchReadResult(dict):
    """Requested-key mapping with non-enumerated batch diagnostics.

    The mapping contains exactly the first occurrence of every requested key;
    duplicate requests do not create duplicate JSON object members.  Read
    planning/accounting is available as attributes (``read_plan`` and
    ``read_effects``) or by indexing an absent reserved diagnostic name, for
    example ``result["read_plan"]``.  If a caller actually requested a key with
    one of those names, that requested value takes precedence and the
    attribute remains unambiguous.
    """

    _DIAGNOSTIC_NAMES = {
        "read_plan", "read_effects", "record_cache_hits",
        "record_cache_misses", "record_cache_inserts", "cache_entries",
        "cache_enabled", "logical_io", "logical_io_counts",
    }

    def __init__(
        self,
        values: dict[str, dict[str, Any] | None],
        *,
        read_plan: dict[str, Any],
        read_effects: dict[str, Any],
        cache_entries: int,
        cache_enabled: bool,
    ) -> None:
        super().__init__(values)
        self.read_plan = read_plan
        self.read_effects = read_effects
        self.record_cache_hits = read_effects.get(
            "record_cache_hits", read_plan.get("cache_hits", 0),
        )
        self.record_cache_misses = read_effects.get(
            "record_cache_misses", read_plan.get("cache_misses", 0),
        )
        self.record_cache_inserts = read_effects.get(
            "record_cache_inserts", read_plan.get("cache_inserts", 0),
        )
        self.cache_entries = cache_entries
        self.cache_enabled = cache_enabled
        self.logical_io = read_plan.get("logical_io", 1)
        self.logical_io_counts = read_plan.get("logical_io_counts", {})

    def __contains__(self, key: object) -> bool:
        return (
            dict.__contains__(self, key)
            or key == "records"
            or key in self._DIAGNOSTIC_NAMES
        )

    def __getitem__(self, key: str) -> Any:
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        if key == "records":
            return dict(self)
        if key == "read_plan":
            return self.read_plan
        if key == "read_effects":
            return self.read_effects
        if key in self._DIAGNOSTIC_NAMES:
            return getattr(self, key)
        raise KeyError(key)

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __copy__(self) -> "BatchReadResult":
        return BatchReadResult(
            dict(self), read_plan=self.read_plan,
            read_effects=self.read_effects,
            cache_entries=self.cache_entries, cache_enabled=self.cache_enabled,
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> "BatchReadResult":
        return BatchReadResult(
            clone(dict(self)), read_plan=clone(self.read_plan),
            read_effects=clone(self.read_effects),
            cache_entries=self.cache_entries, cache_enabled=self.cache_enabled,
        )

    def observed(self) -> dict[str, Any]:
        """Return a query-like envelope for callers that prefer plain JSON."""
        return {
            "records": dict(self),
            "read_plan": clone(self.read_plan),
            "read_effects": clone(self.read_effects),
            "record_cache_hits": self.record_cache_hits,
            "record_cache_misses": self.record_cache_misses,
            "record_cache_inserts": self.record_cache_inserts,
            "cache_entries": self.cache_entries,
            "cache_enabled": self.cache_enabled,
            "logical_io": self.logical_io,
            "logical_io_counts": clone(self.logical_io_counts),
        }


def _batch_limits(
    *,
    max_batch_keys: int,
    max_read_bytes: int,
    max_range_bytes: int,
    max_gap_bytes: int,
    max_pread_calls: int | None,
    read_block_bytes: int,
) -> dict[str, int | None]:
    """Validate explicit, deterministic batch-read budgets."""
    return {
        "max_batch_keys": integer(
            max_batch_keys, name="max_batch_keys", path="/max_batch_keys",
            minimum=1, maximum=BATCH_READ_MAX_KEYS,
        ),
        "max_read_bytes": integer(
            max_read_bytes, name="max_read_bytes", path="/max_read_bytes",
            minimum=0,
        ),
        "max_range_bytes": integer(
            max_range_bytes, name="max_range_bytes", path="/max_range_bytes",
            minimum=1,
        ),
        "max_gap_bytes": integer(
            max_gap_bytes, name="max_gap_bytes", path="/max_gap_bytes",
            minimum=0,
        ),
        "max_pread_calls": None if max_pread_calls is None else integer(
            max_pread_calls, name="max_pread_calls", path="/max_pread_calls",
            minimum=1,
        ),
        "read_block_bytes": integer(
            read_block_bytes, name="read_block_bytes", path="/read_block_bytes",
            minimum=1,
        ),
    }


def _build_key_index(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a deterministic first-character + key-hash trie.

    The first Unicode codepoint selects a root.  Lowercase SHA-256 hex nibbles
    then select up to ``INDEX_MAX_DEPTH`` child nodes.  Leaves contain source
    coordinates, not payloads, so exact key equality is still checked after
    reading a record and hash collisions cannot produce false matches.
    """
    roots: dict[str, Any] = {}
    for entry in records:
        if "parse_error" in entry:
            continue
        key = entry.get("logical_key")
        if not isinstance(key, str) or not key:
            continue
        first = key[0]
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        node = roots.setdefault(first, {"children": {}, "positions": []})
        for nibble in digest[:INDEX_MAX_DEPTH]:
            node = node["children"].setdefault(nibble, {"children": {}, "positions": []})
        node["positions"].append([entry.get("file_role"), entry.get("offset")])
    return {
        "scheme": "first_codepoint_then_sha256_hex_trie_v1",
        "fanout": INDEX_FANOUT,
        "max_depth": INDEX_MAX_DEPTH,
        "roots": roots,
    }


def _trie_lookup(
    key_index: dict[str, Any],
    logical_key: str,
    effects: dict[str, Any] | None = None,
) -> list[tuple[str, int]] | None:
    """Return candidate coordinates by traversing real derived index nodes."""
    roots = key_index.get("roots") if isinstance(key_index, dict) else None
    if not isinstance(roots, dict):
        return None
    first = logical_key[0] if logical_key else ""
    node = roots.get(first)
    if not isinstance(node, dict):
        if effects is not None:
            effects["nodes"].append({"first_char": first, "depth": 0, "found": False})
        return []
    digest = hashlib.sha256(logical_key.encode("utf-8")).hexdigest()
    depth = 0
    if effects is not None:
        effects["nodes"].append({"first_char": first, "depth": depth, "found": True})
    for nibble in digest[:INDEX_MAX_DEPTH]:
        children = node.get("children")
        if not isinstance(children, dict) or nibble not in children:
            if effects is not None:
                effects["nodes"].append({"first_char": first, "depth": depth + 1,
                                        "nibble": nibble, "found": False})
            return []
        node = children[nibble]
        depth += 1
        if effects is not None:
            effects["nodes"].append({"first_char": first, "depth": depth,
                                     "nibble": nibble, "found": True})
    positions = node.get("positions")
    if not isinstance(positions, list):
        raise _IndexUnusable()
    result: list[tuple[str, int]] = []
    for position in positions:
        if (
            not isinstance(position, list) or len(position) != 2
            or not isinstance(position[0], str)
            or not isinstance(position[1], int) or isinstance(position[1], bool)
        ):
            raise _IndexUnusable()
        result.append((position[0], position[1]))
    return result


class RecordStore:
    """Disk-backed record store; no in-memory dictionary is authoritative."""

    def __init__(
        self,
        root: str | os.PathLike[str] | None = None,
        *,
        reader: Callable[[Path, int, int], bytes] | None = None,
        page_cache_entries: int | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        """Open a store and optionally inject all indexed byte reads.

        ``page_cache_entries`` is the explicit LRU capacity from
        ``page_cache_entries`` configuration; zero disables all retention.
        Source stat/content identity is checked before cached derived values
        are reused.  Expiry/invalidation are explicit or source-driven, not
        wall-clock driven.

        ``reader(path, offset, length)`` must return exactly the requested
        byte range (or a short byte string at EOF).  It is a read-effect seam,
        not an alternative authoritative store: hashes and coordinates are
        still verified.  Whole-file hashing and streaming use the same
        accounting wrapper when an operation supplies read effects.
        """
        resolved_root = Path(root) if root is not None else DEFAULT_ROOT
        try:
            if resolved_root.resolve() == BUSINESS_DATA_ROOT.resolve():
                raise StableError(
                    "STORAGE_ROOT_INVALID",
                    "data/ is the read-only authoritative business layout; use state_root for runtime writes",
                    "/root",
                )
        except OSError:
            pass
        self.root = resolved_root
        self.reader = reader
        if config is not None:
            normalized_config = normalize_config(config)
            configured_capacity = normalized_config["page_cache_entries"]
            if page_cache_entries is not None and page_cache_entries != configured_capacity:
                raise StableError(
                    "CONFIG_ALIAS_CONFLICT",
                    "explicit page_cache_entries disagrees with config",
                    "/page_cache_entries",
                    details={"canonical": "page_cache_entries"},
                )
            page_cache_entries = configured_capacity
        elif page_cache_entries is None:
            # Keep the historical API default when no configuration object is
            # supplied; explicit zero and explicit positive values win.
            page_cache_entries = 128
        self.cache = BoundedReadCache(page_cache_entries)
        self._source_lock = threading.RLock()
        self._source_tokens: dict[str, tuple[Any, ...]] = {}
        self._source_revisions: dict[str, int] = {}
        self._compaction_tokens: dict[str, tuple[Any, ...]] = {}
        self._cache_queries = 0
        if self.root.exists() and not self.root.is_dir():
            raise StableError("STORAGE_ROOT_INVALID", "storage root is not a directory", "/root")

    def _read_at(
        self,
        path: Path,
        offset: int,
        length: int,
        *,
        purpose: str = "record",
        effects: dict[str, Any] | None = None,
    ) -> bytes:
        """Read a bounded byte range through the injected reader or ``pread``."""
        if length < 0 or offset < 0:
            raise _IndexUnusable("COORDINATE_OUT_OF_BOUNDS", {
                "file": path.name, "offset": offset, "length": length,
            })
        if self.reader is not None:
            try:
                raw = self.reader(path, offset, length)
            except OSError as exc:
                raise StableError(
                    "STORAGE_READ_FAILED",
                    "injected/physical record read failed; this is not a missing key",
                    "/storage/record",
                    retryable=True,
                    details={
                        "file": path.name, "offset": offset, "length": length,
                        "reason": type(exc).__name__, "missing_key_semantics": False,
                    },
                ) from None
            if not isinstance(raw, bytes):
                raise TypeError("storage reader must return bytes")
        else:
            with path.open("rb") as handle:
                handle.seek(offset)
                raw = handle.read(length)
        _account_read(effects, purpose=purpose, length=len(raw))
        return raw

    def category_paths(self, category: str) -> tuple[Path, Path]:
        """Return the main JSONL and incremental paths for a logical category."""
        category = self._category(category)
        main = self.root / f"{category}.jsonl"
        return main, main if category == "memory" else self.root / f"{category}.inc"

    @staticmethod
    def _category(category: str) -> str:
        """Validate one of the four supported logical categories."""
        if category not in CATEGORIES:
            raise StableError("STORAGE_CATEGORY_INVALID", "unknown storage category", "/category", details={"allowed": list(CATEGORIES)})
        return category

    @contextmanager
    def _lock(self) -> Iterator[None]:
        """Serialize sequence allocation and append repair within this host."""
        with exclusive_file_lock(self.root / ".write.lock"):
            yield

    def _files(self, category: str) -> list[tuple[str, Path]]:
        """Return existing files in main-before-increment priority order."""
        main, inc = self.category_paths(category)
        candidates = [("main", main)] if category == "memory" else [("main", main), ("inc", inc)]
        return [(name, path) for name, path in candidates if path.exists()]

    @staticmethod
    def _windows_change_time_ns(path: Path, fallback: int) -> int:
        """Return NTFS ChangeTime; Python's st_ctime is creation time on Windows."""
        if os.name != "nt":
            return fallback
        from ctypes import wintypes  # noqa: PLC0415

        class FILE_BASIC_INFO(ctypes.Structure):
            _fields_ = [
                ("CreationTime", wintypes.LARGE_INTEGER),
                ("LastAccessTime", wintypes.LARGE_INTEGER),
                ("LastWriteTime", wintypes.LARGE_INTEGER),
                ("ChangeTime", wintypes.LARGE_INTEGER),
                ("FileAttributes", wintypes.DWORD),
            ]

        create_file = ctypes.windll.kernel32.CreateFileW
        create_file.restype = wintypes.HANDLE
        create_file.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
            ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        get_information = ctypes.windll.kernel32.GetFileInformationByHandleEx
        get_information.restype = wintypes.BOOL
        get_information.argtypes = [
            wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
        ]
        close_handle = ctypes.windll.kernel32.CloseHandle
        close_handle.restype = wintypes.BOOL
        close_handle.argtypes = [wintypes.HANDLE]

        handle = create_file(
            str(path), 0x00000080, 0x00000001 | 0x00000002, None,
            3, 0x02000000, None,
        )
        invalid_handle = wintypes.HANDLE(-1).value
        if handle == invalid_handle:
            return fallback
        try:
            info = FILE_BASIC_INFO()
            if not get_information(handle, 0, ctypes.byref(info), ctypes.sizeof(info)):
                return fallback
            # FILETIME ticks are 100 ns intervals since 1601-01-01.  The
            # epoch offset cancels in equality comparisons, so retain the
            # native tick value scaled to nanoseconds without converting.
            return int(info.ChangeTime) * 100
        finally:
            close_handle(handle)

    @classmethod
    def _file_state(cls, file_role: str, path: Path) -> dict[str, Any]:
        """Capture cheap stat predicates used to reject a stale index."""
        stat = path.stat()
        return {
            "file_role": file_role,
            "file": path.name,
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": cls._windows_change_time_ns(path, stat.st_ctime_ns),
            "inode": stat.st_ino,
            "device": stat.st_dev,
        }

    def _source_manifest(
        self,
        category: str,
        files: list[tuple[str, Path]] | None = None,
        *,
        include_sha256: bool = False,
    ) -> list[dict[str, Any]]:
        """Build the current source-file identity and size manifest."""
        states = [self._file_state(role, path) for role, path in (files if files is not None else self._files(category))]
        if include_sha256:
            for state, (_, path) in zip(states, files if files is not None else self._files(category)):
                state["sha256"] = self._hash_file(path)
        return states

    @staticmethod
    def _hash_file(path: Path) -> str:
        """Hash a complete source or compacted file in bounded chunks."""
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while True:
                block = handle.read(1024 * 1024)
                if not block:
                    break
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _atomic_write_bytes(path: Path, raw: bytes, *, temporary: Path | None = None) -> None:
        """Write and fsync a complete file without removing its temp on failure."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = temporary or path.with_name(f".{path.name}.tmp")
        with temp.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        """Best-effort directory fsync after an atomic name publication."""
        try:
            descriptor = os.open(path, os.O_RDONLY)
        except OSError:
            return
        try:
            os.fsync(descriptor)
        except OSError:
            pass
        finally:
            os.close(descriptor)

    def _index_path(self, category: str) -> Path:
        """Return the derived JSON metadata index path for a category."""
        return self.root / f"{category}.index.json"

    @staticmethod
    def _index_digest(
        files: list[dict[str, Any]],
        records: list[dict[str, Any]],
        default: dict[str, Any],
        key_index: dict[str, Any] | None = None,
    ) -> str:
        """Authenticate derived contents; omit the trie for legacy v2 digests."""
        core: dict[str, Any] = {
            "files": files,
            "records": records,
            "default": default,
        }
        if key_index is not None:
            core["key_index"] = key_index
        return content_hash(core)

    @staticmethod
    def _default_entries(records: list[dict[str, Any]]) -> dict[str, Any]:
        """Derive default pointers from indexed metadata, never from payloads."""
        selected: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        for entry in records:
            if "parse_error" in entry or not entry.get("default_eligible"):
                continue
            key = entry.get("logical_key")
            if not key:
                continue
            rank = (1 if entry["file_role"] == "inc" else 0, entry["received_seq"])
            if key not in selected or rank >= selected[key][0]:
                selected[key] = (rank, entry)
        default: dict[str, Any] = {}
        for key, (_, entry) in selected.items():
            default[key] = {
                "record_id": entry.get("record_id"),
                "record_version": entry.get("record_version"),
                "received_seq": entry["received_seq"],
                "file": entry["file"],
                "file_role": entry["file_role"],
                "offset": entry["offset"],
                "end_offset": entry["end_offset"],
            }
        return default

    def _valid_index_layout(self, value: dict[str, Any]) -> bool:
        """Verify contiguous file coordinates and the default pointer projection."""
        try:
            records = value["records"]
            by_role: dict[str, list[dict[str, Any]]] = {}
            for entry in records:
                if not isinstance(entry, dict) or not self._valid_coordinate(entry):
                    return False
                role = entry.get("file_role")
                if not isinstance(role, str):
                    return False
                by_role.setdefault(role, []).append(entry)
            manifest_roles = {source.get("file_role") for source in value["files"] if isinstance(source, dict)}
            if len(manifest_roles) != len(value["files"]) or not set(by_role).issubset(manifest_roles):
                return False
            for source in value["files"]:
                role = source.get("file_role")
                role_records = by_role.get(role, [])
                cursor = 0
                expected_line = 1
                for entry in role_records:
                    if entry.get("file") != source.get("file") or entry.get("offset") != cursor or entry.get("line") != expected_line:
                        return False
                    cursor = entry["end_offset"]
                    expected_line += 1
                if cursor != source.get("size"):
                    return False
            return value["default"] == self._default_entries(records)
        except (KeyError, TypeError, ValueError):
            return False

    def _read_index_bytes(
        self,
        category: str,
        path: Path,
        index_size: int,
        read_effects: dict[str, Any] | None,
    ) -> bytes:
        """Read an index in bounded pages, caching only small raw pages.

        The complete parsed index is never placed in the cache.  Every page is
        still authenticated indirectly by the index's canonical SHA-256 and
        semantic/coordinate validation before use.  A changed index size or
        mtime/inode invalidates the page scope; rebuild also invalidates it.
        """
        stat = path.stat()
        identity = (
            index_size, stat.st_mtime_ns, stat.st_ctime_ns,
            stat.st_ino, stat.st_dev,
        )
        # With capacity>=2, raw index pages participate in the same bounded
        # LRU.  At capacity=1, retaining an index page would always evict the
        # sole record, so record reads take priority and pages are not kept.
        cache_pages = self.cache.capacity >= 2
        parts: list[bytes] = []
        for offset in range(0, index_size, INDEX_PAGE_BYTES):
            length = min(INDEX_PAGE_BYTES, index_size - offset)
            key = (category, "page", path.name, offset, length, identity)
            if cache_pages:
                cached = self.cache.get(key)
                if cached is not None:
                    if read_effects is not None:
                        read_effects["index_cache_hits"] += 1
                    parts.append(cached)
                    continue
                if read_effects is not None:
                    read_effects["index_cache_misses"] += 1
            page = self._read_at(
                path, offset, length, purpose="index", effects=read_effects,
            )
            if cache_pages and len(page) == length:
                self.cache.put(key, page)
            parts.append(page)
        return b"".join(parts)

    def _read_usable_index(
        self,
        category: str,
        read_effects: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        """Load an index only when its version, checksum and coordinates match."""
        path = self._index_path(category)
        try:
            try:
                index_size = path.stat().st_size
            except OSError:
                index_size = 0
            raw_index = self._read_index_bytes(category, path, index_size, read_effects)
            # The derived all-record manifest can legitimately be larger than
            # one business record.  Retain depth/duplicate-key checks without
            # applying the 16 MiB single-record payload ceiling to the index.
            value = parse_json(
                raw_index.decode("utf-8"),
                max_bytes=max(16_777_216, len(raw_index)),
            )
        except (OSError, StableError, UnicodeError):
            return None
        if not isinstance(value, dict) or value.get("schema_version") != SCHEMA_VERSION:
            return None
        index_version = value.get("index_version")
        if value.get("category") != category or index_version not in LEGACY_INDEX_VERSIONS | {INDEX_VERSION}:
            return None
        if value.get("authoritative") is not False or not isinstance(value.get("records"), list):
            return None
        if not isinstance(value.get("default"), dict) or not isinstance(value.get("files"), list):
            return None
        if index_version == INDEX_VERSION and not isinstance(value.get("key_index"), dict):
            return None
        try:
            current = self._source_manifest(category)
        except OSError:
            return None
        if value["files"] != current or value.get("record_count") != len(value["records"]):
            return None
        if any(not isinstance(entry, dict) for entry in value["records"]):
            return None
        if value.get("corrupt_count") != sum("parse_error" in entry for entry in value["records"]):
            return None
        if index_version == INDEX_VERSION:
            expected_digest = self._index_digest(
                value["files"], value["records"], value["default"], value["key_index"]
            )
            if value.get("index_sha256") != expected_digest:
                return None
        else:
            # INDEX_VERSION=2 snapshots remain query-compatible.  They use a
            # full metadata scan until automatically rebuilt as version 3.
            expected_digest = self._index_digest(
                value["files"], value["records"], value["default"]
            )
            if value.get("index_sha256") != expected_digest:
                return None
        if not self._valid_index_layout(value):
            return None
        if index_version == INDEX_VERSION and value["key_index"] != _build_key_index(value["records"]):
            return None
        return value

    @staticmethod
    def _valid_coordinate(entry: dict[str, Any]) -> bool:
        """Check the replay coordinate shape before seeking a source file."""
        offset = entry.get("offset")
        end = entry.get("end_offset")
        size = entry.get("raw_bytes")
        sequence = entry.get("received_seq")
        return (
            isinstance(offset, int) and not isinstance(offset, bool) and offset >= 0
            and isinstance(end, int) and not isinstance(end, bool) and end > offset
            and isinstance(size, int) and not isinstance(size, bool) and size == end - offset
            and isinstance(sequence, int) and not isinstance(sequence, bool) and sequence > 0
            and isinstance(entry.get("raw_sha256"), str)
        )

    def _ensure_index(
        self,
        category: str,
        read_effects: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Use a valid derived index or atomically rebuild missing/stale metadata."""
        index = self._read_usable_index(category, read_effects)
        if index is not None and index.get("index_version") == INDEX_VERSION:
            return index
        with self._lock():
            index = self._read_usable_index(category, read_effects)
            if index is None or index.get("index_version") != INDEX_VERSION:
                self._rebuild_index_unlocked(category, read_effects)
                index = self._read_usable_index(category, read_effects)
        if index is None:
            raise StableError("INDEX_REBUILD_FAILED", "derived index could not be validated after rebuild", "/index", retryable=True)
        return index

    def _file_map(self, category: str) -> dict[str, Path]:
        """Map index file roles to current source paths."""
        return {role: path for role, path in self._files(category)}

    @staticmethod
    def _identity_token(states: list[dict[str, Any]]) -> tuple[Any, ...]:
        """Convert source metadata into a stable cache freshness token."""
        return tuple(
            (
                state.get("file_role"), state.get("file"), state.get("size"),
                state.get("mtime_ns"), state.get("ctime_ns"),
                state.get("inode"), state.get("device"), state.get("sha256"),
            )
            for state in states
        )

    def _hash_source_file(self, path: Path, effects: dict[str, Any] | None) -> str:
        """Hash a source in bounded chunks, accounting integrity reads if asked."""
        if effects is None:
            return self._hash_file(path)
        digest = hashlib.sha256()
        offset = 0
        while True:
            block = self._read_at(
                path, offset, 1024 * 1024, purpose="integrity", effects=effects,
            )
            if not block:
                break
            digest.update(block)
            offset += len(block)
        return digest.hexdigest()

    def _source_cache_token(
        self,
        category: str,
        *,
        force_content: bool = False,
        read_effects: dict[str, Any] | None = None,
    ) -> tuple[Any, ...] | None:
        """Return cheap source identity, hashing same-size stat transitions.

        Ordinary appends/replacements are detected from size, mtime/ctime,
        inode and device across processes.  When the size/file set is unchanged
        but another stat field changed, bounded SHA-256 fingerprints distinguish
        a copied identical file from an in-place same-size edit.  Hashes are
        reused while stat identity remains unchanged.  Hash bytes are never
        retained as cache values.

        An adversarial in-place rewrite that preserves *all* stat fields is
        not observable without reading content on every lookup; callers
        requiring that stronger check can pass ``verify_content=True`` to
        :meth:`query` or :meth:`get_many`.
        """
        with self._source_lock:
            try:
                files = self._files(category)
                states = self._source_manifest(category, files)
            except OSError:
                self.cache.mark_source_changed((category, "record"))
                self._source_tokens.pop(category, None)
                return None
            stat_token = self._identity_token(states)
            previous = self._source_tokens.get(category)
            previous_stat = (
                tuple(state[:7] for state in previous)
                if previous is not None else None
            )
            current_stat = tuple(state[:7] for state in stat_token)
            if previous is not None and previous_stat == current_stat and not force_content:
                revision = self._source_revisions.get(category, 0)
                return previous + (("revision", revision),)
            same_sizes_only = force_content or (
                previous is not None
                and len(previous) == len(states)
                and all(
                    old[0] == new[0] and old[2] == new[2]
                    for old, new in zip(previous, stat_token)
                )
            )
            current = stat_token
            if same_sizes_only:
                hashed_states: list[dict[str, Any]] = []
                try:
                    for state, (_, path) in zip(states, files):
                        hashed_state = dict(state)
                        hashed_state["sha256"] = self._hash_source_file(path, read_effects)
                        hashed_states.append(hashed_state)
                except OSError:
                    self.cache.mark_source_changed((category, "record"))
                    self._source_tokens.pop(category, None)
                    return None
                current = self._identity_token(hashed_states)
            if previous is not None and current != previous:
                self.cache.mark_source_changed((category, "record"))
                self._source_revisions[category] = self._source_revisions.get(category, 0) + 1
            self._source_tokens[category] = current
            revision = self._source_revisions.get(category, 0)
            return current + (("revision", revision),)

    def _verify_source_content(
        self, category: str, read_effects: dict[str, Any] | None = None,
    ) -> tuple[Any, ...] | None:
        """Force bounded whole-source content hashing for paranoid callers."""
        return self._source_cache_token(
            category, force_content=True, read_effects=read_effects,
        )

    def _compaction_cache_token(self, category: str, manifest: dict[str, Any]) -> tuple[Any, ...]:
        """Identify an active compacted generation and its verified bytes."""
        compacted = manifest.get("compacted") if isinstance(manifest, dict) else None
        if not isinstance(compacted, dict):
            return ()
        token = (
            manifest.get("generation"), compacted.get("file"),
            compacted.get("size"), compacted.get("sha256"),
        )
        with self._source_lock:
            previous = self._compaction_tokens.get(category)
            if previous is not None and previous != token:
                self.cache.mark_source_changed((category, "record"))
            self._compaction_tokens[category] = token
        return token

    def cache_stats(self) -> dict[str, Any]:
        """Return process-local occupancy, hit/miss/eviction and source counters."""
        with self._source_lock:
            stats = self.cache.stats()
            stats["queries_using_store_cache_api"] = self._cache_queries
            stats["source_tokens"] = sorted(self._source_tokens)
            stats["compaction_generations"] = sorted(self._compaction_tokens)
        stats["io_note"] = "record_reads counts selected rows, not physical pread calls; observe_reads gives record_calls/bytes"
        return stats

    def _note_cache_query(self) -> None:
        """Count query/get_many cache-api invocations under the source lock."""
        with self._source_lock:
            self._cache_queries += 1

    def invalidate_cache(self, category: str | None = None, *, source_changed: bool = False) -> int:
        """Invalidate derived values, optionally recording a source mutation."""
        prefix = (self._category(category),) if category is not None else None
        if source_changed:
            removed = self.cache.mark_source_changed(prefix)
        else:
            removed = self.cache.invalidate(prefix)
        with self._source_lock:
            if category is None:
                self._source_tokens.clear()
                self._source_revisions = {key: value + 1 for key, value in self._source_revisions.items()}
                self._compaction_tokens.clear()
            else:
                self._source_tokens.pop(category, None)
                self._source_revisions[category] = self._source_revisions.get(category, 0) + 1
                self._compaction_tokens.pop(category, None)
        return removed

    def expire_cache(self, *, before_sequence: int | None = None) -> int:
        """Explicitly expire all entries or entries older than an LRU sequence."""
        return self.cache.expire(before_sequence=before_sequence)

    def _record_read_location(
        self,
        category: str,
        entry: dict[str, Any],
        file_map: dict[str, Path] | None = None,
    ) -> tuple[Path, int, int, str, int]:
        """Validate one entry and return its authoritative physical range."""
        if "parse_error" in entry:
            raise _IndexUnusable("RECORD_CORRUPT", {
                "category": category, "file": entry.get("file"),
                "record_id": entry.get("record_id"), "received_seq": entry.get("received_seq"),
                "line": entry.get("line"), "offset": entry.get("offset"),
            })
        if "record" in entry:
            raise _IndexUnusable()
        if not self._valid_coordinate(entry):
            raise _IndexUnusable("COORDINATE_OUT_OF_BOUNDS", {
                "category": category, "file": entry.get("file"),
                "record_id": entry.get("record_id"),
                "received_seq": entry.get("received_seq"),
                "coordinates": clone(entry.get("coordinates")),
            })
        physical = entry.get("compacted")
        if physical is not None:
            if not isinstance(physical, dict) or not self._valid_coordinate(physical):
                raise _IndexUnusable()
            path = (file_map or {}).get("compacted")
            if path is None or path.name != physical.get("file"):
                raise _IndexUnusable()
            read_offset = physical["offset"]
            read_end = physical["end_offset"]
            read_hash = physical["raw_sha256"]
            read_size = physical["raw_bytes"]
        else:
            path = (file_map or self._file_map(category)).get(entry.get("file_role"))
            if path is None or path.name != entry.get("file"):
                raise _IndexUnusable()
            read_offset = entry["offset"]
            read_end = entry["end_offset"]
            read_hash = entry["raw_sha256"]
            read_size = entry["raw_bytes"]
        return path, read_offset, read_end, read_hash, read_size

    @staticmethod
    def _record_cache_key(
        category: str,
        entry: dict[str, Any],
        path: Path,
        read_offset: int,
        read_end: int,
        read_hash: str,
        source_token: tuple[Any, ...] | None,
        cache_scope: str,
    ) -> tuple[Any, ...] | None:
        """Build the exact source-sensitive key used by record LRU entries."""
        if source_token is None:
            return None
        return (
            category, "record", cache_scope, path.name,
            read_offset, read_end, read_hash, content_hash(entry), source_token,
        )

    def _read_indexed_record(
        self,
        category: str,
        entry: dict[str, Any],
        file_map: dict[str, Path] | None = None,
        read_effects: dict[str, Any] | None = None,
        *,
        source_token: tuple[Any, ...] | None = None,
        cache_scope: str = "index",
        raw_bytes: bytes | None = None,
        cache_prechecked: bool = False,
    ) -> dict[str, Any]:
        """Seek one indexed coordinate and parse only that physical record.

        Compacted entries retain their original public coordinate and add a
        private ``compacted`` read coordinate.  Hash and coordinate mismatches
        invalidate the snapshot; the caller then falls back to streaming.

        When a source token is supplied, the parsed item is a small derived
        record entry eligible for the bounded LRU.  Its key includes category,
        physical file, offset, length, raw hash and source/generation token.
        Hits clone the cached item and perform no source ``pread``; misses
        always verify raw bytes and metadata exactly as the uncached path did.
        """
        path, read_offset, read_end, read_hash, read_size = self._record_read_location(
            category, entry, file_map,
        )
        cache_key = self._record_cache_key(
            category, entry, path, read_offset, read_end, read_hash,
            source_token, cache_scope,
        )
        if cache_key is not None and not cache_prechecked:
            if read_effects is not None:
                read_effects["record_cache_requests"] += 1
            cached = self.cache.get(cache_key, source_token=source_token)
            if cached is not None:
                if read_effects is not None:
                    read_effects["record_cache_hits"] += 1
                return cached
            if read_effects is not None:
                read_effects["record_cache_misses"] += 1
        try:
            if raw_bytes is None:
                raw = self._read_at(
                    path, read_offset, read_end - read_offset,
                    purpose="record", effects=read_effects,
                )
            else:
                raw = raw_bytes
            if len(raw) != read_size or _sha256(raw) != read_hash:
                raise _IndexUnusable("RECORD_HASH_MISMATCH", {
                    "category": category,
                    "file": path.name,
                    "file_role": entry.get("file_role"),
                    "record_id": entry.get("record_id"),
                    "received_seq": entry.get("received_seq"),
                    "line": entry.get("line"),
                    "offset": read_offset,
                    "end_offset": read_end,
                    "expected_bytes": read_size,
                    "actual_bytes": len(raw),
                    "coordinates": clone(entry.get("coordinates")),
                    "recovery": "rebuild_derived_index_or_stream_original_history",
                })
            has_newline = raw.endswith(b"\n")
            body = raw[:-1] if has_newline else raw
            if body.endswith(b"\r"):
                body = body[:-1]
            value = parse_json(body.decode("utf-8"))
            if not isinstance(value, dict):
                raise _IndexUnusable()
            status = _status_of(value)
            expected = (
                _record_id_of(value, category), _version_of(value), _logical_key_of(value), status,
                status in DEFAULT_ACTIVE_STATUSES and _enabled(value), value.get("source"),
            )
            actual = (
                entry.get("record_id"), entry.get("record_version"), entry.get("logical_key"),
                entry.get("validation_status"), entry.get("default_eligible"),
                entry.get("record_source"),
            )
            if expected != actual:
                raise _IndexUnusable()
        except _IndexUnusable:
            raise
        except (OSError, StableError, UnicodeError, ValueError):
            raise _IndexUnusable() from None
        item = clone(entry)
        item["record"] = value
        if cache_key is not None:
            self.cache.put(cache_key, item, source_token=source_token)
            if read_effects is not None:
                read_effects["record_cache_inserts"] += 1
        return item

    def _read_indexed_batch(
        self,
        category: str,
        entries: list[dict[str, Any]],
        *,
        file_map: dict[str, Path],
        read_effects: dict[str, Any] | None,
        source_token: tuple[Any, ...] | None,
        cache_scope: str,
        limits: dict[str, int | None],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Read selected coordinates as sorted, bounded physical ranges.

        Cache lookup happens before coalescing so hits do not force source
        reads.  Exact duplicate entry coordinates share one parse/read state;
        overlapping or adjacent physical ranges are coalesced per file.  A
        range that would exceed ``max_range_bytes`` is split at record-cluster
        boundaries, and an individually oversized record is read in bounded
        byte chunks.  No whole source file is loaded by this routine.
        """
        selected_count = len(entries)
        if selected_count > limits["max_batch_keys"]:
            raise StableError(
                "LIMIT_EXCEEDED",
                "selected batch exceeds max_batch_keys; narrow the key set or raise the explicit budget",
                "/max_batch_keys",
                details={
                    "selected_records": selected_count,
                    "max_batch_keys": limits["max_batch_keys"],
                    "missing_key_semantics": False,
                },
            )
        accounting = read_effects if read_effects is not None else _new_read_effects(
            "injected_reader" if self.reader is not None else "pread",
        )
        initial_calls = accounting["record_calls"]
        initial_bytes = accounting["record_bytes"]
        initial_hits = accounting["record_cache_hits"]
        initial_misses = accounting["record_cache_misses"]
        initial_inserts = accounting["record_cache_inserts"]
        block_bytes = int(limits["read_block_bytes"])
        max_gap = int(limits["max_gap_bytes"])
        max_range = int(limits["max_range_bytes"])

        entry_states: list[dict[str, Any]] = []
        states_by_identity: dict[tuple[Any, ...], dict[str, Any]] = {}
        original_coordinates: list[dict[str, Any]] = []
        groups_by_coordinate: dict[tuple[Any, ...], dict[str, Any]] = {}
        for entry in entries:
            path, offset, end, read_hash, read_size = self._record_read_location(
                category, entry, file_map,
            )
            physical = entry.get("compacted") if cache_scope == "compacted" else None
            file_role = "compacted" if physical is not None else entry.get("file_role")
            original_coordinates.append({
                "logical_key": entry.get("logical_key"),
                "record_id": entry.get("record_id"),
                "record_version": entry.get("record_version"),
                "file": path.name,
                "file_role": file_role,
                "offset": offset,
                "end_offset": end,
                "length": read_size,
                "raw_sha256": read_hash,
            })
            identity = (
                os.fspath(path), offset, end, read_hash,
                content_hash(entry), cache_scope,
            )
            state = states_by_identity.get(identity)
            if state is None:
                cache_key = self._record_cache_key(
                    category, entry, path, offset, end, read_hash,
                    source_token, cache_scope,
                )
                state = {
                    "entry": entry,
                    "path": path,
                    "offset": offset,
                    "end": end,
                    "hash": read_hash,
                    "size": read_size,
                    "cache_key": cache_key,
                    "item": None,
                }
                states_by_identity[identity] = state
            entry_states.append(state)
            coordinate_identity = (os.fspath(path), offset, end, read_hash)
            group = groups_by_coordinate.get(coordinate_identity)
            if group is None:
                group = {
                    "path": path,
                    "offset": offset,
                    "end": end,
                    "length": read_size,
                    "states": [],
                }
                groups_by_coordinate[coordinate_identity] = group
            if all(existing is not state for existing in group["states"]):
                group["states"].append(state)

        # Check each unique cache key once.  A hit removes its record from the
        # read set but remains in original_coordinates and result mapping.
        for state in states_by_identity.values():
            cache_key = state["cache_key"]
            if cache_key is None:
                continue
            accounting["record_cache_requests"] += 1
            cached = self.cache.get(cache_key, source_token=source_token)
            if cached is not None:
                accounting["record_cache_hits"] += 1
                state["item"] = cached
            else:
                accounting["record_cache_misses"] += 1

        original_coordinates.sort(key=lambda item: (
            str(item["file"]), int(item["offset"]), int(item["end_offset"]),
            str(item["record_id"] or ""), str(item["record_version"] or ""),
        ))
        groups = list(groups_by_coordinate.values())
        groups.sort(key=lambda group: (
            group["path"].name, group["offset"], group["end"],
        ))
        pending_groups = [
            group for group in groups
            if any(state["item"] is None for state in group["states"])
        ]

        # Build bounded coalesced clusters independently for each physical
        # file.  Same-logical-block and exactly adjacent coordinates merge even
        # when max_gap_bytes=0; otherwise the gap budget controls amplification.
        clusters: list[dict[str, Any]] = []
        fallback_reasons: list[dict[str, Any]] = []
        by_path: dict[str, list[dict[str, Any]]] = {}
        for group in pending_groups:
            by_path.setdefault(os.fspath(group["path"]), []).append(group)
        for path_groups in by_path.values():
            current: dict[str, Any] | None = None
            for group in path_groups:
                if current is None:
                    current = {
                        "path": group["path"], "offset": group["offset"],
                        "end": group["end"], "groups": [group], "gap_bytes": 0,
                    }
                    continue
                previous_end = current["end"]
                gap = max(0, group["offset"] - previous_end)
                same_block = gap > 0 and (
                    group["offset"] // block_bytes
                    == max(current["offset"], previous_end - 1) // block_bytes
                )
                projected_end = max(previous_end, group["end"])
                projected_length = projected_end - current["offset"]
                can_merge = (
                    projected_length <= max_range
                    and (gap == 0 or gap <= max_gap or same_block)
                )
                if can_merge:
                    current["groups"].append(group)
                    current["end"] = projected_end
                    current["gap_bytes"] += gap
                    continue
                if projected_length > max_range:
                    reason = "merged_range_exceeded_max_range_bytes"
                    strategy = "split_at_record_cluster_boundaries"
                else:
                    reason = "gap_or_logical_block_budget"
                    strategy = "separate_physical_ranges"
                if not any(item["code"] == reason for item in fallback_reasons):
                    fallback_reasons.append({"code": reason, "strategy": strategy})
                clusters.append(current)
                current = {
                    "path": group["path"], "offset": group["offset"],
                    "end": group["end"], "groups": [group], "gap_bytes": 0,
                }
            if current is not None:
                clusters.append(current)

        merged_ranges: list[dict[str, Any]] = []
        estimated_calls = 0
        estimated_bytes = 0
        for cluster in clusters:
            length = cluster["end"] - cluster["offset"]
            calls = max(1, (length + max_range - 1) // max_range)
            estimated_calls += calls
            estimated_bytes += length
            merged_ranges.append({
                "file": cluster["path"].name,
                "offset": cluster["offset"],
                "end_offset": cluster["end"],
                "length": length,
                "gap_bytes": cluster["gap_bytes"],
                "coordinate_count": len(cluster["groups"]),
                "record_state_count": sum(len(group["states"]) for group in cluster["groups"]),
                "estimated_pread_calls": calls,
                "oversize_record_chunked": length > max_range,
            })

        unique_coordinates = len(groups)
        duplicate_coordinates = max(0, selected_count - unique_coordinates)
        baseline_calls = len(pending_groups)
        plan: dict[str, Any] = {
            "version": BATCH_READ_PLAN_VERSION,
            "mode": "physical_file_offset_sort_dedup_and_coalesce_v1",
            "binary_inode_claimed": False,
            "logical_block_bytes": block_bytes,
            "logical_block_note": "coalescing unit only; not a filesystem block or binary .inode claim",
            "selected_records": selected_count,
            "unique_coordinates": unique_coordinates,
            "deduplicated_coordinates": unique_coordinates,
            "duplicate_coordinates": duplicate_coordinates,
            "deduplicated_count": duplicate_coordinates,
            "original_coordinates": original_coordinates,
            "merged_ranges": merged_ranges,
            "estimated_pread_calls": estimated_calls,
            "estimated_bytes": estimated_bytes,
            "unoptimized_pread_calls": baseline_calls,
            "estimated_saved_pread_calls": max(0, baseline_calls - estimated_calls),
            "actual_pread_calls": 0,
            "actual_bytes": 0,
            "bytes": 0,
            "record_bytes": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "cache_inserts": 0,
            "fallback_used": bool(fallback_reasons),
            "fallback_reasons": fallback_reasons,
            "budget": clone(limits),
            "budget_enforced_before_payload_read": True,
            "reads": [],
            "logical_io": 1,
            "logical_io_unit": "one batch lookup; logical_io_counts separates records, pread calls and bytes",
        }
        if estimated_bytes > int(limits["max_read_bytes"]):
            raise StableError(
                "LIMIT_EXCEEDED",
                "planned batch bytes exceed max_read_bytes; narrow the request or raise the explicit budget",
                "/max_read_bytes",
                details={
                    "estimated_bytes": estimated_bytes,
                    "max_read_bytes": limits["max_read_bytes"],
                    "estimated_pread_calls": estimated_calls,
                    "fallback_reasons": clone(fallback_reasons),
                    "missing_key_semantics": False,
                },
            )
        max_calls = limits["max_pread_calls"]
        if max_calls is not None and estimated_calls > int(max_calls):
            raise StableError(
                "LIMIT_EXCEEDED",
                "estimated batch pread calls exceed max_pread_calls; narrow the request or raise the explicit budget",
                "/max_pread_calls",
                details={
                    "estimated_pread_calls": estimated_calls,
                    "max_pread_calls": max_calls,
                    "estimated_bytes": estimated_bytes,
                    "missing_key_semantics": False,
                },
            )

        actual_ranges: list[dict[str, Any]] = []
        for cluster in clusters:
            cluster_start = cluster["offset"]
            parts: list[bytes] = []
            for chunk_offset in range(cluster_start, cluster["end"], max_range):
                chunk_length = min(max_range, cluster["end"] - chunk_offset)
                try:
                    raw_chunk = self._read_at(
                        cluster["path"], chunk_offset, chunk_length,
                        purpose="record", effects=accounting,
                    )
                except OSError as exc:
                    raise StableError(
                        "STORAGE_READ_FAILED",
                        "physical batch record read failed; this is not a missing key",
                        "/storage/record",
                        retryable=True,
                        details={
                            "file": cluster["path"].name,
                            "offset": chunk_offset,
                            "length": chunk_length,
                            "reason": type(exc).__name__,
                            "missing_key_semantics": False,
                        },
                    ) from None
                parts.append(raw_chunk)
                actual_ranges.append({
                    "file": cluster["path"].name,
                    "offset": chunk_offset,
                    "end_offset": chunk_offset + len(raw_chunk),
                    "requested_length": chunk_length,
                    "actual_bytes": len(raw_chunk),
                })
            cluster_raw = parts[0] if len(parts) == 1 else b"".join(parts)
            for group in cluster["groups"]:
                relative = group["offset"] - cluster_start
                raw = cluster_raw[relative:relative + group["length"]]
                for state in group["states"]:
                    if state["item"] is not None:
                        continue
                    state["item"] = self._read_indexed_record(
                        category, state["entry"], file_map, accounting,
                        source_token=source_token, cache_scope=cache_scope,
                        raw_bytes=raw, cache_prechecked=True,
                    )

        actual_calls = accounting["record_calls"] - initial_calls
        actual_bytes = accounting["record_bytes"] - initial_bytes
        hits = accounting["record_cache_hits"] - initial_hits
        misses = accounting["record_cache_misses"] - initial_misses
        inserts = accounting["record_cache_inserts"] - initial_inserts
        plan.update({
            "actual_pread_calls": actual_calls,
            "actual_bytes": actual_bytes,
            "bytes": actual_bytes,
            "record_bytes": actual_bytes,
            "cache_hits": hits,
            "cache_misses": misses,
            "cache_inserts": inserts,
            "actual_saved_pread_calls": max(0, baseline_calls - actual_calls),
            "reads": actual_ranges,
            "logical_io_counts": {
                "batch_operations": 1,
                "selected_records": selected_count,
                "record_reads": selected_count,
                "unique_coordinates": unique_coordinates,
                "record_cache_hits": hits,
                "record_cache_misses": misses,
                "estimated_pread_calls": estimated_calls,
                "actual_pread_calls": actual_calls,
                "record_calls": actual_calls,
                "record_bytes": actual_bytes,
                "index_calls": accounting["index_calls"],
                "index_bytes": accounting["index_bytes"],
                "total_calls": accounting["calls"],
                "total_bytes": accounting["bytes"],
            },
        })
        items = [state["item"] for state in entry_states]
        return items, plan

    def _read_lines(
        self,
        path: Path,
        effects: dict[str, Any] | None,
    ) -> Iterator[bytes]:
        """Yield physical lines while routing reads through the effect seam."""
        if self.reader is None:
            with path.open("rb") as handle:
                while True:
                    raw = handle.readline()
                    if not raw:
                        break
                    _account_read(effects, purpose="stream", length=len(raw))
                    yield raw
            return
        offset = 0
        pending = b""
        eof = False
        with path.open("rb"):
            while True:
                newline = pending.find(b"\n")
                if newline >= 0:
                    raw = pending[:newline + 1]
                    pending = pending[newline + 1:]
                    yield raw
                    continue
                if eof:
                    if pending:
                        raw = pending
                        pending = b""
                        yield raw
                        continue
                    break
                chunk = self._read_at(path, offset, 65_536, purpose="stream", effects=effects)
                offset += len(chunk)
                if not chunk:
                    eof = True
                    continue
                pending += chunk

    def iter_raw(
        self,
        category: str,
        read_effects: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream raw records and normalize local read failures."""
        try:
            yield from self._iter_raw_unchecked(category, read_effects)
        except OSError as exc:
            raise StableError(
                "STORAGE_READ_FAILED",
                "disk record stream could not be read; this is not a missing key",
                "/storage",
                retryable=True,
                details={
                    "reason": type(exc).__name__,
                    "category": category,
                    "location": "jsonl_stream",
                    "missing_key_semantics": False,
                },
            ) from None

    def _iter_raw_unchecked(
        self,
        category: str,
        read_effects: dict[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Stream physical lines with global receive order and byte offsets.

        Each yielded item contains ``raw_sha256``, file/offset information,
        ``parse_error`` for damaged lines and, when parseable, ``record``.
        Lines are never accumulated into a file-sized list by this method.
        """
        category = self._category(category)
        sequence = 0
        for file_role, path in self._files(category):
            offset = 0
            line_number = 0
            for raw in self._read_lines(path, read_effects):
                    line_number += 1
                    sequence += 1
                    line_start = offset
                    offset += len(raw)
                    has_newline = raw.endswith(b"\n")
                    body = raw[:-1] if has_newline else raw
                    if body.endswith(b"\r"):
                        body = body[:-1]
                    item: dict[str, Any] = {
                        "received_seq": sequence,
                        "file": path.name,
                        "file_role": file_role,
                        "line": line_number,
                        "offset": line_start,
                        "end_offset": offset,
                        "raw_bytes": len(raw),
                        "raw_sha256": _sha256(raw),
                        "complete_line": has_newline,
                        "status": "raw",
                        "coordinates": [file_role, line_start, offset],
                        "length": len(raw),
                    }
                    try:
                        text = body.decode("utf-8")
                        value = parse_json(text)
                        if not isinstance(value, dict):
                            raise StableError("RECORD_OBJECT_REQUIRED", "stored line must be a JSON object", "/")
                        item["record"] = value
                        item["record_id"] = _record_id_of(value, category)
                        item["record_version"] = _version_of(value)
                        item["logical_key"] = _logical_key_of(value)
                        item["validation_status"] = _status_of(value)
                        item["default_eligible"] = item["validation_status"] in DEFAULT_ACTIVE_STATUSES and _enabled(value)
                        item["source"] = str(value.get("source") or (value.get("payload", {}).get("source") if isinstance(value.get("payload"), dict) else None) or "unknown")
                        if isinstance(value.get("extensions"), dict):
                            storage_meta = value["extensions"].get("storage")
                            if isinstance(storage_meta, dict):
                                seq = storage_meta.get("received_seq")
                                if isinstance(seq, int) and not isinstance(seq, bool) and seq > 0:
                                    item["received_seq"] = seq
                                    sequence = max(sequence, seq)
                                if isinstance(storage_meta.get("idempotency_hash"), str):
                                    item["idempotency_hash"] = storage_meta["idempotency_hash"]
                                if isinstance(storage_meta.get("idempotency_fingerprint"), str):
                                    item["idempotency_fingerprint"] = storage_meta["idempotency_fingerprint"]
                        # Keep the exact top-level source for the historical
                        # query filter; nested payload source is only a display
                        # fallback and did not match that filter previously.
                        item["record_source"] = value.get("source")
                        item["coordinates"] = [item["file_role"], item["offset"], item["end_offset"]]
                        item["length"] = item["raw_bytes"]
                    except StableError as exc:
                        item["parse_error"] = exc.as_dict()
                        item["validation_status"] = "quarantined"
                        item["status"] = "quarantined"
                        item["source"] = "unknown"
                        item["bad_tail"] = not has_newline and offset == path.stat().st_size
                        item["raw_text"] = _safe_raw_text(body)
                        item["raw_base64"] = base64.b64encode(raw).decode("ascii")
                    except UnicodeDecodeError as exc:
                        error = StableError("RECORD_UTF8_INVALID", "stored line is not valid UTF-8", "/", details={"byte_start": exc.start})
                        item["parse_error"] = error.as_dict()
                        item["validation_status"] = "quarantined"
                        item["status"] = "quarantined"
                        item["source"] = "unknown"
                        item["bad_tail"] = not has_newline and offset == path.stat().st_size
                        item["raw_text"] = None
                        item["raw_base64"] = base64.b64encode(raw).decode("ascii")
                    else:
                        item["status"] = "parsed"
                    yield item

    def _scan(self, category: str) -> list[dict[str, Any]]:
        """Collect index metadata only; record payloads remain on disk."""
        return [self._public_raw(item, include_record=False) for item in self.iter_raw(category)]

    @staticmethod
    def _public_raw(item: dict[str, Any], *, include_record: bool) -> dict[str, Any]:
        """Drop internal raw byte containers while retaining audit metadata."""
        result = {key: clone(value) for key, value in item.items() if key not in {"record", "raw_text"}}
        if include_record and "record" in item:
            result["record"] = clone(item["record"])
        if "raw_text" in item:
            result["raw_text"] = item["raw_text"]
        return result

    def next_seq(self, category: str) -> int:
        """Compute the next receive sequence from all physical records."""
        return max((item["received_seq"] for item in self.iter_raw(category)), default=0) + 1

    def _idempotent_replay(
        self,
        category: str,
        key_hash: str,
        fingerprint: str,
        content_digest: str,
    ) -> tuple[int, dict[str, Any] | None]:
        """Stream all physical records for a persisted idempotency key.

        The returned sequence is the next unused receive sequence.  A matching
        fingerprint replays the first original record; a different intent for
        the same key raises a stable conflict.  Legacy entries without the
        full fingerprint fall back to their original content hash.
        """
        next_sequence = 1
        original: dict[str, Any] | None = None
        for item in self.iter_raw(category):
            next_sequence = max(next_sequence, item["received_seq"] + 1)
            if item.get("idempotency_hash") != key_hash or "record" not in item:
                continue
            stored_fingerprint = item.get("idempotency_fingerprint")
            if stored_fingerprint is not None:
                matches = stored_fingerprint == fingerprint
            else:
                stored_hash = item["record"].get("content_hash")
                matches = stored_hash == content_digest
            if not matches:
                raise StableError(
                    "IDEMPOTENCY_CONFLICT",
                    "same storage idempotency key has different content",
                    "/idempotency_key",
                    details={
                        "record_id": item.get("record_id"),
                        "received_seq": item["received_seq"],
                        "file": item["file"],
                        "offset": item["offset"],
                    },
                )
            if original is None:
                original = item
        return next_sequence, original

    @staticmethod
    def _append_result(item: dict[str, Any]) -> dict[str, Any]:
        """Build the same append reference for new and replayed writes."""
        record = item["record"]
        return {
            "record_id": item.get("record_id"),
            "record_version": item.get("record_version"),
            "logical_key": item.get("logical_key"),
            "received_seq": item["received_seq"],
            "source": record.get("source"),
            "status": item.get("validation_status"),
            "content_hash": record.get("content_hash"),
            "file": item["file"],
            "offset": item["offset"],
            "memory_ref": None,
            "record": clone(record),
        }

    def _version_baseline(
        self,
        category: str,
        *,
        logical_key: str | None,
        expected_record_id: str | None,
    ) -> tuple[int, dict[str, Any] | None]:
        """Return next sequence and the current compare-and-swap baseline.

        A logical-key precondition selects the latest default-eligible record
        using the same main/inc priority as queries.  With only a record ID,
        that explicit record is used even when it is non-default.  The scan is
        streaming and runs under the root write lock for append preconditions.
        """
        next_sequence = 1
        current: dict[str, Any] | None = None
        current_rank: tuple[int, int] | None = None
        index: dict[str, Any] | None = None
        try:
            index = self._read_usable_index(category)
        except (OSError, StableError):
            index = None
        if index is not None:
            next_sequence = max(
                (entry.get("received_seq", 0) for entry in index["records"]
                 if isinstance(entry, dict)), default=0,
            ) + 1
            candidates = []
            for entry in index["records"]:
                if "parse_error" in entry:
                    continue
                if logical_key is None and expected_record_id is not None:
                    if entry.get("record_id") == str(expected_record_id):
                        candidates.append(entry)
                    continue
                if logical_key is None or entry.get("logical_key") != str(logical_key):
                    continue
                if not entry.get("default_eligible"):
                    continue
                candidates.append(entry)
            if candidates:
                selected = candidates[-1]
                if logical_key is not None:
                    selected = max(
                        candidates,
                        key=lambda entry: (
                            1 if entry.get("file_role") == "inc" else 0,
                            entry.get("received_seq", 0),
                        ),
                    )
                try:
                    current = self._read_indexed_record(category, selected)
                except _IndexUnusable:
                    current = None
                    index = None
            else:
                # A valid index with no matching candidate is authoritative
                # metadata for the existence check; do not stream all history.
                return next_sequence, None
        if current is not None:
            return next_sequence, current
        for item in self.iter_raw(category):
            next_sequence = max(next_sequence, item["received_seq"] + 1)
            if "record" not in item:
                continue
            if logical_key is None and expected_record_id is not None:
                if item.get("record_id") == str(expected_record_id):
                    current = item
                continue
            if logical_key is None or item.get("logical_key") != str(logical_key):
                continue
            if not item.get("default_eligible"):
                continue
            rank = (1 if item["file_role"] == "inc" else 0, item["received_seq"])
            if current_rank is None or rank >= current_rank:
                current_rank = rank
                current = item
        return next_sequence, current

    @staticmethod
    def _version_conflict(
        category: str,
        *,
        logical_key: str | None,
        expected: Any,
        current: dict[str, Any] | None,
        reason: str,
    ) -> StableError:
        """Build a deterministic conflict with a bounded reload/retry decision."""
        current_record = current.get("record", {}) if current is not None else {}
        current_hash = current_record.get("content_hash") if isinstance(current_record, dict) else None
        return StableError(
            "STORAGE_VERSION_CONFLICT",
            "expected storage version does not match the current record; no append was made",
            "/expected_version",
            details={
                "category": category,
                "logical_key": str(logical_key) if logical_key is not None else None,
                "reason": reason,
                "expected": expected,
                "current": None if current is None else {
                    "record_id": current.get("record_id"),
                    "record_version": current.get("record_version"),
                    "received_seq": current.get("received_seq"),
                    "content_hash": current_hash,
                    "file": current.get("file"),
                    "offset": current.get("offset"),
                    "coordinates": clone(current.get("coordinates")),
                },
                "append_performed": False,
                "retry_decision": "reload current version, then retry with a new precondition or an explicit deterministic merge",
            },
        )

    def _check_expected_version(
        self,
        category: str,
        *,
        expected_version: Any,
        expected_record_id: str | None,
        expected_received_seq: int | None,
        expected_content_hash: str | None,
        current: dict[str, Any] | None,
    ) -> None:
        """Compare all supplied preconditions without hiding a missing current value."""
        if current is None:
            raise self._version_conflict(
                category, logical_key=None, expected={
                    "record_id": expected_record_id,
                    "record_version": None if expected_version is None else str(expected_version),
                    "received_seq": expected_received_seq,
                    "content_hash": expected_content_hash,
                }, current=None, reason="current_version_missing",
            )
        checks = (
            ("record_id", expected_record_id, current.get("record_id")),
            ("record_version", None if expected_version is None else str(expected_version), current.get("record_version")),
            ("received_seq", expected_received_seq, current.get("received_seq")),
        )
        current_record = current.get("record", {})
        actual_hash = current_record.get("content_hash") if isinstance(current_record, dict) else None
        checks += (("content_hash", expected_content_hash, actual_hash),)
        for field, expected, actual in checks:
            if expected is not None and expected != actual:
                raise self._version_conflict(
                    category,
                    logical_key=current.get("logical_key"),
                    expected={"field": field, "value": expected},
                    current=current,
                    reason=f"{field}_mismatch",
                )

    def read_version(
        self,
        category: str,
        *,
        logical_key: str | None = None,
        record_id: str | None = None,
    ) -> dict[str, Any]:
        """Read the current default or an explicit ID as a CAS precondition."""
        category = self._category(category)
        if logical_key is None and record_id is None:
            raise StableError(
                "STORAGE_VERSION_PRECONDITION_INVALID",
                "logical_key or record_id is required to read a version",
                "/logical_key",
            )
        _, current = self._version_baseline(
            category, logical_key=logical_key, expected_record_id=record_id,
        )
        if current is None:
            return {
                "category": category,
                "logical_key": logical_key,
                "record_id": record_id,
                "exists": False,
                "current": None,
            }
        record = current.get("record", {})
        return {
            "category": category,
            "logical_key": current.get("logical_key"),
            "record_id": current.get("record_id"),
            "record_version": current.get("record_version"),
            "received_seq": current.get("received_seq"),
            "content_hash": record.get("content_hash"),
            "file": current.get("file"),
            "offset": current.get("offset"),
            "end_offset": current.get("end_offset"),
            "coordinates": clone(current.get("coordinates")),
            "exists": True,
        }

    def append(
        self,
        category: str,
        record: Any,
        *,
        source: str | None = None,
        status: str | None = None,
        record_id: str | None = None,
        version: Any = None,
        logical_key: str | None = None,
        idempotency_key: str | None = None,
        expected_version: Any = None,
        expected_record_id: str | None = None,
        expected_received_seq: int | None = None,
        expected_content_hash: str | None = None,
        expected_absent: bool = False,
    ) -> dict[str, Any]:
        """Append one normalized record to ``category.inc`` and return its ref.

        The supplied object is copied, never mutated.  Metadata is available
        both at top level and under ``extensions.storage``.  The original
        content hash is retained even when a generated record ID is needed.
        An idempotency key is checked against all persisted history while the
        write lock is held; an identical request replays the first result and
        a changed request raises ``IDEMPOTENCY_CONFLICT`` without appending.
        """
        category = self._category(category)
        if category == "memory":
            raise StableError("MEMORY_APPEND_USE_DIRECT", "memory envelopes use memory.append", "/category")
        if not isinstance(record, dict):
            record = {"value": record}
        value = clone(record)
        if "schema_version" in value and value.get("schema_version") != SCHEMA_VERSION:
            raise StableError(
                "SCHEMA_VERSION_UNSUPPORTED",
                "record schema_version is unknown or incompatible",
                "/record/schema_version",
                details={"supported": SCHEMA_VERSION, "actual": value.get("schema_version")},
            )
        payload = value.get("payload") if isinstance(value.get("payload"), dict) else {}
        source = source or value.get("source") or payload.get("source") or "api"
        if not isinstance(source, str) or not source:
            raise StableError("SOURCE_INVALID", "source must be a nonempty string", "/source")
        status = status or value.get("validation_status") or value.get("status") or payload.get("validation_status") or payload.get("status") or "pending_validation"
        if status not in EXPLICIT_STATUSES:
            raise StableError("RECORD_STATUS_INVALID", "unsupported validation status", "/status", details={"allowed": sorted(EXPLICIT_STATUSES)})
        ver = str(version if version is not None else _version_of(value))
        key = logical_key or _logical_key_of(value)
        rid_hint = record_id or _record_id_of(value)
        # A caller may retry with the normalized envelope returned by an
        # earlier append.  Compare the original business input and only the
        # caller-supplied identity hints, not allocated storage metadata.
        fingerprint_record = record
        fingerprint_rid = rid_hint
        generated_rid = record_id is None and _record_id_of(value) is None
        if isinstance(record.get("original_record"), dict):
            fingerprint_record = record["original_record"]
            original = fingerprint_record
            retry_extensions = record.get("extensions")
            retry_storage = retry_extensions.get("storage") if isinstance(retry_extensions, dict) else None
            retry_storage = retry_storage if isinstance(retry_storage, dict) else {}
            original_rid = _record_id_of(original)
            if record_id is not None or original_rid is not None:
                fingerprint_rid = record_id or original_rid
            elif retry_storage.get("idempotency_generated_record_id") is True:
                fingerprint_rid = None
            # ``source``, ``status``, ``ver`` and ``key`` were initialized from
            # the normalized envelope when present, preserving explicit first
            # call values; only the business record itself is unwrapped.
        content_digest = content_hash(fingerprint_record)
        fingerprint = content_hash({
            "record": fingerprint_record,
            "source": source,
            "status": status,
            "record_id": fingerprint_rid,
            "record_version": ver,
            "logical_key": key,
        })
        if not isinstance(expected_absent, bool):
            raise StableError("STORAGE_VERSION_PRECONDITION_INVALID", "expected_absent must be boolean", "/expected_absent")
        if expected_received_seq is not None:
            expected_received_seq = integer(
                expected_received_seq, name="expected_received_seq",
                path="/expected_received_seq", minimum=1,
            )
        if expected_content_hash is not None and not isinstance(expected_content_hash, str):
            raise StableError("STORAGE_VERSION_PRECONDITION_INVALID", "expected_content_hash must be a string", "/expected_content_hash")
        has_version_precondition = expected_absent or any(item is not None for item in (
            expected_version, expected_record_id,
            expected_received_seq, expected_content_hash,
        ))
        if has_version_precondition and key is None and expected_record_id is None:
            raise StableError(
                "STORAGE_VERSION_PRECONDITION_INVALID",
                "a version precondition requires logical_key or expected_record_id",
                "/expected_version",
            )
        key_hash = _idempotency_hash(idempotency_key) if idempotency_key is not None else None
        with self._lock():
            current: dict[str, Any] | None = None
            seq: int | None = None
            if has_version_precondition:
                seq, current = self._version_baseline(
                    category, logical_key=key, expected_record_id=expected_record_id,
                )
            if key_hash is not None:
                seq, existing = self._idempotent_replay(category, key_hash, fingerprint, content_digest)
                if existing is not None:
                    return self._append_result(existing)
            elif seq is None:
                seq = self.next_seq(category)
            if expected_absent and current is not None:
                raise self._version_conflict(
                    category, logical_key=key, expected="absent",
                    current=current, reason="expected_absent",
                )
            if not expected_absent and any(item is not None for item in (
                expected_version, expected_record_id,
                expected_received_seq, expected_content_hash,
            )):
                self._check_expected_version(
                    category,
                    expected_version=expected_version,
                    expected_record_id=expected_record_id,
                    expected_received_seq=expected_received_seq,
                    expected_content_hash=expected_content_hash,
                    current=current,
                )
            rid = record_id or _record_id_of(value) or f"{category}-{seq:012d}-{content_hash(value)[:12]}"
            value["original_record"] = clone(record)
            value.setdefault("schema_version", SCHEMA_VERSION)
            value.setdefault("kind", f"{category}.record")
            value["id"] = rid
            value["record_id"] = rid
            value["record_version"] = ver
            value["status"] = status
            value["validation_status"] = status
            value["source"] = source
            value["received_seq"] = seq
            value["content_hash"] = content_digest
            if key is not None:
                value["logical_key"] = key
            extensions = value.setdefault("extensions", {})
            if not isinstance(extensions, dict):
                raise StableError("RECORD_EXTENSIONS_INVALID", "extensions must be an object", "/record/extensions")
            storage_meta = dict(extensions.get("storage")) if isinstance(extensions.get("storage"), dict) else {}
            storage_meta.update({
                "category": category,
                "received_seq": seq,
                "source": source,
                "record_id": rid,
                "record_version": ver,
                "validation_status": status,
                "content_hash": content_digest,
            })
            if key_hash is not None:
                storage_meta["idempotency_hash"] = key_hash
                storage_meta["idempotency_fingerprint"] = fingerprint
                storage_meta["idempotency_generated_record_id"] = generated_rid
            extensions["storage"] = storage_meta
            if isinstance(record, dict) and isinstance(record.get("payload"), dict):
                # Explicit-envelope writes opt into the strict category
                # contract after storage identity fields are normalized.
                # Legacy flat objects remain compatible with existing users.
                validate_or_raise(value, load_schema(f"{category}-record"))
            line = canonical_json(value)
            path = self.root / f"{category}.inc"
            raw = (line + "\n").encode("utf-8")
            try:
                offset = self._append_line(path, line)
            except OSError as exc:
                capacity = getattr(exc, "errno", None) in {28, 122}
                raise StableError(
                    "STORAGE_CAPACITY_EXHAUSTED" if capacity else "STORAGE_IO_ERROR",
                    "storage capacity was exhausted" if capacity else "record append failed; the outcome may be unknown if the write started",
                    f"/{category}",
                    retryable=not capacity,
                    details={
                        "phase": "append",
                        "category": category,
                        "may_have_appended": not capacity,
                        "append_performed": False,
                        "reason": type(exc).__name__,
                        "recovery": "free capacity, verify physical history before retry, and use an idempotency key for automatic replay",
                    },
                ) from None
            self.invalidate_cache(category, source_changed=True)
            item = {
                "record": value,
                "record_id": rid,
                "record_version": ver,
                "logical_key": key,
                "received_seq": seq,
                "validation_status": status,
                "file": path.name,
                "file_role": "inc",
                "offset": offset,
                "end_offset": offset + len(raw),
                "raw_bytes": len(raw),
                "coordinates": ["inc", offset, offset + len(raw)],
                "raw_sha256": _sha256(raw),
            }
            return self._append_result(item)

    @staticmethod
    def _append_line(path: Path, line: str) -> int:
        """Append one line and return its JSON start byte offset.

        A missing separator after a damaged tail terminates that previous raw
        line; the returned coordinate points at the newly appended JSON
        document, not at the inserted separator.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        needs_newline = False
        if path.exists() and path.stat().st_size:
            with path.open("rb") as handle:
                handle.seek(-1, os.SEEK_END)
                needs_newline = handle.read(1) != b"\n"
        with path.open("ab") as handle:
            if needs_newline:
                handle.write(b"\n")
            offset = handle.tell()
            handle.write(line.encode("utf-8") + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        return offset

    @staticmethod
    def _entry_matches(
        entry: dict[str, Any],
        *,
        logical_key: str | None,
        record_id: str | None,
        version: Any,
        source: str | None,
        status: str | None,
    ) -> bool:
        """Apply all non-payload filters to an index entry."""
        if record_id is not None and entry.get("record_id") != str(record_id):
            return False
        if version is not None and entry.get("record_version") != str(version):
            return False
        if logical_key is not None and entry.get("logical_key") != str(logical_key):
            return False
        if source is not None and entry.get("record_source") != source:
            return False
        if status is not None and entry.get("validation_status") != status:
            return False
        return True

    @staticmethod
    def _record_sort_key(entry: dict[str, Any]) -> tuple[str, int, str]:
        """Keep query ordering identical for indexed and streaming paths."""
        return (entry.get("logical_key") or "", entry.get("received_seq", 0), entry.get("record_id") or "")

    def _compaction_path(self, category: str) -> Path:
        """Return the active compaction commit manifest path."""
        return self.root / f"{category}.compaction.json"

    def _compacted_path(self, category: str, generation: str) -> Path:
        """Return the immutable generation data path."""
        return self.root / f"{category}.compacted.{generation}.jsonl"

    @staticmethod
    def _compaction_digest(manifest: dict[str, Any]) -> str:
        """Authenticate all logical and physical compaction metadata."""
        core = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        return content_hash(core)

    def _valid_source_layout(self, sources: list[dict[str, Any]], records: list[dict[str, Any]]) -> bool:
        """Check that source coordinate inventories cover each file exactly."""
        try:
            pseudo = {
                "files": sources,
                "records": records,
                "default": self._default_entries(records),
            }
            return self._valid_index_layout(pseudo)
        except (KeyError, TypeError, ValueError):
            return False

    def _read_usable_compaction(self, category: str) -> dict[str, Any] | None:
        """Load a committed generation only when every integrity predicate fits.

        Source stat identity rejects appends and replacement.  Full compacted
        bytes are hashed before use; a missing/corrupt generation or manifest
        simply makes the default reader fall back to the original JSONL.
        """
        path = self._compaction_path(category)
        try:
            raw_manifest = path.read_bytes()
            value = parse_json(raw_manifest.decode("utf-8"), max_bytes=max(16_777_216, len(raw_manifest)))
        except (OSError, StableError, UnicodeError):
            return None
        if not isinstance(value, dict):
            return None
        try:
            if value.get("schema_version") != SCHEMA_VERSION:
                return None
            if value.get("compaction_version") != COMPACTION_MANIFEST_VERSION:
                return None
            if value.get("kind") != "record_store.compaction_manifest":
                return None
            if value.get("category") != category or value.get("authoritative") is not False:
                return None
            if value.get("manifest_sha256") != self._compaction_digest(value):
                return None
            generation = value["generation"]
            if (
                not isinstance(generation, str) or not generation.startswith("c-")
                or len(generation) > 128
                or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for char in generation)
                or generation in {"c-.", "c-.."}
            ):
                return None
            sources = value["sources"]
            source_records = value["source_records"]
            records = value["records"]
            compacted = value["compacted"]
            default = value["default"]
            if not all(isinstance(item, list) for item in (sources, source_records, records)):
                return None
            if not isinstance(default, dict) or not isinstance(compacted, dict):
                return None
            current_sources = self._source_manifest(category)
            identity_fields = ("file_role", "file", "size", "mtime_ns", "ctime_ns", "inode", "device")
            comparable = [
                {key: item.get(key) for key in identity_fields}
                for item in sources if isinstance(item, dict)
            ]
            if len(comparable) != len(sources):
                return None
            if comparable != current_sources:
                # Copy/restore changes inode and timestamps.  Accept a copied
                # source only when its recorded whole-file SHA-256 also matches;
                # same-size in-place edits therefore cannot pass by stat alone.
                if len(sources) != len(current_sources):
                    return None
                for recorded, current in zip(sources, current_sources):
                    if not isinstance(recorded, dict):
                        return None
                    if any(recorded.get(key) != current.get(key) for key in ("file_role", "file", "size")):
                        return None
                    expected_hash = recorded.get("sha256")
                    if not isinstance(expected_hash, str) or self._hash_file(self.root / current["file"]) != expected_hash:
                        return None
            if not self._valid_source_layout(sources, source_records):
                return None
            if value.get("source_record_count") != len(source_records):
                return None
            if value.get("source_corrupt_count") != sum("parse_error" in item for item in source_records):
                return None

            data_name = f"{category}.compacted.{generation}.jsonl"
            if compacted.get("file") != data_name:
                return None
            data_path = self.root / data_name
            stat = data_path.stat()
            if stat.st_size != compacted.get("size") or self._hash_file(data_path) != compacted.get("sha256"):
                return None
            if compacted.get("record_count") != len(records) or value.get("record_count") != len(records):
                return None

            source_by_coordinate = {
                (entry.get("file_role"), entry.get("offset")): entry
                for entry in source_records if isinstance(entry, dict)
            }
            expected_winners: dict[str, tuple[str, int]] = {}
            expected_ranks: dict[str, tuple[int, int]] = {}
            for source in source_records:
                if not isinstance(source, dict) or "parse_error" in source or not source.get("default_eligible"):
                    continue
                source_key = source.get("logical_key")
                if not source_key:
                    continue
                source_rank = (1 if source.get("file_role") == "inc" else 0, source.get("received_seq", 0))
                if source_key not in expected_ranks or source_rank >= expected_ranks[source_key]:
                    expected_ranks[source_key] = source_rank
                    expected_winners[source_key] = (source.get("file_role"), source.get("offset"))
            actual_winners: dict[str, tuple[str, int]] = {}
            seen_keys: set[str] = set()
            cursor = 0
            expected_line = 1
            for entry in records:
                if not isinstance(entry, dict) or not self._valid_coordinate(entry):
                    return None
                key = entry.get("logical_key")
                if not key or key in seen_keys or not entry.get("default_eligible"):
                    return None
                seen_keys.add(key)
                source = source_by_coordinate.get((entry.get("file_role"), entry.get("offset")))
                if source is None:
                    return None
                original = {name: item for name, item in entry.items() if name != "compacted"}
                if original != source:
                    return None
                actual_winners[key] = (entry.get("file_role"), entry.get("offset"))
                physical = entry.get("compacted")
                if not isinstance(physical, dict) or not self._valid_coordinate(physical):
                    return None
                if physical.get("file") != data_name or physical.get("offset") != cursor:
                    return None
                if physical.get("received_seq") != entry.get("received_seq"):
                    return None
                if physical.get("line") != expected_line or physical.get("end_offset") <= cursor:
                    return None
                cursor = physical["end_offset"]
                expected_line += 1
            if cursor != stat.st_size or default != self._default_entries(records):
                return None
            if actual_winners != expected_winners:
                return None
            if set(default) != seen_keys or value.get("default_keys") != len(seen_keys):
                return None
            return value
        except (KeyError, TypeError, ValueError, OSError, StableError):
            return None

    def _query_compacted(
        self,
        category: str,
        manifest: dict[str, Any] | None = None,
        *,
        logical_key: str | None,
        record_id: str | None,
        version: Any,
        source: str | None,
        status: str | None,
        view: str,
        include_corrupt: bool,
        limit: int,
        read_effects: dict[str, Any] | None = None,
        source_token: tuple[Any, ...] | None = None,
        batch_limits: dict[str, int | None] | None = None,
        coalesce_reads: bool = False,
    ) -> dict[str, Any] | None:
        """Serve an unfiltered default query from one effective record per key."""
        if view != "default" or record_id is not None or version is not None or source is not None or status is not None:
            return None
        manifest = manifest if manifest is not None else self._read_usable_compaction(category)
        if manifest is None:
            return None
        if logical_key is None:
            candidates = list(manifest["records"])
        else:
            candidates = [entry for entry in manifest["records"] if entry.get("logical_key") == str(logical_key)]
        candidates.sort(key=self._record_sort_key)
        if limit:
            candidates = candidates[:limit]
        data_path = self.root / manifest["compacted"]["file"]
        compaction_token = self._compaction_cache_token(category, manifest)
        read_plan = None
        if coalesce_reads:
            items, read_plan = self._read_indexed_batch(
                category, candidates, file_map={"compacted": data_path},
                read_effects=read_effects, source_token=compaction_token,
                cache_scope="compacted", limits=batch_limits or _batch_limits(
                    max_batch_keys=BATCH_READ_MAX_KEYS,
                    max_read_bytes=BATCH_READ_MAX_BYTES,
                    max_range_bytes=BATCH_READ_MAX_RANGE_BYTES,
                    max_gap_bytes=BATCH_READ_MAX_GAP_BYTES,
                    max_pread_calls=None,
                    read_block_bytes=BATCH_READ_BLOCK_BYTES,
                ),
            )
        else:
            items = [
                self._read_indexed_record(
                    category, entry, {"compacted": data_path}, read_effects,
                    source_token=compaction_token, cache_scope="compacted",
                )
                for entry in candidates
            ]
        records = [self._record_result(item) for item in items]
        corrupt: list[dict[str, Any]] = []
        if include_corrupt:
            corrupt = [
                self._public_raw(entry, include_record=False)
                for entry in manifest["source_records"] if "parse_error" in entry
            ]
            if limit:
                corrupt = corrupt[:limit]
        return {
            "category": category,
            "view": view,
            "records": records,
            "count": len(records),
            "corrupt_records": corrupt,
            "corrupt_count": len(corrupt),
            "scanned_lines": manifest["source_record_count"],
            "jsonl_lines_scanned": 0,
            "index_used": True,
            "record_reads": len(records),
            "default_pointer_changed": False,
        }
        if read_effects is not None:
            result["read_effects"] = clone(read_effects)
            if read_plan is not None:
                read_plan["payload_reads"] = len(records)
                read_plan["storage_source"] = "compacted"
                result["read_plan"] = read_plan
            result["record_cache_hits"] = read_effects["record_cache_hits"]
            result["record_cache_misses"] = read_effects["record_cache_misses"]
            result["cache_entries"] = len(self.cache)
            result["cache_enabled"] = self.cache.enabled
        return result

    def compact(self, category: str) -> dict[str, Any]:
        """Create and atomically activate a lossless logical compaction.

        Original JSONL/``.inc`` bytes are never replaced or removed.  Only the
        current default winner for each logical key is written to a new
        generation; all source coordinate metadata remains in the manifest.
        The active manifest is the commit marker.  Failure before its atomic
        replacement leaves a temporary/generation file but no half-active view.
        """
        category = self._category(category)
        with self._lock():
            active = self._read_usable_compaction(category)
            if active is not None:
                return self._compaction_summary(active, changed=False)

            files = self._files(category)
            before_sources = self._source_manifest(category, files, include_sha256=True)
            source_records: list[dict[str, Any]] = []
            winners: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
            for item in self.iter_raw(category):
                source_records.append(self._public_raw(item, include_record=False))
                if "parse_error" in item or not item.get("default_eligible"):
                    continue
                key = item.get("logical_key")
                if key is None:
                    continue
                rank = (1 if item["file_role"] == "inc" else 0, item["received_seq"])
                if key not in winners or rank >= winners[key][0]:
                    winners[key] = (rank, item)
            after_sources = self._source_manifest(category, include_sha256=True)
            if before_sources != after_sources:
                raise StableError(
                    "INDEX_SOURCE_CHANGED",
                    "source records changed during compaction; no generation was activated",
                    "/sources",
                    retryable=True,
                )

            selection = [
                {
                    "logical_key": key,
                    "file_role": winners[key][1]["file_role"],
                    "offset": winners[key][1]["offset"],
                    "raw_sha256": winners[key][1]["raw_sha256"],
                }
                for key in sorted(winners)
            ]
            generation_core = {
                "category": category,
                "sources": before_sources,
                "source_records": source_records,
                "selection": selection,
            }
            generation = "c-" + content_hash(generation_core)[:24]
            data_name = f"{category}.compacted.{generation}.jsonl"
            data_path = self.root / data_name
            temporary_data = self.root / f".{category}.compacted.{generation}.tmp"
            records: list[dict[str, Any]] = []
            cursor = 0
            try:
                with temporary_data.open("wb") as handle:
                    for line_number, key in enumerate(sorted(winners), 1):
                        item = winners[key][1]
                        entry = self._public_raw(item, include_record=False)
                        raw = (canonical_json(item["record"]) + "\n").encode("utf-8")
                        start = cursor
                        cursor += len(raw)
                        handle.write(raw)
                        physical = {
                            "file": data_name,
                            "file_role": "compacted",
                            "line": line_number,
                            "offset": start,
                            "end_offset": cursor,
                            "raw_bytes": len(raw),
                            "raw_sha256": _sha256(raw),
                            "received_seq": item["received_seq"],
                        }
                        entry["compacted"] = physical
                        records.append(entry)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary_data, data_path)
                self._fsync_directory(self.root)
            except OSError as exc:
                raise StableError(
                    "STORAGE_IO_ERROR",
                    "compacted generation was not activated; temporary data was retained",
                    "/compacted",
                    retryable=True,
                    details={"reason": type(exc).__name__, "temporary_file": temporary_data.name},
                ) from None

            default = self._default_entries(records)
            compacted_state = {
                "file": data_name,
                "size": data_path.stat().st_size,
                "sha256": self._hash_file(data_path),
                "record_count": len(records),
            }
            manifest: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "kind": "record_store.compaction_manifest",
                "compaction_version": COMPACTION_MANIFEST_VERSION,
                "authoritative": False,
                "category": category,
                "generation": generation,
                "sources": before_sources,
                "source_records": source_records,
                "source_record_count": len(source_records),
                "source_corrupt_count": sum("parse_error" in item for item in source_records),
                "records": records,
                "record_count": len(records),
                "default": default,
                "default_keys": len(default),
                "compacted": compacted_state,
                "history_view": "original_sources",
                "delete_policy": "no_physical_delete_or_expiry",
                "conflict_policy": "inc_priority_then_received_seq_then_deterministic_tie",
            }
            manifest["manifest_sha256"] = self._compaction_digest(manifest)
            # Refresh the derived original-history index before the commit
            # marker.  A failure here cannot activate the new generation.
            self._rebuild_index_unlocked(category)
            manifest_path = self._compaction_path(category)
            temporary_manifest = self.root / f".{category}.compaction.json.tmp"
            try:
                self._atomic_write_bytes(
                    manifest_path,
                    (canonical_json(manifest) + "\n").encode("utf-8"),
                    temporary=temporary_manifest,
                )
                self._fsync_directory(self.root)
            except OSError as exc:
                raise StableError(
                    "STORAGE_IO_ERROR",
                    "compaction manifest was not activated; temporary manifest was retained",
                    "/manifest",
                    retryable=True,
                    details={"reason": type(exc).__name__, "temporary_file": temporary_manifest.name},
                ) from None
            self.cache.invalidate((category, "record"))
            self._compaction_tokens.pop(category, None)
            return self._compaction_summary(manifest, changed=True)

    @staticmethod
    def _compaction_summary(manifest: dict[str, Any], *, changed: bool) -> dict[str, Any]:
        """Return stable operational facts without embedding all metadata."""
        return {
            "category": manifest["category"],
            "generation": manifest["generation"],
            "manifest": f"{manifest['category']}.compaction.json",
            "compacted_file": manifest["compacted"]["file"],
            "compacted_records": manifest["record_count"],
            "default_keys": manifest["default_keys"],
            "source_records": manifest["source_record_count"],
            "corrupt_records": manifest["source_corrupt_count"],
            "changed": changed,
            "idempotent": not changed,
            "originals_retained": True,
        }

    def compaction_status(self, category: str) -> dict[str, Any]:
        """Report whether the active manifest exists and passed validation."""
        category = self._category(category)
        path = self._compaction_path(category)
        manifest = self._read_usable_compaction(category) if path.exists() else None
        return {
            "category": category,
            "manifest_exists": path.exists(),
            "manifest_valid": manifest is not None,
            "active": manifest is not None,
            "generation": manifest["generation"] if manifest is not None else None,
            "fallback": "original_sources" if manifest is None else "compacted_default",
        }

    @staticmethod
    def _safe_snapshot_member(name: Any) -> str:
        """Accept only a flat, non-traversing snapshot member filename."""
        if not isinstance(name, str) or not name or "\\" in name:
            raise StableError("CHECKPOINT_CORRUPT", "invalid snapshot member path", "/files")
        path = PurePosixPath(name)
        if path.is_absolute() or len(path.parts) != 1 or path.name in {".", ".."}:
            raise StableError("CHECKPOINT_CORRUPT", "snapshot members must be flat filenames", "/files")
        return path.name

    def export_snapshot(
        self,
        destination: str | os.PathLike[str],
        category: str | None = None,
    ) -> dict[str, Any]:
        """Export self-contained JSONL records and a checked snapshot manifest.

        ``destination`` is a directory.  All original source bytes for the
        selected categories are copied, including damaged tails, plus any
        active compacted generation needed for the default view.  The manifest
        records schema/index/compaction versions, file sizes and SHA-256.
        Existing unrelated files are not deleted; same-named members are
        replaced atomically and the manifest is published last.
        """
        categories = [self._category(category)] if category is not None else list(CATEGORIES)
        target = Path(destination)
        if target.exists() and not target.is_dir():
            raise StableError("STORAGE_ROOT_INVALID", "snapshot destination must be a directory", "/destination")
        target.mkdir(parents=True, exist_ok=True)
        files: list[dict[str, Any]] = []
        category_states: dict[str, Any] = {}
        with self._lock():
            shift_path = self.root / "shift-groups.json"
            if shift_path.is_file() and set(categories) == set(CATEGORIES):
                try:
                    shift_manifest = parse_json(shift_path.read_text(encoding="utf-8"))
                    shift_groups = shift_manifest.get("groups", []) if isinstance(shift_manifest, dict) else []
                except (OSError, StableError, UnicodeError):
                    shift_groups = []
                selected_groups = [group for group in shift_groups if isinstance(group, dict)]
                if selected_groups:
                    # A full-store snapshot includes every shift group and its
                    # encoded values/original references.
                    import copy
                    snapshot_shift = copy.deepcopy(shift_manifest)
                    snapshot_shift["groups"] = selected_groups
                    snapshot_shift["categories"] = categories
                    snapshot_shift["manifest_sha256"] = content_hash({
                        key: value for key, value in snapshot_shift.items()
                        if key != "manifest_sha256"
                    })
                    shift_raw = (canonical_json(snapshot_shift) + "\n").encode("utf-8")
                    (target / shift_path.name).write_bytes(shift_raw)
                    files.append({
                        "path": shift_path.name,
                        "category": "*",
                        "role": "shift_groups",
                        "size": len(shift_raw),
                        "sha256": _sha256(shift_raw),
                        "group_count": len(selected_groups),
                    })
            for cat in categories:
                for role, source in self._files(cat):
                    if not source.is_file():
                        continue
                    name = source.name
                    self._safe_snapshot_member(name)
                    shutil.copyfile(source, target / name)
                    stat = source.stat()
                    files.append({
                        "path": name,
                        "category": cat,
                        "role": role,
                        "size": stat.st_size,
                        "sha256": self._hash_file(source),
                        "source_inode": stat.st_ino,
                        "source_device": stat.st_dev,
                    })
                compaction = self._read_usable_compaction(cat)
                if compaction is not None:
                    source = self.root / compaction["compacted"]["file"]
                    name = source.name
                    shutil.copyfile(source, target / name)
                    files.append({
                        "path": name,
                        "category": cat,
                        "role": "compacted",
                        "size": compaction["compacted"]["size"],
                        "sha256": compaction["compacted"]["sha256"],
                        "generation": compaction["generation"],
                    })
                    manifest_name = self._compaction_path(cat).name
                    manifest_raw = self._compaction_path(cat).read_bytes()
                    (target / manifest_name).write_bytes(manifest_raw)
                    files.append({
                        "path": manifest_name,
                        "category": cat,
                        "role": "compaction_manifest",
                        "size": len(manifest_raw),
                        "sha256": _sha256(manifest_raw),
                        "generation": compaction["generation"],
                    })
                    category_states[cat] = {
                        "compaction_generation": compaction["generation"],
                        "source_record_count": compaction["source_record_count"],
                        "default_keys": compaction["default_keys"],
                    }
                else:
                    category_states[cat] = {"compaction_generation": None}
        files.sort(key=lambda item: item["path"])
        manifest: dict[str, Any] = {
            "schema_version": SCHEMA_VERSION,
            "kind": "record_store.snapshot_manifest",
            "snapshot_version": SNAPSHOT_MANIFEST_VERSION,
            "index_version": INDEX_VERSION,
            "compaction_version": COMPACTION_MANIFEST_VERSION,
            "authoritative": False,
            "categories": categories,
            "category_states": category_states,
            "files": files,
            "record_semantics": "original_jsonl_plus_optional_logical_compaction",
            "restore_steps": [
                "verify_schema_and_file_hashes",
                "copy_flat_members_into_an_empty_record_root",
                "rebuild_missing_indexes_from_original_jsonl",
                "query_default_explicit_all_raw_and_get_many",
            ],
            "limitations": "single-host logical snapshot; no live cross-host writer coordination",
        }
        manifest["manifest_sha256"] = self._snapshot_digest(manifest)
        raw = (canonical_json(manifest) + "\n").encode("utf-8")
        self._atomic_write_bytes(target / "snapshot.manifest.json", raw)
        self._fsync_directory(target)
        return {
            "manifest": "snapshot.manifest.json",
            "destination": str(target),
            "categories": categories,
            "file_count": len(files) + 1,
            "bytes": sum(item["size"] for item in files) + len(raw),
            "complete": True,
            "originals_retained": True,
        }

    @staticmethod
    def _snapshot_digest(manifest: dict[str, Any]) -> str:
        """Authenticate snapshot compatibility and the complete file list."""
        core = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
        return content_hash(core)

    @classmethod
    def _read_snapshot_manifest(cls, source: Path) -> dict[str, Any]:
        """Parse and authenticate a snapshot manifest before touching data."""
        path = source / "snapshot.manifest.json" if source.is_dir() else source
        try:
            raw = path.read_bytes()
            manifest = parse_json(raw.decode("utf-8"), max_bytes=max(16_777_216, len(raw)))
        except (OSError, StableError, UnicodeError):
            raise StableError("CHECKPOINT_CORRUPT", "snapshot manifest is missing or unreadable", "/manifest") from None
        if not isinstance(manifest, dict):
            raise StableError("CHECKPOINT_CORRUPT", "snapshot manifest must be an object", "/manifest")
        if manifest.get("schema_version") != SCHEMA_VERSION:
            raise StableError(
                "KNOWLEDGE_VERSION_INCOMPATIBLE",
                "snapshot schema version is not supported",
                "/manifest/schema_version",
                details={"expected": SCHEMA_VERSION, "actual": manifest.get("schema_version")},
            )
        if manifest.get("snapshot_version") != SNAPSHOT_MANIFEST_VERSION:
            raise StableError(
                "KNOWLEDGE_VERSION_INCOMPATIBLE",
                "snapshot manifest version is not supported",
                "/manifest/snapshot_version",
            )
        if manifest.get("kind") != "record_store.snapshot_manifest":
            raise StableError("CHECKPOINT_CORRUPT", "wrong snapshot manifest kind", "/manifest/kind")
        if manifest.get("manifest_sha256") != cls._snapshot_digest(manifest):
            raise StableError("RECORD_HASH_MISMATCH", "snapshot manifest checksum does not match", "/manifest/manifest_sha256")
        if manifest.get("index_version") != INDEX_VERSION or manifest.get("compaction_version") != COMPACTION_MANIFEST_VERSION:
            raise StableError("KNOWLEDGE_VERSION_INCOMPATIBLE", "snapshot derived-format version is unsupported", "/manifest")
        categories = manifest.get("categories")
        states = manifest.get("category_states")
        if not isinstance(manifest.get("files"), list) or not isinstance(categories, list):
            raise StableError("CHECKPOINT_CORRUPT", "snapshot files/categories are missing", "/manifest")
        if (
            not categories or len(set(categories)) != len(categories)
            or any(category not in CATEGORIES for category in categories)
            or not isinstance(states, dict)
            or set(states) != set(categories)
            or any(not isinstance(state, dict) for state in states.values())
        ):
            raise StableError("CHECKPOINT_CORRUPT", "snapshot categories/state map is invalid", "/manifest")
        return manifest

    @classmethod
    def verify_snapshot(cls, source: str | os.PathLike[str]) -> dict[str, Any]:
        """Verify compatibility and every listed file without importing it."""
        root = Path(source)
        manifest = cls._read_snapshot_manifest(root)
        base = root if root.is_dir() else root.parent
        names: set[str] = set()
        total_bytes = 0
        for index, item in enumerate(manifest["files"]):
            if not isinstance(item, dict):
                raise StableError("CHECKPOINT_CORRUPT", "file entry must be an object", f"/files/{index}")
            name = cls._safe_snapshot_member(item.get("path"))
            if name in names or name == "snapshot.manifest.json":
                raise StableError("CHECKPOINT_CORRUPT", "duplicate/reserved snapshot member", f"/files/{index}/path")
            names.add(name)
            path = base / name
            try:
                stat = path.stat()
                actual = cls._hash_file(path)
            except OSError:
                raise StableError("CHECKPOINT_NOT_FOUND", "listed snapshot file is missing", f"/files/{index}/path", details={"file": name}) from None
            if not path.is_file() or stat.st_size != item.get("size") or actual != item.get("sha256"):
                raise StableError("RECORD_HASH_MISMATCH", "snapshot file size/hash does not match", f"/files/{index}", details={"file": name})
            if (
                (item.get("category") not in manifest["categories"] and item.get("role") != "shift_groups")
                or item.get("role") not in {"main", "inc", "compacted", "compaction_manifest", "shift_groups"}
            ):
                raise StableError("CHECKPOINT_CORRUPT", "invalid snapshot category/role", f"/files/{index}")
            total_bytes += stat.st_size
        return {
            "valid": True,
            "schema_version": manifest["schema_version"],
            "snapshot_version": manifest["snapshot_version"],
            "categories": manifest["categories"],
            "file_count": len(names),
            "bytes": total_bytes,
            "manifest_sha256": manifest["manifest_sha256"],
        }

    @classmethod
    def import_snapshot(
        cls,
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        overwrite: bool = False,
        activate: bool = True,
    ) -> "RecordStore":
        """Restore verified snapshot members into ``destination``.

        ``overwrite=False`` requires an absent/empty destination.  Overwrite
        swaps listed files through a temporary backup directory and restores
        previous members if copying or validation fails.  For a snapshot with
        no generation of its own, an old active compaction commit is moved into
        that backup (not deleted), so stale defaults cannot survive restore.
        Source files belonging to a selected category but absent from the
        snapshot are moved to the backup too, making category restore exact.
        Unselected categories are left untouched.
        """
        base = Path(source)
        manifest = cls._read_snapshot_manifest(base)
        cls.verify_snapshot(base)
        target = Path(destination)
        if target.exists() and not target.is_dir():
            raise StableError("STORAGE_ROOT_INVALID", "restore destination is not a directory", "/destination")
        if not overwrite and target.exists() and any(target.iterdir()):
            raise StableError("SNAPSHOT_EXISTS", "restore target is not empty; use an empty destination or overwrite=True", "/destination")
        target.mkdir(parents=True, exist_ok=True)
        source_dir = base if base.is_dir() else base.parent
        if source_dir.resolve() == target.resolve():
            raise StableError("STORAGE_ROOT_INVALID", "snapshot source and restore destination must differ", "/destination")
        store = cls(target)
        selected: list[tuple[str, str]] = []
        for item in manifest["files"]:
            name = cls._safe_snapshot_member(item["path"])
            role = item["role"]
            if not activate and role in {"compacted", "compaction_manifest"}:
                continue
            selected.append((name, role))
        for category in manifest["categories"]:
            state = manifest.get("category_states", {}).get(category, {})
            listed_names = {name for name, _role in selected}
            for _role, source in store._files(category):
                if source.name not in listed_names:
                    selected.append((source.name, "stale_source"))
            if not activate or not state.get("compaction_generation"):
                manifest_name = store._compaction_path(category).name
                if manifest_name not in listed_names:
                    selected.append((manifest_name, "stale_compaction"))
        # A full older snapshot predates shift-group sidecars.  On overwrite,
        # retire the current sidecar too so it cannot survive as a stale view.
        if overwrite and set(manifest["categories"]) == set(CATEGORIES):
            shift_name = "shift-groups.json"
            if shift_name not in listed_names and (target / shift_name).exists():
                selected.append((shift_name, "stale_shift_groups"))

        backup = Path(tempfile.mkdtemp(prefix=".restore-backup-", dir=target))
        installed: list[str] = []
        displaced: list[str] = []
        try:
            with store._lock():
                for name, _role in selected:
                    destination_path = target / name
                    if destination_path.exists():
                        shutil.move(str(destination_path), str(backup / name))
                        displaced.append(name)
                    if _role in {"stale_compaction", "stale_shift_groups"}:
                        continue
                    shutil.copyfile(source_dir / name, destination_path)
                    installed.append(name)
                for category in manifest["categories"]:
                    state = manifest.get("category_states", {}).get(category, {})
                    if activate and state.get("compaction_generation"):
                        if store._read_usable_compaction(category) is None:
                            raise StableError("CHECKPOINT_CORRUPT", "restored compaction manifest did not validate", "/destination")
                    store._rebuild_index_unlocked(category)
                    store.invalidate_cache(category)
                cls._fsync_directory(target)
        except (OSError, StableError):
            for name in installed:
                try:
                    (target / name).unlink()
                except OSError:
                    pass
            for name in displaced:
                backup_path = backup / name
                if backup_path.exists():
                    shutil.move(str(backup_path), str(target / name))
            raise
        finally:
            # rmdir removes an unused/fully rolled-back backup.  A nonempty
            # backup is retained after successful overwrite or failed rollback.
            try:
                backup.rmdir()
            except OSError:
                pass
        return store

    def restore_snapshot(
        self,
        source: str | os.PathLike[str],
        *,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Restore into this store and return verification plus query scope."""
        verification = self.verify_snapshot(source)
        self.import_snapshot(source, self.root, overwrite=overwrite)
        return {"restored": True, "root": str(self.root), "verification": verification}

    def _query_indexed(
        self,
        category: str,
        index: dict[str, Any],
        *,
        logical_key: str | None,
        record_id: str | None,
        version: Any,
        source: str | None,
        status: str | None,
        view: str,
        include_corrupt: bool,
        limit: int,
        read_effects: dict[str, Any] | None = None,
        source_token: tuple[Any, ...] | None = None,
        batch_limits: dict[str, int | None] | None = None,
        coalesce_reads: bool = True,
    ) -> dict[str, Any]:
        """Select candidates through the key trie and read result coordinates."""
        selected: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        candidates: list[dict[str, Any]] = []
        corrupt: list[dict[str, Any]] = []
        direct_default = (
            view == "default" and record_id is None and version is None
            and source is None and status is None
        )
        positions = {
            (entry["file_role"], entry["offset"]): entry
            for entry in index["records"] if "parse_error" not in entry
        }
        key_candidates: list[dict[str, Any]] | None = None
        if logical_key is not None and record_id is None:
            wanted_key = str(logical_key)
            coordinates = _trie_lookup(index["key_index"], wanted_key, read_effects)
            if coordinates is None:
                raise _IndexUnusable()
            key_candidates = []
            for coordinate in coordinates:
                entry = positions.get(coordinate)
                if entry is None:
                    raise _IndexUnusable()
                # Hash-prefix/first-char buckets are not proof of equality.
                if entry.get("logical_key") == wanted_key:
                    key_candidates.append(entry)
        if direct_default and logical_key is not None:
            # Use the trie candidates for the actual winner selection, not
            # merely as an accounting walk beside the default-pointer map.
            if key_candidates is None:
                raise _IndexUnusable()
            winner: tuple[tuple[int, int], dict[str, Any]] | None = None
            for entry in key_candidates:
                if not entry.get("default_eligible"):
                    continue
                rank = (1 if entry["file_role"] == "inc" else 0, entry["received_seq"])
                if winner is None or rank >= winner[0]:
                    winner = (rank, entry)
            if winner is not None:
                candidates.append(winner[1])
        elif direct_default:
            for key in list(index["default"]):
                pointer = index["default"].get(key)
                if pointer is None:
                    continue
                entry = positions.get((pointer["file_role"], pointer["offset"]))
                if entry is None:
                    raise _IndexUnusable()
                candidates.append(entry)
        if direct_default:
            if include_corrupt:
                corrupt = [
                    self._public_raw(entry, include_record=False)
                    for entry in index["records"] if "parse_error" in entry
                ]
        else:
            scan_entries = key_candidates if key_candidates is not None else index["records"]
            for entry in scan_entries:
                if "parse_error" in entry:
                    if include_corrupt or view == "raw":
                        corrupt.append(self._public_raw(entry, include_record=False))
                    continue
                if not self._entry_matches(entry, logical_key=logical_key, record_id=record_id, version=version, source=source, status=status):
                    continue
                if view in {"explicit", "all", "raw"}:
                    candidates.append(entry)
                    continue
                if not entry.get("default_eligible"):
                    continue
                key = entry.get("logical_key")
                if key is None:
                    continue
                rank = (1 if entry["file_role"] == "inc" else 0, entry["received_seq"])
                if key not in selected or rank >= selected[key][0]:
                    selected[key] = (rank, entry)
            if view == "default":
                candidates = [selected[key][1] for key in sorted(selected)]
        candidates.sort(key=self._record_sort_key)
        if limit:
            candidates = candidates[:limit]
            corrupt = corrupt[:limit]
        read_plan: dict[str, Any] | None = None
        if coalesce_reads:
            items, read_plan = self._read_indexed_batch(
                category, candidates,
                file_map=self._file_map(category),
                read_effects=read_effects, source_token=source_token,
                cache_scope="index",
                limits=batch_limits or _batch_limits(
                    max_batch_keys=BATCH_READ_MAX_KEYS,
                    max_read_bytes=BATCH_READ_MAX_BYTES,
                    max_range_bytes=BATCH_READ_MAX_RANGE_BYTES,
                    max_gap_bytes=BATCH_READ_MAX_GAP_BYTES,
                    max_pread_calls=None,
                    read_block_bytes=BATCH_READ_BLOCK_BYTES,
                ),
            )
        else:
            items = [
                self._read_indexed_record(
                    category, entry, read_effects=read_effects,
                    source_token=source_token,
                )
                for entry in candidates
            ]
        records = [self._record_result(item) for item in items]
        result = {
            "category": category,
            "view": view,
            "records": records,
            "count": len(records),
            "corrupt_records": corrupt,
            "corrupt_count": len(corrupt),
            "scanned_lines": index["record_count"],
            "jsonl_lines_scanned": 0,
            "index_used": True,
            "record_reads": len(records),
            "default_pointer_changed": False,
        }
        if read_effects is not None:
            result["read_effects"] = clone(read_effects)
            if read_plan is not None:
                read_plan["first_char_lookup"] = logical_key is not None and record_id is None
                read_plan["candidate_coordinates"] = len(key_candidates) if key_candidates is not None else None
                read_plan["payload_reads"] = len(records)
                result["read_plan"] = read_plan
            else:
                result["read_plan"] = {
                    "mode": "json_metadata_trie_and_coordinate_pread",
                    "binary_inode_claimed": False,
                    "first_char_lookup": logical_key is not None and record_id is None,
                    "candidate_coordinates": len(key_candidates) if key_candidates is not None else None,
                    "payload_reads": len(records),
                    "logical_io": 1,
                    "logical_io_counts": {
                        "batch_operations": 1,
                        "record_reads": len(records),
                        "record_calls": read_effects["record_calls"],
                        "record_bytes": read_effects["record_bytes"],
                        "index_calls": read_effects["index_calls"],
                        "index_bytes": read_effects["index_bytes"],
                        "total_calls": read_effects["calls"],
                        "total_bytes": read_effects["bytes"],
                    },
                }
            result["record_cache_hits"] = read_effects["record_cache_hits"]
            result["record_cache_misses"] = read_effects["record_cache_misses"]
            result["index_cache_hits"] = read_effects["index_cache_hits"]
            result["index_cache_misses"] = read_effects["index_cache_misses"]
            result["cache_entries"] = len(self.cache)
            result["cache_enabled"] = self.cache.enabled
        return result

    def _query_streaming(
        self,
        category: str,
        *,
        logical_key: str | None,
        record_id: str | None,
        version: Any,
        source: str | None,
        status: str | None,
        view: str,
        include_corrupt: bool,
        limit: int,
    ) -> dict[str, Any]:
        """Fallback implementation that streams and parses every source line."""
        selected: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        records: list[dict[str, Any]] = []
        corrupt: list[dict[str, Any]] = []
        scanned = 0
        for item in self.iter_raw(category):
            scanned += 1
            if "parse_error" in item:
                if include_corrupt or view == "raw":
                    corrupt.append(self._public_raw(item, include_record=False))
                continue
            record = item["record"]
            if not self._entry_matches(item, logical_key=logical_key, record_id=record_id, version=version, source=source, status=status):
                continue
            if view in {"explicit", "all", "raw"}:
                records.append(self._record_result(item))
                continue
            if not item.get("default_eligible"):
                continue
            key = item["logical_key"]
            if key is None:
                continue
            rank = (1 if item["file_role"] == "inc" else 0, item["received_seq"])
            if key not in selected or rank >= selected[key][0]:
                selected[key] = (rank, item)
        if view == "default":
            for key in sorted(selected):
                records.append(self._record_result(selected[key][1]))
        records.sort(key=lambda entry: (entry.get("logical_key") or "", entry.get("received_seq", 0), entry.get("record_id") or ""))
        if limit:
            records = records[:limit]
            corrupt = corrupt[:limit]
        return {
            "category": category,
            "view": view,
            "records": records,
            "count": len(records),
            "corrupt_records": corrupt,
            "corrupt_count": len(corrupt),
            "scanned_lines": scanned,
            "jsonl_lines_scanned": scanned,
            "index_used": False,
            "record_reads": len(records),
            "default_pointer_changed": False,
        }

    def query(
        self,
        category: str,
        *,
        logical_key: str | None = None,
        record_id: str | None = None,
        version: Any = None,
        source: str | None = None,
        status: str | None = None,
        view: str = "default",
        include_corrupt: bool = False,
        limit: int = 1000,
        observe_reads: bool = False,
        verify_content: bool = False,
        max_batch_keys: int = BATCH_READ_MAX_KEYS,
        max_read_bytes: int = BATCH_READ_MAX_BYTES,
        max_range_bytes: int = BATCH_READ_MAX_RANGE_BYTES,
        max_gap_bytes: int = BATCH_READ_MAX_GAP_BYTES,
        max_pread_calls: int | None = None,
        read_block_bytes: int = BATCH_READ_BLOCK_BYTES,
        coalesce_reads: bool | None = None,
    ) -> dict[str, Any]:
        """Query default, explicit, history or raw records.

        Valid indexes supply metadata and exact replay coordinates; only final
        result payloads are read.  Missing, stale or damaged indexes are rebuilt
        from JSONL.  A coordinate/hash race falls back to the streaming reader,
        so a bad derived snapshot is never interpreted as a missing record.

        ``verify_content=True`` hashes every current source before using a
        cached record.  The default uses size/stat transitions plus hashes on
        same-size metadata changes; it cannot detect an adversarial rewrite
        that preserves all stat fields.  Views and version selection are the
        same on cached and uncached paths because selection happens on index
        metadata before any cached payload is consulted.
        """
        category = self._category(category)
        if view not in {"default", "explicit", "all", "raw"}:
            raise StableError("QUERY_VIEW_INVALID", "view must be default, explicit, all or raw", "/view")
        limit = integer(limit, name="limit", path="/limit", minimum=0, maximum=100_000)
        batch_limits = _batch_limits(
            max_batch_keys=max_batch_keys,
            max_read_bytes=max_read_bytes,
            max_range_bytes=max_range_bytes,
            max_gap_bytes=max_gap_bytes,
            max_pread_calls=max_pread_calls,
            read_block_bytes=read_block_bytes,
        )
        if coalesce_reads is not None and not isinstance(coalesce_reads, bool):
            raise StableError("INPUT_INVALID", "coalesce_reads must be boolean or null", "/coalesce_reads")
        if coalesce_reads is None:
            # Preserve historical accounting for an unfiltered default query;
            # selective ID/key/version queries use the planner by default and
            # full scans can opt in explicitly with coalesce_reads=True.
            coalesce_reads = not (
                direct_default_query := (
                    view == "default" and logical_key is None and record_id is None
                    and version is None and source is None and status is None
                )
            )
        if view == "explicit" and not record_id:
            raise StableError("RECORD_ID_REQUIRED", "explicit view requires record_id", "/record_id")
        options = {
            "logical_key": logical_key,
            "record_id": record_id,
            "version": version,
            "source": source,
            "status": status,
            "view": view,
            "include_corrupt": include_corrupt,
            "limit": limit,
        }
        effects = _new_read_effects("injected_reader" if self.reader is not None else "pread") if observe_reads else None
        source_token = (
            self._verify_source_content(category, effects)
            if verify_content else self._source_cache_token(category)
        )
        self._note_cache_query()
        compacted_manifest = self._read_usable_compaction(category)
        if compacted_manifest is not None:
            try:
                compacted = self._query_compacted(
                    category, compacted_manifest, **options, read_effects=effects,
                    source_token=source_token, batch_limits=batch_limits,
                    coalesce_reads=coalesce_reads,
                )
                if compacted is not None:
                    return compacted
            except _IndexUnusable:
                # A generation can disappear or change after validation.  Do
                # not treat that as data loss: original history remains.
                self.cache.invalidate((category, "record", "compacted"))
        try:
            return self._query_indexed(
                category, self._ensure_index(category, effects),
                **options, read_effects=effects, source_token=source_token,
                batch_limits=batch_limits, coalesce_reads=coalesce_reads,
            )
        except _IndexUnusable as exc:
            self.cache.invalidate((category, "record", "index"))
            if effects is not None:
                effects["fallbacks"] += 1
                effects["faults"].append({"phase": "indexed_record_read", "code": exc.code, **clone(exc.details)})
            with self._lock():
                self._rebuild_index_unlocked(category, effects)
            index = self._read_usable_index(category, effects)
            if index is not None:
                try:
                    return self._query_indexed(
                        category, index, **options, read_effects=effects,
                        source_token=source_token,
                        batch_limits=batch_limits, coalesce_reads=coalesce_reads,
                    )
                except _IndexUnusable as exc:
                    if effects is not None:
                        effects["fallbacks"] += 1
                        effects["faults"].append({"phase": "rebuilt_index_read", "code": exc.code, **clone(exc.details)})
            result = self._query_streaming(category, **options)
            if effects is not None:
                result["read_effects"] = clone(effects)
                result["read_plan"] = {
                    "mode": "full_jsonl_stream_fallback",
                    "binary_inode_claimed": False,
                }
            return result

    @staticmethod
    def _record_result(item: dict[str, Any]) -> dict[str, Any]:
        """Assemble a query result with both record and replay coordinates."""
        return {
            "record_id": item.get("record_id"),
            "record_version": item.get("record_version"),
            "logical_key": item.get("logical_key"),
            "received_seq": item["received_seq"],
            "validation_status": item.get("validation_status"),
            "source": item["record"].get("source") if isinstance(item["record"], dict) else None,
            "file": item["file"],
            "file_role": item.get("file_role"),
            "offset": item["offset"],
            "end_offset": item["end_offset"],
            "length": item.get("raw_bytes"),
            "coordinates": clone(item.get("coordinates")),
            "raw_sha256": item["raw_sha256"],
            "record": clone(item["record"]),
        }

    def get(self, category: str, record_id: str, version: Any = None) -> dict[str, Any]:
        """Explicitly read one record by ID and optional version."""
        result = self.query(category, record_id=record_id, version=version, view="explicit", limit=0)
        if not result["records"]:
            raise StableError("RECORD_NOT_FOUND", "no record matches the explicit ID/version", "/record_id", details={"record_id": record_id, "version": str(version) if version is not None else None})
        return result["records"][-1]

    @staticmethod
    def _ordered_requested_keys(keys: list[str] | None) -> list[str] | None:
        """Deduplicate requests while retaining first-occurrence order."""
        if keys is None:
            return None
        try:
            return list(dict.fromkeys(keys))
        except TypeError:
            raise StableError(
                "INPUT_INVALID", "keys must be a sequence of hashable logical keys",
                "/keys",
            ) from None

    def _batch_result(
        self,
        found: dict[str, dict[str, Any]],
        requested_order: list[str] | None,
        *,
        requested_keys: list[str] | None = None,
        plan: dict[str, Any],
        effects: dict[str, Any],
        observe_reads: bool,
    ) -> BatchReadResult:
        """Align found values to the first request order and attach metrics."""
        values = (
            dict(found) if requested_order is None
            else {key: found.get(key) for key in requested_order}
        )
        if requested_keys is not None:
            duplicate_requests = len(requested_keys) - len(requested_order or [])
            plan["requested_keys"] = len(requested_keys)
            plan["requested_key_count"] = len(requested_keys)
            plan["requested_key_order"] = list(requested_keys)
            plan["unique_requested_keys"] = len(requested_order or [])
            plan["unique_requested_key_count"] = len(requested_order or [])
            plan["duplicate_requested_keys"] = duplicate_requests
            plan["requested_duplicates_removed"] = duplicate_requests
            plan["deduplicated_count"] = (
                plan.get("duplicate_coordinates", 0) + duplicate_requests
            )
            plan["result_key_order"] = list(requested_order or [])
            plan["missing_keys"] = [
                key for key in requested_order or [] if values.get(key) is None
            ]
            plan["found_keys"] = [
                key for key in requested_order or [] if values.get(key) is not None
            ]
        else:
            plan["requested_keys"] = None
            plan["requested_key_count"] = None
            plan["requested_key_order"] = None
            plan["unique_requested_keys"] = None
            plan["unique_requested_key_count"] = None
            plan["duplicate_requested_keys"] = 0
            plan["requested_duplicates_removed"] = 0
            plan["result_key_order"] = list(found)
            plan["missing_keys"] = []
            plan["found_keys"] = [key for key, value in found.items() if value is not None]
        # Diagnostics are non-enumerated mapping attributes/virtual keys, so
        # exposing them even when observe_reads=False does not alter the
        # historical requested-key mapping.
        public_effects = clone(effects)
        return BatchReadResult(
            values,
            read_plan=clone(plan),
            read_effects=public_effects,
            cache_entries=len(self.cache),
            cache_enabled=self.cache.enabled,
        )

    def _stream_batch_plan(
        self,
        *,
        selected_count: int,
        effects: dict[str, Any],
        limits: dict[str, int | None],
        reason: str,
        source: str = "stream",
    ) -> dict[str, Any]:
        """Describe authoritative streaming recovery without hiding its I/O."""
        return {
            "version": BATCH_READ_PLAN_VERSION,
            "mode": "full_jsonl_stream_fallback",
            "binary_inode_claimed": False,
            "selected_records": selected_count,
            "unique_coordinates": selected_count,
            "deduplicated_coordinates": selected_count,
            "duplicate_coordinates": 0,
            "original_coordinates": [],
            "merged_ranges": [],
            "estimated_pread_calls": 0,
            "estimated_bytes": 0,
            "actual_pread_calls": effects["stream_calls"] if source == "stream" else effects["record_calls"],
            "actual_bytes": effects["stream_bytes"] if source == "stream" else effects["record_bytes"],
            "bytes": effects["stream_bytes"] if source == "stream" else effects["record_bytes"],
            "record_bytes": effects["record_bytes"],
            "cache_hits": effects["record_cache_hits"],
            "cache_misses": effects["record_cache_misses"],
            "cache_inserts": effects["record_cache_inserts"],
            "fallback_used": True,
            "fallback_reasons": [{"code": reason, "strategy": "stream_authoritative_jsonl"}],
            "budget": clone(limits),
            "budget_enforced_before_payload_read": False,
            "reads": [],
            "logical_io": 1,
            "logical_io_counts": {
                "batch_operations": 1,
                "selected_records": selected_count,
                "record_reads": selected_count,
                "record_cache_hits": effects["record_cache_hits"],
                "record_cache_misses": effects["record_cache_misses"],
                "actual_pread_calls": effects["stream_calls"] if source == "stream" else effects["record_calls"],
                "record_calls": effects["record_calls"],
                "record_bytes": effects["record_bytes"],
                "stream_calls": effects["stream_calls"],
                "stream_bytes": effects["stream_bytes"],
                "index_calls": effects["index_calls"],
                "index_bytes": effects["index_bytes"],
                "total_calls": effects["calls"],
                "total_bytes": effects["bytes"],
            },
        }

    def get_many(
        self,
        category: str,
        keys: list[str] | None = None,
        *,
        view: str = "default",
        predicate: Any = None,
        verify_content: bool = False,
        observe_reads: bool = False,
        max_batch_keys: int = BATCH_READ_MAX_KEYS,
        max_read_bytes: int = BATCH_READ_MAX_BYTES,
        max_range_bytes: int = BATCH_READ_MAX_RANGE_BYTES,
        max_gap_bytes: int = BATCH_READ_MAX_GAP_BYTES,
        max_pread_calls: int | None = None,
        read_block_bytes: int = BATCH_READ_BLOCK_BYTES,
        coalesce_reads: bool = True,
    ) -> BatchReadResult:
        """Batch-read logical keys and align by first requested occurrence.

        Missing requested keys map to ``None``; duplicate keys are evaluated
        once and do not create duplicate mapping members.  ``keys=None`` keeps
        predicate-selected found-key insertion order.  Read planning sorts
        physical coordinates, deduplicates exact ranges and coalesces adjacent
        or same-logical-block ranges.  The returned :class:`BatchReadResult` is
        still the requested-key mapping; ``read_plan``/``read_effects`` are
        attributes and also available through absent diagnostic mapping keys,
        while :meth:`BatchReadResult.observed` returns a plain query-like
        envelope.  If a real requested key has a diagnostic name, its mapping
        value takes precedence and the attribute remains available.

        Budgets are checked before payload I/O and apply to unique selected
        records, merged bytes, per-range bytes and estimated pread calls.  A
        range too large to merge is split at record boundaries; an individually
        oversized record is chunked.  Coordinate races stream the authoritative
        JSONL and mark ``fallback_used`` rather than reporting false zero I/O.
        """
        category = self._category(category)
        if view not in {"default", "all"}:
            raise StableError("QUERY_VIEW_INVALID", "batch lookup supports default or all", "/view")
        limits = _batch_limits(
            max_batch_keys=max_batch_keys,
            max_read_bytes=max_read_bytes,
            max_range_bytes=max_range_bytes,
            max_gap_bytes=max_gap_bytes,
            max_pread_calls=max_pread_calls,
            read_block_bytes=read_block_bytes,
        )
        if not isinstance(observe_reads, bool) or not isinstance(coalesce_reads, bool):
            raise StableError("INPUT_INVALID", "observe_reads and coalesce_reads must be boolean", "/get_many")
        if keys is None:
            requested_keys = None
        else:
            try:
                requested_keys = list(keys)
            except TypeError:
                raise StableError(
                    "INPUT_INVALID", "keys must be an iterable of logical keys",
                    "/keys",
                ) from None
        requested_order = self._ordered_requested_keys(requested_keys)
        if requested_order is not None and len(requested_order) > limits["max_batch_keys"]:
            raise StableError(
                "LIMIT_EXCEEDED",
                "unique requested keys exceed max_batch_keys",
                "/max_batch_keys",
                details={
                    "requested_unique_keys": len(requested_order),
                    "max_batch_keys": limits["max_batch_keys"],
                    "missing_key_semantics": False,
                },
            )
        wanted = set(requested_order) if requested_order is not None else None
        effects = _new_read_effects("injected_reader" if self.reader is not None else "pread")
        source_token = (
            self._verify_source_content(category, effects)
            if verify_content else self._source_cache_token(category)
        )
        self._note_cache_query()
        compacted = self._read_usable_compaction(category) if view == "default" else None
        if compacted is not None:
            data_path = self.root / compacted["compacted"]["file"]
            try:
                compacted_entries = []
                compacted_keys = []
                for entry in compacted["records"]:
                    key = entry.get("logical_key")
                    if key is None:
                        continue
                    if wanted is not None and key not in wanted:
                        continue
                    if wanted is None and predicate is not None and not predicate(key):
                        continue
                    compacted_entries.append(entry)
                    compacted_keys.append(key)
                compaction_token = self._compaction_cache_token(category, compacted)
                if coalesce_reads:
                    items, plan = self._read_indexed_batch(
                        category, compacted_entries,
                        file_map={"compacted": data_path},
                        read_effects=effects, source_token=compaction_token,
                        cache_scope="compacted", limits=limits,
                    )
                else:
                    items = [
                        self._read_indexed_record(
                            category, entry, {"compacted": data_path}, effects,
                            source_token=compaction_token, cache_scope="compacted",
                        )
                        for entry in compacted_entries
                    ]
                    plan = self._stream_batch_plan(
                        selected_count=len(items), effects=effects, limits=limits,
                        reason="coalesce_reads_disabled", source="record",
                    )
                    plan["mode"] = "per_record_compacted_pread"
                    plan["fallback_used"] = False
                    plan["fallback_reasons"] = []
                found = {
                    key: self._record_result(item)
                    for key, item in zip(compacted_keys, items)
                }
                return self._batch_result(
                    found, requested_order, requested_keys=requested_keys,
                    plan=plan, effects=effects, observe_reads=observe_reads,
                )
            except _IndexUnusable:
                self.cache.invalidate((category, "record", "compacted"))
        while True:
            try:
                index = self._ensure_index(category, effects)
                entries = index["records"]
                break
            except _IndexUnusable:
                # ``_ensure_index`` normally rebuilds; this is only a defensive
                # path for an invalid coordinate discovered by a caller.
                with self._lock():
                    self._rebuild_index_unlocked(category, effects)
        selected: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        try:
            for entry in entries:
                if "parse_error" in entry:
                    continue
                key = entry.get("logical_key")
                if key is None:
                    continue
                if wanted is not None and key not in wanted:
                    continue
                if wanted is None and predicate is not None and not predicate(key):
                    continue
                if view == "default" and not entry.get("default_eligible"):
                    continue
                rank = (1 if entry["file_role"] == "inc" else 0, entry["received_seq"])
                if key not in selected or rank >= selected[key][0]:
                    selected[key] = (rank, entry)
            selected_entries = [entry for _, entry in selected.values()]
            if coalesce_reads:
                items, plan = self._read_indexed_batch(
                    category, selected_entries,
                    file_map=self._file_map(category),
                    read_effects=effects, source_token=source_token,
                    cache_scope="index", limits=limits,
                )
            else:
                items = [
                    self._read_indexed_record(
                        category, entry, read_effects=effects,
                        source_token=source_token,
                    )
                    for entry in selected_entries
                ]
                plan = self._stream_batch_plan(
                    selected_count=len(items), effects=effects, limits=limits,
                    reason="coalesce_reads_disabled", source="record",
                )
                plan["mode"] = "per_record_coordinate_pread"
                plan["fallback_used"] = False
                plan["fallback_reasons"] = []
            found = {
                key: self._record_result(item)
                for (key, _), item in zip(selected.items(), items)
            }
        except _IndexUnusable as exc:
            # A concurrent source replacement invalidated coordinates.  Do
            # not reuse partially read results; stream the authoritative log.
            selected = {}
            effects["fallbacks"] += 1
            effects["faults"].append({
                "phase": "batch_indexed_record_read",
                "code": exc.code, **clone(exc.details),
            })
            with self._lock():
                self._rebuild_index_unlocked(category, effects)
            for item in self.iter_raw(category, effects):
                if "parse_error" in item:
                    continue
                key = item.get("logical_key")
                if key is None:
                    continue
                if wanted is not None and key not in wanted:
                    continue
                if wanted is None and predicate is not None and not predicate(key):
                    continue
                if view == "default" and not item.get("default_eligible"):
                    continue
                rank = (1 if item["file_role"] == "inc" else 0, item["received_seq"])
                if key not in selected or rank >= selected[key][0]:
                    selected[key] = (rank, item)
            found = {key: self._record_result(item) for key, (_, item) in selected.items()}
            plan = self._stream_batch_plan(
                selected_count=len(selected), effects=effects, limits=limits,
                reason="index_coordinate_unusable_stream_fallback",
            )
        return self._batch_result(
            found, requested_order, requested_keys=requested_keys,
            plan=plan, effects=effects, observe_reads=observe_reads,
        )

    def _rebuild_index_unlocked(
        self,
        category: str,
        read_effects: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Stream one category into a checked, atomically replaced JSON index."""
        files = self._files(category)
        before_files = self._source_manifest(category, files)
        entries = [
            self._public_raw(item, include_record=False)
            for item in self.iter_raw(category, read_effects)
        ]
        # If an external writer changed a source during the scan, do not
        # publish coordinates for a mixture of file generations.
        current_files = self._source_manifest(category)
        if current_files != before_files:
            raise StableError("INDEX_SOURCE_CHANGED", "source record files changed while rebuilding the index", "/index", retryable=True)
        default = self._default_entries(entries)
        index = {
            "schema_version": SCHEMA_VERSION,
            "category": category,
            "index_version": INDEX_VERSION,
            "authoritative": False,
            "record_count": len(entries),
            "corrupt_count": sum("parse_error" in entry for entry in entries),
            "files": current_files,
            "records": entries,
            "default": default,
            "key_index": _build_key_index(entries),
        }
        index["index_sha256"] = self._index_digest(
            current_files, entries, default, index["key_index"]
        )
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._index_path(category)
        temporary = self.root / f".{category}.index.tmp"
        temporary.write_text(canonical_json(index), encoding="utf-8")
        with temporary.open("rb+") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        # Index metadata and coordinates are derived, but cached record items
        # include the old entry digest; never let a rebuild reuse them blindly.
        self.cache.invalidate((category, "record", "index"))
        self.cache.invalidate((category, "page"))
        return index

    def scale_report(
        self,
        category: str = "knowledge",
        *,
        query_key: str | None = None,
        cache_entries: int = 128,
    ) -> dict[str, Any]:
        """Measure this store's index/cache/query sizes without extrapolation.

        Index and source sizes are actual serialized bytes.  Cache occupancy
        and peak are entry counts, not process bytes.  One bounded query is
        executed with read accounting to report transient selected-row and
        logical-I/O counts.  No universal per-node byte formula or large-N
        growth conclusion is inferred from a single sample.
        """
        category = self._category(category)
        cache_entries = integer(
            cache_entries, name="cache_entries", path="/cache_entries",
            minimum=0, maximum=100_000,
        )
        index_path = self._index_path(category)
        query_options: dict[str, Any] = {"observe_reads": True, "limit": 0}
        if query_key is not None:
            query_options["logical_key"] = str(query_key)
        query = self.query(category, **query_options)
        index = parse_json(index_path.read_text(encoding="utf-8"))
        key_index = index.get("key_index") if isinstance(index.get("key_index"), dict) else {}
        roots = key_index.get("roots") if isinstance(key_index.get("roots"), dict) else {}

        def count_nodes(node: Any) -> int:
            if not isinstance(node, dict):
                return 0
            children = node.get("children") if isinstance(node.get("children"), dict) else {}
            return 1 + sum(count_nodes(child) for child in children.values())

        node_count = sum(count_nodes(root) for root in roots.values())
        source_bytes = sum(path.stat().st_size for _, path in self._files(category))
        selected = len(query["records"])
        effects = query.get("read_effects", {})
        cache_stats = self.cache.stats()
        first_table_bytes = len(canonical_json(sorted(roots)).encode("utf-8"))
        node_region_bytes = sum(
            len(canonical_json(root).encode("utf-8")) for root in roots.values()
        )
        query_object_bytes = len(canonical_json({
            "records": query["records"], "corrupt_records": query.get("corrupt_records", []),
        }).encode("utf-8"))
        return {
            "kind": "storage.scale_measurement",
            "measurement_version": 1,
            "category": category,
            "sample_scope": "one current store; not a large-scale benchmark",
            "record_count": index.get("record_count"),
            "default_key_count": len(index.get("default", {})),
            "corrupt_count": index.get("corrupt_count"),
            "source_bytes": source_bytes,
            "index_bytes": index_path.stat().st_size,
            "index_to_source_ratio": (index_path.stat().st_size / source_bytes) if source_bytes else None,
            "trie_root_count": len(roots),
            "trie_node_count_including_roots": node_count,
            "first_character_table_serialized_bytes": first_table_bytes,
            "node_region_serialized_bytes": node_region_bytes,
            "coordinate_bytes": sum(
                len(canonical_json(entry.get("coordinates", [])).encode("utf-8"))
                for entry in index.get("records", [])
            ),
            "query_result_serialized_bytes": query_object_bytes,
            "cache_configured_entry_limit": cache_entries,
            "cache_actual_entries": len(self.cache),
            "cache_peak_entries": cache_stats["peak_entries"],
            "cache_serialized_key_value_bytes": cache_stats["serialized_key_value_bytes"],
            "cache_entry_bytes_measured": True,
            "cache_entry_bytes_scope": cache_stats["serialized_bytes_scope"],
            "resident_structure": "derived JSON index/trie is loaded during rebuild/validation; cache is bounded process-local entries",
            "transient_query": {
                "logical_key": query_key,
                "selected_records": selected,
                "record_reads": query.get("record_reads"),
                "jsonl_lines_scanned": query.get("jsonl_lines_scanned"),
                "candidate_coordinates": query.get("candidate_coordinates"),
                "logical_record_calls": effects.get("record_calls"),
                "record_bytes": effects.get("record_bytes"),
                "index_calls": effects.get("index_calls"),
                "index_bytes": effects.get("index_bytes"),
                "fallbacks": effects.get("fallbacks"),
            },
            "complexity_model": {
                "key_lookup": "O(first-character dispatch + min(key_sha256_hex_depth,8) trie steps + candidate coordinates for hash-prefix collisions)",
                "default_query_without_key": "O(index metadata filtering/sorting up to requested limit); this implementation is not a pure top-k tree scan",
                "get_many": "current implementation scans index metadata and groups by key; physical reads are selected coordinates",
                "streaming_rebuild": "O(N) JSONL parse and index construction; authoritative history is not loaded as payloads",
            },
            "host_process_memory": {
                "peak_rss_bytes": None,
                "available": False,
                "note": "not sampled inside storage; use resource_report.collect_peak_rss for host process-wide RSS",
            },
            "limitations": [
                "small sample does not prove million-record memory growth",
                "JSON index bytes are not Python object heap bytes",
                "coordinate_bytes are serialized coordinate arrays only, not total node size",
                "no binary .inode size or layout is claimed",
            ],
        }

    def rebuild_index(self, category: str | None = None) -> dict[str, Any]:
        """Rebuild the lossless JSON metadata index from JSONL and ``.inc``.

        The index is only a derived snapshot.  Deleting it never affects query
        results or the original records.  Both parseable and damaged lines get
        coordinates, lengths and hashes; no binary ``.inode`` layout is implied.
        """
        categories = [self._category(category)] if category else list(CATEGORIES)
        summary: dict[str, Any] = {}
        with self._lock():
            for cat in categories:
                index = self._rebuild_index_unlocked(cat)
                path = self._index_path(cat)
                summary[cat] = {
                    "index": path.name,
                    "record_count": index["record_count"],
                    "corrupt_count": index["corrupt_count"],
                    "default_keys": len(index["default"]),
                    "rebuilt": True,
                }
        return {"indexes": summary, "index_is_authoritative": False}

    @staticmethod
    def _memory_result_schema(envelope: dict[str, Any]) -> tuple[str, dict[str, Any] | None, bool]:
        """Select the envelope/result schema for a memory kind.

        Full error responses use ``error-envelope.schema.json``.  Segment and
        spacetime kinds additionally validate their payload-specific required
        shapes.  Other result kinds use the common versioned envelope schema.
        ``legacy_partial_error`` is only for old memory rows that predate the
        complete stable-error object; it is explicitly reported rather than
        being presented as full error-schema validation.
        """
        kind = envelope.get("kind")
        if kind == "error":
            payload = envelope.get("payload")
            error = payload.get("error") if isinstance(payload, dict) else None
            required = {"code", "message", "path", "retryable", "missing", "details"}
            if isinstance(error, dict) and required.issubset(error):
                return "error-envelope", None, True
            return "error.legacy_partial", {
                "type": "object",
                "required": ["error"],
                "properties": {
                    "error": {
                        "type": "object",
                        "required": ["code", "message"],
                        "properties": {
                            "code": {"type": "string", "minLength": 1},
                            "message": {"type": "string", "minLength": 1},
                        },
                        "additionalProperties": True,
                    }
                },
                "additionalProperties": True,
            }, False
        if kind in {"segment.result", "segmentation.result", "segment.stream_result"}:
            return "segment.result.payload.v1", {
                "type": "object",
                "required": ["tokens"],
                "properties": {
                    "text": {"type": "string"},
                    "status": {"type": "string"},
                    "tokens": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["text", "start", "end"],
                            "properties": {
                                "text": {"type": "string"},
                                "start": {"type": "integer", "minimum": 0},
                                "end": {"type": "integer", "minimum": 0},
                            },
                            "additionalProperties": True,
                        },
                    },
                },
                "additionalProperties": True,
            }, True
        if kind in {"spacetime.result", "spacetime.guard_result", "spacetime.operation_result"}:
            return "spacetime.result.payload.v1", {
                "type": "object",
                "properties": {
                    "result": {"type": "object"},
                    "scene": {"type": "object"},
                    "coordinates": {"type": "array"},
                    "result_component": {},
                },
                "anyOf": [
                    {"required": ["result"]},
                    {"required": ["scene"]},
                    {"required": ["coordinates"]},
                ],
                "additionalProperties": True,
            }, True
        return "envelope", None, True

    @staticmethod
    def _prefix_payload_issues(issues: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Root payload-schema issues at the enclosing envelope's /payload."""
        prefixed = []
        for issue in issues:
            item = clone(issue)
            path = str(item.get("path", ""))
            item["path"] = "/payload" + (path if path.startswith("/") else "/" + path if path else "")
            schema_path = item.get("schema_path")
            if isinstance(schema_path, str) and schema_path:
                item["payload_schema_path"] = schema_path
            prefixed.append(item)
        return prefixed

    @classmethod
    def _validate_memory_envelope(
        cls,
        envelope: dict[str, Any],
        *,
        strict_schema: bool = False,
    ) -> dict[str, Any]:
        """Validate kind/payload with the selected schema and return evidence."""
        schema_name, payload_schema, complete = cls._memory_result_schema(envelope)
        legacy_error = schema_name == "error.legacy_partial"
        full_envelope = all(
            field in envelope for field in ("schema_version", "kind", "id", "payload", "extensions")
        )
        legacy_partial_envelope = not full_envelope and not strict_schema
        if schema_name == "error.legacy_partial" and strict_schema:
            # Strict mode applies the real error-envelope schema so the caller
            # receives a stable pointer to every missing error field.
            schema_name = "error-envelope"
            payload_schema = None
            complete = True
        issues: list[dict[str, Any]] = []
        if legacy_partial_envelope:
            kind = envelope.get("kind")
            if not isinstance(kind, str) or not kind:
                issues.append({"code": "MIN_LENGTH", "path": "/kind",
                              "message": "legacy memory kind must be a nonempty string"})
            if envelope.get("id") is None and envelope.get("memory_id") is None:
                issues.append({"code": "REQUIRED_MISSING", "path": "/id",
                              "message": "memory id or memory_id is required"})
            if payload_schema is not None and "payload" in envelope:
                payload = envelope.get("payload")
                if isinstance(payload, dict):
                    issues.extend(cls._prefix_payload_issues(validate(payload, payload_schema).errors))
                else:
                    issues.extend(cls._prefix_payload_issues(validate_value(payload, {"type": "object"})))
            schema_name = "legacy.memory_envelope.v1"
            complete = False
        elif payload_schema is None:
            issues = list(validate_named(envelope, schema_name).errors)
        else:
            # Validate envelope identity separately, then the kind-specific
            # payload schema.  This keeps payload pointers rooted at /payload.
            issues = list(validate_named(envelope, "envelope").errors)
            payload = envelope.get("payload")
            if isinstance(payload, dict):
                issues.extend(cls._prefix_payload_issues(validate(payload, payload_schema).errors))
            else:
                issues.extend(cls._prefix_payload_issues(validate_value(payload, {"type": "object"})))
        if issues:
            first = issues[0]
            raise StableError(
                "SCHEMA_VALIDATION_FAILED",
                "memory result does not satisfy its kind-specific schema",
                first.get("path", "/payload"),
                details={
                    "schema": schema_name,
                    "kind": envelope.get("kind"),
                    "issues": issues[:20],
                },
            )
        return {
            "valid": True,
            "schema": schema_name,
            "kind": envelope.get("kind"),
            "complete_result_schema": complete,
            "legacy_partial_error": legacy_error and not strict_schema,
            "legacy_partial_envelope": legacy_partial_envelope,
        }

    def _memory_intent_path(self, key_hash: str) -> Path:
        """Return the durable prepared-append intent for an idempotency key."""
        return self.root / "memory-idempotency" / f"{key_hash}.json"

    def _write_memory_intent(
        self,
        key_hash: str,
        intent: dict[str, Any],
    ) -> None:
        """Atomically persist enough facts to recover an unknown append result."""
        path = self._memory_intent_path(key_hash)
        try:
            self._atomic_write_bytes(
                path,
                (canonical_json(intent) + "\n").encode("utf-8"),
            )
        except OSError as exc:
            raise StableError(
                "STORAGE_IO_ERROR",
                "memory append intent could not be persisted; data write was not attempted",
                "/memory/idempotency",
                retryable=True,
                details={"phase": "prepare", "outcome_unknown": False,
                         "reason": type(exc).__name__},
            ) from None

    def _find_memory_envelope(
        self,
        envelope: dict[str, Any],
        *,
        expected_raw_sha256: str | None = None,
        expected_offset: int | None = None,
    ) -> list[dict[str, Any]]:
        """Find complete physical memory rows by content and optional coordinates."""
        digest = content_hash(envelope)
        matches: list[dict[str, Any]] = []
        for item in self.iter_raw("memory"):
            if "record" not in item:
                continue
            if content_hash(item["record"]) != digest:
                continue
            if expected_raw_sha256 is not None and item.get("raw_sha256") != expected_raw_sha256:
                continue
            if expected_offset is not None and item.get("offset") != expected_offset:
                continue
            matches.append(item)
        return matches

    @staticmethod
    def _memory_ref_from_item(
        item: dict[str, Any],
        *,
        source: str,
        recovered: bool = False,
        idempotent_replay: bool = False,
    ) -> dict[str, Any]:
        """Build a public memory reference from an indexed/scanned row."""
        record = item["record"]
        memory_id = record.get("id") or record.get("memory_id")
        ref = {
            "file": item["file"],
            "file_role": item.get("file_role", "main"),
            "offset": item["offset"],
            "end_offset": item["end_offset"],
            "length": item.get("raw_bytes", item["end_offset"] - item["offset"]),
            "coordinates": clone(item.get("coordinates", ["main", item["offset"], item["end_offset"]])),
            "received_seq": item["received_seq"],
            "record_id": str(memory_id) if memory_id is not None else None,
            "raw_sha256": item["raw_sha256"],
            "content_hash": content_hash(record),
            "source": source,
        }
        if recovered:
            ref["recovered_after_unknown_write"] = True
            ref["write_performed"] = False
        if idempotent_replay:
            ref["idempotent_replay"] = True
            ref["write_performed"] = False
        return ref

    def append_memory(
        self,
        envelope: Any,
        *,
        source: str = "execution",
        idempotency_key: str | None = None,
        recover: bool = False,
        strict_schema: bool = False,
    ) -> dict[str, Any]:
        """Append one validated original result envelope to ``memory.jsonl``.

        The stored JSON object remains byte-for-byte semantically identical to
        the supplied envelope.  If a disk exception occurs after the write may
        have started, the error explicitly marks the outcome unknown instead
        of returning a successful reference.  Retrying with the same
        idempotency key (or recovering by deterministic envelope ID/content)
        verifies the actual coordinate before reporting success and never
        appends a second identical result.
        """
        if not isinstance(envelope, dict):
            raise StableError("MEMORY_ENVELOPE_INVALID", "memory result must be a JSON object envelope", "/envelope")
        if "schema_version" in envelope and envelope.get("schema_version") != SCHEMA_VERSION:
            raise StableError(
                "SCHEMA_VERSION_UNSUPPORTED",
                "memory envelope schema_version is unknown or incompatible",
                "/envelope/schema_version",
                details={"supported": SCHEMA_VERSION, "actual": envelope.get("schema_version")},
            )
        validation = self._validate_memory_envelope(envelope, strict_schema=strict_schema)
        if not isinstance(source, str) or not source:
            raise StableError("SOURCE_INVALID", "source must be a nonempty string", "/source")
        key_hash = _idempotency_hash(idempotency_key) if idempotency_key is not None else None
        fingerprint = content_hash({"envelope": envelope, "source": source})
        line = canonical_json(envelope)
        raw = (line + "\n").encode("utf-8")
        raw_hash = _sha256(raw)
        with self._lock():
            path = self.root / "memory.jsonl"
            intent: dict[str, Any] | None = None
            if key_hash is not None:
                intent_path = self._memory_intent_path(key_hash)
                intent_existed = intent_path.exists()
                if intent_existed:
                    try:
                        intent = parse_json(intent_path.read_text(encoding="utf-8"))
                    except (OSError, StableError, UnicodeError):
                        intent = None
                    if not isinstance(intent, dict) or intent.get("idempotency_hash") != key_hash:
                        raise StableError("MEMORY_ID_CONFLICT", "memory append intent is unreadable or belongs to another key", "/memory/idempotency")
                    if intent.get("fingerprint") != fingerprint:
                        raise StableError("IDEMPOTENCY_CONFLICT", "same memory idempotency key has different content", "/idempotency_key")
                    matches = self._find_memory_envelope(
                        envelope,
                        expected_raw_sha256=intent.get("raw_sha256") if intent.get("state") == "prepared" else None,
                    )
                    if matches:
                        if len(matches) > 1:
                            raise StableError("MEMORY_ID_CONFLICT", "multiple identical memory coordinates match recovery intent", "/memory", details={"coordinates": [[m["file"], m["offset"]] for m in matches]})
                        item = matches[0]
                        ref = self._memory_ref_from_item(
                            item, source=source,
                            recovered=intent.get("state") != "committed",
                            idempotent_replay=intent.get("state") == "committed",
                        )
                        intent.update({"state": "committed", "memory_ref": clone(ref)})
                        self._write_memory_intent(key_hash, intent)
                        return {"memory_ref": ref, "schema_validation": validation,
                                "recovered": ref.get("recovered_after_unknown_write", False),
                                "duplicate": True, **MEMORY_SEQUENCE_POLICY}
                    if intent.get("state") == "committed":
                        raise StableError("STORAGE_READ_FAILED", "committed memory append coordinate cannot be verified; refusing to append a duplicate", "/memory", retryable=True, details={"outcome_unknown": True, "memory_id": envelope.get("id")})
                if intent is None:
                    intent = {
                        "version": 1,
                        "idempotency_hash": key_hash,
                        "fingerprint": fingerprint,
                        "content_hash": content_hash(envelope),
                        "raw_sha256": raw_hash,
                        "state": "prepared",
                    }
                    self._write_memory_intent(key_hash, intent)
            elif recover:
                matches = self._find_memory_envelope(envelope)
                if matches:
                    if len(matches) > 1:
                        raise StableError("MEMORY_ID_CONFLICT", "multiple identical memory rows match recovery content", "/memory")
                    ref = self._memory_ref_from_item(matches[0], source=source, recovered=True)
                    return {"memory_ref": ref, "schema_validation": validation,
                            "recovered": True, "duplicate": True, **MEMORY_SEQUENCE_POLICY}

            seq = self.next_seq("memory")
            try:
                offset = self._append_line(path, line)
                self.invalidate_cache("memory", source_changed=True)
            except (OSError, ValueError) as exc:
                raise StableError(
                    "STORAGE_IO_ERROR",
                    "memory append outcome is unknown because the disk write failed after it may have started; retry recovery with the same idempotency key or envelope ID/content",
                    "/memory",
                    retryable=True,
                    details={
                        "phase": "append",
                        "outcome_unknown": True,
                        "may_have_appended": True,
                        "memory_id": str(envelope.get("id") or envelope.get("memory_id") or "") or None,
                        "content_hash": content_hash(envelope),
                        "idempotency_key_supplied": key_hash is not None,
                        "recovery": "call append_memory again with recover=True and the identical envelope/idempotency key",
                        "reason": type(exc).__name__,
                    },
                ) from None
            item = {
                "record": envelope,
                "record_id": envelope.get("id") or envelope.get("memory_id"),
                "received_seq": seq,
                "file": path.name,
                "file_role": "main",
                "offset": offset,
                "end_offset": offset + len(raw),
                "raw_bytes": len(raw),
                "coordinates": ["main", offset, offset + len(raw)],
                "raw_sha256": raw_hash,
            }
            ref = self._memory_ref_from_item(item, source=source)
            if key_hash is not None and intent is not None:
                intent.update({"state": "committed", "memory_ref": clone(ref),
                               "received_seq": seq, "offset": offset,
                               "end_offset": offset + len(raw)})
                # The data row is already durable and its coordinate is known;
                # failure to update the optimization intent does not turn this
                # acknowledged append into an unknown result.
                try:
                    self._write_memory_intent(key_hash, intent)
                except StableError as exc:
                    ref["idempotency_intent_warning"] = exc.code
            return {"memory_ref": ref, "schema_validation": validation,
                    "recovered": False, "duplicate": False,
                    "received_seq": seq, **MEMORY_SEQUENCE_POLICY}

    def get_memory(
        self,
        *,
        seq: int | None = None,
        memory_id: str | None = None,
        verify_content: bool = False,
    ) -> dict[str, Any]:
        """Read a memory envelope by receive sequence or envelope ID."""
        if seq is None and memory_id is None:
            raise StableError("MEMORY_LOOKUP_REQUIRED", "seq or memory_id is required", "/payload")
        if seq is not None:
            seq = integer(seq, name="seq", path="/seq", minimum=1)
        source_token = (
            self._verify_source_content("memory")
            if verify_content else self._source_cache_token("memory")
        )
        self._note_cache_query()

        def matches(item: dict[str, Any]) -> bool:
            """Check sequence and optional memory ID from index metadata."""
            if seq is not None and item["received_seq"] != seq:
                return False
            if memory_id is not None and item.get("record_id") != str(memory_id):
                return False
            return True

        def result(item: dict[str, Any]) -> dict[str, Any]:
            """Preserve the original envelope and public memory reference."""
            record = item["record"]
            rid = record.get("id", record.get("memory_id"))
            return {
                "memory_ref": {
                    "file": item["file"],
                    "offset": item["offset"],
                    "end_offset": item["end_offset"],
                    "length": item.get("raw_bytes"),
                    "coordinates": clone(item.get("coordinates")),
                    "received_seq": item["received_seq"],
                    "record_id": str(rid) if rid is not None else None,
                    "raw_sha256": item["raw_sha256"],
                },
                "envelope": clone(record),
            }

        try:
            entries = self._ensure_index("memory")["records"]
            for entry in entries:
                if "parse_error" in entry or not matches(entry):
                    continue
                return result(self._read_indexed_record(
                    "memory", entry, source_token=source_token,
                ))
        except _IndexUnusable:
            pass
        for item in self.iter_raw("memory"):
            if "record" not in item or not matches(item):
                continue
            return result(item)
        raise StableError("MEMORY_NOT_FOUND", "no memory envelope matches seq/id", "/payload", details={"seq": seq, "memory_id": memory_id})

    @staticmethod
    def _submission_reason(facts: dict[str, Any], accepted: bool) -> str:
        """Return a bounded reason code, never caller-provided free text."""
        candidate = facts.get("reason")
        if candidate is None:
            return "accepted" if accepted else "rejected"
        if not isinstance(candidate, str) or not candidate:
            raise StableError(
                "SUBMISSION_FACT_INVALID", "submission reason must be a nonempty string",
                "/reason",
            )
        lowered = candidate.lower()
        secret_like = (
            lowered.startswith("sk-") or " sk-" in lowered
            or any(marker in lowered for marker in ("bearer ", "api_key=", "apikey=", "secret=", "token="))
        )
        if not secret_like and len(candidate) <= 256 and all(
            char.isalnum() or char in "_.:/-" for char in candidate
        ):
            return candidate
        return "details_redacted"

    @staticmethod
    def _submission_identifier(value: Any, field: str) -> str | None:
        """Validate an ID without accepting objects or unbounded content."""
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise StableError("SUBMISSION_FACT_INVALID", f"{field} must be a string or integer", f"/{field}")
        text = str(value)
        if not text or len(text) > 512 or any(ord(char) < 32 for char in text):
            raise StableError("SUBMISSION_FACT_INVALID", f"{field} is empty, too long, or contains control characters", f"/{field}")
        lowered = text.lower()
        if (
            lowered.startswith("sk-") or " sk-" in lowered
            or any(marker in lowered for marker in ("bearer ", "api_key=", "apikey=", "secret=", "token="))
        ):
            return "details_redacted"
        return text

    def append_submission(self, facts: dict[str, Any]) -> dict[str, Any]:
        """Append only accepted/rejected submission facts, never task content.

        Arbitrary payload fields, messages, model parameters, free-form error
        text and credential fields are ignored.  Only allow-listed IDs and
        bounded reason codes survive; idempotency keys are hashed.  The logical
        ``submission_id`` is the persisted sequence rendered as ``sub-000...``.
        ``committed_at`` is a caller-injected logical timestamp (or null); the
        storage layer does not read the host clock.
        """
        if not isinstance(facts, dict):
            raise StableError("SUBMISSION_FACT_INVALID", "submission facts must be an object", "/facts")
        accepted = facts.get("accepted")
        if not isinstance(accepted, bool):
            raise StableError("SUBMISSION_FACT_INVALID", "accepted must be boolean", "/accepted")
        entry: dict[str, Any] = {
            "accepted": accepted,
            "reason": self._submission_reason(facts, accepted),
            "extensions": {},
        }
        for field in ("task_id", "message_id", "root_task_id", "request_id", "submission_id"):
            value = self._submission_identifier(facts.get(field), field)
            if value is not None:
                entry[field] = value
        for field in ("queue", "source"):
            value = facts.get(field)
            if value is not None:
                entry[field] = self._submission_identifier(value, field)
        sequence = facts.get("sequence")
        if sequence is not None:
            entry["sequence"] = integer(sequence, name="sequence", path="/sequence", minimum=1)
        if "duplicate" in facts and facts["duplicate"] is not None:
            if not isinstance(facts["duplicate"], bool):
                raise StableError("SUBMISSION_FACT_INVALID", "duplicate must be boolean", "/duplicate")
            entry["duplicate"] = facts["duplicate"]
        if "committed_at" in facts and facts["committed_at"] is not None:
            entry["committed_at"] = integer(
                facts["committed_at"], name="committed_at",
                path="/committed_at", minimum=0,
            )
        if "idempotency_key" in facts and facts["idempotency_key"] is not None:
            entry["idempotency_hash"] = hashlib.sha256(
                str(facts["idempotency_key"]).encode("utf-8")
            ).hexdigest()
        entry["schema_version"] = SCHEMA_VERSION
        entry["kind"] = "task.submission_fact"
        with self._lock():
            path = self.root / "submissions.jsonl"
            seq = 1
            if path.exists():
                with path.open("rb") as handle:
                    # Count physical rows including an unterminated damaged
                    # tail; _append_line terminates that tail before adding a
                    # new fact, so sequence numbers remain unique.
                    seq += sum(1 for _ in handle)
            entry["submission_seq"] = seq
            entry.setdefault("submission_id", f"sub-{seq:012d}")
            if "committed_at" not in entry:
                entry["committed_at"] = None
            self._append_line(path, canonical_json(entry))
        return entry

    def submission_facts(
        self,
        *,
        submission_id: str | int | None = None,
        task_id: str | None = None,
        message_id: str | None = None,
        root_task_id: str | None = None,
        request_id: str | None = None,
        idempotency_key: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Stream submission facts and filter by any persisted correlation ID.

        All supplied filters are ANDed.  ``submission_id`` accepts either the
        logical ID or its positive sequence number.  The returned projection
        contains only allow-listed fact fields; damaged lines are skipped by
        this lookup and remain physically untouched.  Use ``limit=0`` for all
        matching facts up to the documented 100,000-row response bound.
        """
        limit = integer(limit, name="limit", path="/limit", minimum=0, maximum=100_000)
        if submission_id is not None:
            submission_id = self._submission_identifier(submission_id, "submission_id")
        filters = {
            "submission_id": submission_id,
            "task_id": task_id,
            "message_id": message_id,
            "root_task_id": root_task_id,
            "request_id": request_id,
        }
        for field in ("task_id", "message_id", "root_task_id", "request_id"):
            if filters[field] is not None:
                filters[field] = self._submission_identifier(filters[field], field)
        key_hash = (
            hashlib.sha256(str(idempotency_key).encode("utf-8")).hexdigest()
            if idempotency_key is not None else None
        )
        path = self.root / "submissions.jsonl"
        if not path.exists():
            return []
        result: list[dict[str, Any]] = []
        with path.open("rb") as handle:
            for raw in handle:
                if not raw.strip():
                    continue
                try:
                    entry = parse_json(raw.decode("utf-8"))
                except (StableError, UnicodeDecodeError):
                    continue
                if not isinstance(entry, dict) or entry.get("kind") != "task.submission_fact":
                    continue
                if submission_id is not None:
                    logical_id = entry.get("submission_id")
                    sequence = entry.get("submission_seq")
                    if submission_id != str(logical_id) and submission_id != str(sequence):
                        continue
                if any(filters[field] is not None and str(entry.get(field)) != filters[field]
                       for field in ("task_id", "message_id", "root_task_id", "request_id")):
                    continue
                if key_hash is not None and entry.get("idempotency_hash") != key_hash:
                    continue
                result.append(clone(entry))
                if limit and len(result) >= limit:
                    break
        return result

    def submission_lineage(
        self,
        *,
        submission_id: str | int | None = None,
        task_id: str | None = None,
        message_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        """Return the original fact and all duplicates sharing an idempotency key.

        When ``idempotency_key`` is supplied, its hash locates the first fact;
        later accepted duplicate/rejection facts with the same hash are linked
        to the original submission/message IDs without exposing the raw key.
        Otherwise an explicit submission/task/message selects the original.
        """
        if idempotency_key is not None:
            facts = self.submission_facts(idempotency_key=idempotency_key, limit=0)
        elif submission_id is not None:
            facts = self.submission_facts(submission_id=submission_id, limit=0)
        elif task_id is not None:
            facts = self.submission_facts(task_id=task_id, limit=0)
        elif message_id is not None:
            facts = self.submission_facts(message_id=message_id, limit=0)
        else:
            raise StableError(
                "FIELD_REQUIRED",
                "submission_id, task_id, message_id or idempotency_key is required",
                "/submission_id",
            )
        if not facts:
            raise StableError("SUBMISSION_NOT_FOUND", "no submission lineage matches the lookup", "/submission_id")
        original = facts[0]
        duplicates = []
        for fact in facts[1:]:
            linked = clone(fact)
            linked["original_submission_id"] = original.get("submission_id")
            linked["original_message_id"] = original.get("message_id")
            linked["original_task_id"] = original.get("task_id")
            duplicates.append(linked)
        return {
            "original": clone(original),
            "duplicates": duplicates,
            "fact_count": len(facts),
            "raw_idempotency_key_stored": False,
        }

    def get_submission(self, submission_id: str | int) -> dict[str, Any]:
        """Return exactly one submission fact by logical ID or sequence."""
        matches = self.submission_facts(submission_id=submission_id, limit=0)
        if not matches:
            raise StableError(
                "SUBMISSION_NOT_FOUND", "no submission fact matches the ID",
                "/submission_id", details={"submission_id": str(submission_id)},
            )
        if len(matches) > 1:
            raise StableError(
                "SUBMISSION_ID_CONFLICT", "submission ID is not unique in the append-only log",
                "/submission_id", details={"submission_id": str(submission_id), "matches": len(matches)},
            )
        return matches[0]


def _safe_raw_text(raw: bytes) -> str | None:
    """Decode a damaged line lossily only for bounded diagnostic display."""
    text = raw.decode("utf-8", errors="replace")
    return text[:4096]


def merge_frequency_updates(
    current: Any,
    updates: list[dict[str, Any]],
    *,
    mode: str = "last_value",
    maximum: Any = 2**64 - 1,
    policy: str = "error",
) -> dict[str, Any]:
    """Merge same-key frequency records using explicit last-value or sum semantics.

    ``last_value`` returns the final record's ``frequency``.  ``accumulate``
    treats each update's ``increment`` (never its full frequency) as an
    additive delta and checks the total before every addition.
    """
    if mode not in {"last_value", "accumulate"}:
        raise StableError("FREQUENCY_MERGE_MODE_INVALID", "mode must be last_value or accumulate", "/mode")
    if not isinstance(updates, list):
        raise StableError("UPDATES_INVALID", "updates must be an array", "/updates")
    if mode == "last_value":
        if not updates:
            raise StableError("UPDATES_EMPTY", "last-value merge requires at least one update", "/updates")
        last = updates[-1]
        if not isinstance(last, dict) or "frequency" not in last:
            raise StableError("FREQUENCY_MISSING", "last update has no frequency", "/updates/-1/frequency")
        value = integer(last["frequency"], name="frequency", minimum=0, maximum=int(maximum))
        return {"mode": mode, "frequency": value, "warnings": [], "merged_count": len(updates)}
    value = integer(current, name="current", minimum=0, maximum=int(maximum))
    warnings: list[dict[str, Any]] = []
    for index, update in enumerate(updates):
        if not isinstance(update, dict) or "increment" not in update:
            raise StableError("FREQUENCY_INCREMENT_REQUIRED", "accumulate mode requires increment on every update", f"/updates/{index}/increment")
        value, new_warnings = checked_add(value, update["increment"], maximum=int(maximum), policy=policy, path=f"/updates/{index}/increment")
        warnings.extend(new_warnings)
    return {"mode": mode, "frequency": value, "warnings": warnings, "merged_count": len(updates)}
