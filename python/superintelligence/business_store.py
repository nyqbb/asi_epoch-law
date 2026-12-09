"""Read-only adapter for the five Chinese business files.

The authoritative repository layout is ``数据/规则/逻辑/记忆/日志`` with one
``.json`` main file, one ``.inc`` buffer and one ``.inode`` derived index per
group.  :class:`~superintelligence.storage.RecordStore` remains the general
English JSONL implementation used by isolated test/runtime roots.  This
adapter bridges the actual Chinese files without renaming, copying or
converting the 2.38 GB knowledge file and never creates ``*.index.json`` or
lock artifacts in ``data/``.

Knowledge lines are JSONL objects of the form ``{"词条": {envelope...}}``.
The word itself is the logical key; no artificial record ID is allocated.
The first ``__模板__``/``__时空__`` line is ordinary metadata and never enters
the default knowledge view because it has no active status/enabled flag.

``规则.json`` is one compact JSON document (the rule-set envelope), while the
other small files are line-oriented JSONL.  Only knowledge/rule/logic reads are
exposed here; memory and submission facts stay in their dedicated runtime
paths.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from .contracts import StableError, parse_json
from . import paths
from .storage import (
    DEFAULT_ACTIVE_STATUSES,
    BatchReadResult,
    RecordStore,
    _enabled,
    _version_of,
)

ROOT = paths.home()
BUSINESS_DATA_ROOT = paths.data_root()

CATEGORY_FILES = {
    "knowledge": "数据",
    "rule": "规则",
    "logic": "逻辑",
}
_META_KEYS = {"__模板__", "__时空__", "__层级__"}


def is_business_data_root(root: str | Path | None) -> bool:
    """Return true for the authoritative root or a Chinese-file data copy.

    The exact repository root is always protected.  A packaged/read-only copy
    containing ``数据.json``, ``规则.json`` or ``逻辑.json`` is protected too,
    so the generic English JSONL store cannot write index/lock files beside it.
    """
    if root is None:
        return False
    try:
        candidate = Path(root).resolve()
        if candidate == BUSINESS_DATA_ROOT.resolve():
            return True
        return any((candidate / name).exists() for name in ("数据.json", "规则.json", "逻辑.json"))
    except (OSError, RuntimeError, ValueError):
        return False


def ensure_writable_runtime_root(root: str | Path | None) -> None:
    """Reject writes that would mutate the protected five-group data layout."""
    if is_business_data_root(root):
        raise StableError(
            "STORAGE_ROOT_INVALID",
            "data/ is the read-only authoritative five-group business layout; use state_root for runtime writes",
            "/state_root",
            details={"protected_root": "data", "allowed_write_root": "state"},
        )


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _unpack_record(value: dict[str, Any], category: str) -> tuple[dict[str, Any], str | None]:
    """Return the business envelope and its word/logical key.

    Knowledge uses exactly one top-level word key.  Rule/logic records already
    are ordinary envelopes; their explicit logical key/id is retained.
    """
    if category != "knowledge":
        payload = value.get("payload") if isinstance(value.get("payload"), dict) else {}
        key = value.get("logical_key") or payload.get("logical_key") or value.get("id")
        return value, str(key) if key is not None else None
    if "payload" in value and ("kind" in value or "schema_version" in value):
        payload = value.get("payload") if isinstance(value.get("payload"), dict) else {}
        key = value.get("logical_key") or payload.get("key") or payload.get("display_text")
        return value, str(key) if key is not None else None
    if len(value) != 1:
        raise StableError(
            "RECORD_OBJECT_REQUIRED",
            "knowledge line must contain exactly one top-level word key",
            "/",
        )
    word, envelope = next(iter(value.items()))
    if not isinstance(envelope, dict):
        raise StableError("RECORD_OBJECT_REQUIRED", "knowledge word value must be an object", f"/{word}")
    # The outer word is the data identity, not an invented record ID and not
    # an extra field inserted into the authoritative envelope.
    return envelope, word


class BusinessRecordStore:
    """Streaming read-only view over the Chinese business files.

    The public query/get/get_many subset mirrors ``RecordStore`` so CLI and
    segmentation callers can select it by root without special-casing result
    shapes.  Every scan reads one physical line at a time; ``keys`` limits the
    retained matches and never loads the whole dictionary into memory.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root) if root is not None else BUSINESS_DATA_ROOT
        if not self.root.is_dir():
            raise StableError("STORAGE_ROOT_INVALID", "business data root is not a directory", "/root")

    def category_paths(self, category: str) -> tuple[Path, Path]:
        category = self._category(category)
        stem = CATEGORY_FILES[category]
        return self.root / f"{stem}.json", self.root / f"{stem}.inc"

    @staticmethod
    def _category(category: str) -> str:
        if category not in CATEGORY_FILES:
            raise StableError(
                "STORAGE_CATEGORY_INVALID",
                "business store supports knowledge, rule and logic reads only",
                "/category",
                details={"allowed": sorted(CATEGORY_FILES)},
            )
        return category

    def _iter_file(
        self,
        category: str,
        role: str,
        path: Path,
        sequence_start: int,
    ) -> Iterator[dict[str, Any]]:
        """Yield normalized raw items with exact byte/line coordinates."""
        offset = 0
        sequence = sequence_start
        with path.open("rb") as handle:
            for line_number, raw in enumerate(handle, 1):
                sequence += 1
                line_start = offset
                offset += len(raw)
                body = raw[:-1] if raw.endswith(b"\n") else raw
                if body.endswith(b"\r"):
                    body = body[:-1]
                item: dict[str, Any] = {
                    "received_seq": sequence,
                    "file": path.name,
                    "file_role": role,
                    "line": line_number,
                    "offset": line_start,
                    "end_offset": offset,
                    "raw_bytes": len(raw),
                    "raw_sha256": _sha256(raw),
                    "complete_line": raw.endswith(b"\n"),
                    "status": "raw",
                    "coordinates": [role, line_start, offset],
                    "length": len(raw),
                }
                try:
                    text = body.decode("utf-8")
                    value = parse_json(text)
                    if not isinstance(value, dict):
                        raise StableError("RECORD_OBJECT_REQUIRED", "stored line must be a JSON object", "/")
                    record, logical_key = _unpack_record(value, category)
                    item["record"] = record
                    item["logical_key"] = logical_key
                    item["record_id"] = record.get("record_id", record.get("id"))
                    if item["record_id"] is not None:
                        item["record_id"] = str(item["record_id"])
                    item["record_version"] = _version_of(record)
                    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
                    status = record.get(
                        "validation_status",
                        record.get("status", payload.get("validation_status", payload.get("status", "pending_validation"))),
                    )
                    item["validation_status"] = str(status)
                    item["default_eligible"] = (
                        item["validation_status"] in DEFAULT_ACTIVE_STATUSES
                        and _enabled(record)
                        and logical_key not in _META_KEYS
                    )
                    item["source"] = str(
                        record.get("source")
                        or (payload.get("source") if isinstance(payload, dict) else None)
                        or "unknown"
                    )
                    item["record_source"] = record.get("source")
                    item["status"] = "parsed"
                except StableError as exc:
                    item["parse_error"] = exc.as_dict()
                    item["validation_status"] = "quarantined"
                    item["status"] = "quarantined"
                    item["source"] = "unknown"
                except UnicodeDecodeError as exc:
                    error = StableError(
                        "RECORD_UTF8_INVALID", "stored line is not valid UTF-8", "/",
                        details={"byte_start": exc.start},
                    )
                    item["parse_error"] = error.as_dict()
                    item["validation_status"] = "quarantined"
                    item["status"] = "quarantined"
                    item["source"] = "unknown"
                yield item

    def iter_raw(self, category: str, read_effects: dict[str, Any] | None = None) -> Iterator[dict[str, Any]]:
        """Stream main file first and increment buffer second."""
        category = self._category(category)
        sequence = 0
        for role, path in (("main", self.category_paths(category)[0]), ("inc", self.category_paths(category)[1])):
            if not path.exists() or path.stat().st_size == 0:
                continue
            for item in self._iter_file(category, role, path, sequence):
                sequence = max(sequence, item["received_seq"])
                if read_effects is not None:
                    read_effects["record_calls"] = read_effects.get("record_calls", 0) + 1
                    read_effects["record_bytes"] = read_effects.get("record_bytes", 0) + item["raw_bytes"]
                yield item

    @staticmethod
    def _record_result(item: dict[str, Any]) -> dict[str, Any]:
        return {
            "record_id": item.get("record_id"),
            "record_version": item.get("record_version"),
            "logical_key": item.get("logical_key"),
            "received_seq": item["received_seq"],
            "validation_status": item.get("validation_status"),
            "source": item.get("source"),
            "file": item["file"],
            "file_role": item.get("file_role"),
            "line": item.get("line"),
            "offset": item["offset"],
            "end_offset": item["end_offset"],
            "length": item.get("raw_bytes"),
            "coordinates": list(item.get("coordinates") or []),
            "raw_sha256": item["raw_sha256"],
            "record": json.loads(json.dumps(item["record"], ensure_ascii=False)),
        }

    @staticmethod
    def _matches(
        item: dict[str, Any],
        *,
        logical_key: str | None,
        record_id: str | None,
        version: Any,
        source: str | None,
        status: str | None,
    ) -> bool:
        if "parse_error" in item:
            return False
        if logical_key is not None and item.get("logical_key") != str(logical_key):
            return False
        if record_id is not None and item.get("record_id") != str(record_id):
            return False
        if version is not None and item.get("record_version") != str(version):
            return False
        if source is not None and item.get("record_source") != source:
            return False
        if status is not None and item.get("validation_status") != status:
            return False
        return True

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
        **_: Any,
    ) -> dict[str, Any]:
        """Query by word/ID/version/status without loading the whole file.

        ``default`` returns the last eligible main/inc version per word.
        ``all``/``raw`` preserve every matching version.  All current data is
        pending_validation, so a normal default query correctly returns zero
        unless the caller explicitly opts into non-default records.
        """
        category = self._category(category)
        if view not in {"default", "explicit", "all", "raw"}:
            raise StableError("QUERY_VIEW_INVALID", "view must be default, explicit, all or raw", "/view")
        if view == "explicit" and not record_id:
            raise StableError("RECORD_ID_REQUIRED", "explicit view requires record_id", "/record_id")
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0 or limit > 100_000:
            raise StableError("MAX_ITEMS", "limit must be an integer between 0 and 100000", "/limit")
        selected: dict[str, tuple[tuple[int, int], dict[str, Any]]] = {}
        records: list[dict[str, Any]] = []
        corrupt: list[dict[str, Any]] = []
        scanned = 0
        for item in self.iter_raw(category):
            scanned += 1
            if "parse_error" in item:
                if include_corrupt or view == "raw":
                    corrupt.append({key: value for key, value in item.items() if key not in {"record", "raw_text"}})
                continue
            if not self._matches(
                item, logical_key=logical_key, record_id=record_id,
                version=version, source=source, status=status,
            ):
                continue
            if view in {"explicit", "all", "raw"}:
                records.append(self._record_result(item))
                continue
            if not item.get("default_eligible") or item.get("logical_key") is None:
                continue
            key = item["logical_key"]
            rank = (1 if item["file_role"] == "inc" else 0, item["received_seq"])
            if key not in selected or rank >= selected[key][0]:
                selected[key] = (rank, item)
        if view == "default":
            records = [self._record_result(entry) for _, entry in selected.values()]
        records.sort(key=lambda entry: (entry.get("logical_key") or "", entry["received_seq"], entry.get("record_id") or ""))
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
            "index_source": "streaming_chinese_business_jsonl",
            "binary_inode_used": False,
            "record_reads": len(records),
            "default_pointer_changed": False,
            "read_only": True,
        }

    @staticmethod
    def _read_only(operation: str) -> None:
        raise StableError(
            "STORAGE_ROOT_INVALID",
            "authoritative data/ is read-only for runtime writes; use state_root",
            f"/{operation}",
            details={"protected_root": "data", "operation": operation},
        )

    def append(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._read_only("append")
        raise AssertionError("unreachable")

    def append_memory(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._read_only("memory.append")
        raise AssertionError("unreachable")

    def rebuild_index(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._read_only("rebuild_index")
        raise AssertionError("unreachable")

    def compact(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._read_only("compact")
        raise AssertionError("unreachable")

    def export_snapshot(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._read_only("snapshot_export")
        raise AssertionError("unreachable")

    def get(self, category: str, record_id: str, version: Any = None) -> dict[str, Any]:
        result = self.query(category, record_id=record_id, version=version, view="explicit", limit=0)
        if not result["records"]:
            raise StableError(
                "RECORD_NOT_FOUND", "no business record matches the explicit ID/version",
                "/record_id", details={"record_id": record_id, "version": str(version) if version is not None else None},
            )
        return result["records"][-1]

    def read_version(self, category: str, *, logical_key: str | None = None, record_id: str | None = None) -> dict[str, Any]:
        if logical_key is None and record_id is None:
            raise StableError(
                "STORAGE_VERSION_PRECONDITION_INVALID",
                "logical_key or record_id is required to read a version",
                "/logical_key",
            )
        result = self.query(
            category, logical_key=logical_key, record_id=record_id,
            view="explicit" if record_id else "all", limit=0,
        )
        if not result["records"]:
            return {"category": category, "logical_key": logical_key, "record_id": record_id, "exists": False, "current": None}
        current = result["records"][-1]
        record = current["record"]
        return {
            "category": category,
            "logical_key": current.get("logical_key"),
            "record_id": current.get("record_id"),
            "record_version": current.get("record_version"),
            "received_seq": current.get("received_seq"),
            "content_hash": record.get("content_hash") or (record.get("extensions") or {}).get("content_hash"),
            "file": current.get("file"),
            "offset": current.get("offset"),
            "end_offset": current.get("end_offset"),
            "coordinates": current.get("coordinates"),
            "exists": True,
        }

    def get_many(
        self,
        category: str,
        keys: list[str] | None = None,
        *,
        view: str = "default",
        predicate: Any = None,
        **_: Any,
    ) -> BatchReadResult:
        """Stream selected keys and return the same mapping type as RecordStore.

        ``view=all`` plus an explicit request is the only way segmentation can
        consume pending_validation entries; callers still emit the existing
        NONDEFAULT_RECORD_USED warnings.
        """
        category = self._category(category)
        if view not in {"default", "all"}:
            raise StableError("QUERY_VIEW_INVALID", "batch lookup supports default or all", "/view")
        requested = None if keys is None else list(keys)
        wanted = set(requested) if requested is not None else None
        found: dict[str, dict[str, Any]] = {}
        ranks: dict[str, tuple[int, int]] = {}
        scanned = 0
        matched = 0
        effects = {"record_calls": 0, "record_bytes": 0, "fallbacks": 0}
        for item in self.iter_raw(category, effects):
            scanned += 1
            if "parse_error" in item or item.get("logical_key") is None:
                continue
            key = item["logical_key"]
            if wanted is not None and key not in wanted:
                continue
            if wanted is None and predicate is not None and not predicate(key):
                continue
            if view == "default" and not item.get("default_eligible"):
                continue
            rank = (1 if item["file_role"] == "inc" else 0, item["received_seq"])
            if key in ranks and rank < ranks[key]:
                continue
            ranks[key] = rank
            found[key] = self._record_result(item)
            matched += 1
        order = list(dict.fromkeys(requested)) if requested is not None else list(found)
        values = {key: found.get(key) for key in order} if requested is not None else found
        missing = [key for key in order if values.get(key) is None]
        plan = {
            "mode": "streaming_chinese_business_jsonl",
            "binary_inode_claimed": False,
            "read_only": True,
            "scanned_lines": scanned,
            "selected_records": matched,
            "requested_keys": len(requested) if requested is not None else None,
            "unique_requested_keys": len(order) if requested is not None else None,
            "missing_keys": missing,
            "found_keys": [key for key in order if values.get(key) is not None],
            "actual_pread_calls": effects["record_calls"],
            "actual_bytes": effects["record_bytes"],
            "bytes": effects["record_bytes"],
            "fallback_used": False,
        }
        return BatchReadResult(
            values,
            read_plan=plan,
            read_effects=effects,
            cache_entries=0,
            cache_enabled=False,
        )


def find_logic_record(
    logic_id: str,
    root: str | Path | None = None,
    *,
    kind: str | None = None,
) -> dict[str, Any] | None:
    """Resolve one pending/active logic record by its stable ID.

    This is deliberately a read-only lookup: registration/activation remains
    a separate reviewed operation.  It lets callers resolve an
    ``api_config_ref`` without hard-coding provider parameters in code.
    """
    store = BusinessRecordStore(root) if root is None or is_business_data_root(root) else open_store(root)
    result = store.query("logic", view="all", limit=0)
    for item in result["records"]:
        record = item["record"]
        if record.get("id") != logic_id:
            continue
        if kind is not None and record.get("kind") != kind:
            continue
        return record
    return None


def open_store(root: str | Path | None = None) -> RecordStore | BusinessRecordStore:
    """Open the Chinese read-only adapter for the protected data root."""
    if is_business_data_root(root):
        return BusinessRecordStore(root)
    return RecordStore(root)
