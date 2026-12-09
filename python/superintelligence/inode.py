"""Optional derived ``.inode`` index codec (SUP-00-05 / SUP-20-03).

The binary file is a read-only acceleration artifact derived from the
authoritative JSON/JSONL records.  It is never authoritative: any missing,
truncated or corrupted ``.inode`` is discarded and the caller rebuilds from
the JSON metadata index.  The layout is fixed little-endian so that another
language can encode or decode the same test vector byte for byte.
"""
from __future__ import annotations

import hashlib
import struct
from typing import Any

from .contracts import StableError

MAGIC = b"SINODE1\0"
LAYOUT_VERSION = 1
HEADER_SIZE = 64
RECORD_SIZE = 72
DEFAULT_ENTRY_SIZE = 36
FLAG_DEFAULT_TABLE = 1
FLAG_PARSE_ERROR = 1
_HEADER = struct.Struct("<8sHHIIIQ32s")
_FILE_COUNT = struct.Struct("<H")
_FILE_ENTRY = struct.Struct("<HH")
_RECORD = struct.Struct("<HHIQQQQ32s")
_DEFAULT_COUNT = struct.Struct("<I")
_DEFAULT_ENTRY = struct.Struct("<32sI")


def _sha256_key(logical_key: str) -> bytes:
    """Hash one logical key exactly as stored, without case folding."""
    return hashlib.sha256(logical_key.encode("utf-8")).digest()


def _file_identity(item: dict[str, Any]) -> tuple[str, str]:
    return (str(item.get("file_role")), str(item.get("file")))


def _valid_sha256(value: Any, path: str) -> bytes:
    if not isinstance(value, str) or len(value) != 64:
        raise StableError("INDEX_COORDINATE_INVALID", "raw_sha256 must be 64 hex characters", path)
    try:
        return bytes.fromhex(value)
    except ValueError as exc:
        raise StableError("INDEX_COORDINATE_INVALID", "raw_sha256 is not valid hexadecimal", path) from exc


def encode_inode_index(index: dict[str, Any]) -> bytes:
    """Encode one derived JSON index into the version 1 ``.inode`` layout.

    The input is the parsed JSON index produced by ``Storage._rebuild_index_unlocked``.
    Coordinate gaps, overlaps, unknown files and missing default records are
    rejected rather than written into an ambiguous acceleration file.
    """
    files = index.get("files")
    records = index.get("records")
    default = index.get("default")
    if not isinstance(files, list) or not isinstance(records, list):
        raise StableError("INDEX_COORDINATE_INVALID", "index requires files and records arrays", "/index")
    if default is None:
        default = {}
    if not isinstance(default, dict):
        raise StableError("INDEX_COORDINATE_INVALID", "index default must be an object", "/index/default")

    file_ids: dict[tuple[str, str], int] = {}
    file_table = [_FILE_COUNT.pack(len(files))]
    for file_id, raw_file in enumerate(files):
        if not isinstance(raw_file, dict):
            raise StableError("INDEX_COORDINATE_INVALID", "index files entries must be objects", f"/index/files/{file_id}")
        identity = _file_identity(raw_file)
        if identity in file_ids:
            raise StableError("INDEX_COORDINATE_INVALID", "duplicate file identity in index manifest", f"/index/files/{file_id}")
        role = identity[0].encode("utf-8")
        if not role:
            raise StableError("INDEX_COORDINATE_INVALID", "file_role must not be empty", f"/index/files/{file_id}")
        file_ids[identity] = file_id
        file_table.append(_FILE_ENTRY.pack(file_id, len(role)))
        file_table.append(role)

    rows: list[tuple[int, int, bytes]] = []
    for position, raw_record in enumerate(records):
        if not isinstance(raw_record, dict):
            raise StableError("INDEX_COORDINATE_INVALID", "index records entries must be objects", f"/index/records/{position}")
        identity = _file_identity(raw_record)
        file_id = file_ids.get(identity)
        if file_id is None:
            raise StableError("INDEX_COORDINATE_INVALID", "record references a file outside the manifest", f"/index/records/{position}")
        offset = raw_record.get("offset")
        end_offset = raw_record.get("end_offset")
        raw_bytes = raw_record.get("raw_bytes")
        received_seq = raw_record.get("received_seq")
        line = raw_record.get("line")
        for name, value in (("offset", offset), ("end_offset", end_offset), ("raw_bytes", raw_bytes), ("received_seq", received_seq)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise StableError("INDEX_COORDINATE_INVALID", f"{name} must be a nonnegative integer", f"/index/records/{position}/{name}")
        if received_seq < 1:
            raise StableError("INDEX_COORDINATE_INVALID", "received_seq starts at 1", f"/index/records/{position}/received_seq")
        if end_offset <= offset or raw_bytes != end_offset - offset:
            raise StableError("INDEX_COORDINATE_INVALID", "raw_bytes must equal end_offset - offset", f"/index/records/{position}")
        if line is not None and (not isinstance(line, int) or isinstance(line, bool) or line < 0):
            raise StableError("INDEX_COORDINATE_INVALID", "line must be a nonnegative integer", f"/index/records/{position}/line")
        digest = _valid_sha256(raw_record.get("raw_sha256"), f"/index/records/{position}/raw_sha256")
        flags = FLAG_PARSE_ERROR if "parse_error" in raw_record else 0
        rows.append((
            file_id,
            offset,
            _RECORD.pack(file_id, flags, line or 0, offset, end_offset, raw_bytes, received_seq, digest),
        ))

    rows.sort(key=lambda item: (item[0], item[1]))
    previous: dict[int, int] = {}
    for file_id, offset, packed in rows:
        expected = previous.get(file_id, 0)
        if offset != expected:
            raise StableError(
                "INDEX_COORDINATE_INVALID",
                "records must be contiguous per file",
                "/index/records",
                details={"file_id": file_id, "expected_offset": expected, "offset": offset},
            )
        previous[file_id] = struct.unpack_from("<Q", packed, 16)[0]

    default_rows: list[tuple[bytes, int]] = []
    if default:
        for logical_key, pointer in default.items():
            if not isinstance(pointer, dict):
                raise StableError("INDEX_COORDINATE_INVALID", "default pointer must be an object", "/index/default")
            sequence = pointer.get("received_seq")
            match = None
            for position, record in enumerate(index["records"]):
                if record.get("logical_key") == logical_key and record.get("received_seq") == sequence:
                    match = position
                    break
            if match is None:
                raise StableError(
                    "INDEX_COORDINATE_INVALID",
                    "default pointer does not resolve to an indexed record",
                    "/index/default",
                    details={"logical_key": logical_key, "received_seq": sequence},
                )
            default_rows.append((_sha256_key(str(logical_key)), match))
        default_rows.sort(key=lambda item: item[0])

    flags = FLAG_DEFAULT_TABLE if default_rows else 0
    default_table: list[bytes] = []
    if default_rows:
        default_table.append(_DEFAULT_COUNT.pack(len(default_rows)))
        default_table.extend(_DEFAULT_ENTRY.pack(*row) for row in default_rows)
    body = b"".join(file_table) + b"".join(packed for _, _, packed in rows) + b"".join(default_table)
    digest = hashlib.sha256(body).digest()
    header = _HEADER.pack(
        MAGIC,
        LAYOUT_VERSION,
        flags,
        len(rows),
        len(default_rows),
        sum(1 for record in index["records"] if "parse_error" in record),
        len(body),
        digest,
    )
    return header + body


def decode_inode_index(data: bytes) -> dict[str, Any]:
    """Decode and validate a version 1 ``.inode`` byte string.

    Malformed input never raises: it returns ``valid=False`` with a reason so
    the caller can fall back to rebuilding from JSON records.
    """
    try:
        if not isinstance(data, (bytes, bytearray)):
            return {"valid": False, "reason": "not_bytes"}
        raw = bytes(data)
        if len(raw) < HEADER_SIZE:
            return {"valid": False, "reason": "truncated_header"}
        magic, version, flags, record_count, default_count, corrupt_count, body_length, digest = _HEADER.unpack_from(raw, 0)
        if magic != MAGIC:
            return {"valid": False, "reason": "bad_magic"}
        if version != LAYOUT_VERSION:
            return {"valid": False, "reason": "unsupported_layout", "layout_version": version}
        body = raw[HEADER_SIZE:]
        if body_length != len(body):
            return {"valid": False, "reason": "body_length_mismatch"}
        if hashlib.sha256(body).digest() != digest:
            return {"valid": False, "reason": "body_checksum_mismatch"}
        cursor = 0
        (file_count,) = _FILE_COUNT.unpack_from(body, cursor)
        cursor += _FILE_COUNT.size
        files: list[dict[str, Any]] = []
        for expected_id in range(file_count):
            file_id, role_length = _FILE_ENTRY.unpack_from(body, cursor)
            cursor += _FILE_ENTRY.size
            if file_id != expected_id:
                return {"valid": False, "reason": "file_id_out_of_order"}
            role = body[cursor:cursor + role_length]
            cursor += role_length
            if len(role) != role_length:
                return {"valid": False, "reason": "truncated_file_table"}
            try:
                name = role.decode("utf-8")
            except UnicodeDecodeError:
                return {"valid": False, "reason": "file_role_not_utf8"}
            files.append({"file_id": file_id, "file_role": name})
        expected_records = cursor + record_count * RECORD_SIZE
        if expected_records > len(body):
            return {"valid": False, "reason": "truncated_record_table"}
        records: list[dict[str, Any]] = []
        previous: dict[int, int] = {}
        for _ in range(record_count):
            file_id, record_flags, line, offset, end_offset, raw_bytes, received_seq, record_digest = _RECORD.unpack_from(body, cursor)
            cursor += RECORD_SIZE
            if file_id >= file_count:
                return {"valid": False, "reason": "record_file_id_unknown"}
            if end_offset <= offset or raw_bytes != end_offset - offset or received_seq < 1:
                return {"valid": False, "reason": "record_coordinate_invalid"}
            if previous.get(file_id, 0) != offset:
                return {"valid": False, "reason": "record_not_contiguous"}
            previous[file_id] = end_offset
            records.append({
                "file_id": file_id,
                "parse_error": bool(record_flags & FLAG_PARSE_ERROR),
                "line": line,
                "offset": offset,
                "end_offset": end_offset,
                "raw_bytes": raw_bytes,
                "received_seq": received_seq,
                "raw_sha256": record_digest.hex(),
            })
        defaults: list[dict[str, Any]] = []
        if flags & FLAG_DEFAULT_TABLE:
            if cursor + _DEFAULT_COUNT.size > len(body):
                return {"valid": False, "reason": "truncated_default_table"}
            (stored_count,) = _DEFAULT_COUNT.unpack_from(body, cursor)
            cursor += _DEFAULT_COUNT.size
            if stored_count != default_count:
                return {"valid": False, "reason": "default_count_mismatch"}
            if cursor + stored_count * DEFAULT_ENTRY_SIZE != len(body):
                return {"valid": False, "reason": "default_table_length_mismatch"}
            previous_key = None
            for _ in range(stored_count):
                key_hash, record_index = _DEFAULT_ENTRY.unpack_from(body, cursor)
                cursor += DEFAULT_ENTRY_SIZE
                if previous_key is not None and key_hash < previous_key:
                    return {"valid": False, "reason": "default_not_sorted"}
                if record_index >= record_count:
                    return {"valid": False, "reason": "default_record_index_unknown"}
                previous_key = key_hash
                defaults.append({"key_sha256": key_hash.hex(), "record_index": record_index})
        elif default_count != 0 or cursor != len(body):
            return {"valid": False, "reason": "unexpected_default_payload"}
        return {
            "valid": True,
            "layout_version": version,
            "flags": flags,
            "record_count": record_count,
            "default_count": default_count,
            "corrupt_count": corrupt_count,
            "body_sha256": digest.hex(),
            "files": files,
            "records": records,
            "default": defaults,
        }
    except (struct.error, IndexError, ValueError) as exc:
        return {"valid": False, "reason": "malformed", "detail": str(exc)}
