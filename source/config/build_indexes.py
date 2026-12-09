#!/usr/bin/env python3
"""Unified data layout maintenance (超级智能.md §3.4/§4.0/§4.2/§4.5).

data/ contains exactly five business groups; each group is one ``.json``
main file plus one ``.inc`` incremental buffer plus one ``.inode`` index:

    数据.json / 数据.inc / 数据.inode
    规则.json / 规则.inc / 规则.inode
    逻辑.json / 逻辑.inc / 逻辑.inode
    记忆.json / 记忆.inc / 记忆.inode
    日志.json / 日志.inc / 日志.inode

This script
1. integrates hierarchy attributes into the 木/林/森 word entries and drops
   the separate ``__层级__`` line (words carry their own attributes),
2. rebuilds every ``.inode`` index from the raw records (indexes are derived
   accelerators and are always rebuildable, §4.2/§4.5),
3. creates empty ``.inc`` buffers so every .json has its increment file.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from superintelligence.inode import (  # noqa: E402
    FLAG_DEFAULT_TABLE,
    LAYOUT_VERSION,
    MAGIC,
    _DEFAULT_COUNT,
    _DEFAULT_ENTRY,
    _FILE_COUNT,
    _FILE_ENTRY,
    _HEADER,
    _RECORD,
    _sha256_key,
    decode_inode_index,
    encode_inode_index,
)

DATA = ROOT / "data"

HIERARCHY = {
    "木": {"hierarchy_id": "hier-木", "rank": 1, "small": [], "same": ["木"], "large": ["林", "森"], "parents": []},
    "林": {"hierarchy_id": "hier-林", "rank": 2, "small": ["木"], "same": ["林"], "large": ["森"], "parents": ["木"]},
    "森": {"hierarchy_id": "hier-森", "rank": 3, "small": ["木", "林"], "same": ["森"], "large": [], "parents": ["林"]},
}


def rewrite_data() -> dict:
    """Integrate hierarchy into 木/林/森 entries; drop the ``__层级__`` line."""
    path = DATA / "数据.json"
    tmp = path.with_suffix(".json.tmp")
    changed = 0
    dropped = 0
    lines = 0
    missing = set(HIERARCHY)
    with path.open("rb") as source, tmp.open("wb") as target:
        for raw in source:
            lines += 1
            key = raw[2:raw.index(b'":')].decode("utf-8")
            if key == "__层级__":
                dropped += 1
                continue
            if key in HIERARCHY:
                missing.discard(key)
                record = json.loads(raw)
                entry = record[key]
                info = dict(HIERARCHY[key])
                entry["payload"]["hierarchy_ref"] = info.pop("hierarchy_id")
                entry["extensions"]["hierarchy"] = info
                raw = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
                changed += 1
            target.write(raw)
    tmp.replace(path)
    return {"lines": lines, "hierarchy_integrated": changed, "meta_lines_dropped": dropped,
            "words_missing_from_corpus": sorted(missing), "bytes": path.stat().st_size}


def append_missing_words() -> dict:
    """Append corpus-missing hierarchy words (林) to 数据.inc per §4.0."""
    inc = DATA / "数据.inc"
    existing = inc.read_text(encoding="utf-8") if inc.exists() else ""
    if '"key":"林"' in existing:
        return {"appended": 0}
    info = HIERARCHY["林"]
    payload_info = dict(info)
    hierarchy_ref = payload_info.pop("hierarchy_id")
    text = "林"
    record = {
        "schema_version": "1.0.0",
        "kind": "dictionary.entry",
        "status": "pending_validation",
        "payload": {
            "key": text, "display_text": text, "frequency": 0, "pos": None,
            "hierarchy_ref": hierarchy_ref,
            "flags": {"known": False, "enabled": False, "new_word": True},
            "source": "data/数据.inc", "record_version": 1,
        },
        "extensions": {
            "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "language": "zh-CN", "word_type": "common",
            "length": 1, "utf8_length": 3,
            "frequency_source": "missing", "frequency_missing": True,
            "pos_status": "missing", "validation_status": "pending_validation",
            "hierarchy": payload_info,
            "provenance": {"source": "config/build_indexes.py", "reason": "missing_from_corpus"},
        },
    }
    with inc.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps({text: record}, ensure_ascii=False, separators=(",", ":")) + "\n")
    return {"appended": 1, "words": ["林"], "inc_bytes": inc.stat().st_size}


def build_data_inode() -> dict:
    """Stream-build the v1 .inode index covering 数据.json + 数据.inc.

    Every line is indexed, including the ``__模板__``/``__时空__`` meta lines:
    the codec requires each file's records to be contiguous from offset 0, so
    no line may be skipped.  Meta lines are ordinary indexed lines and never
    enter the default-effective view (all entries stay pending_validation).
    """
    main = DATA / "数据.json"
    inc = DATA / "数据.inc"
    role = b"knowledge"
    files = [("data/数据.json", main)]
    if inc.exists() and inc.stat().st_size:
        files.append(("data/数据.inc", inc))
    file_table = bytearray(_FILE_COUNT.pack(len(files)))
    for file_id, (_, path) in enumerate(files):
        file_table += _FILE_ENTRY.pack(file_id, len(role))
        file_table += role

    rows = bytearray()
    records = 0
    for file_id, (_, path) in enumerate(files):
        with path.open("rb") as handle:
            offset = 0
            line_no = 0
            for raw in handle:
                line_no += 1
                end = offset + len(raw)
                records += 1
                rows += _RECORD.pack(
                    file_id, 0, line_no, offset, end, len(raw), records, hashlib.sha256(raw).digest()
                )
                offset = end

    body = bytes(file_table) + bytes(rows)
    header = _HEADER.pack(MAGIC, LAYOUT_VERSION, 0, records, 0, 0, len(body), hashlib.sha256(body).digest())
    out = DATA / "数据.inode"
    out.write_bytes(header + body)
    return {"records": records, "files": [name for name, _ in files], "bytes": out.stat().st_size}


def _group_index(name: str, role: str) -> dict:
    """Build the derived index dict for one small group (json + non-empty inc).

    Single-document files (规则.json) get one record covering the whole file;
    line-oriented files (逻辑/记忆/日志 and .inc buffers) get one record per
    line.  Both shapes satisfy the codec's per-file contiguity contract.
    """
    paths = [(f"data/{name}.json", DATA / f"{name}.json")]
    inc = DATA / f"{name}.inc"
    if inc.exists() and inc.stat().st_size:
        paths.append((f"data/{name}.inc", inc))
    files = [{"file_role": role, "file": file_name} for file_name, _ in paths]
    records: list[dict] = []
    received = 0
    for file_name, path in paths:
        raw = path.read_bytes()
        if not raw:
            continue
        try:
            json.loads(raw.decode("utf-8"))
            document = True
        except (ValueError, UnicodeDecodeError):
            document = False
        if document:
            received += 1
            records.append({
                "file_role": role, "file": file_name,
                "offset": 0, "end_offset": len(raw), "raw_bytes": len(raw),
                "received_seq": received, "line": 1,
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
                "logical_key": "rules-seg-v1" if name == "规则" else f"{role}-main",
            })
        else:
            offset = 0
            for line_no, line in enumerate(raw.splitlines(keepends=True), 1):
                received += 1
                end = offset + len(line)
                records.append({
                    "file_role": role, "file": file_name,
                    "offset": offset, "end_offset": end, "raw_bytes": len(line),
                    "received_seq": received, "line": line_no,
                    "raw_sha256": hashlib.sha256(line).hexdigest(),
                })
                offset = end
    default: dict[str, dict] = {}
    if name == "规则" and records:
        default["rules-seg-v1"] = {"received_seq": 1}
    return {"files": files, "records": records, "default": default}


def ensure_small_files() -> dict:
    """Rename jsonl→json, create .inc buffers, rebuild small .inode indexes."""
    result: dict[str, object] = {}
    groups = [
        ("规则", "rules"),
        ("逻辑", "logic"),
        ("记忆", "memory"),
        ("日志", "submission_log"),
    ]
    for name, role in groups:
        main = DATA / f"{name}.json"
        legacy = DATA / f"{name}.jsonl"
        if legacy.exists() and not main.exists():
            legacy.replace(main)
        inc = DATA / f"{name}.inc"
        if not inc.exists():
            inc.write_bytes(b"")
        index = _group_index(name, role)
        blob = encode_inode_index(index)
        check = decode_inode_index(blob)
        if not check.get("valid"):
            raise SystemExit(f"{name}.inode failed validation: {check}")
        (DATA / f"{name}.inode").write_bytes(blob)
        result[name] = {
            "bytes": main.stat().st_size,
            "inode_bytes": len(blob),
            "records": len(index["records"]),
            "decoded": {
                "valid": check["valid"], "record_count": check["record_count"],
                "default_count": check["default_count"],
            },
        }

    inc = DATA / "数据.inc"
    if not inc.exists():
        inc.write_bytes(b"")
    result["数据"] = {"inc_created": inc.exists()}
    return result


def main() -> int:
    report = {"rewrite": rewrite_data(), "append_missing": append_missing_words(),
              "data_inode": build_data_inode(), "small": ensure_small_files()}
    files = sorted(p.name for p in DATA.iterdir())
    report["files"] = files
    report["file_count"] = len(files)
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
