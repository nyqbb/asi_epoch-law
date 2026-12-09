"""Byte-level checks for the optional ``.inode`` index codec."""
from __future__ import annotations

import hashlib
import json
import struct
import unittest
from pathlib import Path

from superintelligence.contracts import StableError
from superintelligence.inode import (
    HEADER_SIZE,
    LAYOUT_VERSION,
    MAGIC,
    RECORD_SIZE,
    decode_inode_index,
    encode_inode_index,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SUPPLEMENT_PATH = REPO_ROOT / "shared" / "spec" / "supplement_rules.json"


class InodeCodecTests(unittest.TestCase):
    """Prove encode/decode agreement, checksums and corruption fallback."""

    @staticmethod
    def _lines() -> list[bytes]:
        return [
            b'{"kind":"knowledge","record_id":"r1"}\n',
            b'{"kind":"knowledge","record_id":"r2"}\n',
        ]

    def _index(self) -> dict:
        lines = self._lines()
        records = []
        offset = 0
        for index, raw in enumerate(lines, 1):
            records.append({
                "file_role": "main",
                "file": "knowledge.jsonl",
                "line": index,
                "offset": offset,
                "end_offset": offset + len(raw),
                "raw_bytes": len(raw),
                "received_seq": index,
                "raw_sha256": hashlib.sha256(raw).hexdigest(),
                "logical_key": f"key-{index}",
                "default_eligible": True,
            })
            offset += len(raw)
        return {
            "schema_version": "1.0.0",
            "category": "knowledge",
            "index_version": 3,
            "authoritative": False,
            "files": [{"file_role": "main", "file": "knowledge.jsonl", "size": offset}],
            "records": records,
            "default": {
                "key-2": {"record_id": "r2", "record_version": "1", "received_seq": 2},
                "key-1": {"record_id": "r1", "record_version": "1", "received_seq": 1},
            },
        }

    def test_roundtrip_preserves_coordinates_and_checksum(self):
        encoded = encode_inode_index(self._index())
        decoded = decode_inode_index(encoded)
        self.assertTrue(decoded["valid"], decoded)
        self.assertEqual(LAYOUT_VERSION, decoded["layout_version"])
        self.assertEqual(2, decoded["record_count"])
        self.assertEqual(2, decoded["default_count"])
        self.assertEqual("main", decoded["files"][0]["file_role"])
        self.assertEqual(
            [record["raw_sha256"] for record in self._index()["records"]],
            [record["raw_sha256"] for record in decoded["records"]],
        )
        self.assertEqual([0, 38], [record["offset"] for record in decoded["records"]])
        self.assertEqual([38, 76], [record["end_offset"] for record in decoded["records"]])
        self.assertEqual(hashlib.sha256(encoded[HEADER_SIZE:]).hexdigest(), decoded["body_sha256"])
        (body_length,) = struct.unpack_from("<Q", encoded, 24)
        self.assertEqual(len(encoded) - HEADER_SIZE, body_length)

    def test_header_is_fixed_little_endian_layout(self):
        encoded = encode_inode_index(self._index())
        magic, version, flags, record_count, default_count, corrupt_count, body_length, digest = struct.unpack_from("<8sHHIIIQ32s", encoded, 0)
        self.assertEqual(MAGIC, magic)
        self.assertEqual(LAYOUT_VERSION, version)
        self.assertEqual(1, flags)
        self.assertEqual(2, record_count)
        self.assertEqual(2, default_count)
        self.assertEqual(0, corrupt_count)
        self.assertEqual(len(encoded) - HEADER_SIZE, body_length)
        self.assertEqual(hashlib.sha256(encoded[HEADER_SIZE:]).digest(), digest)

    def test_default_table_is_sorted_by_key_hash(self):
        decoded = decode_inode_index(encode_inode_index(self._index()))
        hashes = [bytes.fromhex(item["key_sha256"]) for item in decoded["default"]]
        self.assertEqual(sorted(hashes), hashes)
        expected = {hashlib.sha256(key.encode("utf-8")).hexdigest() for key in ("key-1", "key-2")}
        self.assertEqual(expected, {item["key_sha256"] for item in decoded["default"]})

    def test_empty_default_table_omits_flag(self):
        index = self._index()
        index["default"] = {}
        decoded = decode_inode_index(encode_inode_index(index))
        self.assertTrue(decoded["valid"], decoded)
        self.assertEqual(0, decoded["default_count"])
        self.assertEqual(0, decoded["flags"] & 1)
        self.assertEqual([], decoded["default"])

    def test_corrupt_body_is_rejected_without_raising(self):
        encoded = bytearray(encode_inode_index(self._index()))
        encoded[-1] ^= 0xFF
        decoded = decode_inode_index(bytes(encoded))
        self.assertFalse(decoded["valid"])
        self.assertEqual("body_checksum_mismatch", decoded["reason"])

    def test_truncated_and_bad_magic_are_reported(self):
        encoded = encode_inode_index(self._index())
        self.assertEqual("truncated_header", decode_inode_index(encoded[:10])["reason"])
        broken = bytearray(encoded)
        broken[0:8] = b"XXXXXXXX"
        self.assertEqual("bad_magic", decode_inode_index(bytes(broken))["reason"])

    def test_encode_rejects_gaps_and_unknown_files(self):
        index = self._index()
        index["records"][1]["offset"] = 40
        index["records"][1]["end_offset"] = 78
        index["records"][1]["raw_bytes"] = 38
        with self.assertRaises(StableError) as caught:
            encode_inode_index(index)
        self.assertEqual("INDEX_COORDINATE_INVALID", caught.exception.code)

        index = self._index()
        index["records"][0]["file_role"] = "inc"
        with self.assertRaises(StableError) as caught:
            encode_inode_index(index)
        self.assertEqual("INDEX_COORDINATE_INVALID", caught.exception.code)

    def test_empty_index_roundtrip(self):
        decoded = decode_inode_index(encode_inode_index({"files": [], "records": [], "default": {}}))
        self.assertTrue(decoded["valid"], decoded)
        self.assertEqual([], decoded["files"])
        self.assertEqual([], decoded["records"])
        self.assertEqual([], decoded["default"])
        self.assertEqual(0, decoded["record_count"])

    def test_single_record_and_long_key_roundtrip(self):
        raw = b'{"k":1}\n'
        long_key = "键" * 2048
        index = {
            "files": [{"file_role": "main", "file": "main.jsonl"}],
            "records": [{
                "file_role": "main", "file": "main.jsonl", "line": 1,
                "offset": 0, "end_offset": len(raw), "raw_bytes": len(raw),
                "received_seq": 1, "raw_sha256": hashlib.sha256(raw).hexdigest(),
                "logical_key": long_key, "default_eligible": True,
            }],
            "default": {long_key: {"record_id": "r1", "record_version": "1", "received_seq": 1}},
        }
        decoded = decode_inode_index(encode_inode_index(index))
        self.assertTrue(decoded["valid"], decoded)
        self.assertEqual(1, decoded["record_count"])
        self.assertEqual(1, decoded["default_count"])
        self.assertEqual(hashlib.sha256(long_key.encode("utf-8")).hexdigest(), decoded["default"][0]["key_sha256"])
        self.assertEqual(len(raw), decoded["records"][0]["end_offset"])

    def test_unsupported_layout_and_record_count_are_rejected(self):
        encoded = bytearray(encode_inode_index(self._index()))
        encoded[8:10] = struct.pack("<H", LAYOUT_VERSION + 1)
        decoded = decode_inode_index(bytes(encoded))
        self.assertFalse(decoded["valid"])
        self.assertEqual("unsupported_layout", decoded["reason"])
        encoded = bytearray(encode_inode_index(self._index()))
        struct.pack_into("<I", encoded, 12, 999)
        decoded = decode_inode_index(bytes(encoded))
        self.assertFalse(decoded["valid"])
        self.assertEqual("truncated_record_table", decoded["reason"])

    def test_published_vector_matches_codec_coordinates(self):
        supplement = json.loads(SUPPLEMENT_PATH.read_text(encoding="utf-8"))
        rule = next(item for item in supplement["rules"] if item["id"] == "SUP-00-05")
        vector = rule["test_vectors"][0]["expected"]
        lines = self._lines()
        self.assertEqual(vector["record_1"]["raw_sha256"], hashlib.sha256(lines[0]).hexdigest())
        self.assertEqual(vector["record_2"]["raw_sha256"], hashlib.sha256(lines[1]).hexdigest())
        self.assertEqual(vector["source_sha256"], hashlib.sha256(b"".join(lines)).hexdigest())
        decoded = decode_inode_index(encode_inode_index(self._index()))
        self.assertEqual(vector["record_1"]["offset"], decoded["records"][0]["offset"])
        self.assertEqual(vector["record_2"]["end_offset"], decoded["records"][1]["end_offset"])


if __name__ == "__main__":
    unittest.main()
