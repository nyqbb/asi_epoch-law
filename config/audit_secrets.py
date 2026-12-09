#!/usr/bin/env python3
"""Redacted credential audit for host configuration and release copies.

The report contains only path, line, field and classification.  Matched
values are never printed.  High-confidence live-looking tokens block release;
obvious references, placeholders and test fixtures are informational.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGETS = ("config", "client", "other", "shared/spec", "data/逻辑.json")
SENSITIVE_KEY = re.compile(
    r"(?i)[\"']?(api[_-]?key|authorization|access[_-]?token|refresh[_-]?token|"
    r"client[_-]?secret|secret|password|bearer)"
    r"(?:[_-](?:ref|env|name|variable|var|path|file|reference))?[\"']?\s*[:=]\s*"
    r"(?:[\"']([^\"'\n]{0,512})[\"']|([^\s,;}\]]{1,512}))"
)
TOKEN_PATTERNS = (
    ("openai_like", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b")),
    ("aws_access_key", re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("private_key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)
REFERENCE_MARKERS = (
    "_ref", "host-secret", "host://", "env:", "environment", "placeholder",
    "example", "<", ">", "your_", "${", "%(", "process.env", "getenv",
)
FIXTURE_MARKERS = (
    "test", "fake", "dummy", "invalid", "must-not", "forbidden", "redacted",
    "sample", "demo", "not-a-real", "secret-field", "sk-test", "sk-invalid",
)
ENV_NAMES = (
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "EPOCH_LAW_OPENAI_API_KEY",
    "EPOCH_LAW_OPENAI_BASE_URL", "EL_API_KEY", "EL_BASE_URL",
)


def classify(field: str, value: str, path: Path) -> str:
    lowered = value.lower().strip()
    normalized_field = field.lower()
    if not value or value in {"None", "null", '""', "''"}:
        return "empty"
    # Provider-shaped/private-key tokens always take precedence over a test
    # directory or fixture word; otherwise a real token in tests/ bypasses CI.
    for name, pattern in TOKEN_PATTERNS:
        if pattern.search(value):
            return "high_confidence_secret:" + name
    if any(marker in lowered for marker in REFERENCE_MARKERS) or normalized_field.endswith("_ref"):
        return "reference_or_placeholder"
    if "test" in path.parts or any(marker in lowered for marker in FIXTURE_MARKERS):
        return "test_fixture_or_placeholder"
    if normalized_field in {"authorization", "api_key", "apikey", "password", "client_secret"}:
        # Unknown concrete values require manual review, but are not asserted
        # to be live credentials without provider validation.
        if len(value) >= 12 and not value.startswith(("Bearer ", "Basic ")):
            return "concrete_sensitive_value_review"
        if value.startswith("Bearer ") and len(value) > 15:
            return "concrete_sensitive_value_review"
    return "non_secret_or_code_reference"


MAX_ARCHIVE_DEPTH = 8
MAX_ARCHIVE_TOTAL_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 20000
STREAM_THRESHOLD = 8 * 1024 * 1024
STREAM_CHUNK = 4 * 1024 * 1024
STREAM_OVERLAP = 64 * 1024
ZIP_SIGNATURES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


def iter_files(root: Path, targets: list[str]):
    for target in targets:
        path = (root / target).resolve()
        try:
            path.relative_to(root.resolve())
        except ValueError:
            raise ValueError(f"target escapes audit root: {target}") from None
        if path.is_file():
            yield path
        elif path.is_dir():
            for candidate in path.rglob("*"):
                if candidate.is_file() and "__pycache__" not in candidate.parts:
                    # Directories are scanned exhaustively so PYZ/EXE binary
                    # bytes are not skipped by a text-extension allowlist.
                    yield candidate


def _scan_text(text: str, display: str, relative_path: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    informational: dict[tuple[str, str], dict[str, Any]] = {}
    for line_no, line in enumerate(text.splitlines(), 1):
        for match in SENSITIVE_KEY.finditer(line):
            field = match.group(1)
            value = match.group(2) if match.group(2) is not None else match.group(3) or ""
            category = classify(field, value, relative_path)
            # Ordinary code references can be extremely numerous in generated
            # evidence.  Count them without retaining one dict per match;
            # actionable/reference locations remain bounded and inspectable.
            if category.startswith("high_confidence_secret:"):
                findings.append({"file": display, "line": line_no, "field": field, "classification": category})
            elif category != "non_secret_or_code_reference":
                key = (field, category)
                if key not in informational:
                    informational[key] = {"file": display, "line": line_no, "field": field, "classification": category, "occurrences": 0}
                informational[key]["occurrences"] += 1
        for kind, pattern in TOKEN_PATTERNS:
            match = pattern.search(line)
            if not match:
                continue
            # Avoid an O(findings) scan per matching line.  A field match on
            # this line has already recorded the same high-confidence token.
            category = classify("token", match.group(0), relative_path)
            if category.startswith("high_confidence_secret:"):
                findings.append({"file": display, "line": line_no, "field": "token_pattern", "classification": category})
    findings.extend(informational.values())
    return findings


def _scan_bytes(raw: bytes, display: str, relative_path: Path) -> list[dict[str, Any]]:
    # Token patterns are ASCII; UTF-16 source/config can hide them from a
    # straightforward UTF-8 decode.  Scan both representations.
    findings: list[dict[str, Any]] = []
    # Decode one representation at a time; keeping four whole-file copies plus
    # raw bytes needlessly multiplies peak memory on PYZ/EXE members.
    findings.extend(_scan_text(raw.decode("utf-8", errors="replace"), display, relative_path))
    # Executables may contain UTF-16 string data at either byte alignment.
    for encoding in ("utf-16-le", "utf-16-be"):
        for offset in (0, 1):
            text = raw[offset:].decode(encoding, errors="ignore")
            findings.extend(_scan_text(text, display, relative_path))
            del text
    # Deduplicate actionable/reference findings produced by both decoders.
    # Ordinary non-sensitive matches were never materialised.
    unique: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for item in findings:
        key = (item["file"], item["line"], item["field"], item["classification"])
        if key in unique and "occurrences" in item:
            # UTF-8 and UTF-16 scans describe the same source matches; use the
            # largest count rather than summing duplicate representations.
            unique[key]["occurrences"] = max(unique[key].get("occurrences", 1), item["occurrences"])
        else:
            unique[key] = item
    return list(unique.values())


def _scan_stream(reader, display: str, relative_path: Path, size: int | None = None) -> tuple[list[dict[str, Any]], bytes]:
    """Scan a binary stream with bounded memory and carry token boundaries."""
    findings: list[dict[str, Any]] = []
    prefix = b""
    total = 0
    first = b""
    while True:
        chunk = reader.read(STREAM_CHUNK)
        if not chunk:
            break
        if not first:
            first = chunk[:8]
        raw = prefix + chunk
        findings.extend(_scan_bytes(raw, display, relative_path))
        total += len(chunk)
        prefix = raw[-STREAM_OVERLAP:]
    if size is not None and total != size:
        raise OSError(f"short read: expected {size}, got {total}")
    return findings, first


def scan(root: Path = ROOT, targets: list[str] | None = None) -> dict[str, Any]:
    findings: list[dict[str, Any]] = []
    files_scanned = 0
    archive_members_scanned = 0
    for path in sorted(set(iter_files(root, targets or list(DEFAULT_TARGETS)))):
        files_scanned += 1
        relative = path.relative_to(root)
        display = relative.as_posix()
        try:
            size = path.stat().st_size
            if size > STREAM_THRESHOLD:
                with path.open("rb") as source:
                    stream_findings, first_bytes = _scan_stream(source, display, relative, size)
                findings.extend(stream_findings)
                is_zip = zipfile.is_zipfile(path)
            else:
                raw = path.read_bytes()
                findings.extend(_scan_bytes(raw, display, relative))
                first_bytes = raw[:8]
                is_zip = zipfile.is_zipfile(path)
        except OSError as exc:
            findings.append({"file": display, "line": 0, "field": "file", "classification": "file_read_error_blocked", "error_type": type(exc).__name__})
            continue
        if is_zip:
            try:
                with zipfile.ZipFile(path) as archive:
                    total_uncompressed = 0
                    with tempfile.TemporaryDirectory(prefix="el-secret-nested-") as spill:
                        def scan_archive(current: zipfile.ZipFile, prefix: str, depth: int) -> None:
                            nonlocal archive_members_scanned, total_uncompressed
                            if depth > MAX_ARCHIVE_DEPTH:
                                raise ValueError(f"archive nesting exceeds {MAX_ARCHIVE_DEPTH}")
                            for info in current.infolist():
                                if info.is_dir():
                                    continue
                                archive_members_scanned += 1
                                total_uncompressed += info.file_size
                                if archive_members_scanned > MAX_ARCHIVE_MEMBERS or total_uncompressed > MAX_ARCHIVE_TOTAL_BYTES:
                                    raise ValueError("archive resource limit exceeded")
                                member_name = PurePosixPath(info.filename)
                                member_display = f"{prefix}!/{info.filename}"
                                relative_member = Path(*member_name.parts)
                                with current.open(info) as source:
                                    member_findings, first = _scan_stream(source, member_display, relative_member, info.file_size)
                                findings.extend(member_findings)
                                if any(signature in first for signature in ZIP_SIGNATURES):
                                    # Spill nested containers to disk instead
                                    # of retaining every decompressed archive.
                                    nested_path = Path(spill) / f"nested-{archive_members_scanned}.zip"
                                    with current.open(info) as source, nested_path.open("wb") as output:
                                        while True:
                                            block = source.read(STREAM_CHUNK)
                                            if not block:
                                                break
                                            output.write(block)
                                    try:
                                        with zipfile.ZipFile(nested_path) as nested:
                                            scan_archive(nested, member_display, depth + 1)
                                    except zipfile.BadZipFile:
                                        pass
                                    finally:
                                        nested_path.unlink(missing_ok=True)

                        scan_archive(archive, display, 0)
            except (zipfile.BadZipFile, OSError, RuntimeError, ValueError, NotImplementedError) as exc:
                findings.append({
                    "file": display, "line": 0, "field": "archive",
                    "classification": "archive_read_error_blocked",
                    "error_type": type(exc).__name__,
                })
    counts: dict[str, int] = {}
    for item in findings:
        key = item["classification"].split(":", 1)[0]
        counts[key] = counts.get(key, 0) + item.get("occurrences", 1)
    blockers = [
        item for item in findings
        if item["classification"].startswith("high_confidence_secret:")
        or item["classification"] in {"archive_read_error_blocked", "file_read_error_blocked"}
    ]
    review = [item for item in findings if item["classification"] == "concrete_sensitive_value_review"]
    return {
        "files_scanned": files_scanned,
        "archive_members_scanned": archive_members_scanned,
        "findings_total": sum(item.get("occurrences", 1) for item in findings),
        "counts": counts,
        "blockers": blockers,
        "manual_review": review,
        "findings": findings,
        "environment_presence": {name: bool(os.environ.get(name)) for name in ENV_NAMES},
        "values_included": False,
        "external_validation_performed": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Redacted API-key/configuration audit")
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--target", action="append", dest="targets")
    parser.add_argument("--json", type=Path, help="optional report path; must be outside scanned release secrets")
    args = parser.parse_args()
    report = scan(Path(args.root).resolve(), args.targets)
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {key: value for key, value in report.items() if key != "findings"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 1 if report["blockers"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
