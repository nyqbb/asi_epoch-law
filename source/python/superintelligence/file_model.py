"""File-based external model request/reply transport.

The channel is disabled by default.  When enabled, the host writes a versioned
JSON request below an explicit root and waits for an external program to write
the matching reply file.  This module performs only bounded host-file I/O; it
never calls a network provider, starts a subprocess or touches authoritative
``data/``.

Layout::

    <root>/requests/<request_id>.json
    <root>/replies/<request_id>.json
    <root>/archive/requests|replies/   (after successful folding)

``request_id`` is a deterministic digest of task/effect identity rather than
raw user text.  ``reply_to`` is relative to the root and the server only polls
the path recorded in its own request document.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import stat
import time
from pathlib import Path
from typing import Any

from .contracts import StableError
from .util import reject_secret_fields

PROTOCOL = "file-model-request-reply"
SCHEMA_VERSION = "1.0.0"
DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_POLL_INTERVAL_SECONDS = 0.2
DEFAULT_MAX_FILE_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_TOTAL_BYTES = 16 * 1024 * 1024
MAX_TIMEOUT_SECONDS = 3600.0
MAX_POLL_INTERVAL_SECONDS = 10.0
_FILE_ATTRIBUTE_REPARSE_POINT = 0x400
_TEMP_SEQUENCE = itertools.count(1)


def _is_link_or_reparse_point(path: Path) -> bool:
    """Detect symlinks and Windows junctions without following the final path.

    ``Path.is_symlink()`` is false for directory junctions on Windows.  The
    final component must therefore be inspected with ``lstat``; any reparse
    point is rejected even when its substitute is an ordinary local directory.
    Missing paths are not links, while other ``OSError`` values fail closed.
    """
    try:
        stat_result = path.lstat()
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise StableError("FILE_MODEL_PATH_UNSAFE", f"cannot inspect file model path: {type(exc).__name__}", "/file_model/root") from exc
    attributes = getattr(stat_result, "st_file_attributes", 0)
    return bool(stat.S_ISLNK(stat_result.st_mode) or attributes & _FILE_ATTRIBUTE_REPARSE_POINT)


def _bounded_number(value: Any, name: str, default: float, minimum: float, maximum: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StableError("FILE_MODEL_CONFIG_INVALID", f"{name} must be numeric", f"/file_model/{name}")
    value = float(value)
    if not minimum <= value <= maximum:
        raise StableError("FILE_MODEL_CONFIG_INVALID", f"{name} is outside its supported range", f"/file_model/{name}")
    return value


def _bounded_int(value: Any, name: str, default: int, minimum: int, maximum: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool) or not isinstance(value, int) or not minimum <= value <= maximum:
        raise StableError("FILE_MODEL_CONFIG_INVALID", f"{name} must be an integer in [{minimum}, {maximum}]", f"/file_model/{name}")
    return value


class FileModelConfig:
    """Validated file-channel settings rooted at one explicit directory."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
        max_total_bytes: int = DEFAULT_MAX_TOTAL_BYTES,
    ) -> None:
        requested_root = Path(root).expanduser()
        if _is_link_or_reparse_point(requested_root):
            raise StableError("FILE_MODEL_ROOT_INVALID", "file model root must not be a symbolic link or junction", "/file_model/root")
        self.root = requested_root.resolve()
        if self.root == Path(self.root.anchor):
            raise StableError("FILE_MODEL_ROOT_INVALID", "file model root must not be a filesystem root", "/file_model/root")
        self.timeout_seconds = _bounded_number(timeout_seconds, "timeout_seconds", DEFAULT_TIMEOUT_SECONDS, 0.05, MAX_TIMEOUT_SECONDS)
        self.poll_interval_seconds = _bounded_number(
            poll_interval_seconds, "poll_interval_seconds", DEFAULT_POLL_INTERVAL_SECONDS, 0.01, MAX_POLL_INTERVAL_SECONDS,
        )
        if self.poll_interval_seconds > self.timeout_seconds:
            self.poll_interval_seconds = self.timeout_seconds
        self.max_file_bytes = _bounded_int(max_file_bytes, "max_file_bytes", DEFAULT_MAX_FILE_BYTES, 1024, 16 * 1024 * 1024)
        self.max_total_bytes = _bounded_int(max_total_bytes, "max_total_bytes", DEFAULT_MAX_TOTAL_BYTES, self.max_file_bytes, 256 * 1024 * 1024)

    def ensure_directories(self) -> None:
        """Create each path segment only after rejecting existing symlinks."""
        if _is_link_or_reparse_point(self.root):
            raise StableError("FILE_MODEL_PATH_UNSAFE", "file model root must not be a symbolic link or junction", "/file_model/root")
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("requests", "replies", "archive", "archive/requests", "archive/replies"):
            current = self.root
            for part in Path(name).parts:
                current = current / part
                if _is_link_or_reparse_point(current):
                    raise StableError("FILE_MODEL_PATH_UNSAFE", "file model directories must not contain symbolic links, junctions or other reparse points", "/file_model/root")
                if current.exists() and not current.is_dir():
                    raise StableError("FILE_MODEL_PATH_UNSAFE", "file model directory path contains a non-directory", "/file_model/root")
                current.mkdir(exist_ok=True)
                if _is_link_or_reparse_point(current):
                    raise StableError("FILE_MODEL_PATH_UNSAFE", "file model directory changed to a link or reparse point", "/file_model/root")

    def ensure_plain_directory(self, relative: str) -> None:
        """Create one relative parent chain without following links at any rung."""
        pure = Path(relative)
        if pure.is_absolute() or pure.drive or ".." in pure.parts:
            raise StableError("FILE_MODEL_PATH_UNSAFE", "directory path must stay below the file model root", "/file_model/root")
        current = self.root
        for part in pure.parts:
            current = current / part
            if _is_link_or_reparse_point(current):
                raise StableError("FILE_MODEL_PATH_UNSAFE", "file model parent directories must not contain links or reparse points", "/file_model/root")
            if current.exists() and not current.is_dir():
                raise StableError("FILE_MODEL_PATH_UNSAFE", "file model parent path contains a non-directory", "/file_model/root")
            current.mkdir(exist_ok=True)
            if _is_link_or_reparse_point(current):
                raise StableError("FILE_MODEL_PATH_UNSAFE", "file model parent directory changed to a link or reparse point", "/file_model/root")

    def safe_path(self, relative: str) -> Path:
        """Resolve a protocol relative path and reject traversal/symlink escape."""
        if not isinstance(relative, str) or not relative or "\x00" in relative:
            raise StableError("FILE_MODEL_PATH_UNSAFE", "reply_to must be a nonempty relative path", "/file_model/reply_to")
        pure = Path(relative)
        if pure.is_absolute() or pure.drive or ".." in pure.parts:
            raise StableError("FILE_MODEL_PATH_UNSAFE", "reply_to must stay below the file model root", "/file_model/reply_to")
        root = self.root
        candidate = (root / pure).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            raise StableError("FILE_MODEL_PATH_UNSAFE", "file model path escapes its root", "/file_model/reply_to") from None
        current = root
        for part in pure.parts:
            current = current / part
            if _is_link_or_reparse_point(current):
                raise StableError("FILE_MODEL_PATH_UNSAFE", "symbolic links, junctions and other reparse points are not allowed in file model paths", "/file_model/reply_to")
        return candidate


def identity_for(task_id: str, effect_id: str) -> str:
    """Return a filesystem-safe stable request identity (never raw user text)."""
    return "fm-" + hashlib.sha256(f"{task_id}\0{effect_id}".encode("utf-8")).hexdigest()[:32]


def _atomic_write_json(config: FileModelConfig, relative: str, value: dict[str, Any], max_bytes: int) -> int:
    """Safely create a sibling temp file and atomically replace the target.

    The temporary name is unique and opened with O_EXCL, so a pre-existing
    symlink is rejected rather than followed.  Both target and temp relative
    paths pass through the same full parent-chain symlink checks.
    """
    raw = json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    if len(raw) > max_bytes:
        raise StableError("FILE_MODEL_REQUEST_TOO_LARGE", "file model JSON exceeds the protocol file limit", "/file_model")
    path = config.safe_path(relative)
    config.ensure_plain_directory(Path(relative).parent.as_posix())
    config.safe_path(Path(relative).parent.as_posix())
    temporary = path.with_name(f".{path.name}.{next(_TEMP_SEQUENCE)}.tmp")
    temporary_relative = (Path(relative).parent / temporary.name).as_posix()
    config.safe_path(temporary_relative)
    descriptor = None
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(str(temporary), flags, 0o600)
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = None
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError as exc:
        if descriptor is not None:
            os.close(descriptor)
        try:
            if temporary.is_file() and not temporary.is_symlink():
                temporary.unlink()
        except OSError:
            pass
        raise StableError("FILE_MODEL_IO_ERROR", f"cannot atomically write model JSON: {type(exc).__name__}", "/file_model") from exc
    return len(raw)


def write_request(config: FileModelConfig, request: dict[str, Any]) -> tuple[Path, str, int]:
    """Write one unique request file and return its path, relative reply path and size."""
    config.ensure_directories()
    request_id = str(request["request_id"])
    path = config.safe_path(f"requests/{request_id}.json")
    if path.exists():
        # A timeout/retry may re-enter the same waiting effect.  Reuse its
        # registered reply path instead of creating a second request.
        existing, existing_size = read_bounded_json(config, f"requests/{request_id}.json")
        for field in ("task_id", "effect_id", "receipt_id"):
            if existing.get(field) != request.get(field):
                raise StableError("FILE_MODEL_REQUEST_EXISTS", "request identity conflicts with an existing file", f"/file_model/request/{field}")
        return path, str(existing.get("reply_to") or request["reply_to"]), existing_size
    size = _atomic_write_json(config, f"requests/{request_id}.json", request, config.max_file_bytes)
    if size > config.max_total_bytes:
        raise StableError("FILE_MODEL_TOTAL_BYTES_EXCEEDED", "request exceeds total byte budget", "/file_model/request")
    return path, f"replies/{request_id}.json", size


def read_bounded_json(config: FileModelConfig, relative: str) -> tuple[dict[str, Any], int]:
    """Read a regular JSON file with a hard byte cap and no symlink escape."""
    path = config.safe_path(relative)
    try:
        if path.is_symlink() or not path.is_file():
            raise StableError("FILE_MODEL_REPLY_INVALID", "reply file is not a regular file", "/file_model/reply")
        size = path.stat().st_size
        if size > config.max_file_bytes:
            raise StableError("FILE_MODEL_REPLY_TOO_LARGE", "reply file exceeds max_file_bytes", "/file_model/reply")
        with path.open("rb") as handle:
            raw = handle.read(config.max_file_bytes + 1)
    except StableError:
        raise
    except OSError as exc:
        raise StableError("FILE_MODEL_IO_ERROR", f"cannot read model reply: {type(exc).__name__}", "/file_model/reply") from exc
    if len(raw) > config.max_file_bytes:
        raise StableError("FILE_MODEL_REPLY_TOO_LARGE", "reply file exceeds max_file_bytes", "/file_model/reply")
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise StableError("FILE_MODEL_REPLY_INVALID", "reply must be UTF-8 JSON", "/file_model/reply") from exc
    if not isinstance(value, dict):
        raise StableError("FILE_MODEL_REPLY_INVALID", "reply must be a JSON object", "/file_model/reply")
    reject_secret_fields(value, "/file_model/reply")
    return value, len(raw)


def validate_reply(reply: dict[str, Any], request: dict[str, Any]) -> None:
    """Fail closed on mismatched identities or unsupported reply status."""
    if reply.get("schema_version") not in (None, SCHEMA_VERSION):
        raise StableError("SCHEMA_VERSION_UNSUPPORTED", "unsupported file-model reply schema_version", "/file_model/reply/schema_version")
    for field in ("request_id", "task_id", "effect_id", "receipt_id"):
        if reply.get(field) != request.get(field):
            raise StableError("FILE_MODEL_REPLY_MISMATCH", f"reply {field} does not match its request", f"/file_model/reply/{field}")
    status = reply.get("status")
    if not isinstance(status, str) or not status:
        raise StableError("FILE_MODEL_REPLY_INVALID", "reply status is required", "/file_model/reply/status")
    if status not in {"success", "succeeded", "completed", "failed", "failure", "error", "timeout", "timed_out", "rate_limited", "rejected"}:
        raise StableError("FILE_MODEL_REPLY_INVALID", "unsupported reply status", "/file_model/reply/status")
    if status in {"success", "succeeded", "completed"}:
        result = reply.get("result")
        if not isinstance(result, dict) or not isinstance(result.get("content"), str) or not result["content"]:
            raise StableError("FILE_MODEL_REPLY_INVALID", "successful reply requires result.content text", "/file_model/reply/result/content")
    elif not isinstance(reply.get("error"), dict):
        raise StableError("FILE_MODEL_REPLY_INVALID", "failed reply requires an error object", "/file_model/reply/error")


def write_reply(config: FileModelConfig, request: dict[str, Any], reply: dict[str, Any]) -> Path:
    """Atomically write a reply to the request's registered relative path."""
    validate_reply(reply, request)
    relative = request.get("reply_to")
    if not isinstance(relative, str):
        raise StableError("FILE_MODEL_REPLY_INVALID", "request has no reply_to path", "/file_model/reply_to")
    path = config.safe_path(relative)
    if path.exists():
        existing, _ = read_bounded_json(config, relative)
        if existing != reply:
            raise StableError("RECEIPT_ID_CONFLICT", "reply file already contains different content", "/file_model/reply")
        return path
    size = _atomic_write_json(config, relative, reply, config.max_file_bytes)
    if size > config.max_total_bytes:
        path.unlink(missing_ok=True)
        raise StableError("FILE_MODEL_TOTAL_BYTES_EXCEEDED", "reply exceeds total byte budget", "/file_model/reply")
    return path


def wait_for_reply(config: FileModelConfig, request: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Poll only the registered reply path until valid JSON, failure or timeout."""
    relative = str(request["reply_to"])
    path = config.safe_path(relative)
    deadline = time.monotonic() + config.timeout_seconds
    total = 0
    request_path = f"requests/{request['request_id']}.json"
    try:
        _, total = read_bounded_json(config, request_path)
    except StableError:
        total = 0
    last_invalid: StableError | None = None
    while True:
        try:
            if path.is_file() and not path.is_symlink():
                reply, size = read_bounded_json(config, relative)
                validate_reply(reply, request)
                total += size
                if total > config.max_total_bytes:
                    raise StableError("FILE_MODEL_TOTAL_BYTES_EXCEEDED", "reply byte budget exceeded", "/file_model/reply")
                return reply, total
        except StableError as exc:
            # A partially written JSON file may be observed before atomic
            # replacement.  Keep polling until the deadline; protocol identity
            # and size errors remain diagnosable if the file never becomes valid.
            if exc.code not in {"FILE_MODEL_REPLY_INVALID", "JSON_INVALID"}:
                last_invalid = exc
                if exc.code in {"FILE_MODEL_REPLY_MISMATCH", "FILE_MODEL_REPLY_TOO_LARGE", "FILE_MODEL_PATH_UNSAFE", "FILE_MODEL_TOTAL_BYTES_EXCEEDED"}:
                    raise
                raise
            last_invalid = exc
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if last_invalid is not None and last_invalid.code in {"FILE_MODEL_REPLY_MISMATCH", "FILE_MODEL_REPLY_INVALID"}:
                raise last_invalid
            raise StableError(
                "FILE_MODEL_TIMEOUT",
                f"no valid matching model reply within {config.timeout_seconds:g} seconds",
                "/file_model/reply",
                retryable=True,
                details={"request_id": request["request_id"]},
            )
        time.sleep(min(config.poll_interval_seconds, remaining))


def archive_pair(config: FileModelConfig, request: dict[str, Any]) -> None:
    """Move consumed request/reply files out of live directories (best effort)."""
    request_id = request["request_id"]
    pairs = [(f"requests/{request_id}.json", f"archive/requests/{request_id}.json"),
             (str(request["reply_to"]), f"archive/replies/{request_id}.json")]
    for source_rel, target_rel in pairs:
        try:
            source = config.safe_path(source_rel)
            target = config.safe_path(target_rel)
            config.ensure_plain_directory(Path(target_rel).parent.as_posix())
            # Re-check after mkdir: a pre-existing archive link must never be
            # followed or used as a rename destination.
            target = config.safe_path(target_rel)
            config.safe_path(Path(target_rel).parent.as_posix())
            if source.exists() and not source.is_symlink() and not target.exists():
                os.replace(source, target)
        except (OSError, StableError):
            # Archival is diagnostic housekeeping only; receipt folding is the
            # authoritative state transition and must not be rolled back.
            pass


def receipt_from_reply(request: dict[str, Any], reply: dict[str, Any]) -> dict[str, Any]:
    """Translate a validated file reply into the existing receipt envelope."""
    payload: dict[str, Any] = {
        "task_id": request["task_id"],
        "effect_id": request["effect_id"],
        "receipt_id": request["receipt_id"],
        "status": reply["status"],
        "producer": "file-model",
    }
    if "result" in reply:
        result = dict(reply["result"])
        responder = result.get("producer")
        result["producer"] = "file-model"
        result["model_called"] = True
        result["model_provider"] = "file"
        if responder and responder != "file-model":
            result["responder"] = responder
        payload["result"] = result
    if "error" in reply:
        payload["error"] = reply["error"]
    return payload
