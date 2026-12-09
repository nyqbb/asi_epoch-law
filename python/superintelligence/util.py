"""Small validation and JSON helpers shared by the standard-library modules."""
from __future__ import annotations

from typing import Any

from .contracts import StableError, integer


def require_object(value: Any, path: str = "/payload") -> dict[str, Any]:
    """Require a JSON object and return it unchanged."""
    if not isinstance(value, dict):
        raise StableError("OBJECT_INVALID", "expected a JSON object", path)
    return value


def require_array(value: Any, path: str = "/payload", *, nonempty: bool = False) -> list[Any]:
    """Require a JSON array, optionally rejecting an empty array."""
    if not isinstance(value, list):
        raise StableError("ARRAY_INVALID", "expected a JSON array", path)
    if nonempty and not value:
        raise StableError("ARRAY_EMPTY", "array must not be empty", path)
    return value


def require_string(value: Any, path: str = "/value", *, allow_empty: bool = True) -> str:
    """Require a Unicode string; Python strings are already decoded."""
    if not isinstance(value, str):
        raise StableError("STRING_INVALID", "expected a string", path)
    if not allow_empty and not value:
        raise StableError("STRING_EMPTY", "string must not be empty", path)
    return value


def optional_string(obj: dict[str, Any], key: str, path: str, default: str | None = None) -> str | None:
    """Read an optional string, treating JSON null as absent."""
    if key not in obj or obj[key] is None:
        return default
    return require_string(obj[key], f"{path}/{key}")


def positive_int(value: Any, path: str, default: int, *, maximum: int | None = None) -> int:
    """Read a positive bounded integer or return the supplied default."""
    if value is None:
        return default
    return integer(value, path=path, minimum=1, maximum=maximum)


def nonempty_string(value: Any, path: str) -> str:
    """Require a nonempty string."""
    return require_string(value, path, allow_empty=False)


SECRET_FIELD_NAMES = {
    "api_key", "apikey", "authorization", "proxy-authorization",
    "access_token", "refresh_token", "client_secret",
}


def reject_secret_fields(value: Any, path: str = "") -> None:
    """Reject credential object keys recursively, allowing host key refs."""
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = f"{path}/{key}"
            if str(key).lower() in SECRET_FIELD_NAMES:
                raise StableError("SECRET_FIELD_FORBIDDEN", "credentials must stay in host secret configuration", child_path)
            reject_secret_fields(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            reject_secret_fields(child, f"{path}/{index}")


def clone(value: Any) -> Any:
    """Copy JSON-compatible nested containers without copying scalar values."""
    if isinstance(value, dict):
        return {key: clone(child) for key, child in value.items()}
    if isinstance(value, list):
        return [clone(child) for child in value]
    return value


def get_path(value: Any, path: str | list[Any] | tuple[Any, ...]) -> Any:
    """Read a constrained slash path or a list of object keys/array indexes."""
    if isinstance(path, (list, tuple)):
        current = value
        for part in path:
            current = _part_get(current, part)
        return current
    if path in ("", "/"):
        return value
    if not isinstance(path, str) or not path.startswith("/"):
        raise StableError("TARGET_PATH_INVALID", "target path must start with '/'", "/target_path")
    current = value
    for raw in path[1:].split("/"):
        part: Any = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(current, list):
            if not part.isdigit():
                raise StableError("TARGET_PATH_INVALID", "array target segment must be an index", path)
            part = int(part)
        current = _part_get(current, part)
    return current


def _part_get(current: Any, part: Any) -> Any:
    """Read one object member or array element with stable target errors."""
    if isinstance(current, dict):
        if not isinstance(part, str) or part not in current:
            raise StableError("TARGET_NOT_FOUND", "target item does not exist", f"/{part}")
        return current[part]
    if isinstance(current, list):
        if isinstance(part, bool) or not isinstance(part, int) or part < 0 or part >= len(current):
            raise StableError("TARGET_NOT_FOUND", "target array index does not exist", f"/{part}")
        return current[part]
    raise StableError("TARGET_NOT_FOUND", "cannot descend into target scalar", f"/{part}")


def set_path(value: Any, path: str | list[Any] | tuple[Any, ...], new_value: Any) -> None:
    """Set an existing scalar item without adding list entries or broadcast axes."""
    parts = _path_parts(path)
    if not parts:
        raise StableError("TARGET_PATH_INVALID", "a single target item is required", "/target_path")
    current = value
    for index, part in enumerate(parts[:-1]):
        current = _part_get(current, part)
    last = parts[-1]
    if isinstance(current, dict):
        if not isinstance(last, str) or last not in current:
            raise StableError("TARGET_NOT_FOUND", "target object member does not exist", f"/{last}")
        current[last] = new_value
    elif isinstance(current, list):
        if isinstance(last, bool) or not isinstance(last, int) or last < 0 or last >= len(current):
            raise StableError("TARGET_NOT_FOUND", "target array index does not exist", f"/{last}")
        current[last] = new_value
    else:
        raise StableError("TARGET_NOT_FOUND", "target parent is not a container", f"/{last}")


def _path_parts(path: str | list[Any] | tuple[Any, ...]) -> list[Any]:
    """Normalize a JSON Pointer or an explicit sequence of path segments."""
    if isinstance(path, (list, tuple)):
        return list(path)
    if not isinstance(path, str) or not path.startswith("/") or path == "/":
        raise StableError("TARGET_PATH_INVALID", "target path must be a non-root JSON Pointer", "/target_path")
    if "*" in path or ".." in path:
        raise StableError("TARGET_AMBIGUOUS", "wildcards and multi-target paths are forbidden", "/target_path")
    parts: list[Any] = []
    for raw in path[1:].split("/"):
        decoded = raw.replace("~1", "/").replace("~0", "~")
        parts.append(int(decoded) if decoded.isdigit() else decoded)
    return parts


def path_string(path: str | list[Any] | tuple[Any, ...]) -> str:
    """Return a canonical JSON Pointer for result reporting."""
    if isinstance(path, str):
        return path
    output = ""
    for part in path:
        text = str(part).replace("~", "~0").replace("/", "~1")
        output += "/" + text
    return output


def json_hash(value: Any) -> str:
    """Return the canonical content hash used by idempotency and receipts."""
    from .contracts import content_hash

    return content_hash(value)


def int_or_string(value: int, *, safe_max: int = 2**53 - 1) -> int | str:
    """Keep ordinary integers as JSON numbers and large counts lossless as strings."""
    return value if -safe_max <= value <= safe_max else str(value)
