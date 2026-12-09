"""Shared JSON values, stable errors, text offsets and bounded numeric operations.

The module is deliberately free of clock, randomness, network and environment
access.  Those inputs must be injected by the caller or a persistence adapter.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import math
import re
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from typing import Any, Iterable

SCHEMA_VERSION = "1.0.0"
NUMERIC_V1 = "numeric-v1"
MAX_SAFE_INTEGER = 2**53 - 1
UINT64_MAX = 2**64 - 1

# Numeric-v1 is deliberately independent of the host binary float context.
# Arithmetic is exact unless the caller supplies a precision and explicit
# rounding mode.  Division never invents a binary approximation.
DECIMAL_PRECISION = 34
DECIMAL_ROUNDING = ROUND_HALF_EVEN
DECIMAL_MAX_DIGITS = 1000
DECIMAL_MAX_SCALE = 1000
DECIMAL_MAX_EXPONENT = 1000
FIXED_MAX_SCALE = 18
BINARY_MAX_BYTES = 16_777_216
REFERENCE_MAX_LENGTH = 4096
_BASE64_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"


def _is_decimal_text(value: Any) -> bool:
    """Validate canonical non-exponent decimal text without regex imports."""
    if not isinstance(value, str) or not value:
        return False
    text = value[1:] if value.startswith("-") else value
    if not text:
        return False
    if "." in text:
        integer, fraction = text.split(".", 1)
        if not fraction or not fraction.isascii() or not fraction.isdigit():
            return False
    else:
        integer = text
    if not integer or not integer.isascii() or not integer.isdigit():
        return False
    return integer == "0" or not integer.startswith("0")


def _is_reference_text(value: Any) -> bool:
    """Accept the bounded RFC3986 path character subset used by binary URIs."""
    if not isinstance(value, str) or not value:
        return False
    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._~:/-")
    return all(char in allowed for char in value)


def _valid_array_token(token: str) -> bool:
    """Return whether a JSON Pointer array token is a canonical index."""
    return re.fullmatch(r"0|[1-9][0-9]*", token) is not None


def _valid_pointer_tilde(raw: str) -> bool:
    """Return whether every tilde in a raw pointer token is escaped."""
    return re.search(r"~(?:[^01]|$)", raw) is None


class StableError(Exception):
    """A serializable, language-independent business error.

    Args:
        code: Stable uppercase error code.
        message: Human-readable explanation without secrets or stack traces.
        path: JSON Pointer identifying the offending field or record.
        retryable: Whether a bounded retry may succeed.
        missing: Structured missing-knowledge declarations.
        details: Deterministic additional facts; never credentials.
    """

    def __init__(
        self,
        code: str,
        message: str,
        path: str = "",
        retryable: bool = False,
        missing: list[dict[str, Any]] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Initialize a stable business error with serializable diagnostics."""
        super().__init__(message)
        self.code = code
        self.message = message
        self.path = path
        self.retryable = retryable
        self.missing = missing or []
        self.details = details or {}

    def as_dict(self) -> dict[str, Any]:
        """Return the cross-language error object without implementation traces."""
        return {
            "code": self.code,
            "message": self.message,
            "path": self.path,
            "retryable": self.retryable,
            "missing": self.missing,
            "details": self.details,
        }


def error_result(command_id: str, error: StableError) -> dict[str, Any]:
    """Build the common error envelope for a failed command."""
    return envelope("error", command_id, {"error": error.as_dict()})


def envelope(kind: str, record_id: str, payload: Any, extensions: dict[str, Any] | None = None) -> dict[str, Any]:
    """Wrap a payload in the versioned five-field system envelope.

    The payload is not interpreted here; individual result kinds retain their
    own schema so that memory can store each result in its original format.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": kind,
        "id": str(record_id),
        "payload": payload,
        "extensions": extensions or {},
    }


def canonical_json(value: Any) -> str:
    """Serialize deterministically with sorted keys and no insignificant space.

    ``Decimal`` is emitted as an exact JSON number token, never through binary
    float.  Numeric-v1 wrappers preserve declared scale separately.  Explicit
    legacy ``float`` inputs remain serializable for diagnostic ratios, but
    strict parsing produces Decimal and integer/decimal field validators reject
    float.  Bytes require the versioned binary wrapper.

    Raises:
        StableError: ``JSON_NON_FINITE`` for NaN/infinity and
            ``JSON_SERIALIZATION_FAILED`` for values outside the JSON data model.
    """
    try:
        return _canonical_encode(value, path="")
    except StableError:
        raise
    except (ValueError, TypeError, InvalidOperation) as exc:
        code = "JSON_NON_FINITE" if isinstance(exc, ValueError) else "JSON_SERIALIZATION_FAILED"
        raise StableError(code, "value is not canonical JSON", "/") from None


def _canonical_encode(value: Any, *, path: str) -> str:
    """Encode one JSON value while retaining exact Decimal number tokens."""
    if value is None:
        return "null"
    if value is True:
        return "true"
    if value is False:
        return "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise StableError("JSON_NON_FINITE", "Decimal NaN/infinity is not valid JSON", path or "/")
        return _decimal_canonical_text(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise StableError("JSON_NON_FINITE", "NaN and infinity are not valid JSON numbers", path or "/")
        return json.dumps(value, allow_nan=False, separators=(",", ":"))
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (bytes, bytearray)):
        raise StableError("JSON_VALUE_INVALID", "bytes require binary-v1 JSON representation", path or "/")
    if isinstance(value, dict):
        members = []
        for key in sorted(value):
            if not isinstance(key, str):
                raise StableError("OBJECT_KEY_INVALID", "JSON object member names must be strings", path)
            child_path = f"{path}/{escape_pointer(key)}"
            members.append(json.dumps(key, ensure_ascii=False) + ":" + _canonical_encode(value[key], path=child_path))
        return "{" + ",".join(members) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_canonical_encode(child, path=f"{path}/{index}") for index, child in enumerate(value)) + "]"
    raise StableError("JSON_SERIALIZATION_FAILED", "value is not supported JSON data", path or "/")


def content_hash(value: Any) -> str:
    """Return the SHA-256 of canonical JSON text or raw bytes."""
    if isinstance(value, bytes):
        raw = value
    else:
        raw = canonical_json(value).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def parse_json(text: str, *, max_depth: int = 128, max_bytes: int = 16_777_216) -> Any:
    """Parse strict JSON while rejecting duplicate object keys and deep nesting.

    Args:
        text: JSON source text.
        max_depth: Maximum permitted container nesting depth.
        max_bytes: Maximum UTF-8 source size in bytes.

    Returns:
        The parsed JSON value.  Integers remain Python arbitrary-precision
        values; callers apply the relevant field width policy.  This legacy
        storage parser keeps host float compatibility for non-keyword fields;
        public strict parsing uses ``validation.parse_json_strict``/Decimal.
    """
    if len(text.encode("utf-8")) > max_bytes:
        raise StableError("JSON_SIZE_LIMIT", "JSON input exceeds the configured size limit", "/")
    depth = 0

    def check_depth(value: Any) -> None:
        """Check nested container depth without recursive JSON evaluation."""
        nonlocal depth
        if isinstance(value, dict):
            depth += 1
            if depth > max_depth:
                raise StableError("JSON_DEPTH_LIMIT", "JSON nesting exceeds the configured depth", "/")
            for child in value.values():
                check_depth(child)
            depth -= 1
        elif isinstance(value, list):
            depth += 1
            if depth > max_depth:
                raise StableError("JSON_DEPTH_LIMIT", "JSON nesting exceeds the configured depth", "/")
            for child in value:
                check_depth(child)
            depth -= 1

    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        """Reject duplicate member names in one JSON object."""
        obj: dict[str, Any] = {}
        for key, value in pairs:
            if key in obj:
                raise StableError("JSON_DUPLICATE_KEY", "duplicate JSON object key", "/" + escape_pointer(key))
            obj[key] = value
        return obj

    try:
        value = json.loads(text, object_pairs_hook=no_duplicates, parse_constant=_reject_constant)
    except StableError:
        raise
    except (json.JSONDecodeError, ValueError):
        raise StableError("JSON_INVALID", "input is not valid JSON", "/") from None
    check_depth(value)
    return value


def _reject_constant(value: str) -> None:
    """Reject NaN and infinity instead of accepting Python's nonstandard JSON."""
    raise StableError("JSON_NON_FINITE", "NaN and infinity are not valid JSON numbers", "/")


def escape_pointer(token: str) -> str:
    """Escape one JSON Pointer reference token according to RFC 6901."""
    return token.replace("~", "~0").replace("/", "~1")


def pointer_get(value: Any, path: str, default: Any = None) -> Any:
    """Read a JSON Pointer, returning ``default`` for a missing path.

    A present JSON ``null`` and a missing path both return ``None``; callers
    that must distinguish them should use :func:`pointer_resolve`.
    """
    try:
        return pointer_resolve(value, path)
    except StableError:
        return default


def pointer_resolve(value: Any, path: str) -> Any:
    """Resolve an RFC 6901 JSON Pointer against arrays and objects.

    Raises:
        StableError: ``POINTER_NOT_FOUND`` or ``POINTER_TYPE_ERROR`` with the
            failing prefix as its JSON Pointer path.
    """
    if path in ("", "/"):
        return value
    if not path.startswith("/"):
        raise StableError("POINTER_INVALID", "JSON Pointer must start with '/'", path)
    current = value
    traversed = ""
    for raw in path[1:].split("/"):
        token = raw.replace("~1", "/").replace("~0", "~")
        traversed += "/" + escape_pointer(token)
        if isinstance(current, dict):
            if token not in current:
                raise StableError("POINTER_NOT_FOUND", "JSON Pointer target does not exist", traversed)
            current = current[token]
        elif isinstance(current, list):
            if not token.isdigit() or int(token) >= len(current):
                raise StableError("POINTER_NOT_FOUND", "array index does not exist", traversed)
            current = current[int(token)]
        else:
            raise StableError("POINTER_TYPE_ERROR", "cannot descend into a scalar", traversed)
    return current


def require_fields(obj: Any, fields: Iterable[str], *, path: str = "", kind: str = "OBJECT_INVALID") -> None:
    """Require an object and a set of non-missing member names."""
    if not isinstance(obj, dict):
        raise StableError(kind, "expected a JSON object", path or "/")
    for field in fields:
        if field not in obj:
            raise StableError("FIELD_REQUIRED", f"missing required field: {field}", f"{path}/{escape_pointer(field)}")


def reject_unknown_fields(obj: dict[str, Any], allowed: set[str], *, path: str = "") -> None:
    """Reject undeclared fields unless the schema explicitly permits extensions."""
    for key in sorted(set(obj) - allowed):
        raise StableError("FIELD_UNKNOWN", f"unknown field: {key}", f"{path}/{escape_pointer(key)}")


def integer(
    value: Any,
    *,
    name: str = "value",
    path: str = "",
    minimum: int | None = None,
    maximum: int | None = None,
    decimal_strings: bool = True,
) -> int:
    """Convert a bounded JSON integer or decimal string without float rounding.

    ``bool`` is rejected even though it is an ``int`` subclass in Python.
    Values outside the configured range produce ``NUMBER_OUT_OF_RANGE``.
    """
    original = value
    if isinstance(value, bool) or value is None:
        raise StableError("NUMBER_INVALID", f"{name} must be an integer", path or f"/{name}")
    if isinstance(value, int):
        result = value
    elif decimal_strings and isinstance(value, str):
        try:
            result = int(value, 10)
        except ValueError:
            raise StableError("NUMBER_INVALID", f"{name} is not a decimal integer", path or f"/{name}") from None
    else:
        raise StableError("NUMBER_INVALID", f"{name} must be an integer or decimal string", path or f"/{name}")
    if minimum is not None and result < minimum:
        raise StableError("NUMBER_OUT_OF_RANGE", f"{name} is below the minimum", path or f"/{name}", details={"value": str(result), "minimum": str(minimum)})
    if maximum is not None and result > maximum:
        raise StableError("NUMBER_OUT_OF_RANGE", f"{name} exceeds the maximum", path or f"/{name}", details={"value": str(result), "maximum": str(maximum)})
    if isinstance(original, float) and not math.isfinite(original):
        raise StableError("JSON_NON_FINITE", f"{name} is not finite", path or f"/{name}")
    return result


def checked_add(current: Any, increment: Any, *, maximum: int = UINT64_MAX, policy: str = "error", path: str = "/frequency") -> tuple[int, list[dict[str, Any]]]:
    """Add nonnegative integers with pre-overflow checks.

    Args:
        current: Existing count; may be a decimal string for large values.
        increment: Nonnegative amount to add.
        maximum: Inclusive representable maximum.
        policy: ``error`` rejects overflow; ``saturate`` returns the maximum and
            a deterministic warning.
        path: JSON Pointer used in errors and warnings.

    Returns:
        ``(value, warnings)`` where value is exact and never wraps.
    """
    if policy not in ("error", "saturate"):
        raise StableError("POLICY_INVALID", "overflow policy must be error or saturate", "/policy")
    left = integer(current, name="current", path=path, minimum=0, maximum=maximum)
    right = integer(increment, name="increment", path=path, minimum=0, maximum=maximum)
    if right > maximum - left:
        details = {"current": str(left), "increment": str(right), "max": str(maximum), "policy": policy}
        if policy == "saturate":
            return maximum, [{"code": "FREQUENCY_SATURATED", "path": path, "details": details}]
        raise StableError("FREQUENCY_ADD_OVERFLOW", "frequency addition exceeds the allowed maximum", path, details=details)
    return left + right, []


def checked_mul(value: Any, multiplier: Any, *, maximum: int = MAX_SAFE_INTEGER, policy: str = "error", path: str = "/rank_frequency") -> tuple[int, list[dict[str, Any]]]:
    """Multiply two nonnegative integers with an explicit upper bound."""
    left = integer(value, name="value", path=path, minimum=0, maximum=maximum)
    right = integer(multiplier, name="multiplier", path=path, minimum=0)
    if left != 0 and right > maximum // left:
        details = {"value": str(left), "multiplier": str(right), "max": str(maximum), "policy": policy}
        if policy == "saturate":
            return maximum, [{"code": "FREQUENCY_RANK_SATURATED", "path": path, "details": details}]
        raise StableError("FREQUENCY_RANK_OVERFLOW", "frequency multiplication exceeds the allowed maximum", path, details=details)
    return left * right, []


def decimal_value(value: Any, *, path: str = "/value") -> Decimal:
    """Parse a finite decimal without binary floating-point conversion.

    Accepted inputs are Decimal, an integer, a strict decimal string, or a
    decimal-v1/fixed-v1 wrapper.  Python floats are rejected: ``str(float)``
    would silently choose a shortest-rounding representation that was not in
    the original JSON token.  Use :func:`parse_json_strict` to preserve token
    text, or ``Decimal(str(value))`` explicitly at a host boundary.
    """
    if isinstance(value, bool) or value is None or isinstance(value, float):
        raise StableError("DECIMAL_INVALID", "expected an exact decimal value, not bool/null/float", path)
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, str):
        if not _is_decimal_text(value):
            raise StableError("DECIMAL_INVALID", "decimal strings use optional minus, integer part and optional fraction; exponent is not canonical", path)
        try:
            result = Decimal(value)
        except InvalidOperation:
            raise StableError("DECIMAL_INVALID", "value is not a decimal number", path) from None
    elif isinstance(value, dict) and value.get("$type") in {"decimal-v1", "fixed-v1"}:
        return numeric_from_json(value, path=path)
    else:
        raise StableError("DECIMAL_INVALID", "expected Decimal, integer, decimal string or numeric-v1 wrapper", path)
    if not result.is_finite():
        raise StableError("DECIMAL_INVALID", "decimal value must be finite", path)
    _check_decimal_bounds(result, path=path)
    return result


def _check_decimal_bounds(value: Decimal, *, path: str) -> None:
    """Bound coefficient digits and fractional scale independently of context."""
    sign, digits, exponent = value.as_tuple()
    del sign
    if len(digits) > DECIMAL_MAX_DIGITS:
        raise StableError("NUMBER_OUT_OF_RANGE", "decimal coefficient exceeds the numeric-v1 digit limit", path, details={"max_digits": DECIMAL_MAX_DIGITS})
    if not isinstance(exponent, int) or exponent > DECIMAL_MAX_EXPONENT:
        raise StableError("NUMBER_OUT_OF_RANGE", "decimal exponent exceeds the numeric-v1 limit", path, details={"max_exponent": DECIMAL_MAX_EXPONENT})
    scale = max(0, -exponent)
    if scale > DECIMAL_MAX_SCALE:
        raise StableError("NUMBER_OUT_OF_RANGE", "decimal fractional scale exceeds the numeric-v1 limit", path, details={"max_scale": DECIMAL_MAX_SCALE})


def _decimal_canonical_text(value: Decimal) -> str:
    """Return non-exponent canonical decimal text, preserving negative zero."""
    if not value.is_finite():
        raise StableError("DECIMAL_INVALID", "decimal value must be finite", "/value")
    sign, digits, exponent = value.as_tuple()
    if not isinstance(exponent, int):
        raise StableError("DECIMAL_INVALID", "special Decimal values are not allowed", "/value")
    raw = "".join(str(digit) for digit in digits) or "0"
    if exponent >= 0:
        text = raw + ("0" * exponent)
    elif -exponent >= len(raw):
        text = "0." + ("0" * (-exponent - len(raw))) + raw
    else:
        split = len(raw) + exponent
        text = raw[:split] + "." + raw[split:]
    if sign:
        text = "-" + text
    # Remove leading integer zeroes while retaining one before the decimal.
    if "." in text:
        integer, fraction = text.split(".", 1)
        negative = integer.startswith("-")
        integer = integer.lstrip("-").lstrip("0") or "0"
        text = ("-" if negative else "") + integer + "." + fraction
    else:
        negative = text.startswith("-")
        digits_only = text.lstrip("-").lstrip("0") or "0"
        text = ("-" if negative else "") + digits_only
    return text


def decimal_to_json(value: Any, *, kind: str = "decimal-v1") -> dict[str, Any]:
    """Encode an exact decimal/fixed value as a versioned JSON object.

    ``decimal-v1`` preserves the supplied fractional scale.  ``fixed-v1``
    additionally requires ``scale`` and validates that the value has exactly
    that many fractional digits; encoding does not round silently.
    """
    if kind not in {"decimal-v1", "fixed-v1"}:
        raise StableError("JSON_VALUE_INVALID", "numeric kind must be decimal-v1 or fixed-v1", "/$type")
    decimal = decimal_value(value)
    text = _decimal_canonical_text(decimal)
    if kind == "decimal-v1":
        return {"$type": kind, "$version": NUMERIC_V1, "value": text}
    exponent = decimal.as_tuple().exponent
    scale = max(0, -exponent) if isinstance(exponent, int) else 0
    if scale > FIXED_MAX_SCALE:
        raise StableError("NUMBER_OUT_OF_RANGE", "fixed-v1 supports at most 18 fractional digits", "/value")
    return {"$type": kind, "$version": NUMERIC_V1, "value": text, "scale": scale}


def fixed_to_json(value: Any, scale: int, *, rounding: str | None = None, path: str = "/value") -> dict[str, Any]:
    """Encode a fixed-scale value, optionally rounding explicitly.

    Without ``rounding``, a value with more than ``scale`` fractional digits is
    rejected (``DECIMAL_INVALID``).  With ``rounding='half_even'`` the
    requested decimal context is used; callers must opt in at every boundary.
    """
    if isinstance(scale, bool) or not isinstance(scale, int) or not 0 <= scale <= FIXED_MAX_SCALE:
        raise StableError("NUMBER_INVALID", "fixed scale must be an integer from 0 to 18", "/scale")
    decimal = decimal_value(value, path=path)
    exponent = decimal.as_tuple().exponent
    current_scale = max(0, -exponent) if isinstance(exponent, int) else 0
    if current_scale > scale:
        if rounding is None:
            raise StableError("DECIMAL_INVALID", "fixed value has more fractional digits than declared scale; explicit rounding is required", path, details={"reason": "scale_rounding_required", "actual_scale": current_scale, "expected_scale": scale})
        rounded = decimal_round(decimal, precision=DECIMAL_PRECISION, rounding=rounding, quantum=Decimal(1).scaleb(-scale), path=path)
        decimal = rounded
    text = _decimal_canonical_text(decimal)
    if scale == 0 and "." in text:
        text = text.split(".", 1)[0]
    elif scale > 0:
        if "." not in text:
            text += "." + ("0" * scale)
        else:
            integer, fraction = text.split(".", 1)
            text = integer + "." + fraction.ljust(scale, "0")[:scale]
    return {"$type": "fixed-v1", "$version": NUMERIC_V1, "value": text, "scale": scale}


def numeric_from_json(value: Any, *, path: str = "/value") -> Any:
    """Validate and decode a numeric-v1/binary-v1 object.

    Returns ``Decimal`` for decimal/fixed and ``bytes`` for base64 binary;
    references remain a validated string dictionary.  Unknown versions/kinds
    and extra/missing fields fail closed with stable errors.
    """
    if not isinstance(value, dict):
        raise StableError("JSON_VALUE_INVALID", "expected a versioned value object", path)
    kind = value.get("$type")
    version = value.get("$version")
    if version != NUMERIC_V1:
        raise StableError("SCHEMA_VERSION_UNSUPPORTED", "unsupported numeric representation version", f"{path}/$version", details={"supported": NUMERIC_V1})
    if kind not in {"decimal-v1", "fixed-v1", "binary-v1"}:
        raise StableError("JSON_VALUE_INVALID", "unsupported numeric/binary representation type", f"{path}/$type")
    if kind in {"decimal-v1", "fixed-v1"}:
        allowed = {"$type", "$version", "value"} | ({"scale"} if kind == "fixed-v1" else set())
        extra = sorted(set(value) - allowed)
        missing = sorted(allowed - set(value))
        if extra or missing:
            raise StableError("JSON_VALUE_INVALID", "decimal wrapper has missing or unknown members", path, details={"extra": extra, "missing": missing})
        if not _is_decimal_text(value["value"]):
            raise StableError("DECIMAL_INVALID", "decimal value must be canonical non-exponent text", f"{path}/value")
        result = Decimal(value["value"])
        _check_decimal_bounds(result, path=f"{path}/value")
        if kind == "fixed-v1":
            scale = value.get("scale")
            if isinstance(scale, bool) or not isinstance(scale, int) or not 0 <= scale <= FIXED_MAX_SCALE:
                raise StableError("NUMBER_INVALID", "fixed scale must be an integer from 0 to 18", f"{path}/scale")
            exponent = result.as_tuple().exponent
            actual_scale = max(0, -exponent) if isinstance(exponent, int) else 0
            if actual_scale != scale:
                raise StableError("DECIMAL_INVALID", "fixed text scale does not match declared scale", path, details={"actual_scale": actual_scale, "expected_scale": scale})
        return result
    allowed = {"$type", "$version", "media_type"}
    if "data" in value:
        allowed.add("data")
    elif "uri" in value:
        allowed.update({"uri", "sha256", "length"})
    else:
        raise StableError("JSON_VALUE_INVALID", "binary-v1 requires exactly one of data or uri", path)
    extra = sorted(set(value) - allowed)
    if extra or ("data" in value and "uri" in value):
        raise StableError("JSON_VALUE_INVALID", "binary wrapper has unknown or mutually exclusive members", path, details={"extra": extra})
    media_type = value.get("media_type", "application/octet-stream")
    if not isinstance(media_type, str) or not 1 <= len(media_type) <= 127:
        raise StableError("STRING_INVALID", "media_type must be a nonempty string of at most 127 characters", f"{path}/media_type")
    if "data" in value:
        encoded = value["data"]
        if not isinstance(encoded, str):
            raise StableError("JSON_VALUE_INVALID", "data must be a canonical base64 string", f"{path}/data")
        if len(encoded) > ((BINARY_MAX_BYTES + 2) // 3) * 4:
            raise StableError("JSON_SIZE_LIMIT", "base64 text exceeds the numeric-v1 decoded-size bound", f"{path}/data")
        try:
            raw = base64.b64decode(encoded.encode("ascii"), validate=True)
        except (UnicodeEncodeError, binascii.Error, ValueError):
            raise StableError("JSON_VALUE_INVALID", "data must be valid canonical base64", f"{path}/data") from None
        if base64.b64encode(raw).decode("ascii") != encoded:
            raise StableError("JSON_VALUE_INVALID", "base64 must use canonical padding and alphabet", f"{path}/data")
        if len(raw) > BINARY_MAX_BYTES:
            raise StableError("JSON_SIZE_LIMIT", "decoded binary exceeds the numeric-v1 limit", path, details={"max_bytes": BINARY_MAX_BYTES})
        return raw
    missing_reference_fields = sorted({"uri", "sha256", "length"} - set(value))
    if missing_reference_fields:
        raise StableError("JSON_VALUE_INVALID", "binary-v1 reference requires uri, sha256 and length", path, details={"missing": missing_reference_fields})
    uri = value["uri"]
    if not isinstance(uri, str) or not 1 <= len(uri) <= REFERENCE_MAX_LENGTH or not _is_reference_text(uri):
        raise StableError("DICTIONARY_REF_INVALID", "uri must be a bounded opaque reference containing only RFC3986 path characters", f"{path}/uri")
    digest = value.get("sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise StableError("DICTIONARY_REF_INVALID", "reference requires lowercase sha256 hex", f"{path}/sha256")
    length = value.get("length")
    if isinstance(length, bool) or not isinstance(length, int) or not 0 <= length <= BINARY_MAX_BYTES:
        raise StableError("JSON_SIZE_LIMIT", "reference length must be an integer in [0, 16777216]", f"{path}/length")
    return {"uri": uri, "sha256": digest, "length": length, "media_type": media_type}


def binary_to_json(data: bytes | bytearray, *, media_type: str = "application/octet-stream") -> dict[str, Any]:
    """Encode bytes as canonical padded base64 binary-v1."""
    if not isinstance(data, (bytes, bytearray)):
        raise StableError("JSON_VALUE_INVALID", "data must be bytes", "/data")
    if len(data) > BINARY_MAX_BYTES:
        raise StableError("JSON_SIZE_LIMIT", "binary value exceeds the numeric-v1 limit", "/data", details={"max_bytes": BINARY_MAX_BYTES})
    if not isinstance(media_type, str) or not 1 <= len(media_type) <= 127:
        raise StableError("STRING_INVALID", "media_type must be a nonempty string of at most 127 characters", "/media_type")
    return {
        "$type": "binary-v1", "$version": NUMERIC_V1, "media_type": media_type,
        "data": base64.b64encode(bytes(data)).decode("ascii"),
    }


def binary_reference_to_json(uri: str, *, sha256: str, length: int, media_type: str = "application/octet-stream") -> dict[str, Any]:
    """Encode an out-of-line binary reference; fetching is a host adapter duty."""
    result = {"$type": "binary-v1", "$version": NUMERIC_V1, "media_type": media_type, "uri": uri, "sha256": sha256, "length": length}
    numeric_from_json(result)
    return result


def decimal_divide(
    dividend: Any,
    divisor: Any,
    *,
    precision: int = DECIMAL_PRECISION,
    rounding: str = "half_even",
    path: str = "/divisor",
) -> Decimal:
    """Divide exact decimals with an explicit context and stable zero error.

    Non-terminating quotients are rounded only under the caller-visible
    precision policy (default 34 significant digits, half-even).  Division by
    zero always raises ``NUMBER_INVALID`` before applying context.
    """
    left = decimal_value(dividend, path="/dividend")
    right = decimal_value(divisor, path=path)
    if right.is_zero():
        raise StableError("NUMBER_INVALID", "division by zero is undefined", path, details={"reason": "division_by_zero", "dividend": _decimal_canonical_text(left), "divisor": "0"})
    mode = _rounding_mode(rounding, path=path)
    if isinstance(precision, bool) or not isinstance(precision, int) or not 1 <= precision <= DECIMAL_MAX_DIGITS:
        raise StableError("VALIDATION_LIMIT_INVALID", "precision must be an integer from 1 to 1000", "/precision")
    try:
        with localcontext() as context:
            context.prec = precision
            context.rounding = mode
            result = left / right
    except (InvalidOperation, OverflowError):
        raise StableError("NUMBER_OUT_OF_RANGE", "decimal division overflowed the supported context", path) from None
    _check_decimal_bounds(result, path="/quotient")
    return result


def decimal_round(
    value: Any,
    *,
    precision: int = DECIMAL_PRECISION,
    rounding: str = "half_even",
    quantum: Decimal | None = None,
    path: str = "/value",
) -> Decimal:
    """Round an exact decimal only when a caller explicitly requests it."""
    decimal = decimal_value(value, path=path)
    mode = _rounding_mode(rounding, path=path)
    if isinstance(precision, bool) or not isinstance(precision, int) or not 1 <= precision <= DECIMAL_MAX_DIGITS:
        raise StableError("VALIDATION_LIMIT_INVALID", "precision must be an integer from 1 to 1000", "/precision")
    try:
        with localcontext() as context:
            context.prec = precision
            context.rounding = mode
            result = decimal.quantize(quantum, rounding=mode) if quantum is not None else +decimal
    except (InvalidOperation, OverflowError):
        raise StableError("NUMBER_OUT_OF_RANGE", "decimal rounding cannot represent the result at the requested precision", path) from None
    _check_decimal_bounds(result, path=path)
    return result


def _rounding_mode(rounding: str, *, path: str) -> str:
    """Map language-neutral rounding names to Decimal constants."""
    modes = {"half_even": ROUND_HALF_EVEN}
    try:
        from decimal import ROUND_DOWN, ROUND_HALF_UP, ROUND_UP
        modes.update({"half_up": ROUND_HALF_UP, "down": ROUND_DOWN, "up": ROUND_UP})
    except ImportError:  # pragma: no cover - standard Python always provides these
        pass
    if rounding not in modes:
        raise StableError("POLICY_INVALID", "rounding must be half_even, half_up, down or up", path, details={"rounding": str(rounding)})
    return modes[rounding]


def decode_numeric_tree(value: Any, *, path: str = "", max_depth: int = 128, max_nodes: int = 100_000) -> Any:
    """Validate every numeric-v1/binary-v1 wrapper in a JSON tree iteratively.

    Ordinary objects remain ordinary.  A wrapper is identified only by a
    ``$type`` string ending in ``-v1``; malformed wrappers are rejected instead
    of being treated as extension-bearing plain objects.
    """
    count = 0
    stack: list[tuple[Any, str, int]] = [(value, path, 0)]
    while stack:
        current, current_path, depth = stack.pop()
        count += 1
        if count > max_nodes:
            raise StableError("LIMIT_EXCEEDED", "numeric tree node count exceeds the configured maximum", current_path)
        if depth > max_depth:
            raise StableError("JSON_DEPTH_LIMIT", "numeric tree exceeds the configured depth", current_path)
        if isinstance(current, dict):
            if isinstance(current.get("$type"), str) and current["$type"] in {"decimal-v1", "fixed-v1", "binary-v1"}:
                numeric_from_json(current, path=current_path)
                continue
            for key in sorted(current, reverse=True):
                stack.append((current[key], f"{current_path}/{escape_pointer(str(key))}", depth + 1))
        elif isinstance(current, list):
            for index in range(len(current) - 1, -1, -1):
                stack.append((current[index], f"{current_path}/{index}", depth + 1))
    return value


def codepoint_offsets(text: str) -> list[int]:
    """Return UTF-8 byte offsets at every Unicode code-point boundary.

    The final entry is the byte length.  ``start/end`` in segmentation are
    code-point indices, while ``utf8_start/utf8_end`` index this table.
    """
    offsets = [0]
    total = 0
    for char in text:
        total += len(char.encode("utf-8"))
        offsets.append(total)
    return offsets


def ensure_span(text: str, start: Any, end: Any, *, path: str = "/span") -> tuple[int, int]:
    """Validate a half-open code-point span and return normalized integers."""
    length = len(text)
    left = integer(start, name="start", path=f"{path}/start", minimum=0, maximum=length)
    right = integer(end, name="end", path=f"{path}/end", minimum=0, maximum=length)
    if right < left:
        raise StableError("SPAN_INVALID", "end must be greater than or equal to start", path)
    return left, right


DEFAULT_TREE_MAX_DEPTH = 128
DEFAULT_TREE_MAX_NODES = 100_000
DEFAULT_TREE_MAX_BYTES = 16_777_216


def _tree_child_path(path: str, token: str | int) -> str:
    """Append a token without doubling a root-slash prefix."""
    escaped = escape_pointer(str(token))
    if path in {"", "/"}:
        return "/" + escaped
    return path.rstrip("/") + "/" + escaped


def _check_tree_limits(
    root: Any,
    *,
    path: str = "",
    max_depth: int = DEFAULT_TREE_MAX_DEPTH,
    max_nodes: int = DEFAULT_TREE_MAX_NODES,
    max_bytes: int | None = DEFAULT_TREE_MAX_BYTES,
) -> dict[str, int]:
    """Iteratively validate JSON shape/cycles and charge every node.

    The depth bound applies to every path edge, including a newly inserted
    subtree.  Byte size is the canonical UTF-8 encoding of the whole supplied
    tree; callers additionally check replacement/result trees.
    """
    for name, value, minimum in (("max_depth", max_depth, 0), ("max_nodes", max_nodes, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise StableError("VALIDATION_LIMIT_INVALID", f"{name} is outside its configured range", f"/options/{name}")
    if max_bytes is not None and (isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0):
        raise StableError("VALIDATION_LIMIT_INVALID", "max_bytes must be a nonnegative integer or None", "/options/max_bytes")
    nodes = 0
    maximum_seen_depth = 0
    active: set[int] = set()
    stack: list[tuple[Any, str, int, bool]] = [(root, path or "", 0, False)]
    while stack:
        current, current_path, depth, leaving = stack.pop()
        if leaving:
            active.discard(id(current))
            continue
        nodes += 1
        if nodes > max_nodes:
            raise StableError("LIMIT_EXCEEDED", "JSON tree node count exceeds the configured maximum", current_path or "/", details={"max_nodes": max_nodes})
        maximum_seen_depth = max(maximum_seen_depth, depth)
        if depth > max_depth:
            raise StableError("JSON_DEPTH_LIMIT", "JSON tree nesting exceeds the configured maximum", current_path or "/", details={"max_depth": max_depth})
        if current is None or isinstance(current, (str, bool, int)):
            continue
        if isinstance(current, Decimal):
            if not current.is_finite():
                raise StableError("JSON_NON_FINITE", "Decimal values must be finite", current_path or "/")
            continue
        if isinstance(current, float):
            if not math.isfinite(current):
                raise StableError("JSON_NON_FINITE", "float values must be finite", current_path or "/")
            continue
        if isinstance(current, (dict, list, tuple)):
            identity = id(current)
            if identity in active:
                raise StableError("JSON_VALUE_INVALID", "JSON tree must not contain a cycle", current_path or "/")
            active.add(identity)
            stack.append((current, current_path, depth, True))
            if isinstance(current, dict):
                for key in current:
                    if not isinstance(key, str):
                        raise StableError("OBJECT_KEY_INVALID", "JSON object member names must be strings", current_path or "/")
                for key in sorted(current, reverse=True):
                    stack.append((current[key], _tree_child_path(current_path, key), depth + 1, False))
            else:
                for index in range(len(current) - 1, -1, -1):
                    stack.append((current[index], _tree_child_path(current_path, index), depth + 1, False))
            continue
        raise StableError("JSON_VALUE_INVALID", "value is not supported JSON data", current_path or "/")
    encoded = canonical_json(root).encode("utf-8")
    if max_bytes is not None and len(encoded) > max_bytes:
        raise StableError("JSON_SIZE_LIMIT", "JSON tree exceeds the configured canonical UTF-8 byte limit", path or "/", details={"actual_bytes": len(encoded), "max_bytes": max_bytes})
    return {"nodes": nodes, "depth": maximum_seen_depth, "bytes": len(encoded)}


def _clone_tree(root: Any) -> Any:
    """Clone an already depth-validated JSON tree without sharing containers."""
    if isinstance(root, dict):
        return {key: _clone_tree(root[key]) for key in sorted(root)}
    if isinstance(root, (list, tuple)):
        return [_clone_tree(child) for child in root]
    return root




def merge_json(
    base: Any,
    patch: Any,
    *,
    path: str = "",
    max_depth: int = DEFAULT_TREE_MAX_DEPTH,
    max_nodes: int = DEFAULT_TREE_MAX_NODES,
    max_bytes: int | None = DEFAULT_TREE_MAX_BYTES,
) -> Any:
    """Recursively merge JSON objects without mutating either input.

    ``None`` patch values are ordinary JSON values and replace the base value;
    arrays/scalars replace wholesale.  Both inputs, every newly inserted
    subtree and the merged result are charged against depth/node/byte limits.
    """
    _check_tree_limits(base, path=path, max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)
    _check_tree_limits(patch, path=path, max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)

    def walk(left: Any, right: Any, depth: int, child_path: str) -> Any:
        if depth > max_depth:
            raise StableError("JSON_DEPTH_LIMIT", "JSON merge nesting exceeds the configured maximum", child_path or "/", details={"max_depth": max_depth})
        if isinstance(left, dict) and isinstance(right, dict):
            result = _clone_tree(left)
            for key in sorted(right):
                target_path = _tree_child_path(child_path, key)
                if key in result:
                    result[key] = walk(result[key], right[key], depth + 1, target_path)
                else:
                    # This is the previously bypassed branch: validate the
                    # complete new subtree before cloning it into the result.
                    if depth + 1 > max_depth:
                        raise StableError("JSON_DEPTH_LIMIT", "JSON merge nesting exceeds the configured maximum", target_path, details={"max_depth": max_depth})
                    _check_tree_limits(right[key], path=target_path, max_depth=max_depth - depth - 1, max_nodes=max_nodes, max_bytes=max_bytes)
                    result[key] = _clone_tree(right[key])
            return result
        return _clone_tree(right)

    result = walk(base, patch, 0, path)
    _check_tree_limits(result, path=path, max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)
    return result


def merge_trees(base: Any, patch: Any, **options: Any) -> Any:
    """Alias for the bounded immutable JSON merge."""
    return merge_json(base, patch, **options)


merge_tree = merge_json
json_merge = merge_json


def diff_json(
    expected: Any,
    actual: Any,
    *,
    max_depth: int = DEFAULT_TREE_MAX_DEPTH,
    max_nodes: int = DEFAULT_TREE_MAX_NODES,
    max_bytes: int | None = DEFAULT_TREE_MAX_BYTES,
) -> list[dict[str, Any]]:
    """Return deterministic JSON differences with pointer paths.

    Both complete trees are bounded before the difference cap is applied, so
    an untouched large/deep inserted subtree cannot bypass traversal limits.
    """
    _check_tree_limits(expected, max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)
    _check_tree_limits(actual, max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)
    differences: list[dict[str, Any]] = []

    def kind(value: Any) -> str:
        """Return JSON kind without treating bool as int."""
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, dict):
            return "object"
        if isinstance(value, list):
            return "array"
        if isinstance(value, str):
            return "string"
        return "number"

    def walk(left: Any, right: Any, path: str) -> None:
        """Collect bounded recursive differences at JSON Pointer paths."""
        if len(differences) >= 20:
            return
        left_kind, right_kind = kind(left), kind(right)
        if left_kind != right_kind:
            differences.append({"path": path, "expected": left, "actual": right, "kind": "type", "expected_type": left_kind, "actual_type": right_kind})
        elif isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                child = _tree_child_path(path, key)
                if key not in left:
                    differences.append({"path": child, "kind": "unexpected", "actual": right[key]})
                elif key not in right:
                    differences.append({"path": child, "kind": "missing", "expected": left[key]})
                else:
                    walk(left[key], right[key], child)
        elif isinstance(left, list) and isinstance(right, list):
            if len(left) != len(right):
                differences.append({"path": path, "kind": "length", "expected": len(left), "actual": len(right)})
            for index, (a, b) in enumerate(zip(left, right)):
                walk(a, b, f"{path}/{index}")
        elif left != right:
            differences.append({"path": path, "expected": left, "actual": right, "kind": "value"})

    walk(expected, actual, "")
    return differences


def diff_trees(expected: Any, actual: Any, **options: Any) -> list[dict[str, Any]]:
    """Alias for deterministic bounded JSON diff."""
    return diff_json(expected, actual, **options)


json_diff = diff_json




# Existing public names and noun-first compatibility aliases.
merge_objects = merge_json
merge_trees = merge_json
merge_tree = merge_json
canonical_compare = diff_json
diff_trees = diff_json
