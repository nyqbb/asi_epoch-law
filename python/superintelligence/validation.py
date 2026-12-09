"""Deterministic JSON parsing, subset Schema validation and configuration.

This module is intentionally independent of the existing execution modules.
It uses only the Python standard library, performs no environment, credential,
network, clock or random-source access, and never evaluates schema data.

Supported Schema keywords are: ``type``, ``required``, ``properties``,
``additionalProperties``, ``items``, ``enum``, ``const``, ``oneOf``, ``anyOf``,
``minimum``, ``maximum``, ``minLength``, ``maxLength``, ``minItems`` and
``maxItems``.  Annotation keywords are accepted but do not assert.  ``$ref``,
remote retrieval, regular expressions and conditional applicators are outside
this P0 subset and are reported as unsupported instead of being ignored.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Iterator

from . import paths
from .contracts import (
    Decimal,
    InvalidOperation,
    DECIMAL_MAX_DIGITS,
    DECIMAL_MAX_EXPONENT,
    DECIMAL_MAX_SCALE,
    DEFAULT_TREE_MAX_BYTES,
    DEFAULT_TREE_MAX_DEPTH,
    DEFAULT_TREE_MAX_NODES,
    StableError,
    _check_tree_limits,
    _clone_tree,
    _tree_child_path,
    _valid_array_token,
    _valid_pointer_tilde,
    canonical_json,
    content_hash,
    diff_json,
    escape_pointer,
    merge_json,
)

SCHEMA_VERSION = "1.0.0"
ROOT = paths.home()
SHARED_ROOT = paths.shared_root()
SCHEMA_DIR = SHARED_ROOT / "schemas"
ERROR_CATALOG_PATH = SHARED_ROOT / "spec" / "error_catalog.json"
COMMAND_EVENTS_PATH = SHARED_ROOT / "spec" / "command_events.json"
SUPPORTED_SCHEMA_VERSIONS = (SCHEMA_VERSION,)
SCHEMA_VALIDATION_MODES = ("strict", "warn", "off")
DEFAULT_SCHEMA_VALIDATION = "warn"
REQUEST_RUNTIME_FIELDS = {"kind", "target", "schema_validation"}
EVENT_DELIVERY_STATES = ("applied", "duplicate", "late", "gap")
DEFAULT_EVENT_STREAM = "default"

JSON_TYPES = {"null", "boolean", "object", "array", "number", "integer", "string"}
ANNOTATION_KEYWORDS = {
    "$schema", "$id", "$comment", "title", "description", "default", "examples",
    "deprecated", "readOnly", "writeOnly",
}
SUPPORTED_KEYWORDS = ANNOTATION_KEYWORDS | {
    "type", "required", "properties", "additionalProperties", "items", "enum",
    "const", "oneOf", "anyOf", "minimum", "maximum", "minLength", "maxLength",
    "minItems", "maxItems",
}
SECRET_CONFIG_KEYS = {
    "api_key", "apikey", "authorization", "proxy-authorization", "access_token",
    "refresh_token", "client_secret", "secret", "password", "token",
}


class _JsonFailure(Exception):
    """Internal parse failure carrying a stable public error code."""

    def __init__(self, code: str, message: str, path: str = "", details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.path = path
        self.details = details or {}


class _ObjectNode:
    """Parsed object pairs retained until duplicate paths can be located."""

    __slots__ = ("pairs",)

    def __init__(self, pairs: list[tuple[str, Any]]) -> None:
        self.pairs = pairs


class ValidationReport(list):
    """List of deterministic issues with mapping-style report helpers.

    Iteration and indexing with an integer behave like a list.  String keys
    ``valid``, ``errors`` and ``error_count`` provide the common report view.
    """

    @property
    def errors(self) -> list[dict[str, Any]]:
        """Return the issue dictionaries as a plain list."""
        return list(self)

    @property
    def valid(self) -> bool:
        """Whether no validation issue was produced."""
        return not self

    @property
    def ok(self) -> bool:
        """Alias for :attr:`valid`."""
        return self.valid

    def get(self, key: str, default: Any = None) -> Any:
        """Return a named report field or ``default``."""
        try:
            return self[key]
        except (KeyError, IndexError, TypeError):
            return default

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report object."""
        return {"valid": self.valid, "error_count": len(self), "errors": self.errors}

    def __getitem__(self, key: Any) -> Any:
        """Support both integer list access and named report fields."""
        if key == "valid":
            return self.valid
        if key == "errors":
            return self.errors
        if key == "error_count":
            return len(self)
        return super().__getitem__(key)


def pointer_join(path: str, token: str | int) -> str:
    """Append an object member or array index to a JSON Pointer."""
    if isinstance(token, int) and not isinstance(token, bool):
        return f"{path}/{token}"
    return f"{path}/{escape_pointer(str(token))}"


def parse_json_strict(
    text: str,
    *,
    max_bytes: int = 16_777_216,
    max_depth: int = 128,
    max_integer_digits: int = 1000,
) -> Any:
    """Parse strict JSON without duplicate keys, NaN, infinity or truncation.

    Integers remain arbitrary-precision Python integers.  ``max_integer_digits``
    is a denial-of-service bound, not a numeric-width conversion; schemas and
    field policies enforce actual business ranges.  Non-integer tokens are
    parsed as exact Decimal values (never binary float).  Their coefficient
    digits and fractional scale are bounded; exponent notation is accepted on
    input but canonical output uses non-exponent decimal text.
    """
    if not isinstance(text, str):
        raise StableError("JSON_INVALID", "JSON source must be text", "")
    try:
        source_size = len(text.encode("utf-8"))
    except UnicodeEncodeError:
        raise StableError("JSON_INVALID", "JSON text must contain valid Unicode", "") from None
    if source_size > max_bytes:
        raise StableError("JSON_SIZE_LIMIT", "JSON input exceeds the configured size limit", "")

    def parse_integer(raw: str) -> int:
        """Parse bounded integers in chunks, independent of interpreter digit limits."""
        negative = raw.startswith("-")
        digits = raw[1:] if negative else raw
        if len(digits) > max_integer_digits:
            raise _JsonFailure(
                "JSON_INTEGER_LIMIT",
                "integer token exceeds the configured digit limit",
                "",
                {"max_integer_digits": max_integer_digits},
            )
        value = 0
        for offset in range(0, len(digits), 9):
            chunk = digits[offset:offset + 9]
            value = value * (10 ** len(chunk)) + int(chunk)
        return -value if negative else value

    def parse_float(raw: str) -> Decimal:
        """Preserve a non-integer token as exact decimal text."""
        try:
            value = Decimal(raw)
        except InvalidOperation:
            raise _JsonFailure("JSON_INVALID", "JSON number is not valid decimal", "") from None
        if not value.is_finite():
            raise _JsonFailure("JSON_NON_FINITE", "JSON number must be finite", "")
        sign, digits, exponent = value.as_tuple()
        del sign
        if len(digits) > DECIMAL_MAX_DIGITS:
            raise _JsonFailure("JSON_INTEGER_LIMIT", "numeric coefficient exceeds the configured digit limit", "", {"max_digits": DECIMAL_MAX_DIGITS})
        if not isinstance(exponent, int) or exponent > DECIMAL_MAX_EXPONENT:
            raise _JsonFailure("JSON_NUMBER_OUT_OF_RANGE", "JSON decimal exponent exceeds the numeric-v1 limit", "", {"max_exponent": DECIMAL_MAX_EXPONENT})
        scale = max(0, -exponent)
        if scale > DECIMAL_MAX_SCALE:
            raise _JsonFailure("JSON_NUMBER_OUT_OF_RANGE", "JSON fractional scale exceeds the numeric-v1 limit", "", {"max_scale": DECIMAL_MAX_SCALE})
        return value

    def reject_constant(raw: str) -> None:
        """Reject Python's nonstandard NaN and Infinity extensions."""
        raise _JsonFailure("JSON_NON_FINITE", "NaN and infinity are not valid JSON values", "")

    decoder = json.JSONDecoder(
        object_pairs_hook=_ObjectNode,
        parse_int=parse_integer,
        parse_float=parse_float,
        parse_constant=reject_constant,
    )
    try:
        node = decoder.decode(text)
    except _JsonFailure as exc:
        raise StableError(exc.code, exc.message, exc.path, details=exc.details) from None
    except (json.JSONDecodeError, ValueError, UnicodeError):
        raise StableError("JSON_INVALID", "input is not valid JSON", "") from None
    except RecursionError:
        raise StableError("JSON_DEPTH_LIMIT", "JSON nesting exceeds the parser recursion bound", "") from None

    _check_parsed_tree(node, max_depth=max_depth)
    try:
        return _materialize(node)
    except RecursionError:
        raise StableError("JSON_DEPTH_LIMIT", "JSON nesting exceeds the configured depth", "") from None


def _child_nodes(node: Any) -> Iterator[tuple[str | int, Any]]:
    """Yield children of a parsed object or array with path tokens."""
    if isinstance(node, _ObjectNode):
        for key, value in node.pairs:
            yield key, value
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield index, value


def _check_parsed_tree(root: Any, *, max_depth: int) -> None:
    """Check depth and duplicates iteratively and report sorted duplicate keys."""
    stack: list[tuple[Any, str, int]] = [(root, "", 1)]
    while stack:
        node, path, depth = stack.pop()
        if isinstance(node, (_ObjectNode, list)):
            if depth > max_depth:
                raise StableError(
                    "JSON_DEPTH_LIMIT",
                    "JSON nesting exceeds the configured depth",
                    path,
                    details={"max_depth": max_depth},
                )
        if isinstance(node, _ObjectNode):
            seen: set[str] = set()
            duplicates: set[str] = set()
            for key, _ in node.pairs:
                if key in seen:
                    duplicates.add(key)
                seen.add(key)
            if duplicates:
                key = sorted(duplicates)[0]
                raise StableError(
                    "JSON_DUPLICATE_KEY",
                    "duplicate JSON object key",
                    pointer_join(path, key),
                    details={"key": key},
                )
        children = list(_child_nodes(node))
        for token, child in reversed(children):
            stack.append((child, pointer_join(path, token), depth + 1))


def _materialize(node: Any) -> Any:
    """Convert retained pair nodes to ordinary dictionaries after checks."""
    if isinstance(node, _ObjectNode):
        return {key: _materialize(value) for key, value in node.pairs}
    if isinstance(node, list):
        return [_materialize(value) for value in node]
    return node


def json_type_name(value: Any) -> str:
    """Return the JSON type name, keeping booleans distinct from integers."""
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
    if isinstance(value, int):
        return "integer"
    if isinstance(value, Decimal) and value.is_finite():
        return "number"
    if isinstance(value, float) and math.isfinite(value):
        return "number"
    return "unknown"


def _is_finite_schema_number(value: Any) -> bool:
    """Return finiteness without converting arbitrary-precision ints to float."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if isinstance(value, Decimal):
        return value.is_finite()
    return isinstance(value, float) and math.isfinite(value)


def _matches_type(value: Any, expected: str) -> bool:
    """Match one JSON Schema type, including the integer/number distinction."""
    actual = json_type_name(value)
    if expected == "number":
        return actual in {"integer", "number"}
    if expected == "integer":
        return actual == "integer"
    return actual == expected


def _json_equal(left: Any, right: Any) -> bool:
    """Compare JSON values without Python's bool/int equality collision."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float, Decimal)) and isinstance(right, (int, float, Decimal)):
        return left == right
    return type(left) is type(right) and left == right


class _Validator:
    """Bounded recursive validator; no references or dynamic evaluation."""

    def __init__(self, *, max_errors: int, max_depth: int) -> None:
        self.max_errors = max_errors
        self.max_depth = max_depth
        self.issues: list[dict[str, Any]] = []

    def add(self, code: str, path: str, message: str, schema_path: str, **details: Any) -> None:
        """Append one deterministic issue unless the error cap was reached."""
        if len(self.issues) >= self.max_errors:
            return
        issue = {"code": code, "path": path, "message": message, "schema_path": schema_path}
        if details:
            issue["details"] = details
        self.issues.append(issue)

    def validate(self, instance: Any, schema: Any, path: str, schema_path: str, depth: int = 0) -> None:
        """Validate an instance against one schema node."""
        if len(self.issues) >= self.max_errors:
            return
        if depth > self.max_depth:
            self.add("JSON_DEPTH_LIMIT", path, "instance/schema nesting exceeds the configured limit", schema_path)
            return
        if not isinstance(schema, dict):
            self.add("SCHEMA_INVALID", path, "schema node must be an object", schema_path)
            return

        for keyword in sorted(set(schema) - SUPPORTED_KEYWORDS):
            self.add(
                "SCHEMA_KEYWORD_UNSUPPORTED",
                path,
                "schema keyword is not supported by this validator",
                pointer_join(schema_path, keyword),
                keyword=keyword,
            )
        if "$ref" in schema:
            return

        if json_type_name(instance) == "unknown":
            code = "JSON_NON_FINITE" if isinstance(instance, float) and not math.isfinite(instance) else "JSON_VALUE_INVALID"
            self.add(code, path, "instance is not a supported finite JSON value", schema_path)
            return

        expected = schema.get("type")
        if expected is not None:
            types = expected if isinstance(expected, list) else [expected]
            if not types or any(not isinstance(item, str) or item not in JSON_TYPES for item in types):
                self.add("SCHEMA_INVALID", path, "schema type is invalid", pointer_join(schema_path, "type"))
            elif not any(_matches_type(instance, item) for item in types):
                self.add(
                    "TYPE_MISMATCH",
                    path,
                    "instance type does not match schema",
                    pointer_join(schema_path, "type"),
                    expected=types,
                    actual=json_type_name(instance),
                )

        for keyword in ("minimum", "maximum"):
            if keyword in schema and not _is_finite_schema_number(schema[keyword]):
                self.add("SCHEMA_INVALID", path, f"{keyword} must be a finite number", pointer_join(schema_path, keyword))
        for keyword in ("minLength", "maxLength", "minItems", "maxItems"):
            if keyword in schema and (not isinstance(schema[keyword], int) or isinstance(schema[keyword], bool) or schema[keyword] < 0):
                self.add("SCHEMA_INVALID", path, f"{keyword} must be a nonnegative integer", pointer_join(schema_path, keyword))

        if "const" in schema and not _json_equal(instance, schema["const"]):
            self.add("CONST_MISMATCH", path, "instance does not equal const", pointer_join(schema_path, "const"))
        if "enum" in schema:
            choices = schema["enum"]
            if not isinstance(choices, list) or not choices:
                self.add("SCHEMA_INVALID", path, "enum must be a nonempty array", pointer_join(schema_path, "enum"))
            elif not any(_json_equal(instance, choice) for choice in choices):
                self.add("ENUM_MISMATCH", path, "instance is not in enum", pointer_join(schema_path, "enum"))

        if isinstance(instance, dict):
            self._object(instance, schema, path, schema_path, depth)
        elif isinstance(instance, list):
            self._array(instance, schema, path, schema_path, depth)
        elif isinstance(instance, str):
            self._string(instance, schema, path, schema_path)
        elif isinstance(instance, (int, float, Decimal)) and not isinstance(instance, bool):
            self._number(instance, schema, path, schema_path)

        for combinator in ("oneOf", "anyOf"):
            branches = schema.get(combinator)
            if branches is None:
                continue
            if not isinstance(branches, list) or not branches or any(not isinstance(branch, dict) for branch in branches):
                self.add("SCHEMA_INVALID", path, f"{combinator} must be a nonempty array of schema objects", pointer_join(schema_path, combinator))
                continue
            matches = 0
            for index, branch in enumerate(branches):
                branch_validator = _Validator(max_errors=self.max_errors + 1, max_depth=self.max_depth)
                branch_validator.validate(instance, branch, path, pointer_join(pointer_join(schema_path, combinator), index), depth + 1)
                if not branch_validator.issues:
                    matches += 1
            if (combinator == "oneOf" and matches != 1) or (combinator == "anyOf" and matches < 1):
                code = "ONE_OF_MISMATCH" if combinator == "oneOf" else "ANY_OF_MISMATCH"
                self.add(
                    code,
                    path,
                    "instance does not satisfy the required branch count",
                    pointer_join(schema_path, combinator),
                    matches=matches,
                    branch_count=len(branches),
                )

    def _object(self, value: dict[str, Any], schema: dict[str, Any], path: str, schema_path: str, depth: int) -> None:
        """Validate required members, properties and additional properties."""
        if any(not isinstance(key, str) for key in value):
            self.add("OBJECT_KEY_INVALID", path, "JSON object member names must be strings", schema_path)
            return
        required = schema.get("required", [])
        if not isinstance(required, list) or any(not isinstance(item, str) for item in required):
            self.add("SCHEMA_INVALID", path, "required must be an array of strings", pointer_join(schema_path, "required"))
            required = []
        for key in sorted(set(required) - set(value)):
            self.add(
                "REQUIRED_MISSING",
                pointer_join(path, key),
                "required object member is missing",
                pointer_join(schema_path, "required"),
                field=key,
            )
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            self.add("SCHEMA_INVALID", path, "properties must be an object", pointer_join(schema_path, "properties"))
            properties = {}
        for key in sorted(set(value) & set(properties)):
            self.validate(
                value[key],
                properties[key],
                pointer_join(path, key),
                pointer_join(pointer_join(schema_path, "properties"), key),
                depth + 1,
            )
        additional = schema.get("additionalProperties", True)
        extras = sorted(set(value) - set(properties))
        if additional is False:
            for key in extras:
                self.add(
                    "ADDITIONAL_PROPERTY",
                    pointer_join(path, key),
                    "additional object member is not allowed",
                    pointer_join(schema_path, "additionalProperties"),
                    field=key,
                )
        elif isinstance(additional, dict):
            for key in extras:
                self.validate(value[key], additional, pointer_join(path, key), pointer_join(schema_path, "additionalProperties"), depth + 1)
        elif additional is not True:
            self.add("SCHEMA_INVALID", path, "additionalProperties must be boolean or a schema", pointer_join(schema_path, "additionalProperties"))

    def _array(self, value: list[Any], schema: dict[str, Any], path: str, schema_path: str, depth: int) -> None:
        """Validate array length and a single item schema."""
        if "minItems" in schema and isinstance(schema["minItems"], int) and len(value) < schema["minItems"]:
            self.add("MIN_ITEMS", path, "array has fewer items than allowed", pointer_join(schema_path, "minItems"), minimum=schema["minItems"], actual=len(value))
        if "maxItems" in schema and isinstance(schema["maxItems"], int) and len(value) > schema["maxItems"]:
            self.add("MAX_ITEMS", path, "array has more items than allowed", pointer_join(schema_path, "maxItems"), maximum=schema["maxItems"], actual=len(value))
        items = schema.get("items")
        if isinstance(items, dict):
            for index, child in enumerate(value):
                self.validate(child, items, pointer_join(path, index), pointer_join(schema_path, "items"), depth + 1)
        elif items is not None:
            self.add("SCHEMA_INVALID", path, "this subset requires items to be one schema object", pointer_join(schema_path, "items"))

    def _string(self, value: str, schema: dict[str, Any], path: str, schema_path: str) -> None:
        """Validate Unicode code-point length bounds without normalization."""
        if "minLength" in schema and isinstance(schema["minLength"], int) and len(value) < schema["minLength"]:
            self.add("MIN_LENGTH", path, "string is shorter than allowed", pointer_join(schema_path, "minLength"), minimum=schema["minLength"], actual=len(value))
        if "maxLength" in schema and isinstance(schema["maxLength"], int) and len(value) > schema["maxLength"]:
            self.add("MAX_LENGTH", path, "string is longer than allowed", pointer_join(schema_path, "maxLength"), maximum=schema["maxLength"], actual=len(value))

    def _number(self, value: int | float | Decimal, schema: dict[str, Any], path: str, schema_path: str) -> None:
        """Validate inclusive numeric bounds without converting big/Decimal values to float."""
        if "minimum" in schema and _is_finite_schema_number(schema["minimum"]) and value < schema["minimum"]:
            self.add("MINIMUM", path, "number is below the inclusive minimum", pointer_join(schema_path, "minimum"), minimum=_diagnostic_number(schema["minimum"]), actual=_diagnostic_number(value))
        if "maximum" in schema and _is_finite_schema_number(schema["maximum"]) and value > schema["maximum"]:
            self.add("MAXIMUM", path, "number exceeds the inclusive maximum", pointer_join(schema_path, "maximum"), maximum=_diagnostic_number(schema["maximum"]), actual=_diagnostic_number(value))


def _diagnostic_number(value: Any) -> Any:
    """Keep error details JSON-serializable without float coercion."""
    if isinstance(value, Decimal):
        return str(value)
    return value


def validate(
    instance: Any,
    schema: Any,
    *,
    max_errors: int = 100,
    max_depth: int = 128,
    allow_additional: bool = False,
) -> ValidationReport:
    """Return a deterministic validation report with code and JSON Pointer.

    ``allow_additional`` is only for explicitly preserving unknown configuration
    fields; it upgrades ``additionalProperties: false`` to permit those fields.
    Normal contract validation must leave it false.
    """
    if not isinstance(max_errors, int) or isinstance(max_errors, bool) or max_errors < 1:
        raise StableError("VALIDATION_LIMIT_INVALID", "max_errors must be a positive integer", "/options/max_errors")
    if not isinstance(max_depth, int) or isinstance(max_depth, bool) or max_depth < 0:
        raise StableError("VALIDATION_LIMIT_INVALID", "max_depth must be a nonnegative integer", "/options/max_depth")
    if allow_additional and isinstance(schema, dict):
        schema = _allow_additional(schema)
    validator = _Validator(max_errors=max_errors, max_depth=max_depth)
    validator.validate(instance, schema, "", "#")
    validator.issues.sort(key=lambda issue: (issue["path"], issue["code"], issue["schema_path"], issue["message"]))
    return ValidationReport(validator.issues)


def validate_value(instance: Any, schema: Any, **options: Any) -> list[dict[str, Any]]:
    """Return only the plain issue list from :func:`validate`."""
    return validate(instance, schema, **options).errors


def is_valid(instance: Any, schema: Any, **options: Any) -> bool:
    """Return whether an instance satisfies a schema subset."""
    return validate(instance, schema, **options).valid


def validate_or_raise(instance: Any, schema: Any, **options: Any) -> None:
    """Raise the first issue as a serializable :class:`StableError`."""
    report = validate(instance, schema, **options)
    if report.valid:
        return
    first = report[0]
    raise StableError(first["code"], first["message"], first["path"], details={"schema_path": first["schema_path"], **first.get("details", {})})


def _allow_additional(schema: Any) -> Any:
    """Clone a schema while permitting additional properties at every level."""
    if isinstance(schema, dict):
        cloned = {key: _allow_additional(value) for key, value in schema.items()}
        if cloned.get("additionalProperties") is False:
            cloned["additionalProperties"] = True
        return cloned
    if isinstance(schema, list):
        return [_allow_additional(item) for item in schema]
    return schema


def load_schema(name: str) -> dict[str, Any]:
    """Load a named schema from ``shared/schemas`` without remote resolution."""
    if not isinstance(name, str) or "/" in name or "\\" in name or name in {"", ".", ".."}:
        raise StableError("SCHEMA_NAME_INVALID", "schema name must be a simple file name", "/schema")
    filename = name if name.endswith(".schema.json") else f"{name}.schema.json"
    path = SCHEMA_DIR / filename
    if not path.is_file():
        raise StableError("SCHEMA_NOT_FOUND", "schema file does not exist", "/schema", details={"name": name})
    value = parse_json_strict(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise StableError("SCHEMA_INVALID", "schema root must be an object", "/schema")
    return value


def validate_named(instance: Any, schema_name: str, **options: Any) -> ValidationReport:
    """Validate against a named file in the shared schema directory."""
    return validate(instance, load_schema(schema_name), **options)


class ContractValidationReport(dict):
    """JSON-serializable report with convenient mapping/attribute access."""

    @property
    def valid(self) -> bool:
        return bool(self.get("valid"))

    @property
    def ok(self) -> bool:
        return self.valid

    @property
    def accepted(self) -> bool:
        return bool(self.get("accepted", self.valid))

    @property
    def contract_valid(self) -> bool:
        return bool(self.get("contract_valid", self.valid))

    @property
    def errors(self) -> list[dict[str, Any]]:
        return list(self.get("errors", []))

    @property
    def warnings(self) -> list[dict[str, Any]]:
        return list(self.get("warnings", []))

    def as_dict(self) -> dict[str, Any]:
        return dict(self)


COMMAND_INDEX_CACHE: dict[str, dict[str, dict[str, Any]] | None] = {"commands": None, "kinds": None}


def _command_catalog_indexes() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load and index the versioned command/kind catalog once per process."""
    cached_commands = COMMAND_INDEX_CACHE["commands"]
    cached_kinds = COMMAND_INDEX_CACHE["kinds"]
    if cached_commands is not None and cached_kinds is not None:
        return cached_commands, cached_kinds
    document = parse_json_strict(COMMAND_EVENTS_PATH.read_text(encoding="utf-8"))
    commands = document.get("commands")
    mappings = document.get("kind_payload_map")
    if not isinstance(commands, list) or not isinstance(mappings, list):
        raise StableError("SCHEMA_INVALID", "command catalog must contain commands and kind_payload_map", "/")
    command_index: dict[str, dict[str, Any]] = {}
    for entry in commands:
        if not isinstance(entry, dict) or not isinstance(entry.get("command"), str):
            raise StableError("SCHEMA_INVALID", "command entry has no command name", "/commands")
        name = entry["command"]
        if name in command_index:
            raise StableError("SCHEMA_INVALID", "duplicate command entry", "/commands", details={"command": name})
        command_index[name] = entry
    kind_index: dict[str, dict[str, Any]] = {}
    for entry in mappings:
        if not isinstance(entry, dict) or not isinstance(entry.get("kind"), str):
            raise StableError("SCHEMA_INVALID", "kind mapping has no kind", "/kind_payload_map")
        kind = entry["kind"]
        if kind in kind_index:
            raise StableError("SCHEMA_INVALID", "duplicate kind mapping", "/kind_payload_map", details={"kind": kind})
        kind_index[kind] = entry
    COMMAND_INDEX_CACHE["commands"] = command_index
    COMMAND_INDEX_CACHE["kinds"] = kind_index
    return command_index, kind_index


def command_kind_map() -> dict[str, dict[str, Any]]:
    """Return the internal kind→contract index; callers must treat it read-only."""
    _, kinds = _command_catalog_indexes()
    return kinds


def negotiate_schema_version(
    request_or_version: Any = None,
    *,
    supported_versions: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Negotiate an envelope schema version without migrating old documents.

    An omitted version defaults to ``1.0.0`` for legacy CLI requests.  An
    explicit null/non-string or an unsupported version is rejected because
    silently interpreting unknown fields would violate the version contract.
    No old-version migrator is provided by this function.
    """
    supported = tuple(supported_versions or SUPPORTED_SCHEMA_VERSIONS)
    if not supported or any(not isinstance(item, str) or not item for item in supported):
        raise StableError("SCHEMA_VERSION_UNSUPPORTED", "supported schema version list is invalid", "/schema_version")
    omitted = False
    if isinstance(request_or_version, dict):
        omitted = "schema_version" not in request_or_version
        requested = request_or_version.get("schema_version")
    else:
        requested = request_or_version
        omitted = requested is None
    if omitted:
        requested = SCHEMA_VERSION
    if not isinstance(requested, str) or requested not in supported:
        raise StableError(
            "SCHEMA_VERSION_UNSUPPORTED",
            "requested schema version has no registered runtime contract",
            "/schema_version",
            details={
                "requested_schema_version": requested,
                "supported_schema_versions": list(supported),
                "missing_items": ["compatible_request_schema_version"],
                "migration": "explicit migration is required; validate never mutates or guesses old versions",
            },
        )
    return {
        "requested_version": requested,
        "negotiated_version": requested,
        "supported_versions": list(supported),
        "defaulted": omitted,
        "migrator_available": False,
    }


def _validation_mode(value: Any, path: str) -> str:
    if value is None:
        return DEFAULT_SCHEMA_VALIDATION
    if not isinstance(value, str) or value not in SCHEMA_VALIDATION_MODES:
        raise StableError(
            "VALIDATION_LIMIT_INVALID",
            "schema_validation must be strict, warn or off",
            path,
            details={"allowed": list(SCHEMA_VALIDATION_MODES)},
        )
    return value


def request_validation_mode(request: dict[str, Any], *, override: Any = None) -> tuple[str, str]:
    """Resolve mode from explicit argument, request field, then extensions."""
    if override is not None:
        return _validation_mode(override, "/schema_validation"), "/schema_validation"
    if "schema_validation" in request:
        value = request.get("schema_validation")
        if value is None:
            raise StableError(
                "VALIDATION_LIMIT_INVALID", "schema_validation must be strict, warn or off", "/schema_validation",
                details={"allowed": list(SCHEMA_VALIDATION_MODES)},
            )
        return _validation_mode(value, "/schema_validation"), "/schema_validation"
    extensions = request.get("extensions")
    if isinstance(extensions, dict) and "schema_validation" in extensions:
        value = extensions.get("schema_validation")
        if value is None:
            raise StableError(
                "VALIDATION_LIMIT_INVALID", "schema_validation must be strict, warn or off",
                "/extensions/schema_validation", details={"allowed": list(SCHEMA_VALIDATION_MODES)},
            )
        return _validation_mode(value, "/extensions/schema_validation"), "/extensions/schema_validation"
    return DEFAULT_SCHEMA_VALIDATION, "/schema_validation"


def _issue_with_pointer(issue: dict[str, Any], prefix: str, *, kind: str, command: str) -> dict[str, Any]:
    rewritten = dict(issue)
    local_path = issue.get("path", "")
    if local_path.startswith("/"):
        rewritten["path"] = f"{prefix}{local_path}"
    elif local_path:
        rewritten["path"] = pointer_join(prefix, local_path)
    else:
        rewritten["path"] = prefix
    rewritten["kind"] = kind
    rewritten["command"] = command
    return rewritten


def _request_base_schema() -> dict[str, Any]:
    """Load the shipped request envelope schema (without applying defaults)."""
    return load_schema("command-request")


def validate_command_request(
    request: Any,
    *,
    mode: str | None = None,
    max_errors: int = 100,
    raise_on_error: bool = False,
) -> ContractValidationReport:
    """Validate request envelope, kind/command relation and selected payload.

    ``strict`` reports every contract issue as blocking.  ``warn`` exposes the
    same issues as warnings and leaves routing to legacy handler preflight.
    ``off`` skips envelope/payload Schema assertions but still performs version
    negotiation and the explicit runtime target safety check in the CLI.

    Paths in the returned issues are request-level JSON Pointers, for example
    ``/payload/text`` and ``/kind``.  The input is never modified and defaults
    are not materialized.
    """
    if not isinstance(request, dict):
        raise StableError("OBJECT_INVALID", "request must be a JSON object", "/")
    if mode is None:
        mode, _ = request_validation_mode(request)
    else:
        mode = _validation_mode(mode, "/schema_validation")
    negotiation = negotiate_schema_version(request)
    command = request.get("command")
    if not isinstance(command, str) or not command:
        raise StableError("FIELD_REQUIRED", "command must be a nonempty string", "/command")
    command_index, kind_index = _command_catalog_indexes()
    errors: list[dict[str, Any]] = []
    if mode != "off":
        report = validate(request, _request_base_schema(), max_errors=max_errors)
        errors.extend(dict(issue) for issue in report.errors)

    requested_kind = request.get("kind")
    selected_kind = requested_kind if isinstance(requested_kind, str) else command
    mapping = kind_index.get(selected_kind)
    if mode != "off" and requested_kind is not None and requested_kind != "command.request":
        if mapping is None:
            errors.append({
                "code": "COMMAND_KIND_MISMATCH",
                "path": "/kind",
                "message": "request kind is not registered",
                "schema_path": "#/kind_payload_map",
                "details": {"reason": "unknown_kind", "kind": requested_kind, "command": command},
            })
        elif mapping.get("kind_class") != "command" or mapping.get("command") != command:
            errors.append({
                "code": "COMMAND_KIND_MISMATCH",
                "path": "/kind",
                "message": "kind and command do not select the same command contract",
                "schema_path": "#/kind_payload_map",
                "details": {"kind": requested_kind, "command": command, "mapped_command": mapping.get("command")},
            })
    if mode != "off" and command not in command_index:
        errors.append({
            "code": "COMMAND_UNKNOWN",
            "path": "/command",
            "message": "command has no registered command/payload contract",
            "schema_path": "#/commands",
            "details": {"command": command},
        })

    if mode != "off" and command in command_index and isinstance(request.get("payload", {}), dict):
        # The command name always selects the payload schema; a mismatched
        # kind is reported independently rather than changing validation.
        payload = request.get("payload", {})
        payload_schema = command_index[command].get("payload_schema")
        if not isinstance(payload_schema, dict):
            command_mapping = kind_index.get(command)
            payload_schema = command_mapping.get("payload_schema") if command_mapping else None
        if isinstance(payload_schema, dict):
            payload_report = validate(payload, payload_schema, max_errors=max_errors)
            errors.extend(
                _issue_with_pointer(issue, "/payload", kind=selected_kind, command=command)
                for issue in payload_report.errors
            )
        else:
            errors.append({
                "code": "SCHEMA_INVALID",
                "path": "/payload",
                "message": "known command has no payload schema",
                "schema_path": "#/commands/payload_schema",
                "command": command,
                "kind": selected_kind,
            })

    # Generic issues are request-level; add relation context to all entries.
    for issue in errors:
        issue.setdefault("command", command)
        issue.setdefault("kind", selected_kind)
    errors.sort(key=lambda issue: (issue.get("path", ""), issue.get("code", ""), issue.get("message", "")))
    if mode == "strict":
        blocking = errors
        warnings: list[dict[str, Any]] = []
    elif mode == "warn":
        blocking = []
        warnings = errors
    else:
        blocking = []
        warnings = []
    result = ContractValidationReport({
        "valid": not errors,
        "accepted": not blocking,
        "contract_valid": not errors,
        "mode": mode,
        "errors": blocking,
        "warnings": warnings,
        "issue_count": len(errors),
        "command": command,
        "kind": selected_kind,
        "schema_version": negotiation["negotiated_version"],
        "negotiation": negotiation,
    })
    if raise_on_error and blocking:
        first = blocking[0]
        details = {"schema_path": first.get("schema_path"), **first.get("details", {})}
        raise StableError(first["code"], first["message"], first["path"], details=details)
    return result


def validate_request(request: Any, **options: Any) -> ContractValidationReport:
    """Alias for :func:`validate_command_request`."""
    return validate_command_request(request, **options)


def validate_request_or_raise(request: Any, **options: Any) -> dict[str, Any]:
    """Return a successful request report or raise the first blocking issue."""
    options["raise_on_error"] = True
    return validate_command_request(request, **options).as_dict()


def validate_event(
    event: Any,
    payload: Any = None,
    *,
    event_type: str | None = None,
    mode: str = "strict",
    max_errors: int = 100,
    raise_on_error: bool = False,
) -> ContractValidationReport:
    """Validate an event envelope and its ``event_type`` payload contract.

    The one-argument form accepts a full ``event-record`` (requires
    ``event_type``/``event_seq``/...) or a generic envelope carrying ``kind``.
    The two-argument form ``validate_event(type, payload)`` validates only the
    registered payload body.  Unsupported schema versions always raise
    ``SCHEMA_VERSION_UNSUPPORTED``; no migration is attempted.
    """
    if isinstance(event, str):
        if payload is None and event_type is None:
            raise StableError("FIELD_REQUIRED", "event payload is required", "/payload")
        actual_type = event
        event_document = {"event_type": actual_type, "payload": payload}
        body_only = True
    elif isinstance(event, dict):
        event_document = event
        actual_type = event.get("event_type", event.get("kind", event_type))
        body_only = False
        negotiate_schema_version(event_document)
    else:
        raise StableError("OBJECT_INVALID", "event must be an object or event_type string", "/")
    if not isinstance(actual_type, str) or not actual_type:
        raise StableError("FIELD_REQUIRED", "event_type or kind must be a nonempty string", "/event_type")
    mode = _validation_mode(mode, "/schema_validation")
    _, kind_index = _command_catalog_indexes()
    mapping = kind_index.get(actual_type)
    errors: list[dict[str, Any]] = []
    if mapping is None or not _is_event_kind_mapping(mapping):
        if mode != "off":
            errors.append({
                "code": "COMMAND_KIND_MISMATCH",
                "path": "/event_type" if "event_type" in event_document else "/kind",
                "message": "event type has no registered event payload contract",
                "schema_path": "#/kind_payload_map",
                "details": {"event_type": actual_type},
            })
    elif mode != "off":
        if not body_only and "event_type" in event_document:
            generic = validate(event_document, load_schema("event-record"), max_errors=max_errors)
            errors.extend(dict(issue) for issue in generic.errors)
        event_payload = event_document.get("payload", {})
        schema = mapping.get("payload_schema")
        if mapping.get("schema_name"):
            schema = load_schema(mapping["schema_name"])
            # Whole-record mappings validate the event itself, not /payload.
            if mapping.get("validation_pointer") == "/":
                event_payload = event_document
                prefix = ""
            else:
                prefix = "/payload"
        else:
            prefix = "/payload"
        if isinstance(schema, dict):
            payload_report = validate(event_payload, schema, max_errors=max_errors)
            for issue in payload_report.errors:
                errors.append(_issue_with_pointer(issue, prefix, kind=actual_type, command=""))
    for issue in errors:
        issue.setdefault("kind", actual_type)
        issue.pop("command", None)
    errors.sort(key=lambda issue: (issue.get("path", ""), issue.get("code", ""), issue.get("message", "")))
    blocking = errors if mode == "strict" else []
    warnings = [] if mode == "strict" or mode == "off" else errors
    result = ContractValidationReport({
        "valid": not errors,
        "accepted": not blocking,
        "contract_valid": not errors,
        "mode": mode,
        "errors": blocking,
        "warnings": warnings,
        "issue_count": len(errors),
        "event_type": actual_type,
    })
    if raise_on_error and blocking:
        first = blocking[0]
        raise StableError(
            first["code"], first["message"], first["path"],
            details={"schema_path": first.get("schema_path"), **first.get("details", {})},
        )
    return result


def _is_event_kind_mapping(mapping: dict[str, Any]) -> bool:
    """Recognize operation events and append-only event/fact records."""
    return (
        mapping.get("kind_class") == "event"
        or mapping.get("kind") in {"spacetime.event", "spacetime.checkpoint", "task.submission_fact"}
    )


def _event_identity(event: dict[str, Any], index: int) -> tuple[str, Any, int | None, str]:
    """Return stable stream/event identity without using clocks or randomness."""
    stream = str(event.get("stream", event.get("queue", event.get("task_id", event.get("trajectory_id", DEFAULT_EVENT_STREAM)))))
    sequence_value = event.get("event_seq", event.get("sequence"))
    sequence = sequence_value if isinstance(sequence_value, int) and not isinstance(sequence_value, bool) else None
    event_id = event.get("event_id", event.get("id"))
    if not isinstance(event_id, str) or not event_id:
        if sequence is not None:
            event_id = f"{stream}:{sequence}"
        else:
            event_id = f"content:{content_hash(event)}"
    fingerprint = content_hash(event)
    return stream, event_id, sequence, fingerprint


def fold_events(
    events: Iterable[dict[str, Any]],
    *,
    state: Any = None,
    reducer: Any = None,
    current_sequence: int | None = None,
    seen: dict[str, str] | None = None,
    on_gap: str = "error",
) -> dict[str, Any]:
    """Classify and fold a deterministic event suffix.

    This is a generic stream utility, not a task-state reducer.  Replaying an
    already seen ``event_id`` with identical content is ``duplicate``; an
    unseen sequence below the stream high-water mark is ``late``.  Same
    identity with different content raises ``IDEMPOTENCY_CONFLICT`` and reuse
    of a sequence for another identity raises ``REPLAY_MISMATCH``.

    ``on_gap="error"`` (default) rejects a missing sequence.  ``"record"``
    records the gap and leaves state unchanged for that event; ``"apply"``
    applies it while retaining an explicit gap descriptor.  With no reducer,
    ``state`` is a list of applied event objects.  A caller-supplied reducer
    must be a pure ``(state, event) -> new_state`` function; persistence,
    snapshots and task-specific transition rules remain outside this helper.
    """
    if on_gap not in {"error", "record", "apply"}:
        raise StableError("VALIDATION_LIMIT_INVALID", "on_gap must be error, record or apply", "/options/on_gap")
    if current_sequence is not None and (
        not isinstance(current_sequence, int) or isinstance(current_sequence, bool) or current_sequence < 0
    ):
        raise StableError("VALIDATION_LIMIT_INVALID", "current_sequence must be a nonnegative integer", "/options/current_sequence")
    if seen is not None and not isinstance(seen, dict):
        raise StableError("OBJECT_INVALID", "seen must be an object mapping event_id to fingerprint", "/options/seen")
    known = seen if seen is not None else {}
    sequence_identity: dict[tuple[str, int], str] = {}
    high_water: dict[str, int] = {}
    started_streams: set[str] = set()
    if current_sequence is not None:
        # An external cursor is stream-scoped only when every input belongs to
        # that stream; callers with multiple streams should pass seen and an
        # explicit per-stream reducer state rather than one global cursor.
        high_water[DEFAULT_EVENT_STREAM] = current_sequence
        started_streams.add(DEFAULT_EVENT_STREAM)
    applied_state = _clone_tree(state) if state is not None else []
    if reducer is None and not isinstance(applied_state, list):
        raise StableError("TYPE_MISMATCH", "default event state must be an array or null", "/options/state")
    buckets: dict[str, list[dict[str, Any]]] = {name: [] for name in EVENT_DELIVERY_STATES}
    duplicates: list[dict[str, Any]] = []
    late: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    gaps: list[dict[str, Any]] = []
    position = current_sequence or 0
    counts = {"applied": 0, "duplicate": 0, "late": 0, "gap": 0, "conflict": 0}

    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise StableError("OBJECT_INVALID", "each event must be an object", pointer_join("/events", index))
        stream, event_id, sequence, fingerprint = _event_identity(event, index)
        descriptor = {"index": index, "event_id": event_id, "stream": stream}
        if sequence is not None:
            descriptor["event_seq"] = sequence
        previous_fingerprint = known.get(event_id)
        if previous_fingerprint is not None:
            if previous_fingerprint != fingerprint:
                raise StableError(
                    "IDEMPOTENCY_CONFLICT", "same event_id has different content", pointer_join(pointer_join("/events", index), "event_id"),
                    details={"event_id": event_id},
                )
            duplicates.append(descriptor)
            counts["duplicate"] += 1
            continue
        if sequence is not None:
            seq_key = (stream, sequence)
            watermark = high_water.get(stream, current_sequence or 0)
            stream_started = stream in started_streams or current_sequence is not None
            if sequence < watermark:
                # An unseen old position is audit-only even when another event
                # already owns that sequence; it cannot rewrite the fold.
                late.append(descriptor)
                counts["late"] += 1
                known[event_id] = fingerprint
                sequence_identity.setdefault(seq_key, event_id)
                continue
            if (
                sequence == watermark == current_sequence
                and seq_key not in sequence_identity
                and event_id not in known
            ):
                # A new event at an externally supplied current position is an
                # old/unseen delivery, not permission to apply it twice.
                late.append(descriptor)
                counts["late"] += 1
                known[event_id] = fingerprint
                continue
            prior_id = sequence_identity.get(seq_key)
            if prior_id is not None and prior_id != event_id:
                raise StableError(
                    "REPLAY_MISMATCH", "same stream sequence belongs to a different event",
                    pointer_join(pointer_join("/events", index), "event_seq"),
                    details={"stream": stream, "event_seq": sequence, "event_id": event_id, "prior_event_id": prior_id},
                )
            if sequence > watermark + 1 and stream_started:
                gap = {"stream": stream, "after": watermark, "before": sequence, "missing_count": sequence - watermark - 1}
                gaps.append(gap)
                counts["gap"] += 1
                if on_gap == "error":
                    raise StableError(
                        "REPLAY_MISMATCH", "event stream sequence gap prevents a complete fold",
                        pointer_join(pointer_join("/events", index), "event_seq"), details=gap,
                    )
                if on_gap == "record":
                    buckets["gap"].append(descriptor)
                    known[event_id] = fingerprint
                    sequence_identity[seq_key] = event_id
                    high_water[stream] = sequence
                    started_streams.add(stream)
                    position = max(position, sequence)
                    continue
            high_water[stream] = max(watermark, sequence)
            started_streams.add(stream)
            position = max(position, sequence)
            sequence_identity[seq_key] = event_id
        known[event_id] = fingerprint
        if reducer is None:
            applied_state.append(_clone_tree(event))
        else:
            applied_state = reducer(applied_state, event)
        buckets["applied"].append(descriptor)
        counts["applied"] += 1

    return {
        "state": applied_state,
        "applied": buckets["applied"],
        "duplicates": duplicates,
        "late": late,
        "conflicts": conflicts,
        "gaps": gaps,
        "position": position,
        "counts": counts,
        "complete": not gaps and not conflicts,
        "scope": "generic event classification/fold only; no task snapshot or business transition is implied",
        "seen": known,
    }


def fold_event_stream(events: Iterable[dict[str, Any]], **options: Any) -> dict[str, Any]:
    """Alias for :func:`fold_events`."""
    return fold_events(events, **options)


# Flat configuration avoids ambiguous precedence between nested and aliased
# budget names.  Every default is explicit and independent of the environment.
CONFIG_SPECS: dict[str, dict[str, Any]] = {
    "schema_version": {"default": SCHEMA_VERSION, "type": "string", "enum": [SCHEMA_VERSION]},
    "storage_root": {"default": None, "types": ["string", "null"], "minLength": 1},
    "main_json_path": {"default": None, "types": ["string", "null"], "minLength": 1},
    "increment_jsonl_path": {"default": None, "types": ["string", "null"], "minLength": 1},
    "index_path": {"default": None, "types": ["string", "null"], "minLength": 1},
    "read_chunk_bytes": {"default": 65_536, "type": "integer", "minimum": 1, "maximum": 16_777_216},
    "page_cache_entries": {"default": 128, "type": "integer", "minimum": 0, "maximum": 100_000},
    "max_json_bytes": {"default": 16_777_216, "type": "integer", "minimum": 1, "maximum": 1_073_741_824},
    "max_json_depth": {"default": 128, "type": "integer", "minimum": 1, "maximum": 1024},
    "max_validation_errors": {"default": 100, "type": "integer", "minimum": 1, "maximum": 1000},
    "max_steps": {"default": 100, "type": "integer", "minimum": 1, "maximum": 1_000_000},
    "max_effects": {"default": 20, "type": "integer", "minimum": 1, "maximum": 100_000},
    "max_recomputed_steps": {"default": 30, "type": "integer", "minimum": 0, "maximum": 1_000_000},
    "max_supplement_rounds": {"default": 3, "type": "integer", "minimum": 0, "maximum": 1000},
    "max_external_requests": {"default": 3, "type": "integer", "minimum": 0, "maximum": 1000},
    "max_corrections_per_problem": {"default": 3, "type": "integer", "minimum": 0, "maximum": 100},
    "max_total_correction_rounds": {"default": 9, "type": "integer", "minimum": 0, "maximum": 10_000},
    "retry_max_attempts": {"default": 3, "type": "integer", "minimum": 0, "maximum": 100},
    "retry_backoff_ms": {"default": 100, "type": "integer", "minimum": 0, "maximum": 600_000},
    "retry_max_backoff_ms": {"default": 5000, "type": "integer", "minimum": 0, "maximum": 3_600_000},
    "retry_unknown_effects": {"default": False, "type": "boolean"},
    "organize_mode": {"default": "check_only", "type": "string", "enum": ["off", "check_only", "on_start", "command"]},
    "organize_run_on_first_open": {"default": False, "type": "boolean"},
    "organize_lossless_only": {"default": True, "type": "boolean"},
    "unknown_fields": {"default": "reject", "type": "string", "enum": ["reject", "drop", "preserve"]},
}

# Explicit host wiring map.  Changing TaskEngine/RecordStore files is outside
# the 10-08 compatibility patch; this table prevents an unused normalized
# setting from being mistaken for a runtime guarantee.  Values are descriptive
# and deterministic, and are exposed by config_wiring().
CONFIG_WIRING: dict[str, dict[str, str]] = {
    "page_cache_entries": {"consumer": "RecordStore(config=...)", "status": "wired_only_when_config_object_is_passed", "mapping": "page_cache_entries -> BoundedReadCache capacity"},
    "max_validation_errors": {"consumer": "validate()", "status": "option_not_automatically_injected", "mapping": "caller passes max_errors=max_validation_errors"},
    "max_json_bytes": {"consumer": "parse_json_strict/tree limits", "status": "not_globally_wired", "mapping": "caller passes max_bytes explicitly; RecordStore/TaskEngine keep their parser defaults"},
    "max_json_depth": {"consumer": "parse_json_strict/tree limits", "status": "not_globally_wired", "mapping": "caller passes max_depth explicitly; TaskEngine/RecordStore do not receive config"},
    "max_steps": {"consumer": "TaskEngine budget", "status": "per_task_only_not_global_config", "mapping": "normalize config -> task.budget.max_steps before submit"},
    "max_effects": {"consumer": "TaskEngine budget", "status": "per_task_only_not_global_config", "mapping": "normalize config -> task.budget.max_effects before submit"},
    "max_recomputed_steps": {"consumer": "TaskEngine budget", "status": "per_task_only_not_global_config", "mapping": "same canonical name under task.budget"},
    "max_supplement_rounds": {"consumer": "TaskEngine/preparation", "status": "alias_mapping_not_global", "mapping": "max_supplement_rounds -> task.budget.max_supplements or preparation max_supplements"},
    "max_external_requests": {"consumer": "TaskEngine budget", "status": "alias_mapping_not_global", "mapping": "max_external_requests -> task.budget.max_external_effects"},
    "max_corrections_per_problem": {"consumer": "TaskEngine budget", "status": "per_task_only_not_global_config", "mapping": "same canonical name under task.budget"},
    "max_total_correction_rounds": {"consumer": "TaskEngine budget", "status": "alias_mapping_not_global", "mapping": "max_total_correction_rounds -> task.budget.max_total_corrections"},
    "retry_max_attempts": {"consumer": "TaskEngine retry policy", "status": "explicit_policy_mapping_required", "mapping": "retry_max_attempts -> retry_policy.max_attempts; engine constructor retry_policy/retry only"},
    "retry_backoff_ms": {"consumer": "TaskEngine retry policy", "status": "not_safely_wired_unit_gap", "mapping": "milliseconds cannot be assigned to logical-step base_backoff without a clock conversion"},
    "retry_max_backoff_ms": {"consumer": "TaskEngine retry policy", "status": "not_safely_wired_unit_gap", "mapping": "milliseconds cannot be assigned to logical-step max_backoff without a clock conversion"},
    "retry_unknown_effects": {"consumer": "TaskEngine receipt/retry", "status": "not_wired", "mapping": "unknown receipt behavior remains task-engine policy; no global config parameter exists"},
    "organize_mode": {"consumer": "adapters.organize_shift", "status": "caller_option_only", "mapping": "pass mode explicitly; no process-wide config object"},
    "organize_run_on_first_open": {"consumer": "adapters/storage caller", "status": "not_globally_wired", "mapping": "host must invoke organize explicitly"},
    "organize_lossless_only": {"consumer": "adapters.organize_shift", "status": "caller_option_only", "mapping": "pass lossless_only explicitly"},
    "storage_root": {"consumer": "RecordStore/TaskEngine root", "status": "constructor_mapping_required", "mapping": "storage_root -> RecordStore(root) or TaskEngine(root)"},
    "main_json_path": {"consumer": "storage layout", "status": "not_wired", "mapping": "RecordStore derives category paths from root; arbitrary main_json_path is not consumed"},
    "increment_jsonl_path": {"consumer": "storage layout", "status": "not_wired", "mapping": "RecordStore derives .inc path; arbitrary increment_jsonl_path is not consumed"},
    "index_path": {"consumer": "storage layout", "status": "not_wired", "mapping": "RecordStore derives rebuildable index path; arbitrary index_path is not consumed"},
    "read_chunk_bytes": {"consumer": "RecordStore reader", "status": "not_wired", "mapping": "no global chunk-size parameter; injected reader/call sites choose ranges"},
    "unknown_fields": {"consumer": "normalize_config/config_schema", "status": "wired", "mapping": "reject raises; drop omits unknown top-level keys; preserve retains them and selects an open-additionalProperties schema"},
    "schema_version": {"consumer": "normalize_config/schema", "status": "wired", "mapping": "only 1.0.0"},
}

CONFIG_ALIASES = {
    "cache_entries": "page_cache_entries",
    "run_on_first_open": "organize_run_on_first_open",
    "max_total_steps": "max_steps",
    "max_supplements": "max_supplement_rounds",
    "max_external_effects": "max_external_requests",
    "max_total_corrections": "max_total_correction_rounds",
}


def default_config() -> dict[str, Any]:
    """Return a fresh copy of all configuration defaults."""
    return {key: spec["default"] for key, spec in CONFIG_SPECS.items()}


def normalize_config(value: Any = None) -> dict[str, Any]:
    """Normalize a flat JSON configuration without environment lookups.

    Args:
        value: JSON object, or ``None`` for defaults.
    """
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise StableError("OBJECT_INVALID", "configuration must be a JSON object", "")
    if any(not isinstance(key, str) for key in value):
        raise StableError("CONFIG_KEY_INVALID", "configuration member names must be strings", "")
    requested_depth = value.get("max_json_depth", CONFIG_SPECS["max_json_depth"]["default"])
    requested_bytes = value.get("max_json_bytes", CONFIG_SPECS["max_json_bytes"]["default"])
    depth_spec = CONFIG_SPECS["max_json_depth"]
    bytes_spec = CONFIG_SPECS["max_json_bytes"]
    if isinstance(requested_depth, bool) or not isinstance(requested_depth, int) or not depth_spec["minimum"] <= requested_depth <= depth_spec["maximum"]:
        raise StableError("TYPE_MISMATCH" if not isinstance(requested_depth, int) or isinstance(requested_depth, bool) else "MINIMUM" if requested_depth < depth_spec["minimum"] else "MAXIMUM", "max_json_depth is outside its declared range", "/max_json_depth")
    if isinstance(requested_bytes, bool) or not isinstance(requested_bytes, int) or not bytes_spec["minimum"] <= requested_bytes <= bytes_spec["maximum"]:
        raise StableError("TYPE_MISMATCH" if not isinstance(requested_bytes, int) or isinstance(requested_bytes, bool) else "MINIMUM" if requested_bytes < bytes_spec["minimum"] else "MAXIMUM", "max_json_bytes is outside its declared range", "/max_json_bytes")
    _check_tree_limits(
        value,
        max_depth=requested_depth,
        max_nodes=DEFAULT_TREE_MAX_NODES,
        max_bytes=requested_bytes,
    )
    _reject_secret_keys(value)
    policy = value.get("unknown_fields", "reject")
    if not isinstance(policy, str) or policy not in {"reject", "drop", "preserve"}:
        raise StableError("CONFIG_UNKNOWN_POLICY_INVALID", "unknown_fields must be reject, drop or preserve", "/unknown_fields")

    normalized = default_config()
    unknown: dict[str, Any] = {}
    for raw_key in sorted(value):
        key = CONFIG_ALIASES.get(raw_key, raw_key)
        path = pointer_join("", raw_key)
        if key not in CONFIG_SPECS:
            if policy == "reject":
                raise StableError("FIELD_UNKNOWN", "unknown configuration field", path, details={"field": raw_key})
            if policy == "preserve":
                unknown[raw_key] = _sorted_json(value[raw_key])
            continue
        if raw_key in CONFIG_ALIASES and key in value and not _json_equal(value[raw_key], value[key]):
            raise StableError("CONFIG_ALIAS_CONFLICT", "alias and canonical field have different values", path, details={"canonical": key})
        normalized[key] = value[raw_key]

    for key in sorted(CONFIG_SPECS):
        spec = CONFIG_SPECS[key]
        if key not in value and not (key in CONFIG_ALIASES.values() and any(CONFIG_ALIASES.get(raw) == key and raw in value for raw in value)):
            normalized[key] = spec["default"]
        candidate = normalized[key]
        schema = _config_field_schema(spec)
        issues = validate(candidate, schema)
        if issues:
            first = issues[0]
            raise StableError(first["code"], first["message"], pointer_join("", key), details={"expected": first.get("details", {})})

    if normalized["retry_max_backoff_ms"] < normalized["retry_backoff_ms"]:
        raise StableError("CONFIG_RETRY_RANGE_INVALID", "retry_max_backoff_ms must be >= retry_backoff_ms", "/retry_max_backoff_ms")
    normalized.update(unknown)
    return _sorted_json(normalized)


def _config_field_schema(spec: dict[str, Any]) -> dict[str, Any]:
    """Build the small validation schema for one configuration field."""
    schema: dict[str, Any] = {}
    if "types" in spec:
        schema["type"] = spec["types"]
    elif "type" in spec:
        schema["type"] = spec["type"]
    for keyword in ("minimum", "maximum", "minLength", "enum"):
        if keyword in spec:
            schema[keyword] = spec[keyword]
    return schema


def _reject_secret_keys(value: Any, path: str = "") -> None:
    """Reject credential fields even when unknown fields are preserved."""
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise StableError("OBJECT_KEY_INVALID", "JSON object member names must be strings", path)
        for key in sorted(value):
            child_path = pointer_join(path, key)
            if str(key).lower() in SECRET_CONFIG_KEYS:
                raise StableError("SECRET_FIELD_FORBIDDEN", "credentials are not configuration inputs", child_path)
            _reject_secret_keys(value[key], child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _reject_secret_keys(child, pointer_join(path, index))


def _sorted_json(value: Any) -> Any:
    """Recursively sort object keys for deterministic serialized output."""
    if isinstance(value, dict):
        return {key: _sorted_json(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_json(item) for item in value]
    return value


def numeric_value_schema(kind: str | None = None) -> dict[str, Any]:
    """Return the supported Schema-subset definition for numeric-v1 values.

    ``kind`` may be decimal-v1, fixed-v1 or binary-v1; None returns the union.
    ``pattern`` is intentionally not used because this validator does not
    implement regular expressions.  Text shape/scale/base64 are checked by
    ``numeric_from_json`` during decode.
    """
    version = {"const": "numeric-v1"}
    decimal = {
        "type": "object",
        "required": ["$type", "$version", "value"],
        "properties": {
            "$type": {"const": "decimal-v1"}, "$version": version,
            "value": {"type": "string", "minLength": 1},
        },
        "additionalProperties": False,
    }
    fixed = {
        "type": "object",
        "required": ["$type", "$version", "value", "scale"],
        "properties": {
            "$type": {"const": "fixed-v1"}, "$version": version,
            "value": {"type": "string", "minLength": 1},
            "scale": {"type": "integer", "minimum": 0, "maximum": 18},
        },
        "additionalProperties": False,
    }
    binary_data = {
        "type": "object",
        "required": ["$type", "$version", "data"],
        "properties": {
            "$type": {"const": "binary-v1"}, "$version": version,
            "media_type": {"type": "string", "minLength": 1, "maxLength": 127},
            "data": {"type": "string"},
        },
        "additionalProperties": False,
    }
    binary_reference = {
        "type": "object",
        "required": ["$type", "$version", "uri", "sha256", "length"],
        "properties": {
            "$type": {"const": "binary-v1"}, "$version": version,
            "media_type": {"type": "string", "minLength": 1, "maxLength": 127},
            "uri": {"type": "string", "minLength": 1, "maxLength": 4096},
            "sha256": {"type": "string", "minLength": 64, "maxLength": 64},
            "length": {"type": "integer", "minimum": 0, "maximum": 16_777_216},
        },
        "additionalProperties": False,
    }
    kinds = {
        "decimal-v1": [decimal], "fixed-v1": [fixed],
        "binary-v1": [binary_data, binary_reference],
        None: [decimal, fixed, binary_data, binary_reference],
    }
    if kind not in kinds:
        raise StableError("JSON_VALUE_INVALID", "unsupported numeric schema kind", "/kind")
    branches = kinds[kind]
    return branches[0] if len(branches) == 1 else {"anyOf": branches}


def config_schema(policy: str = "reject") -> dict[str, Any]:
    """Return the policy-specific normalized configuration schema.

    ``reject`` and ``drop`` produce the closed shipped schema.  ``preserve``
    permits unknown top-level members while keeping every declared field's
    type/range constraints.  Nested unknown values remain arbitrary JSON data;
    callers that need a stricter extension registry must validate those
    extensions separately.  The returned schema is a fresh deep copy.
    """
    if policy not in {"reject", "drop", "preserve"}:
        raise StableError("CONFIG_UNKNOWN_POLICY_INVALID", "unknown_fields must be reject, drop or preserve", "/unknown_fields")
    schema = load_schema("config")
    if policy == "preserve":
        schema["additionalProperties"] = True
    return schema


def validate_normalized_config(value: Any, **options: Any) -> ValidationReport:
    """Normalize then validate with the schema selected by unknown_fields.

    This is the canonical way to prove that a preserved configuration is valid
    under its corresponding schema.  ``allow_additional`` is not needed and is
    rejected here to avoid letting a caller accidentally make ``reject`` or
    ``drop`` accept unknown fields.
    """
    if "allow_additional" in options:
        raise StableError("VALIDATION_LIMIT_INVALID", "validate_normalized_config selects additionalProperties from unknown_fields", "/options/allow_additional")
    normalized = normalize_config(value)
    return validate(normalized, config_schema(normalized["unknown_fields"]), **options)


def numeric_field_policy() -> dict[str, Any]:
    """Return the explicit numeric width/precision map and remaining gaps.

    This is a declaration, not an automatic rewrite of storage/task records.
    ``integer``/``checked_add``/``checked_mul`` are the required validators for
    exact counts; ``decimal_value``/numeric-v1 cover non-integer exact values.
    """
    return {
        "version": "numeric-field-policy-v1",
        "json_integer": {
            "representation": "arbitrary precision Python int; parser digit bound default 1000",
            "bool": "never accepted as integer",
            "default_business_width": "field-specific; no universal 64-bit coercion",
        },
        "frequency": {
            "type": "nonnegative integer or decimal string",
            "default_maximum": "2^64-1",
            "overflow": "error or explicit saturation; never wrap",
            "large_public_result": "decimal string above 2^53-1",
        },
        "rank_frequency": {
            "type": "nonnegative integer/decimal string",
            "default_maximum": "2^53-1 for checked_mul; callers must set final field bound",
            "remaining_gap": "weighted ranking/score formula and final width are not specified",
        },
        "decimal": {
            "representation": "decimal-v1 {value:string} or fixed-v1 {value:string,scale}",
            "coefficient_max_digits": 1000,
            "max_fractional_scale": 1000,
            "fixed_max_scale": 18,
            "rounding": "no implicit rounding; explicit decimal_round/divide policy; default division precision=34 half_even",
            "division_by_zero": "NUMBER_INVALID details.reason=division_by_zero",
        },
        "binary": {
            "representation": "binary-v1 data=canonical padded base64 or uri+sha256+length reference",
            "max_bytes": 16_777_216,
            "remaining_gap": "reference fetch authorization, content negotiation and streaming are host adapters",
        },
        "known_exact_integer_fields": [
            "budget.max_steps", "budget.max_effects", "budget.max_recomputed_steps",
            "budget.max_supplements", "budget.max_external_effects",
            "budget.max_corrections_per_problem", "budget.max_total_corrections",
            "config.read_chunk_bytes", "config.page_cache_entries", "config.max_json_bytes",
            "config.max_json_depth", "config.max_validation_errors", "config.max_steps",
            "config.max_effects", "queue.priority", "resource.observation_counts",
        ],
        "remaining_field_gaps": [
            "OpenAI temperature/top_p and model/provider-specific numeric ranges pass through as external JSON numbers; no canonical per-provider precision standard.",
            "Multimodal pixel/audio sample rates, normalized coordinates, weights and embedding/score fields lack a complete field-by-field decimal/fixed scale and rounding map.",
            "Spacetime units, dimensions, intervals and collision/ranking scores have pending formulas and precision rules; only explicit integer/discrete operations are exact.",
            "RecordStore/TaskEngine use contracts.parse_json for legacy records; its host-float compatibility remains for non-keyword fields. Migrating those call sites to parse_json_strict requires a schema/version migration and is outside the allowed file scope.",
            "Zig does not yet implement numeric-v1 wrappers or this Python tree API; shared vectors are reusable but not cross-language pass evidence.",
        ],
    }


def config_wiring() -> dict[str, Any]:
    """Return the explicit normalized-field to runtime-consumer mapping."""
    return {
        "schema_version": "config-wiring-v1",
        "normalization": "normalize_config is pure and environment-independent; normalization alone does not inject values into engines.",
        "fields": {key: dict(CONFIG_WIRING[key]) for key in sorted(CONFIG_WIRING)},
        "task_engine": {
            "wired": False,
            "reason": "TaskEngine has no config parameter and uses per-task budgets/retry_policy. Its file is intentionally unchanged by this patch.",
            "host_mapping": {
                "max_steps": "payload.budget.max_steps",
                "max_effects": "payload.budget.max_effects",
                "max_recomputed_steps": "payload.budget.max_recomputed_steps",
                "max_corrections_per_problem": "payload.budget.max_corrections_per_problem",
                "max_supplement_rounds": "payload.budget.max_supplements",
                "max_external_requests": "payload.budget.max_external_effects",
                "max_total_correction_rounds": "payload.budget.max_total_corrections",
                "retry_max_attempts": "retry_policy.max_attempts (constructor or task submission)",
            },
        },
        "record_store": {
            "wired_only_explicit_config": True,
            "supported_now": {"page_cache_entries": "RecordStore(config=normalized)"},
            "note": "Other normalized settings are retained for host adapters but do not change storage parser/read behavior unless explicitly passed.",
        },
        "remaining_unit_gap": "retry_backoff_ms/retry_max_backoff_ms are milliseconds while TaskEngine retry backoff uses logical steps; no global time conversion is defined.",
    }


def canonical_config_json(value: Any = None) -> str:
    """Serialize normalized configuration deterministically."""
    return canonical_json(normalize_config(value))


def load_error_catalog() -> dict[str, Any]:
    """Load the versioned stable error classification catalog."""
    value = parse_json_strict(ERROR_CATALOG_PATH.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not isinstance(value.get("categories"), dict) or not isinstance(value.get("codes"), dict):
        raise StableError("ERROR_CATALOG_INVALID", "error catalog must contain categories and codes", "/")
    return value


def classify_error(code_or_error: Any) -> dict[str, Any]:
    """Classify a known error code without trusting caller-provided retry flags.

    Unknown codes are explicitly ``known: false``, ``category: unknown``,
    ``retryable: false`` and ``human_required: true``.  This fail-safe default
    prevents a new or misspelled code from being treated as transient.
    """
    if isinstance(code_or_error, dict):
        code = code_or_error.get("code")
    elif hasattr(code_or_error, "code"):
        code = code_or_error.code
    else:
        code = code_or_error
    if not isinstance(code, str) or not code:
        code = "UNKNOWN"
    catalog = load_error_catalog()
    entry = catalog["codes"].get(code)
    if entry is None:
        # Fail closed in code: a catalog editing mistake must never make a
        # new or misspelled error code automatically retryable.
        return {
            "code": code,
            "known": False,
            "category": "unknown",
            "retryable": False,
            "human_required": True,
            "waiting_required": False,
            "correctable": False,
            "action": "human_review",
        }
    category_name = entry if isinstance(entry, str) else entry.get("category")
    category = catalog["categories"].get(category_name)
    if not isinstance(category, dict):
        raise StableError("ERROR_CATALOG_INVALID", "error code references an unknown category", "/codes", details={"code": code, "category": category_name})
    result = {
        "code": code,
        "known": True,
        "category": category_name,
        "retryable": bool(category.get("retryable", False)),
        "human_required": bool(category.get("human_required", False)),
        "waiting_required": bool(category.get("waiting_required", False)),
        "correctable": bool(category.get("correctable", False)),
        "action": str(category.get("action", "stop")),
    }
    if isinstance(entry, dict):
        for flag in ("retryable", "human_required", "waiting_required", "correctable"):
            if flag in entry:
                result[flag] = bool(entry[flag])
    return result


def apply_error_classification(error: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of an error object with catalog-authoritative flags."""
    if not isinstance(error, dict):
        raise StableError("OBJECT_INVALID", "error must be an object", "/error")
    classification = classify_error(error.get("code"))
    result = dict(error)
    result["retryable"] = classification["retryable"]
    result["human_required"] = classification["human_required"]
    result["classification"] = {
        "known": classification["known"],
        "category": classification["category"],
        "action": classification["action"],
    }
    return result


def _strict_pointer_tokens(pointer: Any, *, max_depth: int = DEFAULT_TREE_MAX_DEPTH) -> list[str]:
    """Parse RFC 6901 tokens, rejecting invalid tilde escapes and deep pointers."""
    if not isinstance(pointer, str):
        raise StableError("POINTER_INVALID", "JSON Pointer must be a string", "/pointer")
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise StableError("POINTER_INVALID", "JSON Pointer must start with '/'", pointer)
    raw_tokens = pointer[1:].split("/")
    if len(raw_tokens) > max_depth:
        raise StableError("JSON_DEPTH_LIMIT", "JSON Pointer exceeds the configured depth", pointer, details={"max_depth": max_depth})
    tokens = []
    for raw in raw_tokens:
        if not _valid_pointer_tilde(raw):
            raise StableError("POINTER_INVALID", "JSON Pointer contains an invalid tilde escape", pointer)
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _pointer_lookup(value: Any, tokens: list[str], *, path: str = "") -> dict[str, Any]:
    """Resolve parsed tokens and classify null/missing/type/bounds separately."""
    current = value
    traversed = path if path not in {"", "/"} else ""
    for token in tokens:
        traversed = _tree_child_path(traversed, token)
        if isinstance(current, dict):
            if token not in current:
                return {"status": "missing", "found": False, "value": None, "code": "POINTER_NOT_FOUND", "path": traversed, "message": "object member does not exist", "reason": "missing"}
            current = current[token]
        elif isinstance(current, list):
            if not _valid_array_token(token):
                return {"status": "path_type_error", "found": False, "value": None, "code": "POINTER_TYPE_ERROR", "path": traversed, "message": "array index token must be a nonnegatively numbered index", "reason": "path_type_error"}
            if len(token) > 20 or int(token) >= len(current):
                return {"status": "path_out_of_bounds", "found": False, "value": None, "code": "POINTER_NOT_FOUND", "path": traversed, "message": "array index is out of bounds", "reason": "path_out_of_bounds"}
            current = current[int(token)]
        else:
            return {"status": "path_type_error", "found": False, "value": None, "code": "POINTER_TYPE_ERROR", "path": traversed, "message": "cannot descend into a scalar or null", "reason": "path_type_error"}
    if current is None:
        return {"status": "null", "found": True, "value": None, "code": None, "path": traversed or path, "message": "present JSON null", "reason": "null"}
    return {"status": "value", "found": True, "value": current, "code": None, "path": traversed or path, "message": "value found", "reason": "value"}


def _tree_get_after_check(value: Any, pointer: str, *, max_depth: int) -> dict[str, Any]:
    """Resolve one pointer after the caller has charged the source tree once."""
    try:
        tokens = _strict_pointer_tokens(pointer, max_depth=max_depth)
    except StableError as exc:
        if exc.code != "POINTER_INVALID":
            raise
        return {"status": "pointer_invalid", "found": False, "value": None, "code": exc.code, "path": pointer if isinstance(pointer, str) else "", "message": exc.message, "reason": "pointer_invalid"}
    result = _pointer_lookup(value, tokens)
    result["path"] = pointer if pointer == "" else result["path"]
    return result


def tree_get(value: Any, pointer: str = "", *, max_depth: int = DEFAULT_TREE_MAX_DEPTH) -> dict[str, Any]:
    """Read one pointer and return a deterministic status object.

    Unlike :func:`pointer_resolve`, absence does not raise.  Resource-limit
    errors still raise; malformed pointer syntax returns ``pointer_invalid``.
    """
    _check_tree_limits(value, max_depth=max_depth, max_nodes=DEFAULT_TREE_MAX_NODES)
    return _tree_get_after_check(value, pointer, max_depth=max_depth)


def _filter_values_equal(left: Any, right: Any) -> bool:
    """Compare filter scalars with JSON bool/int and Decimal exactness."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float, Decimal)) and isinstance(right, (int, float, Decimal)):
        return left == right
    return type(left) is type(right) and left == right


def filter_tree(
    value: Any,
    pointers: Iterable[str] | None = None,
    *,
    where: dict[str, Any] | None = None,
    max_depth: int = DEFAULT_TREE_MAX_DEPTH,
    max_nodes: int = DEFAULT_TREE_MAX_NODES,
    max_bytes: int | None = DEFAULT_TREE_MAX_BYTES,
) -> list[dict[str, Any]]:
    """Filter/read selected nodes without evaluating expressions.

    With ``pointers``, return one pointer-status record per requested path in
    input order.  With declarative ``where``, walk the whole tree and return
    ``{pointer,value}`` records for objects matching fixed conditions:
    ``field``/``pointer`` + ``equals``/``in``/``exists``.  Exactly one mode is
    required.  Inputs and matched values are not mutated.
    """
    _check_tree_limits(value, max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)
    if (pointers is None) == (where is None):
        raise StableError("INPUT_INVALID", "filter_tree requires exactly one of pointers or where", "/filter")
    if pointers is not None:
        if isinstance(pointers, str):
            pointers = [pointers]
        if not isinstance(pointers, Iterable):
            raise StableError("INPUT_INVALID", "pointers must be an iterable of JSON Pointer strings", "/pointers")
        pointers = list(pointers)
        if len(pointers) > max_nodes:
            raise StableError("LIMIT_EXCEEDED", "pointer filter count exceeds max_nodes", "/pointers", details={"max_nodes": max_nodes})
        matches = []
        for index, pointer in enumerate(pointers):
            result = _tree_get_after_check(value, pointer, max_depth=max_depth)
            result["index"] = index
            matches.append(result)
        _check_tree_limits(matches, max_depth=max_depth + 2, max_nodes=max_nodes, max_bytes=max_bytes)
        return matches
    if not isinstance(where, dict):
        raise StableError("INPUT_INVALID", "where must be a declarative JSON object, not an expression", "/where")
    allowed = {"field", "pointer", "equals", "in", "exists"}
    operators = {"equals", "in", "exists"} & set(where)
    if set(where) - allowed or len(operators) != 1:
        raise StableError("INPUT_INVALID", "where supports field/pointer plus exactly one of equals/in/exists", "/where")
    if "field" in where and "pointer" in where:
        raise StableError("INPUT_INVALID", "where accepts field or pointer, not both", "/where")
    selector = where.get("pointer")
    if selector is None:
        field = where.get("field")
        if not isinstance(field, str) or not field:
            raise StableError("INPUT_INVALID", "where.field must be a nonempty string", "/where/field")
        selector = "/" + escape_pointer(field)
    tokens = _strict_pointer_tokens(selector, max_depth=max_depth)
    if "in" in where and (not isinstance(where["in"], list) or len(where["in"]) > 10_000):
        raise StableError("INPUT_INVALID", "where.in must be an array of at most 10000 choices", "/where/in")
    matches: list[dict[str, Any]] = []
    stack: list[tuple[Any, str]] = [(value, "")]
    while stack:
        current, path = stack.pop()
        if isinstance(current, dict):
            selected = _pointer_lookup(current, tokens)
            matched = False
            if selected["status"] in {"value", "null"}:
                if "equals" in where:
                    matched = _filter_values_equal(selected["value"], where["equals"])
                elif "in" in where:
                    matched = any(_filter_values_equal(selected["value"], choice) for choice in where["in"])
                else:
                    expected = where["exists"]
                    if not isinstance(expected, bool):
                        raise StableError("INPUT_INVALID", "where.exists must be boolean", "/where/exists")
                    matched = selected["found"] == expected
            elif "exists" in where:
                expected = where["exists"]
                if not isinstance(expected, bool):
                    raise StableError("INPUT_INVALID", "where.exists must be boolean", "/where/exists")
                matched = not selected["found"] if not expected else False
            if matched:
                matches.append({"pointer": path, "value": _clone_tree(current)})
            for key in sorted(current, reverse=True):
                stack.append((current[key], _tree_child_path(path, key)))
        elif isinstance(current, list):
            for index in range(len(current) - 1, -1, -1):
                stack.append((current[index], f"{path}/{index}"))
    _check_tree_limits(matches, max_depth=max_depth + 2, max_nodes=max_nodes, max_bytes=max_bytes)
    return matches


def update_tree(
    value: Any,
    pointer: str,
    new_value: Any,
    *,
    create_missing: bool = False,
    max_depth: int = DEFAULT_TREE_MAX_DEPTH,
    max_nodes: int = DEFAULT_TREE_MAX_NODES,
    max_bytes: int | None = DEFAULT_TREE_MAX_BYTES,
) -> Any:
    """Return a new tree with one pointer target replaced/created.

    Existing array indexes and object members can be replaced, including a
    present null.  Missing object members and missing object ancestors are
    created only with ``create_missing=True``; arrays are never extended and
    null/scalar parents are never silently replaced.  The input is untouched.
    """
    if not isinstance(create_missing, bool):
        raise StableError("INPUT_INVALID", "create_missing must be boolean", "/create_missing")
    _check_tree_limits(value, max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)
    _check_tree_limits(new_value, path="/new_value", max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)
    tokens = _strict_pointer_tokens(pointer, max_depth=max_depth)
    if not tokens:
        result = _clone_tree(new_value)
        _check_tree_limits(result, max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)
        return result
    result = _clone_tree(value)
    current = result
    traversed = ""
    for index, token in enumerate(tokens):
        last = index == len(tokens) - 1
        traversed = _tree_child_path(traversed, token)
        if isinstance(current, dict):
            if token not in current:
                if not create_missing:
                    raise StableError("POINTER_NOT_FOUND", "update target does not exist", traversed, details={"reason": "missing"})
                if last:
                    current[token] = _clone_tree(new_value)
                    break
                current[token] = {}
            child = current[token]
            if last:
                current[token] = _clone_tree(new_value)
                break
            if not isinstance(child, (dict, list)):
                raise StableError("POINTER_TYPE_ERROR", "cannot descend through scalar or null during update", traversed, details={"reason": "path_type_error"})
            current = child
        elif isinstance(current, list):
            if not _valid_array_token(token):
                raise StableError("POINTER_TYPE_ERROR", "array update index must be canonical digits", traversed, details={"reason": "path_type_error"})
            if len(token) > 20 or int(token) >= len(current):
                raise StableError("POINTER_NOT_FOUND", "array update index is out of bounds; append is forbidden", traversed, details={"reason": "path_out_of_bounds"})
            position = int(token)
            if last:
                current[position] = _clone_tree(new_value)
                break
            child = current[position]
            if not isinstance(child, (dict, list)):
                raise StableError("POINTER_TYPE_ERROR", "cannot descend through scalar or null during update", traversed, details={"reason": "path_type_error"})
            current = child
        else:
            raise StableError("POINTER_TYPE_ERROR", "cannot descend into scalar or null during update", traversed, details={"reason": "path_type_error"})
    _check_tree_limits(result, max_depth=max_depth, max_nodes=max_nodes, max_bytes=max_bytes)
    return result


# Stable public aliases for callers that use noun-first tree API names.
json_get = tree_get
get_pointer_status = tree_get
merge_tree = merge_json
merge_trees = merge_json
json_merge = merge_json
diff_trees = diff_json
json_diff = diff_json
filter_json = filter_tree
update_json = update_tree
json_filter = filter_tree
json_update = update_tree


__all__ = [
    "CONFIG_SPECS", "CONFIG_WIRING", "ValidationReport", "apply_error_classification",
    "canonical_config_json", "classify_error", "config_schema", "config_wiring",
    "default_config", "is_valid", "load_error_catalog", "load_schema",
    "normalize_config", "numeric_field_policy", "numeric_value_schema", "parse_json_strict", "pointer_join", "validate",
    "validate_normalized_config", "validate_named", "validate_or_raise", "validate_value",
    "tree_get", "json_get", "get_pointer_status", "merge_json", "merge_tree",
    "json_merge", "merge_trees", "diff_json", "json_diff", "diff_trees",
    "filter_tree", "filter_json", "json_filter", "update_tree", "update_json", "json_update",
    "DEFAULT_TREE_MAX_DEPTH", "DEFAULT_TREE_MAX_NODES", "DEFAULT_TREE_MAX_BYTES",
]
