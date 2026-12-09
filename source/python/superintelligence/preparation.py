"""Execution preparation: collection, slots, rules, readiness and versions.

This module implements the reusable preparation boundary described by
requirements 25-01 through 25-06, 30-16 and 10-12 and by architecture 3A
section 3.  It deliberately performs no network, clock, random or environment
access and does not execute rule expressions.  RecordStore access is through
the small ``get_many`` / ``get`` protocol, so callers can supply an explicit
store and only requested logical keys or record IDs are read.

The public result is JSON-compatible.  Inputs are deep-copied before being
merged or enriched; a null value, an absent member, a type error and an array
index failure remain distinct slot outcomes.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Iterable

from .contracts import (
    StableError,
    canonical_compare,
    canonical_json,
    content_hash,
    escape_pointer,
    integer,
    merge_json,
    parse_json,
)
from .util import clone, require_array, require_object, require_string

PREPARATION_VERSION = "1.0.0"
ACTIVE_STATUSES = {"valid", "active"}
DEFAULT_MAX_RULES = 10_000
DEFAULT_MAX_CONDITIONS = 100
DEFAULT_MAX_SLOTS = 1_000
DEFAULT_MAX_POINTER_DEPTH = 128
DEFAULT_MAX_QUERY_KEYS = 10_000

# Operators are data names only.  Their implementations below are fixed Python
# branches; operator text from a record is never eval'd or imported.
CONDITION_OPS = {
    "char_in", "text_in", "at_start", "at_end", "match_range",
    "equals", "not_equals", "exists", "not_exists", "type_is",
}
ACTION_OPS = {
    "add_candidate", "cut", "boundary", "mark", "stop", "stop_on_match",
}
RULE_STAGES = {
    "identify", "operation_required", "structure", "description", "trace",
}
MISSING_REASONS = {
    "not_found", "read_failed", "unverified", "version_incompatible",
    "slot_missing", "null", "type_error", "path_not_found",
    "path_out_of_bounds", "path_type_error", "pointer_invalid",
    "capability_unavailable", "user_required", "not_requested",
}

_CAPABILITY_ALIASES = {
    "segment": "segment",
    "segmentation": "segment",
    "text.segment": "segment",
    "text_segment": "segment",
    "spacetime.add": "spacetime.add",
    "spacetime_add": "spacetime.add",
    "add": "spacetime.add",
    "spacetime.+": "spacetime.add",
}

# ``degrade_if_missing`` marks optional knowledge whose absence is allowed but
# must still be visible.  It does not manufacture a frequency, POS or dimension.
_CAPABILITIES: dict[str, dict[str, Any]] = {
    "segment": {
        "aliases": ["segmentation", "text.segment", "text_segment"],
        "steps": [
            ("identify", ["input"]),
            ("collect.knowledge", ["knowledge"]),
            ("fill.input", ["input"]),
            ("fill.dictionary", ["knowledge:dictionary"]),
            ("fill.structure", ["knowledge:pos", "knowledge:hierarchy"]),
            ("collect.rules", ["rule"]),
            ("prepare.rules", ["rule"]),
            ("check.readiness", ["input", "knowledge", "rule", "logic", "policy"]),
            ("segment", ["input", "knowledge", "rule", "logic", "policy"]),
            ("validate.result", ["segment"]),
            ("memory.append", ["segment"]),
        ],
        "slots": [
            {
                "slot": "text", "category": "input", "kind": "text",
                "source": "input", "pointer": "/text", "target": "/text",
                "type": "string", "required": True, "stage": "operation_required",
                "impact": "block", "fields": ["text"],
            },
            {
                "slot": "dictionary", "category": "knowledge", "kind": "dictionary",
                "requirement_id": "knowledge:dictionary",
                "source": "record", "pointer": "/", "input_pointer": "/dictionary", "target": "/knowledge/dictionary",
                "type": "array", "many": True, "required": False, "stage": "operation_required",
                "impact": "degrade", "degrade_if_missing": True,
                "fields": ["key", "frequency", "language", "word_type", "corpus_id"],
            },
            {
                "slot": "pos", "category": "knowledge", "kind": "pos",
                "requirement_id": "knowledge:pos",
                "source": "record", "pointer": "/pos", "input_pointer": "/pos", "target": "/knowledge/pos",
                "type": "any", "required": False, "stage": "structure",
                "impact": "degrade", "degrade_if_missing": True,
                "fields": ["pos", "pos_candidates"],
            },
            {
                "slot": "hierarchy", "category": "knowledge", "kind": "hierarchy",
                "requirement_id": "knowledge:hierarchy",
                "source": "record", "pointer": "/hierarchy", "input_pointer": "/hierarchy", "target": "/knowledge/hierarchy",
                "type": "object", "required": False, "stage": "structure",
                "impact": "degrade", "degrade_if_missing": True,
                "fields": ["nodes"],
            },
            {
                "slot": "description", "category": "knowledge", "kind": "description",
                "source": "record", "pointer": "/description", "target": "/knowledge/descriptions",
                "type": "any", "required": False, "stage": "description",
                "impact": "none", "degrade_if_missing": False,
                "fields": ["description", "remarks", "examples"],
            },
            {
                "slot": "rules", "category": "rule", "kind": "segment",
                "source": "rule", "pointer": "/", "input_pointer": "/rules", "target": "/rules/segment",
                "type": "any", "required": False, "stage": "operation_required",
                "impact": "block", "degrade_if_missing": False,
                "fields": ["layers", "conditions", "actions"],
            },
        ],
        "knowledge": [
            {"requirement_id": "knowledge:dictionary", "kind": "dictionary", "required": False, "impact": "degrade"},
            {"requirement_id": "knowledge:pos", "kind": "pos", "required": False, "impact": "degrade"},
            {"requirement_id": "knowledge:hierarchy", "kind": "hierarchy", "required": False, "impact": "degrade"},
        ],
        "rules": [
            {"requirement_id": "rule:segment", "kind": "segment", "scenario": "segment", "required": False, "layers": [1, 2, 3]},
        ],
        "logic": [
            {"requirement_id": "logic:segment", "logic_id": "segmentation", "required": False, "entrypoint": "segment"},
        ],
        "memory": [
            {"requirement_id": "memory:run", "kind": "result", "required": False, "impact": "none", "source": "execution"},
        ],
        "dimensions": [],
        "policy_fields": ["normalization", "unknown_mode", "ambiguity_mode", "cross_bucket_policy"],
        "execution_step": "segment",
    },
    "spacetime.add": {
        "aliases": ["spacetime_add", "add", "spacetime.+"],
        "steps": [
            ("identify", ["input"]),
            ("collect.knowledge", ["knowledge"]),
            ("fill.a", ["input:a", "knowledge:a"]),
            ("fill.b", ["input:b", "knowledge:b"]),
            ("collect.rules", ["rule"]),
            ("prepare.rules", ["rule"]),
            ("check.dimensions", ["input:a", "input:b", "knowledge:dimension"]),
            ("check.readiness", ["input", "knowledge", "rule", "logic", "policy"]),
            ("spacetime.add", ["input", "knowledge", "rule", "logic", "policy"]),
            ("validate.result", ["spacetime.add"]),
            ("memory.append", ["spacetime.add"]),
        ],
        "slots": [
            {
                "slot": "a", "category": "input", "kind": "scene",
                "requirement_id": "knowledge:a",
                "source": "input", "pointer": "/a", "target": "/spacetime/a",
                "type": "object", "required": True, "stage": "operation_required",
                "impact": "block", "fields": ["dimension", "values", "value_type", "unit"],
            },
            {
                "slot": "b", "category": "input", "kind": "scene",
                "requirement_id": "knowledge:b",
                "source": "input", "pointer": "/b", "target": "/spacetime/b",
                "type": "object", "required": True, "stage": "operation_required",
                "impact": "block", "fields": ["dimension", "values", "value_type", "unit"],
            },
            {
                "slot": "side", "category": "input", "kind": "side",
                "source": "input", "pointer": "/side", "target": "/spacetime/side",
                "type": "string", "enum": ["time", "space"], "required": False,
                "stage": "operation_required", "impact": "degrade",
                "degrade_if_missing": False, "fields": ["side"],
            },
            {
                "slot": "overflow_policy", "category": "policy", "kind": "overflow",
                "source": "input", "pointer": "/overflow_policy", "target": "/policy/overflow_policy",
                "type": "any", "required": False, "stage": "operation_required",
                "impact": "block", "fields": ["overflow_policy", "min_value", "max_value"],
            },
            {
                "slot": "description", "category": "knowledge", "kind": "description",
                "source": "record", "pointer": "/attributes/description",
                "target": "/spacetime/descriptions", "type": "any", "required": False,
                "stage": "description", "impact": "none", "degrade_if_missing": False,
                "fields": ["attributes", "description", "remarks"],
            },
        ],
        "knowledge": [
            {"requirement_id": "knowledge:a", "kind": "scene", "role": "a", "required": False, "impact": "none"},
            {"requirement_id": "knowledge:b", "kind": "scene", "role": "b", "required": False, "impact": "none"},
            {"requirement_id": "knowledge:dimension", "kind": "dimension", "required": False, "impact": "none"},
        ],
        "rules": [
            {"requirement_id": "rule:spacetime.add", "kind": "spacetime", "scenario": "spacetime.add", "required": False, "layers": [1, 2, 3]},
        ],
        "logic": [
            {"requirement_id": "logic:spacetime", "logic_id": "spacetime", "required": False, "entrypoint": "add_subtract"},
        ],
        "memory": [
            {"requirement_id": "memory:run", "kind": "result", "required": False, "impact": "none", "source": "execution"},
        ],
        "dimensions": ["time.dimension", "space.dimension"],
        "policy_fields": ["overflow_policy", "min_value", "max_value", "side"],
        "execution_step": "spacetime.add",
    },
}


def _path_escape(token: Any) -> str:
    """Escape one JSON Pointer reference token."""
    return escape_pointer(str(token))


def _issue(
    code: str,
    reason: str,
    message: str,
    path: str = "",
    *,
    required: bool = False,
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic, JSON-serializable readiness issue."""
    return {
        "code": code,
        "reason": reason,
        "message": message,
        "path": path,
        "required": required,
        "retryable": retryable,
        "details": clone(details or {}),
    }


def _error_from_exception(exc: StableError, *, required: bool = False) -> dict[str, Any]:
    """Convert a storage/query failure without calling it absence."""
    data = exc.as_dict()
    reason = "read_failed"
    if exc.code == "RECORD_NOT_FOUND":
        reason = "not_found"
    elif exc.code == "KNOWLEDGE_VERSION_INCOMPATIBLE":
        reason = "version_incompatible"
    elif exc.code in {"RULE_SET_INVALID", "FIELD_TYPE_INVALID", "OBJECT_INVALID", "TYPE_MISMATCH", "SPEC_REQUIRED", "ARRAY_INVALID", "STRING_INVALID", "NUMBER_INVALID"}:
        reason = "invalid"
    return _issue(
        exc.code, reason, exc.message, exc.path,
        required=required, retryable=exc.retryable,
        details={**exc.details, "missing": clone(exc.missing)},
    )


def _identity(value: Any, field: str, path: str, *, required: bool = False) -> str | None:
    """Read a nonempty string identity without inventing one."""
    if value is None:
        if required:
            raise StableError("FIELD_REQUIRED", f"{field} is required", path)
        return None
    return require_string(value, path, allow_empty=False)


def _string_list(value: Any, path: str, *, allow_empty: bool = True) -> list[str]:
    """Normalize a string array or one string to a sorted unique array."""
    if value is None:
        return []
    raw = require_array(value, path) if isinstance(value, (list, tuple)) else [value]
    if not raw and not allow_empty:
        raise StableError("ARRAY_EMPTY", "array must not be empty", path)
    result = [require_string(item, f"{path}/{index}", allow_empty=False) for index, item in enumerate(raw)]
    return sorted(set(result))


def _normalize_requirement(raw: Any, index: int, default_category: str | None = None) -> dict[str, Any]:
    """Validate one explicit knowledge/rule/logic/memory requirement."""
    if isinstance(raw, str):
        raw = {"logical_key": raw}
    item = require_object(raw, f"/requirements/{index}")
    category = item.get("category", default_category or "knowledge")
    if category not in {"knowledge", "rule", "logic", "memory", "input", "policy", "capability"}:
        raise StableError("FIELD_TYPE_INVALID", "unsupported requirement category", f"/requirements/{index}/category")
    kind = item.get("kind", item.get("type"))
    if kind is not None:
        kind = require_string(kind, f"/requirements/{index}/kind", allow_empty=False)
    record_id = item.get("record_id", item.get("id"))
    if record_id is not None:
        record_id = _identity(record_id, "record_id", f"/requirements/{index}/record_id")
    keys = item.get("keys")
    logical_key = item.get("logical_key", item.get("key"))
    if keys is None:
        keys = [] if logical_key is None else [logical_key]
    keys = _string_list(keys, f"/requirements/{index}/keys")
    if logical_key is not None:
        keys = sorted(set(keys + [_identity(logical_key, "logical_key", f"/requirements/{index}/logical_key")]))
    if len(keys) > DEFAULT_MAX_QUERY_KEYS:
        raise StableError("LIMIT_EXCEEDED", "too many keys in one requirement", f"/requirements/{index}/keys")
    version = item.get("version", item.get("record_version"))
    if version is not None and isinstance(version, bool):
        raise StableError("FIELD_TYPE_INVALID", "version must be a string or integer", f"/requirements/{index}/version")
    if version is not None:
        version = str(version)
    required = item.get("required", True)
    if not isinstance(required, bool):
        raise StableError("FIELD_TYPE_INVALID", "required must be boolean", f"/requirements/{index}/required")
    raw_layers = item.get("layers") or []
    if not isinstance(raw_layers, (list, tuple)):
        raise StableError("FIELD_TYPE_INVALID", "layers must be an array", f"/requirements/{index}/layers")
    impact = item.get("impact", "block" if required else "degrade")
    if impact not in {"block", "degrade", "none"}:
        raise StableError("FIELD_TYPE_INVALID", "impact must be block, degrade or none", f"/requirements/{index}/impact")
    if not required and impact == "block":
        impact = "degrade"
    degrade_if_missing = item.get("degrade_if_missing", impact == "degrade")
    if not isinstance(degrade_if_missing, bool):
        raise StableError("FIELD_TYPE_INVALID", "degrade_if_missing must be boolean", f"/requirements/{index}/degrade_if_missing")
    fields = _string_list(item.get("fields"), f"/requirements/{index}/fields")
    requirement_id = item.get("requirement_id", item.get("id") if record_id is None else None)
    if requirement_id is None:
        identity = record_id or (keys[0] if len(keys) == 1 else None)
        if identity is None:
            identity = "anon-" + content_hash([category, kind, keys, fields, version, required])[:16]
        requirement_id = f"{category}:{kind or 'item'}:{identity}"
    requirement_id = _identity(requirement_id, "requirement_id", f"/requirements/{index}/requirement_id", required=True)
    steps = _string_list(item.get("affected_steps", item.get("steps")), f"/requirements/{index}/affected_steps")
    compatible_versions = _string_list(
        item.get("compatible_versions", item.get("accepted_versions")),
        f"/requirements/{index}/compatible_versions",
    )
    query = item.get("query")
    if query is not None:
        query = require_object(query, f"/requirements/{index}/query")
    return {
        "requirement_id": requirement_id,
        "category": category,
        "kind": kind,
        "logical_key": keys[0] if len(keys) == 1 else None,
        "keys": keys,
        "record_id": record_id,
        "version": version,
        "required": required,
        "impact": impact,
        "degrade_if_missing": degrade_if_missing,
        "fields": fields,
        "affected_steps": steps,
        "source": item.get("source"),
        "view": item.get("view", "default"),
        "allow_nondefault": item.get("allow_nondefault"),
        "compatible_versions": compatible_versions,
        "compatible_with": clone(item.get("compatible_with", {})),
        "query": clone(query),
        "scenario": item.get("scenario"),
        "role": item.get("role"),
        "layers": sorted({integer(layer, name="layer", path=f"/requirements/{index}/layers", minimum=1, maximum=7) for layer in raw_layers}),
        "logic_id": item.get("logic_id"),
        "entrypoint": item.get("entrypoint"),
        "runtime": item.get("runtime"),
        "source_sha256": item.get("source_sha256", item.get("logic_sha256")),
        "notes": clone(item.get("notes", item.get("description"))),
    }


def capability_name(capability: str | None = None, command: dict[str, Any] | None = None) -> str:
    """Resolve a capability alias without guessing from free-text notes."""
    if capability is None and isinstance(command, dict):
        capability = command.get("capability", command.get("operation"))
        if capability is None and isinstance(command.get("payload"), dict):
            capability = command["payload"].get("capability", command["payload"].get("operation"))
    if not isinstance(capability, str) or not capability:
        raise StableError("FIELD_REQUIRED", "capability is required", "/capability")
    normalized = _CAPABILITY_ALIASES.get(capability, capability)
    if normalized not in _CAPABILITIES:
        raise StableError("OPERATION_UNKNOWN", "capability is not registered for preparation", "/capability", details={"capability": capability})
    return normalized


def capability_spec(capability: str | None = None, *, command: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a deep copy of one versioned capability declaration."""
    name = capability_name(capability, command)
    return clone(_CAPABILITIES[name])


def _command_payload(command: Any) -> dict[str, Any]:
    """Accept either a payload or a five-field command envelope."""
    if command is None:
        return {}
    if isinstance(command, (str, bytes)):
        command = parse_json(command.decode("utf-8") if isinstance(command, bytes) else command)
    obj = require_object(command, "/command")
    payload = obj.get("payload")
    if isinstance(payload, dict) and any(key in obj for key in ("kind", "schema_version", "command_id", "capability", "operation")):
        return clone(payload)
    return clone(obj)


def build_collection_plan(
    capability: str | None = None,
    *,
    command: dict[str, Any] | None = None,
    requirements: Iterable[Any] | None = None,
    extra_requirements: Iterable[Any] | None = None,
    versions: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
    steps: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Build a deterministic collection plan for one capability.

    Explicit ``requirements`` are merged with the capability baseline.  A
    caller requirement with the same ``requirement_id`` extends fields/keys
    and can tighten optionality; it never silently replaces a required item
    with an optional one.  ``versions`` is keyed by requirement ID, logical key
    or record ID and only pins versions explicitly supplied by the caller.
    """
    name = capability_name(capability, command)
    spec = _CAPABILITIES[name]
    payload = _command_payload(command)
    if versions is None:
        versions = payload.get("versions", payload.get("version_pins", {}))
    if versions is None:
        versions = {}
    versions = require_object(versions, "/versions")
    if policy is None:
        supplied_policy = payload.get("policy")
        if supplied_policy is None:
            policy = {key: payload[key] for key in spec["policy_fields"] if key in payload}
        else:
            policy = supplied_policy
    policy = require_object(policy, "/policy")
    requested_steps = spec["steps"] if steps is None else steps
    normalized_steps = _normalize_steps(requested_steps)

    raw_requirements: list[tuple[Any, str]] = [(item, "knowledge") for item in spec["knowledge"]]
    raw_requirements.extend((item, "rule") for item in spec["rules"])
    raw_requirements.extend((item, "logic") for item in spec["logic"])
    raw_requirements.extend((item, "memory") for item in spec.get("memory", []))

    def add_explicit(value: Any, default_category: str) -> None:
        """Add one requirement, a list, or a category-keyed mapping."""
        if value is None:
            return
        if isinstance(value, dict) and not any(key in value for key in ("requirement_id", "id", "kind", "category", "record_id", "logical_key", "key", "keys")):
            for category, items in sorted(value.items()):
                if isinstance(items, dict):
                    items = [items]
                add_explicit(items, str(category))
            return
        if isinstance(value, dict) or isinstance(value, (str,)):
            value = [value]
        if not isinstance(value, (list, tuple)):
            raise StableError("FIELD_TYPE_INVALID", "requirements must be a list, object or category mapping", "/requirements")
        raw_requirements.extend((item, default_category) for item in value)

    if requirements is None:
        requirements = payload.get("requirements", payload.get("knowledge_requirements"))
    if extra_requirements is None:
        extra_requirements = payload.get("extra_requirements")
    add_explicit(requirements, "knowledge")
    add_explicit(extra_requirements, "knowledge")
    normalized = [
        _normalize_requirement(item, index, default_category)
        for index, (item, default_category) in enumerate(raw_requirements)
    ]
    merged: dict[str, dict[str, Any]] = {}
    for item in normalized:
        rid = item["requirement_id"]
        if rid not in merged:
            merged[rid] = item
            continue
        current = merged[rid]
        if current["category"] != item["category"]:
            raise StableError("CONFLICT_POLICY_INVALID", "requirement_id has conflicting categories", "/requirements", details={"requirement_id": rid})
        current["keys"] = sorted(set(current["keys"]) | set(item["keys"]))
        current["fields"] = sorted(set(current["fields"]) | set(item["fields"]))
        current["affected_steps"] = sorted(set(current["affected_steps"]) | set(item["affected_steps"]))
        current["compatible_versions"] = sorted(set(current["compatible_versions"]) | set(item["compatible_versions"]))
        current["required"] = current["required"] or item["required"]
        if current["impact"] == "none" or item["impact"] == "block":
            current["impact"] = "block" if current["required"] or item["required"] else item["impact"]
        current["degrade_if_missing"] = current["degrade_if_missing"] or item["degrade_if_missing"]
        for field in ("record_id", "version", "kind", "logical_key", "source", "view"):
            if current.get(field) is None and item.get(field) is not None:
                current[field] = item[field]
            elif field in {"record_id", "version"} and item.get(field) is not None and current.get(field) != item.get(field):
                raise StableError("CONFLICT_POLICY_INVALID", "conflicting explicit requirement versions", "/requirements", details={"requirement_id": rid, "field": field})
    items = [merged[key] for key in sorted(merged)]
    for item in items:
        if not item["affected_steps"]:
            item["affected_steps"] = [
                step["step_id"] for step in normalized_steps
                if _requirement_matches_uses(item, step["uses"])
            ]
        pin = versions.get(item["requirement_id"])
        if pin is None and item.get("logical_key") is not None:
            pin = versions.get(item["logical_key"])
        if pin is None and item.get("record_id") is not None:
            pin = versions.get(item["record_id"])
        if isinstance(pin, dict):
            if pin.get("record_id") is not None:
                item["record_id"] = _identity(pin["record_id"], "record_id", "/versions", required=True)
            for field in ("logic_id", "entrypoint", "runtime", "source_sha256"):
                if pin.get(field) is not None:
                    item[field] = pin[field]
            pin = pin.get("version", pin.get("record_version"))
        if pin is not None:
            item["version"] = str(pin)
        item["query"] = _query_for_requirement(item)
    plan = {
        "schema_version": PREPARATION_VERSION,
        "capability": name,
        "steps": normalized_steps,
        "requirements": items,
        "knowledge": [item for item in items if item["category"] == "knowledge"],
        "rules": [item for item in items if item["category"] == "rule"],
        "logic": [item for item in items if item["category"] == "logic"],
        "memory": [item for item in items if item["category"] == "memory"],
        "sources": [
            {
                "requirement_id": item["requirement_id"],
                "category": item["category"],
                "source": clone(item.get("source")),
                "record_id": item.get("record_id"),
                "requested_version": item.get("version"),
                "view": item.get("view"),
            }
            for item in items
        ],
        "dimensions": clone(spec["dimensions"]),
        "slots": clone(spec["slots"]),
        "policy": clone(policy),
        "policy_sha256": content_hash(policy),
        "compatibility": clone(payload.get("compatibility", {})),
        "execution_step": spec["execution_step"],
    }
    plan["plan_sha256"] = content_hash({key: value for key, value in plan.items() if key != "plan_sha256"})
    return plan


def _requirement_matches_uses(item: dict[str, Any], uses: list[str]) -> bool:
    """Return whether a step's declared uses consume one requirement."""
    rid = item["requirement_id"]
    category = item["category"]
    kind = item.get("kind")
    candidates = {rid, category}
    if kind:
        candidates.add(category + ":" + kind)
        candidates.add(kind)
    return any(use in candidates or use == category for use in uses)


def _normalize_steps(raw_steps: Iterable[Any]) -> list[dict[str, Any]]:
    """Normalize linear step declarations and their dependency edges."""
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_steps):
        if isinstance(raw, str):
            raw = {"step_id": raw}
        elif isinstance(raw, (list, tuple)) and len(raw) == 2 and isinstance(raw[0], str):
            raw = {"step_id": raw[0], "uses": raw[1]}
        step = require_object(raw, f"/steps/{index}")
        step_id = _identity(step.get("step_id", step.get("id")), "step_id", f"/steps/{index}/step_id", required=True)
        if step_id in seen:
            raise StableError("CONFLICT_POLICY_INVALID", "duplicate step_id", f"/steps/{index}/step_id")
        seen.add(step_id)
        uses = _string_list(step.get("uses", step.get("requires")), f"/steps/{index}/uses")
        depends_on = _string_list(step.get("depends_on"), f"/steps/{index}/depends_on")
        if not depends_on and index:
            depends_on = [result[-1]["step_id"]]
        result.append({
            "step_id": step_id,
            "uses": uses,
            "depends_on": depends_on,
            "checkpoint": clone(step.get("checkpoint")),
        })
    for step in result:
        unknown = set(step["depends_on"]) - seen
        if unknown:
            raise StableError("FIELD_REQUIRED", "step dependency does not exist", "/steps", details={"step_id": step["step_id"], "depends_on": sorted(unknown)})
    return result


def _query_for_requirement(item: dict[str, Any]) -> dict[str, Any] | None:
    """Build only an exact-key or explicit-ID query, never an all-key scan."""
    if item["category"] not in {"knowledge", "rule", "logic", "memory"}:
        return None
    if item["query"] is not None:
        return clone(item["query"])
    if item["category"] == "memory":
        memory_id = item["record_id"]
        seq = None
        if memory_id is None:
            return None
        if re.fullmatch(r"[1-9][0-9]*", memory_id):
            seq = int(memory_id)
            memory_id = None
        return {"operation": "get_memory", "seq": seq, "memory_id": memory_id, "version": item["version"]}
    if item["record_id"] is not None:
        return {
            "operation": "get",
            "category": item["category"],
            "record_id": item["record_id"],
            "version": item["version"],
            "view": "explicit",
        }
    if item["keys"]:
        if item["version"] is not None and len(item["keys"]) == 1:
            return {
                "operation": "query_exact_version",
                "category": item["category"],
                "logical_key": item["keys"][0],
                "version": item["version"],
                "view": "all",
            }
        return {
            "operation": "get_many",
            "category": item["category"],
            "keys": list(item["keys"]),
            "view": item["view"],
            "version": None,
        }
    return None


def slot_definitions(
    capability: str | None = None,
    *,
    plan: dict[str, Any] | None = None,
    extra_slots: Iterable[Any] | None = None,
) -> list[dict[str, Any]]:
    """Return normalized unified slot definitions for a capability."""
    if plan is None:
        plan = build_collection_plan(capability)
    definitions = [_normalize_slot(raw, index) for index, raw in enumerate(plan.get("slots", []))]
    if extra_slots is not None:
        definitions.extend(_normalize_slot(raw, len(definitions) + index) for index, raw in enumerate(extra_slots))
    merged: dict[str, dict[str, Any]] = {}
    for slot in definitions:
        name = slot["slot"]
        if name in merged:
            current = merged[name]
            if current["pointer"] != slot["pointer"] or current["category"] != slot["category"]:
                raise StableError("CONFLICT_POLICY_INVALID", "duplicate slot has conflicting mapping", "/slots", details={"slot": name})
            current["required"] = current["required"] or slot["required"]
            current["fields"] = sorted(set(current["fields"]) | set(slot["fields"]))
        else:
            merged[name] = slot
    return [merged[name] for name in sorted(merged)]


def _normalize_slot(raw: Any, index: int) -> dict[str, Any]:
    """Validate a kind + source pointer + type + target mapping declaration."""
    if isinstance(raw, str):
        raw = {"slot": raw}
    item = require_object(raw, f"/slots/{index}")
    name = _identity(item.get("slot", item.get("name")), "slot", f"/slots/{index}/slot", required=True)
    pointer = item.get("pointer", item.get("source_pointer", item.get("field_path", item.get("path"))))
    if pointer is None:
        pointer = "/" + _path_escape(name)
    if not isinstance(pointer, str):
        raise StableError("POINTER_INVALID", "source pointer must be a string", f"/slots/{index}/pointer")
    target = item.get("target", item.get("target_path"))
    if target is None:
        target = "/slots/" + name
    if not isinstance(target, str) or not target.startswith("/"):
        raise StableError("POINTER_INVALID", "target must be a non-root JSON Pointer", f"/slots/{index}/target")
    value_type = item.get("type", item.get("value_type", "any"))
    if value_type not in {"any", "object", "array", "string", "integer", "number", "boolean"}:
        raise StableError("FIELD_TYPE_INVALID", "unsupported slot type", f"/slots/{index}/type")
    source = item.get("source", "auto")
    if source not in {"auto", "input", "record", "rule", "memory", "value"}:
        raise StableError("FIELD_TYPE_INVALID", "unsupported slot source", f"/slots/{index}/source")
    stage = item.get("stage", "operation_required")
    if stage not in RULE_STAGES:
        raise StableError("FIELD_TYPE_INVALID", "invalid slot filling stage", f"/slots/{index}/stage")
    category = item.get("category", "knowledge")
    if category not in {"knowledge", "rule", "logic", "memory", "input", "policy"}:
        raise StableError("FIELD_TYPE_INVALID", "unsupported slot category", f"/slots/{index}/category")
    required = item.get("required", False)
    if not isinstance(required, bool):
        raise StableError("FIELD_TYPE_INVALID", "required must be boolean", f"/slots/{index}/required")
    nullable = item.get("nullable", not required)
    if not isinstance(nullable, bool):
        raise StableError("FIELD_TYPE_INVALID", "nullable must be boolean", f"/slots/{index}/nullable")
    enum = item.get("enum")
    if enum is not None:
        enum = require_array(enum, f"/slots/{index}/enum")
    many = item.get("many", False)
    if not isinstance(many, bool):
        raise StableError("FIELD_TYPE_INVALID", "many must be boolean", f"/slots/{index}/many")
    degrade_if_missing = item.get("degrade_if_missing", False)
    if not isinstance(degrade_if_missing, bool):
        raise StableError("FIELD_TYPE_INVALID", "degrade_if_missing must be boolean", f"/slots/{index}/degrade_if_missing")
    fields = _string_list(item.get("fields"), f"/slots/{index}/fields")
    return {
        "slot": name,
        "category": category,
        "kind": item.get("kind"),
        "source": source,
        "pointer": pointer,
        "target": target,
        "type": value_type,
        "required": required,
        "nullable": nullable,
        "many": many,
        "stage": stage,
        "impact": item.get("impact", "block" if required else "degrade"),
        "degrade_if_missing": degrade_if_missing,
        "fields": fields,
        "enum": clone(enum),
        "record_id": item.get("record_id"),
        "logical_key": item.get("logical_key", item.get("key")),
        "input_pointer": item.get("input_pointer"),
        "source_name": item.get("source_name", item.get("source_record")),
        "requirement_id": item.get("requirement_id", f"{item.get('category', 'knowledge')}:{item.get('kind')}" if item.get("kind") else None),
        "affected_steps": _string_list(item.get("affected_steps", item.get("steps")), f"/slots/{index}/affected_steps"),
    }


def _pointer_tokens(pointer: str, path: str = "/pointer") -> list[str]:
    """Parse an RFC 6901 pointer without evaluating an expression."""
    if not isinstance(pointer, str):
        raise StableError("POINTER_INVALID", "JSON Pointer must be a string", path)
    if pointer in {"", "/"}:
        return []
    if not pointer.startswith("/"):
        raise StableError("POINTER_INVALID", "JSON Pointer must start with '/'", path)
    if pointer.count("/") > DEFAULT_MAX_POINTER_DEPTH:
        raise StableError("JSON_DEPTH_LIMIT", "JSON Pointer exceeds the configured depth", path)
    return [token.replace("~1", "/").replace("~0", "~") for token in pointer[1:].split("/")]


def resolve_pointer(value: Any, pointer: str) -> dict[str, Any]:
    """Resolve a pointer and distinguish null, absence and index failures.

    The returned ``status`` is one of ``value``, ``null``, ``missing``,
    ``path_out_of_bounds``, ``path_type_error`` or ``pointer_invalid``.
    ``code`` retains the repository's stable error vocabulary.
    """
    try:
        tokens = _pointer_tokens(pointer)
    except StableError as exc:
        return {"status": "pointer_invalid", "found": False, "value": None, "code": exc.code, "path": pointer, "message": exc.message}
    current = value
    traversed = ""
    for token in tokens:
        traversed += "/" + _path_escape(token)
        if isinstance(current, dict):
            if token not in current:
                return {"status": "missing", "found": False, "value": None, "code": "POINTER_NOT_FOUND", "path": traversed, "message": "object member does not exist"}
            current = current[token]
        elif isinstance(current, list):
            if not re.fullmatch(r"0|[1-9][0-9]*", token):
                return {"status": "path_type_error", "found": False, "value": None, "code": "POINTER_TYPE_ERROR", "path": traversed, "message": "array index token must be a nonnegatively numbered index"}
            if int(token) >= len(current):
                return {"status": "path_out_of_bounds", "found": False, "value": None, "code": "POINTER_NOT_FOUND", "path": traversed, "message": "array index is out of bounds"}
            current = current[int(token)]
        else:
            return {"status": "path_type_error", "found": False, "value": None, "code": "POINTER_TYPE_ERROR", "path": traversed, "message": "cannot descend into a scalar"}
    if current is None:
        return {"status": "null", "found": True, "value": None, "code": None, "path": pointer, "message": "present JSON null"}
    return {"status": "value", "found": True, "value": current, "code": None, "path": pointer, "message": "value found"}


def _json_type_matches(value: Any, expected: str) -> bool:
    """Check the declared JSON type; bool is not treated as an integer."""
    if expected == "any":
        return True
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return False


def _record_view(record: Any) -> tuple[Any, dict[str, Any]]:
    """Unwrap a record/query-result payload and retain authoritative metadata."""
    if record is None:
        return None, {}
    if hasattr(record, "read"):
        record = record.read()
    if isinstance(record, (str, bytes)):
        record = parse_json(record.decode("utf-8") if isinstance(record, bytes) else record)
    if not isinstance(record, dict):
        return record, {}
    envelope = record
    nested = record.get("record")
    if isinstance(nested, dict):
        envelope = nested
    metadata = {
        key: clone(record[key])
        for key in ("record_id", "record_version", "logical_key", "received_seq", "validation_status", "source", "file", "offset", "end_offset", "coordinates", "raw_sha256")
        if key in record
    }
    for key in ("record_id", "id", "record_version", "version", "validation_status", "status", "source", "logical_key", "received_seq", "content_hash", "enabled", "flags", "file", "offset", "end_offset", "coordinates"):
        if key in envelope and key not in metadata:
            metadata[key] = clone(envelope[key])
    if "record_id" not in metadata and "id" in metadata:
        metadata["record_id"] = metadata["id"]
    if "record_version" not in metadata and "version" in metadata:
        metadata["record_version"] = metadata["version"]
    payload = envelope.get("payload")
    if isinstance(payload, dict):
        view = clone(payload)
        for key, value in metadata.items():
            if key in {"record_id", "record_version", "validation_status", "status", "source", "logical_key", "received_seq", "content_hash"} or key not in view:
                view[key] = clone(value)
        return view, metadata
    view = clone(envelope)
    if isinstance(nested, dict):
        # Query-wrapper fields are storage facts, not business payload.  Do
        # not copy the wrapper's ``record`` member recursively into the view.
        for key in ("record_id", "record_version", "validation_status", "logical_key", "received_seq", "coordinates"):
            if key in metadata:
                view[key] = clone(metadata[key])
    return view, metadata


def _assign_target(tree: dict[str, Any], pointer: str, value: Any) -> None:
    """Immutably fill a target tree, creating only missing object members."""
    tokens = _pointer_tokens(pointer, "/target")
    if not tokens:
        raise StableError("TARGET_PATH_INVALID", "target must not be the document root", "/target")
    current: Any = tree
    traversed = ""
    for index, token in enumerate(tokens[:-1]):
        traversed += "/" + _path_escape(token)
        if isinstance(current, dict):
            if token not in current:
                current[token] = {}
            child = current[token]
            if not isinstance(child, dict):
                raise StableError("TARGET_PATH_INVALID", "target parent exists and is not an object", traversed)
            current = child
        elif isinstance(current, list):
            raise StableError("TARGET_PATH_INVALID", "target creation cannot descend through an array", traversed)
        else:
            raise StableError("TARGET_PATH_INVALID", "target parent is not a container", traversed)
    last = tokens[-1]
    if not isinstance(current, dict):
        raise StableError("TARGET_PATH_INVALID", "target parent is not an object", pointer)
    if last in current:
        raise StableError("CONFLICT_POLICY_INVALID", "two slots target the same existing member", pointer, details={"target": pointer})
    current[last] = clone(value)


def fill_slots(
    definitions: Iterable[Any] | None = None,
    *,
    record: Any = None,
    input: Any = None,
    sources: dict[str, Any] | None = None,
    capability: str | None = None,
    plan: dict[str, Any] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Extract and type-check slots without modifying any source object.

    ``sources`` maps source names to records.  The special names ``input`` and
    ``record`` are initialized from the keyword arguments.  A definition may
    select a named source through ``source_record``/``source_name``; otherwise
    ``input`` slots read input and ``record``/``rule`` slots read the default
    record.  ``auto`` tries the selected record first and then input.
    """
    if definitions is None:
        definitions = slot_definitions(capability, plan=plan)
    normalized = [_normalize_slot(raw, index) for index, raw in enumerate(list(definitions))]
    if len(normalized) > DEFAULT_MAX_SLOTS:
        raise StableError("LIMIT_EXCEEDED", "too many slot definitions", "/slots")
    input_view = _command_payload(input) if input is not None else {}
    source_map: dict[str, Any] = {"input": input_view, "record": record}
    if sources:
        for name, value in sources.items():
            source_map[name] = value
    slots: dict[str, dict[str, Any]] = {}
    issues: list[dict[str, Any]] = []
    tree: dict[str, Any] = {}
    for definition in normalized:
        name = definition["slot"]
        source_name = definition.get("source_name", definition.get("record_id"))
        if source_name is None and definition.get("requirement_id") in source_map:
            selected_source = source_map[definition["requirement_id"]]
            if definition["many"] or not isinstance(selected_source, list):
                source_name = definition["requirement_id"]
        if source_name is None:
            if definition["source"] == "input" or definition["category"] in {"input", "policy"}:
                source_name = "input"
            elif definition["source"] == "value":
                source_name = "value"
            else:
                source_name = "record"
        source_available = True
        if source_name == "input":
            root: Any = input_view
            record_ref: dict[str, Any] = {}
        elif source_name == "value":
            root = definition.get("value")
            record_ref = {}
        elif source_name == "record" and definition.get("requirement_id") in source_map:
            source_name = definition["requirement_id"]
        elif isinstance(source_map.get(str(source_name)), list) and definition["many"]:
            raw_sources = source_map[str(source_name)]
            views = []
            refs = []
            for raw_item in raw_sources:
                view, ref = _record_view(raw_item)
                views.append(view)
                refs.append(ref)
            root = views
            record_ref = {"records": refs}
        elif isinstance(source_map.get(str(source_name)), list):
            raw_source = source_map[str(source_name)][-1] if source_map[str(source_name)] else None
            source_available = raw_source is not None
            root, record_ref = _record_view(raw_source)
        else:
            raw_source = source_map.get(str(source_name))
            source_available = raw_source is not None
            root, record_ref = _record_view(raw_source)
            if definition.get("logical_key") and isinstance(record_ref, dict) and record_ref.get("logical_key") is None:
                # A declared query key describes the lookup, not a fabricated
                # payload field; it is retained only in source_ref.
                record_ref["logical_key"] = definition["logical_key"]
        if not source_available:
            resolved = {"status": "missing", "found": False, "value": None, "code": "POINTER_NOT_FOUND", "path": definition["pointer"], "message": "source record was not supplied"}
        else:
            resolved = resolve_pointer(root, definition["pointer"])
        if resolved["status"] == "missing" and definition.get("input_pointer") and source_name != "input":
            inline = resolve_pointer(input_view, definition["input_pointer"])
            if inline["status"] in {"value", "null"}:
                resolved = inline
                source_name = "input"
                record_ref = {}
        if (
            resolved["status"] == "missing" and source_name == "input"
            and definition.get("requirement_id") in source_map
        ):
            # Inline input has precedence; absent A/B may be supplied by an
            # explicitly selected knowledge record without treating the
            # missing inline field as a type error.
            raw_source = source_map[definition["requirement_id"]]
            if isinstance(raw_source, list) and raw_source:
                raw_source = raw_source[-1]
            root, record_ref = _record_view(raw_source)
            source_name = definition["requirement_id"]
            resolved = resolve_pointer(root, definition["pointer"])
            if resolved["status"] == "missing" and definition["pointer"] in {"/a", "/b"} and isinstance(root, dict) and ("dimension" in root or "time" in root or "space" in root):
                resolved = {"status": "value", "found": True, "value": root, "code": None, "path": "", "message": "direct scene record"}
        status = resolved["status"]
        value = resolved["value"]
        if status == "value" and definition["many"]:
            value = clone(value) if isinstance(value, list) else [clone(value)]
        issue: dict[str, Any] | None = None
        if status == "null" and definition["required"]:
            issue = _issue("REQUIRED_MISSING", "null", "required slot is present but null", resolved["path"], required=True, details={"slot": name})
        elif status == "value" and not _json_type_matches(value, definition["type"]):
            status = "type_error"
            issue = _issue(
                "TYPE_MISMATCH", "type_error", "slot value has the wrong JSON type",
                resolved["path"], required=definition["required"],
                details={"slot": name, "expected": definition["type"], "actual": type(value).__name__},
            )
        elif status == "value" and definition["enum"] is not None and value not in definition["enum"]:
            status = "type_error"
            issue = _issue(
                "TYPE_MISMATCH", "enum_mismatch", "slot value is outside the declared enum",
                resolved["path"], required=definition["required"],
                details={"slot": name, "allowed": definition["enum"]},
            )
        elif status == "null" and not definition["nullable"]:
            issue = _issue("TYPE_MISMATCH", "null", "present null is not allowed for this optional non-nullable slot", resolved["path"], required=False, details={"slot": name})
        elif status == "missing":
            issue = _issue(
                "REQUIRED_MISSING" if definition["required"] else "KNOWLEDGE_MISSING",
                "slot_missing", "required slot is absent" if definition["required"] else "optional slot is absent",
                resolved["path"], required=definition["required"],
                details={"slot": name, "missing_status": status, "impact": definition["impact"]},
            )
        elif status in {"path_out_of_bounds", "path_type_error", "pointer_invalid"}:
            issue = _issue(
                resolved["code"], status, resolved["message"], resolved["path"],
                required=definition["required"], details={"slot": name},
            )
        if issue is not None:
            issues.append(issue)
        filled = status == "value" or (status == "null" and definition["nullable"] and not definition["required"])
        entry = {
            "slot": name,
            "category": definition["category"],
            "kind": definition["kind"],
            "stage": definition["stage"],
            "required": definition["required"],
            "many": definition["many"],
            "status": status,
            "filled": filled,
            "value": clone(value) if filled else None,
            "source": source_name,
            "source_pointer": definition["pointer"],
            "source_resolved_path": resolved["path"],
            "target": definition["target"],
            "type": definition["type"],
            "impact": definition["impact"],
            "degrade_if_missing": definition["degrade_if_missing"],
            "fields": list(definition["fields"]),
            "affected_steps": list(definition["affected_steps"]),
            "record_ref": clone(record_ref),
        }
        slots[name] = entry
        if filled:
            _assign_target(tree, definition["target"], value)
    if strict and any(item["required"] and not item["filled"] for item in slots.values()):
        first = next(issue for issue in issues if issue["required"])
        raise StableError(first["code"], first["message"], first["path"], missing=[{"slot": name} for name, item in slots.items() if item["required"] and not item["filled"]], details=first["details"])
    ordered = {name: slots[name] for name in sorted(slots)}
    return {
        "slots": ordered,
        "values": {name: clone(entry["value"]) for name, entry in ordered.items() if entry["filled"]},
        "tree": tree,
        "issues": issues,
        "fill_order": [name for name, _ in sorted(slots.items(), key=lambda pair: ({"identify": 0, "operation_required": 1, "structure": 2, "description": 3, "trace": 4}[pair[1]["stage"]], pair[0]))],
        "input_sha256": content_hash(input_view),
    }


def merge_tree(base: Any, patch: Any, **options: Any) -> Any:
    """Delegate to the shared bounded, immutable JSON merge.

    Keeping this alias is important: an earlier local implementation cloned
    newly inserted subtrees without counting/checking their depth and could
    bypass the tree limits.  ``None`` still replaces rather than deletes.
    """
    options.setdefault("max_depth", DEFAULT_MAX_POINTER_DEPTH)
    return merge_json(base, patch, **options)


def _rule_document(raw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """Unwrap a rule set envelope and its record metadata.

    RecordStore retains the exact caller input under ``original_record`` and
    adds audit fields around it.  Rule validation sees that original business
    document; version/status/source stay on the outer metadata mapping.
    """
    view, metadata = _record_view(raw)
    if not isinstance(view, dict):
        raise StableError("RULE_SET_INVALID", "rule set must be a JSON object", "/rules")
    original = view.get("original_record")
    if isinstance(original, dict):
        view = clone(original)
    if isinstance(view.get("payload"), dict):
        view = view["payload"]
    return view, metadata


def _rule_layers(document: dict[str, Any]) -> list[tuple[int, dict[str, Any], dict[str, Any]]]:
    """Yield declared layers; a flat rules array is one explicit layer 1."""
    unknown_document_fields = sorted(set(document) - _RULE_DOCUMENT_FIELDS)
    if unknown_document_fields:
        raise StableError("RULE_SET_INVALID", "unknown rule-set document field", f"/rules/{unknown_document_fields[0]}", details={"fields": unknown_document_fields})
    raw_layers = document.get("layers")
    if raw_layers is None:
        if "rule_id" in document or "conditions" in document or "actions" in document:
            raw_rules = [document]
        else:
            raw_rules = document.get("rules", [])
        if not isinstance(raw_rules, list):
            raise StableError("RULE_SET_INVALID", "rules must be an array", "/rules/rules")
        raw_layers = [{"layer": document.get("layer", 1), "priority": document.get("priority", 0), "enabled": document.get("enabled", True), "rules": raw_rules}]
    raw_layers = require_array(raw_layers, "/rules/layers")
    result = []
    for layer_index, raw_layer in enumerate(raw_layers):
        path = f"/rules/layers/{layer_index}"
        layer = require_object(raw_layer, path)
        number = integer(layer.get("layer", 1), name="layer", path=f"{path}/layer", minimum=1, maximum=7)
        if number > 3:
            raise StableError("SPEC_REQUIRED", "rule layers 4-7 are not specified", f"{path}/layer", details={"spec": "30-16", "layer": number})
        if "enabled" in layer and not isinstance(layer["enabled"], bool):
            raise StableError("RULE_SET_INVALID", "layer enabled must be boolean", f"{path}/enabled")
        priority = integer(layer.get("priority", 0), name="priority", path=f"{path}/priority", minimum=0)
        result.append((number, layer, {"path": path, "priority": priority, "index": layer_index}))
    return result


_RULE_DOCUMENT_FIELDS = {
    "schema_version", "kind", "id", "rule_id", "version", "ruleset_version",
    "name", "description", "metadata", "extensions", "source", "layers", "rules",
    "layer", "enabled", "priority", "scenario", "scenarios", "capabilities",
    "conditions", "condition", "actions", "action", "knowledge_versions",
    "dictionary_versions", "compatible_dictionary_versions", "compatible_versions",
    "compatible_with", "record_id", "record_version", "validation_status", "status",
}
_RULE_FIELDS = {
    "rule_id", "id", "version", "record_version", "layer", "priority",
    "scenario", "scenarios", "applies_to", "capabilities", "enabled",
    "conditions", "condition", "actions", "action", "stop_on_match",
    "description", "description_text", "remarks", "notes", "note", "examples",
    "metadata", "extensions", "compatible_versions",
    "compatible_knowledge_versions", "dictionary_versions",
    "compatible_dictionary_versions", "requires", "source", "record_id",
    "validation_status", "status", "tags", "action_name", "params",
}
_CONDITION_FIELDS = {
    "op", "operator", "type", "chars", "char", "values", "value", "texts",
    "text", "length", "range", "span", "start", "min", "end", "max",
    "path", "equals", "expected", "case_sensitive",
}
_ACTION_FIELDS = {
    "op", "operator", "type", "length", "text", "frequency", "pos",
    "language", "word_type", "corpus_id", "category", "cut", "mark", "name",
    "value", "path", "target", "candidate", "priority",
}


def _validate_operator_object(obj: dict[str, Any], path: str, *, action: bool) -> str:
    """Validate a finite declarative condition/action operator."""
    allowed_fields = _ACTION_FIELDS if action else _CONDITION_FIELDS
    unknown = sorted(set(obj) - allowed_fields)
    if unknown:
        raise StableError("RULE_SET_INVALID", "unknown fields in declarative operator", f"{path}/{unknown[0]}", details={"fields": unknown})
    op = obj.get("op", obj.get("operator", obj.get("type")))
    allowed = ACTION_OPS if action else CONDITION_OPS
    if not isinstance(op, str) or op not in allowed:
        raise StableError("RULE_SET_INVALID", "unknown or unregistered rule operator", f"{path}/op", details={"op": op, "allowed": sorted(allowed), "action": action})
    if not action and op in {"char_in", "text_in", "equals", "not_equals", "in"}:
        has_literal = any(key in obj for key in ("chars", "char", "values", "value", "texts", "text", "equals", "expected"))
        if not has_literal:
            raise StableError("RULE_SET_INVALID", "operator requires a literal comparison value", f"{path}/value")
    if not action and op == "match_range":
        if obj.get("range", obj.get("span")) is None and any(key not in obj for key in ("start", "end", "min", "max")):
            has_start = "start" in obj or "min" in obj
            has_end = "end" in obj or "max" in obj
            if not (has_start and has_end):
                raise StableError("RULE_SET_INVALID", "match_range requires start and end", path)
    return op


def _normalize_rule(
    raw: Any,
    *,
    layer: int,
    layer_priority: int,
    layer_enabled: bool,
    path: str,
    declaration_index: int,
    document: dict[str, Any],
    metadata: dict[str, Any],
    scenario: str | None,
    capability: str | None,
    explicit_nondefault: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Validate and normalize one rule, returning it or an exclusion issue."""
    rule = require_object(raw, path)
    unknown = sorted(set(rule) - _RULE_FIELDS)
    if unknown:
        raise StableError("RULE_SET_INVALID", "unknown rule field; executable scripts are not accepted", f"{path}/{unknown[0]}", details={"fields": unknown})
    rule_id = rule.get("rule_id", rule.get("id"))
    if rule_id is None:
        raise StableError("RULE_SET_INVALID", "rule_id is required; no identity was fabricated", f"{path}/rule_id")
    rule_id = require_string(rule_id, f"{path}/rule_id", allow_empty=False)
    enabled = rule.get("enabled", True)
    if not isinstance(enabled, bool):
        raise StableError("RULE_SET_INVALID", "rule enabled must be boolean", f"{path}/enabled")
    status = metadata.get("validation_status", rule.get("validation_status", rule.get("status")))
    if status is not None and str(status) not in ACTIVE_STATUSES:
        if not explicit_nondefault:
            return None, _issue(
                "KNOWLEDGE_REQUIRED", "unverified", "non-active rule was not selected for default execution",
                path, required=True, details={"rule_id": rule_id, "status": str(status)},
            )
    if not enabled or not layer_enabled:
        return None, None
    declared_version = rule.get("version", rule.get("record_version", metadata.get("record_version")))
    accepted_versions = _string_list(rule.get("compatible_versions"), f"{path}/compatible_versions")
    if accepted_versions and declared_version is not None and str(declared_version) not in accepted_versions:
        raise StableError("KNOWLEDGE_VERSION_INCOMPATIBLE", "rule version is outside its declared compatible set", f"{path}/compatible_versions", details={"rule_id": rule_id, "version": str(declared_version), "accepted_versions": accepted_versions})
    scenarios = rule.get("scenarios", rule.get("applies_to"))
    if scenarios is None:
        single = rule.get("scenario")
        scenarios = [] if single is None else [single]
    scenarios = _string_list(scenarios, f"{path}/scenarios")
    if scenario is not None and scenarios and scenario not in scenarios and "*" not in scenarios:
        return None, None
    capabilities = _string_list(rule.get("capabilities"), f"{path}/capabilities")
    if capability is not None and capabilities and capability not in capabilities and "*" not in capabilities:
        return None, None
    priority = integer(rule.get("priority", layer_priority), name="priority", path=f"{path}/priority", minimum=0)
    conditions = rule.get("conditions", rule.get("condition", []))
    if isinstance(conditions, dict):
        conditions = [conditions]
    conditions = require_array(conditions, f"{path}/conditions")
    if len(conditions) > DEFAULT_MAX_CONDITIONS:
        raise StableError("LIMIT_EXCEEDED", "rule condition count exceeds the configured maximum", f"{path}/conditions")
    condition_names = []
    for index, condition in enumerate(conditions):
        condition_path = f"{path}/conditions/{index}"
        condition = require_object(condition, condition_path)
        condition_names.append(_validate_operator_object(condition, condition_path, action=False))
    raw_actions = rule.get("actions", rule.get("action", []))
    if isinstance(raw_actions, (dict, str)):
        raw_actions = [raw_actions]
    raw_actions = require_array(raw_actions, f"{path}/actions")
    action_names = []
    for index, action in enumerate(raw_actions):
        action_path = f"{path}/actions/{index}"
        if isinstance(action, str):
            action = {"op": action}
        action = require_object(action, action_path)
        action_names.append(_validate_operator_object(action, action_path, action=True))
    if "stop_on_match" in rule and not isinstance(rule["stop_on_match"], bool):
        raise StableError("RULE_SET_INVALID", "stop_on_match must be boolean", f"{path}/stop_on_match")
    version = declared_version
    normalized = {
        "rule_id": rule_id,
        "version": str(version) if version is not None else None,
        "record_id": rule.get("record_id", metadata.get("record_id")),
        "layer": layer,
        "layer_priority": layer_priority,
        "priority": priority,
        "scenario": scenario or (scenarios[0] if len(scenarios) == 1 else "*"),
        "scenarios": scenarios,
        "capabilities": capabilities,
        "conditions": clone(conditions),
        "condition_ops": condition_names,
        "actions": clone(raw_actions),
        "action_ops": action_names,
        "stop_on_match": bool(rule.get("stop_on_match", "stop_on_match" in action_names)),
        "path": path,
        "declaration_index": declaration_index,
        "enabled": True,
        "experimental": str(status) not in ACTIVE_STATUSES if status is not None else False,
        "validation_status": str(status) if status is not None else None,
        "compatible_versions": accepted_versions,
        "compatible_with": clone(rule.get("compatible_with", {})),
        "compatible_knowledge_versions": _string_list(
            rule.get("compatible_knowledge_versions", rule.get("dictionary_versions", rule.get("compatible_dictionary_versions"))),
            f"{path}/compatible_knowledge_versions",
        ),
        "description": clone(rule.get("description", rule.get("remarks", rule.get("notes")))),
        "source": clone(metadata.get("source", rule.get("source"))),
    }
    normalized["rule_sha256"] = content_hash({key: value for key, value in normalized.items() if key not in {"rule_sha256", "path", "declaration_index"}})
    return normalized, None


def _check_rule_compatibility(
    rules: list[dict[str, Any]],
    document: dict[str, Any],
    knowledge_versions: dict[str, Any] | None,
) -> None:
    """Reject declared rule/knowledge version incompatibility explicitly."""
    if not knowledge_versions:
        return
    if isinstance(document.get("payload"), dict):
        document = document["payload"]
    flat_versions = {str(key): str(value) for key, value in knowledge_versions.items() if value is not None}
    accepted_document = _string_list(
        document.get("dictionary_versions", document.get("compatible_dictionary_versions", document.get("knowledge_versions"))),
        "/rules/compatible_knowledge_versions",
    )
    candidates = []
    for key in ("dictionary", "knowledge", "knowledge:dictionary"):
        if key in flat_versions:
            candidates.append(flat_versions[key])
    if accepted_document and candidates:
        for actual in candidates:
            if actual not in accepted_document:
                raise StableError(
                    "KNOWLEDGE_VERSION_INCOMPATIBLE", "rule set does not accept this knowledge version",
                    "/rules/compatible_knowledge_versions",
                    details={"actual_version": actual, "accepted_versions": accepted_document},
                )
    for rule in rules:
        accepted = rule.get("compatible_knowledge_versions", [])
        if accepted and candidates:
            for actual in candidates:
                if actual not in accepted:
                    raise StableError(
                        "KNOWLEDGE_VERSION_INCOMPATIBLE", "rule does not accept this knowledge version",
                        rule["path"] + "/compatible_knowledge_versions",
                        details={"rule_id": rule["rule_id"], "actual_version": actual, "accepted_versions": accepted},
                    )
        matrix = rule.get("compatible_with", {})
        if not isinstance(matrix, dict):
            raise StableError("RULE_SET_INVALID", "compatible_with must be an object", rule["path"] + "/compatible_with")
        for requirement_id, accepted_versions in sorted(matrix.items()):
            if requirement_id not in flat_versions:
                continue
            allowed = accepted_versions if isinstance(accepted_versions, list) else [accepted_versions]
            actual = flat_versions[requirement_id]
            if actual not in {str(value) for value in allowed}:
                raise StableError(
                    "KNOWLEDGE_VERSION_INCOMPATIBLE", "rule compatibility matrix rejected a dependency version",
                    rule["path"] + "/compatible_with/" + _path_escape(requirement_id),
                    details={"rule_id": rule["rule_id"], "requirement_id": requirement_id, "actual_version": actual, "accepted_versions": [str(value) for value in allowed]},
                )


def collect_rules(
    rules: Any,
    *,
    scenario: str | None = None,
    capability: str | None = None,
    knowledge_versions: dict[str, Any] | None = None,
    explicit_nondefault: bool = False,
    max_rules: int = DEFAULT_MAX_RULES,
    required_layers: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Flatten, validate, compatibility-check and deterministically sort rules.

    The order is exactly ``layer`` ascending, ``priority`` descending,
    ``scenario`` lexical, ``rule_id`` lexical and then immutable version/ID
    tie-breakers.  Disabled and nonmatching rules are excluded, while explicit
    non-default records remain marked experimental and generate a warning.
    """
    max_rules = integer(max_rules, name="max_rules", path="/max_rules", minimum=1, maximum=100_000)
    if isinstance(rules, dict) and isinstance(rules.get("records"), list):
        documents = rules["records"]
    elif isinstance(rules, list):
        # Accept both a list of complete rule documents and a flat rule list.
        if any(isinstance(item, dict) and ("rule_id" in item or "conditions" in item or "actions" in item) for item in rules) and not any(isinstance(item, dict) and ("layers" in item or "rules" in item) for item in rules):
            documents = [{"layers": [{"layer": 1, "rules": rules}]}]
        else:
            documents = rules
    else:
        documents = [rules]
    normalized: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    documents_count = 0
    for document_index, raw_document in enumerate(documents):
        if raw_document is None:
            continue
        document, metadata = _rule_document(raw_document)
        documents_count += 1
        for layer, layer_obj, layer_meta in _rule_layers(document):
            layer_enabled = layer_obj.get("enabled", True)
            if not isinstance(layer_enabled, bool):
                raise StableError("RULE_SET_INVALID", "layer enabled must be boolean", f"/rules/layers/{layer}/enabled")
            raw_rules = layer_obj.get("rules", [])
            raw_rules = require_array(raw_rules, f"{layer_meta['path']}/rules")
            for rule_index, raw_rule in enumerate(raw_rules):
                path = f"{layer_meta['path']}/rules/{rule_index}"
                rule, issue = _normalize_rule(
                    raw_rule, layer=layer, layer_priority=layer_meta["priority"],
                    layer_enabled=layer_enabled, path=path, declaration_index=rule_index,
                    document=document, metadata=metadata, scenario=scenario,
                    capability=capability, explicit_nondefault=explicit_nondefault,
                )
                if issue is not None:
                    issues.append(issue)
                if rule is None:
                    continue
                if rule["experimental"]:
                    warnings.append(_issue(
                        "EXPLICIT_NONDEFAULT_RECORD_USED", "explicit_nondefault",
                        "non-default rule used only in an isolated experimental context",
                        path, details={"rule_id": rule["rule_id"], "version": rule["version"], "status": rule["validation_status"]},
                    ))
                normalized.append(rule)
    if len(normalized) > max_rules:
        raise StableError("LIMIT_EXCEEDED", "rule count exceeds the configured maximum", "/max_rules")
    if required_layers is not None:
        wanted = {integer(layer, name="required_layer", path="/required_layers", minimum=1, maximum=3) for layer in required_layers}
        present = {rule["layer"] for rule in normalized}
        for layer in sorted(wanted - present):
            issues.append(_issue("KNOWLEDGE_REQUIRED", "rule_missing", "required rule layer has no enabled matching rule", "/rules", required=True, details={"layer": layer}))
    by_identity: dict[tuple[str, str, str | None], dict[str, Any]] = {}
    for rule in normalized:
        identity = (rule["rule_id"], rule["scenario"], rule["version"])
        previous = by_identity.get(identity)
        if previous is not None:
            if previous["priority"] != rule["priority"]:
                raise StableError("RULE_SET_INVALID", "one rule_id/scenario/version has conflicting priorities", rule["path"], details={"rule_id": rule["rule_id"], "reason": "priority_conflict"})
            if previous["rule_sha256"] != rule["rule_sha256"]:
                raise StableError("RULE_SET_INVALID", "conflicting definitions for one rule_id/version", rule["path"], details={"rule_id": rule["rule_id"], "reason": "duplicate_rule_conflict"})
            raise StableError("RULE_SET_INVALID", "duplicate rule_id in one scenario and version", rule["path"], details={"rule_id": rule["rule_id"], "reason": "duplicate_rule_id"})
        by_identity[identity] = rule
    versions_by_identity: dict[tuple[str, str], set[str | None]] = {}
    priorities_by_identity: dict[tuple[str, str], set[int]] = {}
    for rule in normalized:
        identity = (rule["rule_id"], rule["scenario"])
        versions_by_identity.setdefault(identity, set()).add(rule["version"])
        priorities_by_identity.setdefault(identity, set()).add(rule["priority"])
    for identity in sorted(versions_by_identity):
        rule_id, scenario = identity
        versions = versions_by_identity[identity]
        if len(versions) > 1:
            raise StableError("RULE_SET_INVALID", "multiple active versions of one rule_id/scenario require explicit version selection", "/rules", details={"rule_id": rule_id, "scenario": scenario, "reason": "rule_version_conflict", "versions": sorted(str(v) for v in versions)})
        priorities = priorities_by_identity[identity]
        if len(priorities) > 1:
            raise StableError("RULE_SET_INVALID", "one rule_id/scenario has conflicting priorities in the same collection", "/rules", details={"rule_id": rule_id, "scenario": scenario, "reason": "priority_conflict", "priorities": sorted(priorities)})
    _check_rule_compatibility(normalized, documents[0] if documents and isinstance(documents[0], dict) else {}, knowledge_versions)
    normalized.sort(key=lambda rule: (
        rule["layer"], -rule["priority"], rule["scenario"], rule["rule_id"],
        rule["version"] or "", str(rule["record_id"] or ""), rule["rule_sha256"],
    ))
    ordered = [{key: clone(value) for key, value in rule.items()} for rule in normalized]
    explicit_version = None
    if isinstance(rules, dict):
        raw_version = rules.get("version", rules.get("ruleset_version"))
        if raw_version is None and isinstance(rules.get("payload"), dict):
            raw_version = rules["payload"].get("version", rules["payload"].get("ruleset_version"))
        explicit_version = str(raw_version) if raw_version is not None else None
    ruleset_hash = content_hash([{key: rule[key] for key in ("rule_id", "version", "layer", "priority", "scenario", "conditions", "actions", "stop_on_match", "rule_sha256")} for rule in ordered])
    return {
        "rules": ordered,
        "rule_order": [rule["rule_id"] for rule in ordered],
        "count": len(ordered),
        "documents": documents_count,
        "scenario": scenario,
        "capability": capability,
        "ruleset_version": explicit_version or ruleset_hash,
        "version_source": "declared" if explicit_version is not None else "content_hash",
        "ruleset_sha256": ruleset_hash,
        "issues": issues,
        "warnings": warnings,
    }


def _condition_value(condition: dict[str, Any], keys: tuple[str, ...]) -> list[Any]:
    """Read literal condition arguments from one of the declared fields."""
    for key in keys:
        if key in condition and condition[key] is not None:
            value = condition[key]
            return value if isinstance(value, list) else [value]
    return []


def _condition_matches(condition: dict[str, Any], context: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
    """Evaluate one supported condition against bounded literal context data."""
    op = _validate_operator_object(condition, "/condition", action=False)
    text = context.get("text", "")
    if not isinstance(text, str):
        text = ""
    position = context.get("position", 0)
    if not isinstance(position, int) or isinstance(position, bool) or position < 0:
        raise StableError("NUMBER_INVALID", "position must be a nonnegative integer", "/context/position")
    offset = context.get("position_offset", 0)
    global_position = position + offset
    total_length = context.get("global_length", len(text) + offset)
    details: dict[str, Any] = {"op": op, "path": condition.get("path"), "position": global_position}
    if op == "char_in":
        values = [str(item) for item in _condition_value(condition, ("chars", "char", "values", "value"))]
        actual = text[position:position + 1]
        matched = any(actual in item for item in values)
        details["actual"] = actual
    elif op == "text_in":
        values = [str(item) for item in _condition_value(condition, ("texts", "values", "value", "text"))]
        matched = any(text.startswith(item, position) for item in values)
    elif op == "at_start":
        matched = global_position == 0
    elif op == "at_end":
        if context.get("final", True) is False:
            matched = False
        elif condition.get("length") is None:
            matched = position + 1 + offset == total_length
        else:
            length = integer(condition["length"], name="length", path="/condition/length", minimum=1)
            matched = global_position + length == total_length
    elif op == "match_range":
        raw_range = condition.get("range", condition.get("span"))
        if raw_range is not None:
            raw_range = require_array(raw_range, "/condition/range")
            if len(raw_range) != 2:
                raise StableError("RULE_SET_INVALID", "match_range requires exactly [start, end]", "/condition/range")
            start, end = raw_range
        else:
            start = condition.get("start", condition.get("min"))
            end = condition.get("end", condition.get("max"))
        start = integer(start, name="start", path="/condition/start", minimum=0)
        end = integer(end, name="end", path="/condition/end", minimum=0)
        matched = start <= global_position < end
        details.update({"start": start, "end": end})
    elif op in {"equals", "not_equals"}:
        path = condition.get("path")
        if path is None:
            actual = context.get("value")
        else:
            resolved = resolve_pointer(context, require_string(path, "/condition/path", allow_empty=False))
            if resolved["status"] != "value":
                actual = None
            else:
                actual = resolved["value"]
        expected = condition.get("equals", condition.get("expected", condition.get("value")))
        matched = actual == expected
        if op == "not_equals":
            matched = not matched
        details["actual"] = clone(actual)
    elif op in {"exists", "not_exists", "type_is"}:
        path = condition.get("path", "")
        resolved = resolve_pointer(context, require_string(path, "/condition/path", allow_empty=False))
        if op == "exists":
            matched = resolved["status"] in {"value", "null"}
        elif op == "not_exists":
            matched = resolved["status"] not in {"value", "null"}
        else:
            expected = condition.get("expected", condition.get("value"))
            matched = resolved["status"] == "value" and _json_type_matches(resolved["value"], str(expected))
        details["resolution"] = resolved["status"]
    else:  # pragma: no cover - blocked by the operator registry.
        raise StableError("RULE_SET_INVALID", "operator has no evaluator", "/condition/op")
    return matched, details


def evaluate_rule_hits(
    rule_set: dict[str, Any] | list[dict[str, Any]],
    context: Any = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Explain rule hits without executing actions or arbitrary code.

    ``context`` may be a text string or an object containing ``text``,
    ``position``, ``value`` and JSON values addressable by condition paths.
    """
    if isinstance(rule_set, list):
        if rule_set and all(isinstance(item, dict) and "rule_sha256" in item for item in rule_set):
            prepared = {
                "rules": clone(rule_set),
                "rule_order": [item["rule_id"] for item in rule_set],
                "ruleset_version": None,
                "ruleset_sha256": content_hash(rule_set),
            }
        else:
            prepared = collect_rules(rule_set)
    elif isinstance(rule_set, dict) and "rules" in rule_set and "rule_order" in rule_set:
        prepared = rule_set
    else:
        prepared = collect_rules(rule_set)
    if context is None:
        context = {}
    if isinstance(context, str):
        context = {"text": context}
    context = require_object(context, "/context")
    context = {**context, **kwargs}
    evaluations = []
    hits = []
    stopped_by = None
    for order, rule in enumerate(prepared["rules"]):
        if stopped_by is not None:
            break
        condition_traces = []
        matched = True
        for index, condition in enumerate(rule["conditions"]):
            result, details = _condition_matches(condition, context)
            condition_traces.append({"index": index, "matched": result, **details})
            if not result:
                matched = False
                break
        evaluation = {
            "rule_id": rule["rule_id"],
            "version": rule["version"],
            "layer": rule["layer"],
            "priority": rule["priority"],
            "scenario": rule["scenario"],
            "order": order,
            "matched": matched,
            "conditions": condition_traces,
            "action_ops": list(rule["action_ops"]),
            "stop_on_match": rule["stop_on_match"],
            "experimental": rule["experimental"],
            "record_id": rule["record_id"],
            "source": clone(rule["source"]),
        }
        evaluations.append(evaluation)
        if matched:
            hits.append(clone(evaluation))
            if rule["stop_on_match"]:
                stopped_by = rule["rule_id"]
    return {
        "hits": hits,
        "evaluations": evaluations,
        "rule_order": list(prepared["rule_order"]),
        "ruleset_version": prepared["ruleset_version"],
        "ruleset_sha256": prepared["ruleset_sha256"],
        "stopped_by": stopped_by,
        "actions_executed": False,
        "arbitrary_code_executed": False,
    }


# Concise alias for callers that model this as an explanation query.
explain_rule_hits = evaluate_rule_hits


def _query_requirement(
    item: dict[str, Any],
    reason: str,
    *,
    code: str,
    message: str,
    path: str = "",
    retryable: bool = False,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a task-engine-ready missing query and matching issue."""
    query = item.get("query") or _query_for_requirement(item) or {
        "operation": "explicit_input", "category": item["category"],
        "keys": list(item["keys"]), "record_id": item["record_id"], "version": item["version"],
    }
    steps = list(item["affected_steps"])
    return {
        "query_id": "query:" + item["requirement_id"],
        "requirement_id": item["requirement_id"],
        "category": item["category"],
        "kind": item["kind"],
        "keys": list(item["keys"]),
        "record_id": item["record_id"],
        "version": item["version"],
        "reason": reason,
        "code": code,
        "required": item["required"],
        "impact": item["impact"],
        "affected_steps": steps,
        "logical_key": item.get("logical_key"),
        "query": clone(query),
        "message": message,
        "retryable": retryable,
        "details": clone(details or {}),
        "path": path,
    }


def _record_ref(item: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Extract actual version/source/status facts from a store result."""
    if isinstance(result.get("envelope"), dict):
        record = result["envelope"]
        metadata = result.get("memory_ref", {})
    else:
        record = result.get("record") if isinstance(result.get("record"), dict) else result
        metadata = result if result.get("record") is not None else {}
    content_hash_value = record.get("content_hash", metadata.get("content_hash", result.get("raw_sha256")))
    if content_hash_value is None and isinstance(result.get("record"), dict):
        content_hash_value = result["record"].get("content_hash")
    if content_hash_value is None:
        # Inline/supplemented records may not have storage metadata.  Binding
        # their canonical content prevents an unversioned supplement from
        # silently looking unchanged across run contexts.
        content_hash_value = content_hash(result)
    return {
        "requirement_id": item["requirement_id"],
        "category": item["category"],
        "kind": item.get("kind"),
        "logical_key": result.get("logical_key", item["logical_key"]),
        "record_id": result.get("record_id", metadata.get("record_id", record.get("record_id", record.get("id")))),
        "record_version": str(result["record_version"]) if result.get("record_version") is not None else (str(record["record_version"]) if record.get("record_version") is not None else None),
        "source": record.get("source", metadata.get("source")),
        "validation_status": result.get("validation_status", metadata.get("validation_status", record.get("validation_status", record.get("status")))),
        "content_hash": content_hash_value,
        "received_seq": metadata.get("received_seq", result.get("received_seq", record.get("received_seq"))),
        "coordinates": clone(metadata.get("coordinates", result.get("coordinates"))),
        "requested_version": item["version"],
        "explicit": item["record_id"] is not None or item["version"] is not None,
    }


def collect_records(
    plan: dict[str, Any],
    *,
    store: Any = None,
    records: Any = None,
    explicit_refs: dict[str, Any] | list[Any] | None = None,
    allow_nondefault: bool = False,
) -> dict[str, Any]:
    """Resolve declared requirements from supplied records or exact store queries.

    ``records`` may be a list of query results/raw records, a mapping from
    requirement ID/logical key to one record, or a list aligned by category
    and key.  Missing keys are not loaded as full category payloads.  Store
    exceptions become read-failure issues and never become ``not_found``.
    """
    supplied: dict[str, list[Any]] = {}
    if records is not None:
        if isinstance(records, dict):
            for key, value in records.items():
                supplied[str(key)] = value if isinstance(value, list) else [value]
        elif isinstance(records, list):
            for record in records:
                view, _ = _record_view(record)
                if not isinstance(view, dict):
                    continue
                keys = {view.get("requirement_id"), view.get("logical_key"), view.get("key"), view.get("kind"), view.get("record_id"), view.get("id")}
                for key in keys:
                    if key is not None:
                        supplied.setdefault(str(key), []).append(record)
        else:
            raise StableError("FIELD_TYPE_INVALID", "records must be a list or mapping", "/records")
    refs_by_requirement: dict[str, list[dict[str, Any]]] = {}
    if explicit_refs is not None:
        if isinstance(explicit_refs, dict):
            for key, value in explicit_refs.items():
                raw_list = value if isinstance(value, list) else [value]
                refs_by_requirement[str(key)] = [require_object(ref, "/explicit_refs") for ref in raw_list]
        elif isinstance(explicit_refs, list):
            for index, ref in enumerate(explicit_refs):
                ref = require_object(ref, f"/explicit_refs/{index}")
                key = ref.get("requirement_id", ref.get("category", ref.get("kind")))
                if key is None:
                    raise StableError("FIELD_REQUIRED", "explicit ref needs requirement_id/category/kind", f"/explicit_refs/{index}")
                refs_by_requirement.setdefault(str(key), []).append(ref)
        else:
            raise StableError("FIELD_TYPE_INVALID", "explicit_refs must be an object or array", "/explicit_refs")

    selected: dict[str, list[dict[str, Any]]] = {}
    explicit_rids: set[str] = set()
    actual_versions: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    read_only_categories = {"knowledge", "rule", "logic"}
    explicit_candidate_versions: dict[int, str | None] = {}

    def get_explicit(category: str, record_id: str, version: Any) -> dict[str, Any]:
        """Read an exact ID/version, then distinguish a version mismatch.

        The unversioned fallback still names the same unique record ID and is
        used only after the pinned read returns RECORD_NOT_FOUND.  A genuinely
        absent ID or an I/O error is propagated unchanged.
        """
        query = {"operation": "get", "category": category, "record_id": record_id, "version": version}
        queries.append(query)
        try:
            result = store.get(category, record_id, version)
            if version is not None:
                explicit_candidate_versions[id(result)] = str(version)
            return result
        except StableError as exc:
            if exc.code != "RECORD_NOT_FOUND" or version is None:
                raise
            fallback = {**query, "version": None, "fallback_after_version_not_found": True}
            queries.append(fallback)
            result = store.get(category, record_id)
            explicit_candidate_versions[id(result)] = str(version)
            return result

    for item in plan["requirements"]:
        rid = item["requirement_id"]
        category = item["category"]
        if category not in read_only_categories and category != "memory":
            continue

        def record_absent(key: str, original_query: dict[str, Any]) -> None:
            """Classify an absent default result using exact-key history metadata."""
            per_key = {**item, "keys": [key], "logical_key": key, "query": {**original_query, "keys": [key]}}
            reason = "not_found"
            code = "KNOWLEDGE_REQUIRED"
            details: dict[str, Any] = {}
            if store is not None and callable(getattr(store, "query", None)):
                probe = {"operation": "query", "category": category, "logical_key": key, "view": "all", "limit": 1}
                queries.append(probe)
                try:
                    history = store.query(category, logical_key=key, view="all", limit=1)
                except StableError as exc:
                    converted = _error_from_exception(exc, required=item["required"])
                    issues.append(converted)
                    missing.append(_query_requirement(per_key, "read_failed", code=exc.code, message=exc.message, path=exc.path, retryable=exc.retryable, details=exc.details))
                    return
                records = history.get("records", []) if isinstance(history, dict) else []
                if records:
                    pinned = item.get("version") is not None or original_query.get("operation") == "query_exact_version"
                    if pinned:
                        reason = "version_incompatible"
                        code = "KNOWLEDGE_VERSION_INCOMPATIBLE"
                    else:
                        reason = "unverified"
                    actual = records[-1]
                    details = {"record_id": actual.get("record_id"), "status": actual.get("validation_status"), "record_version": actual.get("record_version")}
            missing.append(_query_requirement(per_key, reason, code=code, message=f"requested key is {reason}", path=f"/keys/{_path_escape(key)}", details=details))

        candidates: list[Any] = []
        for lookup in (rid, item["kind"], item["logical_key"], item["record_id"], *item["keys"]):
            if lookup is not None and str(lookup) in supplied:
                candidates.extend(supplied[str(lookup)])
        refs = refs_by_requirement.get(rid, []) + refs_by_requirement.get(str(item["kind"]), [])
        if refs:
            explicit_rids.add(rid)
            for ref in refs:
                ref_id = ref.get("record_id", ref.get("id"))
                if ref_id is None:
                    issues.append(_issue("FIELD_REQUIRED", "not_found", "explicit reference lacks record_id", "/explicit_refs", required=item["required"]))
                    continue
                if store is None:
                    issues.append(_issue("REQUEST_READ_FAILED", "read_failed", "explicit reference requires a record store", "/explicit_refs", required=item["required"], retryable=True))
                    continue
                query_version = ref.get("version", item["version"])
                try:
                    result = get_explicit(category, str(ref_id), query_version)
                except StableError as exc:
                    converted = _error_from_exception(exc, required=item["required"])
                    issues.append(converted)
                    if exc.code == "RECORD_NOT_FOUND":
                        missing.append(_query_requirement(item, "not_found", code=exc.code, message=exc.message, path=exc.path))
                    else:
                        missing.append(_query_requirement(item, converted["reason"], code=exc.code, message=exc.message, path=exc.path, retryable=exc.retryable, details=exc.details))
                else:
                    candidates.append(result)
        elif candidates:
            pass
        elif store is not None and item["query"] is not None:
            query = clone(item["query"])
            if category == "memory":
                # Memory lookup is explicit by seq/id; it never implies that
                # memory may become default knowledge.
                getter = getattr(store, "get_memory", None)
                if getter is None:
                    raise StableError("STORAGE_READ_FAILED", "store does not support memory lookup", "/store", retryable=True)
                queries.append(query)
                try:
                    result = getter(seq=query.get("seq"), memory_id=query.get("memory_id") or item.get("record_id"))
                except StableError as exc:
                    converted = _error_from_exception(exc, required=item["required"])
                    issues.append(converted)
                    missing.append(_query_requirement(item, converted["reason"], code=exc.code, message=exc.message, retryable=exc.retryable))
                else:
                    candidates.append(result)
            elif query.get("operation") == "get":
                try:
                    result = get_explicit(category, query["record_id"], query.get("version"))
                except StableError as exc:
                    converted = _error_from_exception(exc, required=item["required"])
                    issues.append(converted)
                    missing.append(_query_requirement(item, converted["reason"], code=exc.code, message=exc.message, path=exc.path, retryable=exc.retryable, details=exc.details))
                else:
                    candidates.append(result)
            elif query.get("operation") == "query_exact_version":
                key = query["logical_key"]
                queries.append(query)
                try:
                    history = store.query(
                        category, logical_key=key, version=query["version"],
                        view="all", limit=0,
                    )
                    records = history.get("records", []) if isinstance(history, dict) else []
                except StableError as exc:
                    converted = _error_from_exception(exc, required=item["required"])
                    issues.append(converted)
                    missing.append(_query_requirement(item, converted["reason"], code=exc.code, message=exc.message, path=exc.path, retryable=exc.retryable, details=exc.details))
                else:
                    if not records:
                        record_absent(key, query)
                    else:
                        candidates.append(records[-1])
            elif query.get("operation") == "get_many" and query.get("keys"):
                keys = list(query["keys"])
                queries.append(query)
                try:
                    batch = store.get_many(category, keys, view=query.get("view", "default"))
                except StableError as exc:
                    converted = _error_from_exception(exc, required=item["required"])
                    issues.append(converted)
                    for key in keys:
                        per_key = {**item, "keys": [key], "logical_key": key, "query": {**query, "keys": [key]}}
                        missing.append(_query_requirement(per_key, converted["reason"], code=exc.code, message=exc.message, path=exc.path, retryable=exc.retryable, details=exc.details))
                else:
                    for key in keys:
                        result = batch.get(key) if isinstance(batch, dict) else None
                        if result is None:
                            record_absent(key, query)
                            continue
                        candidates.append(result)
        elif item["required"] and item["query"] is None:
            missing.append(_query_requirement(item, "not_found", code="KNOWLEDGE_REQUIRED", message="required record has no explicit key/ID and no supplied record", path="/requirements"))
        elif item["required"]:
            missing.append(_query_requirement(item, "not_found", code="KNOWLEDGE_REQUIRED", message="required record was not supplied", path="/requirements"))

        seen_ids: set[tuple[Any, Any, str]] = set()
        for candidate in candidates:
            ref = _record_ref(item, candidate)
            requested_version = explicit_candidate_versions.get(id(candidate), item["version"])
            ref["requested_version"] = requested_version
            identity = (
                ref["record_id"], ref["record_version"],
                ref["content_hash"] or content_hash(candidate),
            )
            if identity in seen_ids:
                continue
            seen_ids.add(identity)
            status = ref["validation_status"]
            explicit = ref["explicit"] or rid in explicit_rids or allow_nondefault or item.get("allow_nondefault") is True
            if status is not None and str(status) not in ACTIVE_STATUSES and not explicit:
                issue = _issue("KNOWLEDGE_REQUIRED", "unverified", "record is not valid/active in the default view", "/records", required=item["required"], details={"requirement_id": rid, "record_id": ref["record_id"], "status": status})
                issues.append(issue)
                missing.append(_query_requirement(item, "unverified", code=issue["code"], message=issue["message"], details=issue["details"]))
                continue
            if status is not None and str(status) not in ACTIVE_STATUSES and explicit:
                warnings.append(_issue("EXPLICIT_NONDEFAULT_RECORD_USED", "explicit_nondefault", "non-default record used by explicit request; default pointer was not changed", "/records", details={"requirement_id": rid, "record_id": ref["record_id"], "status": status}))
            if requested_version is not None and ref["record_version"] is not None and ref["record_version"] != requested_version:
                issue = _issue("KNOWLEDGE_VERSION_INCOMPATIBLE", "version_incompatible", "actual record version does not match the explicit pin", "/versions", required=item["required"], details={"requirement_id": rid, "expected": requested_version, "actual": ref["record_version"]})
                issues.append(issue)
                missing.append(_query_requirement(item, "version_incompatible", code=issue["code"], message=issue["message"], details=issue["details"]))
                continue
            if item["compatible_versions"] and ref["record_version"] is not None and ref["record_version"] not in item["compatible_versions"]:
                issue = _issue("KNOWLEDGE_VERSION_INCOMPATIBLE", "version_incompatible", "record version is outside the declared compatible set", "/requirements", required=item["required"], details={"requirement_id": rid, "actual": ref["record_version"], "accepted": item["compatible_versions"]})
                issues.append(issue)
                missing.append(_query_requirement(item, "version_incompatible", code=issue["code"], message=issue["message"], details=issue["details"]))
                continue
            selected.setdefault(rid, []).append(candidate)
            ref["explicit"] = explicit
            actual_versions.append(ref)
        has_missing = any(entry["requirement_id"] == rid for entry in missing)
        if item["required"] and rid not in selected and not has_missing:
            missing.append(_query_requirement(item, "not_found", code="KNOWLEDGE_REQUIRED", message="required record was not selected", path="/requirements"))
        elif (
            not item["required"] and item["impact"] == "degrade"
            and (item["keys"] or item["record_id"])
            and rid not in selected and not has_missing
        ):
            missing.append(_query_requirement(item, "not_found", code="KNOWLEDGE_MISSING", message="optional declared record was not supplied or selected", path="/requirements"))
    actual_versions.sort(key=lambda ref: (ref["requirement_id"], str(ref["logical_key"] or ""), str(ref["record_id"] or ""), str(ref["record_version"] or "")))
    missing.sort(key=lambda query: query["query_id"] + ":" + str(query["logical_key"] if "logical_key" in query else query["keys"]))
    # Deduplicate exact queries produced by multiple store errors.
    unique_missing: list[dict[str, Any]] = []
    seen_queries: set[str] = set()
    for query in missing:
        identity = canonical_json(query)
        if identity not in seen_queries:
            seen_queries.add(identity)
            unique_missing.append(query)
    return {
        "records": selected,
        "actual_versions": actual_versions,
        "queries": queries,
        "issues": issues,
        "warnings": warnings,
        "missing": unique_missing,
        "store_used": store is not None,
        "full_category_scan": False,
    }


def _validate_capability_inputs(plan: dict[str, Any], filled: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate capability-critical nested fields without executing formulas."""
    if plan["capability"] != "spacetime.add":
        return []
    issues: list[dict[str, Any]] = []
    values = filled.get("values", {})
    side = values.get("side") or plan.get("policy", {}).get("side", "space")
    if side not in {"time", "space"}:
        return [_issue("SIDE_INVALID", "invalid", "side must be time or space", "/side", required=True)]
    components: dict[str, dict[str, Any]] = {}
    for name in ("a", "b"):
        scene = values.get(name)
        if not isinstance(scene, dict):
            continue
        component = scene.get(side, scene.get("时间" if side == "time" else "空间"))
        if component is None and ("dimension" in scene or "values" in scene or "data" in scene):
            component = scene
        if not isinstance(component, dict):
            issues.append(_issue("DIMENSION_MISSING", "slot_missing", f"{name}.{side} component is required", f"/{name}/{side}", required=True, details={"slot": name}))
            continue
        components[name] = component
        path = f"/{name}/{side}"
        try:
            dimension = component.get("dimension", component.get("维度"))
            if dimension is None:
                raise StableError("DIMENSION_MISSING", "explicit dimension is required; it cannot be inferred from shape", path + "/dimension")
            dimension = integer(dimension, name="dimension", path=path + "/dimension", minimum=1)
            if "shape" in component and component["shape"] is not None:
                shape = require_array(component["shape"], path + "/shape")
                if len(shape) != dimension:
                    raise StableError("SHAPE_INCOMPATIBLE", "shape rank does not equal explicit dimension", path + "/shape", details={"dimension": dimension, "shape_rank": len(shape)})
            if not any(key in component for key in ("values", "data", "value")):
                raise StableError("VALUES_MISSING", "component requires value/values/data", path)
            raw_values = component.get("values", component.get("data", component.get("value")))

            def check_numbers(value: Any, value_path: str) -> None:
                """Validate every scalar leaf as an exact integer/decimal string."""
                if isinstance(value, list):
                    for index, child in enumerate(value):
                        check_numbers(child, f"{value_path}/{index}")
                elif isinstance(value, dict):
                    raise StableError("TYPE_MISMATCH", "values must contain arrays or scalar leaves", value_path)
                else:
                    integer(value, name="value", path=value_path)

            check_numbers(raw_values, path + "/values")
        except StableError as exc:
            missing_field = exc.code in {"DIMENSION_MISSING", "VALUES_MISSING"}
            converted = _issue(
                exc.code, "slot_missing" if missing_field else "type_error",
                exc.message, exc.path, required=True, retryable=False,
                details=exc.details,
            )
            issues.append(converted)
    if set(components) == {"a", "b"}:
        left, right = components["a"], components["b"]
        atype = left.get("value_type", left.get("type"))
        btype = right.get("value_type", right.get("type"))
        if atype is not None and btype is not None and atype != btype:
            issues.append(_issue("VALUE_TYPE_MISMATCH", "type_error", "A/B value types differ", "/b/value_type", required=True, details={"source_type": atype, "target_type": btype}))
        aunit = left.get("unit")
        bunit = right.get("unit")
        if aunit is not None and bunit is not None and canonical_json(aunit) != canonical_json(bunit):
            issues.append(_issue("UNIT_MISMATCH", "invalid", "A/B units differ without a declared conversion", "/b/unit", required=True))
        ashape = left.get("shape")
        bshape = right.get("shape")
        if ashape is not None and bshape is not None and ashape != bshape:
            issues.append(_issue("SHAPE_INCOMPATIBLE", "type_error", "A/B shapes differ", "/b/shape", required=True))
        adim = left.get("dimension", left.get("维度"))
        bdim = right.get("dimension", right.get("维度"))
        if adim is not None and bdim is not None and str(adim) != str(bdim):
            issues.append(_issue("DIMENSION_MISMATCH", "invalid", "same-dimension add requires equal dimensions", "/b/dimension", required=True))
    policy = plan.get("policy", {})
    overflow = policy.get("overflow_policy")
    if isinstance(overflow, dict):
        mode = overflow.get("policy", overflow.get("mode", "error"))
        if mode not in {"error", "saturate"}:
            issues.append(_issue("POLICY_INVALID", "invalid", "overflow policy must be error or saturate", "/policy/overflow_policy", required=True))
    elif overflow is not None and overflow not in {"error", "saturate"}:
        issues.append(_issue("POLICY_INVALID", "invalid", "overflow policy must be error or saturate", "/policy/overflow_policy", required=True))
    return issues


def _affected_steps_for(plan: dict[str, Any], requirement_id: str | None, category: str | None, kind: str | None = None) -> list[str]:
    """Resolve the declared step impact set for a slot or requirement."""
    candidates = {value for value in (requirement_id, category, kind) if value}
    if category and kind:
        candidates.add(category + ":" + kind)
    return [
        step["step_id"] for step in plan.get("steps", [])
        if any(use in candidates or use == category for use in step.get("uses", []))
    ]


def readiness(
    plan: dict[str, Any] | None = None,
    *,
    collection: dict[str, Any] | None = None,
    slots: dict[str, Any] | None = None,
    rules: dict[str, Any] | None = None,
    errors: Iterable[Any] | None = None,
    capability_available: bool = True,
    user_required: bool = False,
    supplement_attempts: int = 0,
    max_supplements: int = 3,
    budget_exhausted: bool | None = None,
) -> dict[str, Any]:
    """Aggregate readiness into the five requested execution states.

    ``ready`` and ``degraded`` permit execution; the other three do not.
    Retryable read failures and required missing items wait for supplements
    while budget remains.  Exhausted budgets and permanent validation/version
    failures become ``failed``.  A query failure is reported as
    ``read_failed`` and never relabeled as absent knowledge.
    """
    if plan is None:
        plan = build_collection_plan("segment")
    collection = collection or {}
    slots_result = slots or {}
    rule_set = rules or {}
    issues: list[dict[str, Any]] = []
    issues.extend(clone(collection.get("issues", [])))
    issues.extend(clone(slots_result.get("issues", [])))
    issues.extend(clone(rule_set.get("issues", [])))
    capability_issues = _validate_capability_inputs(plan, slots_result)
    issues.extend(capability_issues)
    for error in errors or []:
        if isinstance(error, StableError):
            issues.append(_error_from_exception(error, required=True))
        elif isinstance(error, dict):
            issues.append(clone(error))
        else:
            raise StableError("FIELD_TYPE_INVALID", "errors must contain StableError objects or issue objects", "/errors")
    missing_queries: list[dict[str, Any]] = clone(collection.get("missing", []))
    # Required/type/path slot failures not already represented as queries are
    # converted into explicit query/fill requirements for the task engine.
    for name, slot in sorted((slots_result.get("slots") or {}).items()):
        if slot.get("filled"):
            continue
        required = slot.get("required", False)
        degrade = slot.get("degrade_if_missing", False)
        if not required and not degrade:
            continue
        reason = {
            "missing": "slot_missing", "null": "null", "type_error": "type_error",
            "path_out_of_bounds": "path_out_of_bounds", "path_type_error": "path_type_error",
            "pointer_invalid": "pointer_invalid",
        }.get(slot.get("status"), "slot_missing")
        query_id = "slot:" + name
        if any(query.get("query_id") == query_id for query in missing_queries):
            continue
        missing_queries.append({
            "query_id": query_id,
            "requirement_id": "slot:" + name,
            "category": slot.get("category", "input"),
            "kind": slot.get("kind"),
            "keys": [],
            "record_id": None,
            "version": None,
            "reason": reason,
            "code": "REQUIRED_MISSING" if required else "KNOWLEDGE_MISSING",
            "required": required,
            "impact": "block" if required else "degrade",
            "affected_steps": slot.get("affected_steps") or _affected_steps_for(plan, slot.get("requirement_id") or "slot:" + name, slot.get("category"), slot.get("kind")),
            "query": {"operation": "fill_slot", "slot": name, "source_pointer": slot.get("source_pointer"), "target": slot.get("target")},
            "message": f"slot {name} is not filled: {slot.get('status')}",
            "retryable": False,
            "details": {"slot_status": slot.get("status"), "source_resolved_path": slot.get("source_resolved_path")},
            "path": slot.get("source_resolved_path", ""),
        })
    for issue in capability_issues:
        if issue.get("reason") not in {"slot_missing", "null"}:
            continue
        query_id = "capability:" + str(issue.get("path"))
        if any(query.get("query_id") == query_id for query in missing_queries):
            continue
        field = "dimension" if issue.get("code") == "DIMENSION_MISSING" else "values"
        missing_queries.append({
            "query_id": query_id,
            "requirement_id": query_id,
            "category": "input",
            "kind": field,
            "keys": [],
            "record_id": None,
            "version": None,
            "reason": issue["reason"],
            "code": issue["code"],
            "required": True,
            "impact": "block",
            "affected_steps": _affected_steps_for(plan, "knowledge:dimension", "knowledge", "dimension"),
            "logical_key": None,
            "query": {"operation": "fill_capability_field", "field": field, "path": issue.get("path")},
            "message": issue["message"],
            "retryable": False,
            "details": clone(issue.get("details", {})),
            "path": issue.get("path", ""),
        })
    if not capability_available:
        issues.append(_issue("OPERATION_UNKNOWN", "capability_unavailable", "required capability is unavailable", "/capability", required=True))
    if user_required:
        issues.append(_issue("TARGET_AMBIGUOUS", "user_required", "user clarification is required before selecting a record, target or version", "/clarification", required=True))

    required_blocking = any(issue.get("required") for issue in issues) or any(query.get("required") for query in missing_queries)
    permanent_failure = False
    retryable_missing = False
    version_conflict = False
    for query in missing_queries:
        if not query.get("required"):
            continue
        reason = query.get("reason")
        if reason in {"version_incompatible", "type_error", "path_out_of_bounds", "path_type_error", "pointer_invalid", "invalid", "capability_unavailable"}:
            permanent_failure = True
        if reason == "version_incompatible":
            version_conflict = True
    for issue in issues:
        reason = issue.get("reason")
        if reason in {"invalid", "type_error", "path_out_of_bounds", "path_type_error", "pointer_invalid", "version_incompatible", "capability_unavailable", "enum_mismatch"} and issue.get("required"):
            permanent_failure = True
        if reason == "version_incompatible":
            version_conflict = True
        if issue.get("retryable"):
            retryable_missing = True
    if budget_exhausted is None:
        budget_exhausted = supplement_attempts >= max_supplements
    if not isinstance(budget_exhausted, bool):
        raise StableError("FIELD_TYPE_INVALID", "budget_exhausted must be boolean", "/budget_exhausted")
    if permanent_failure or (required_blocking and budget_exhausted):
        status = "failed"
    elif user_required:
        status = "waiting_user"
    elif required_blocking:
        status = "failed" if budget_exhausted else "waiting_supplement"
    elif retryable_missing:
        status = "failed" if budget_exhausted else "waiting_supplement"
    else:
        optional_degraded = any(query.get("impact") == "degrade" for query in missing_queries)
        optional_degraded = optional_degraded or any(
            not slot.get("filled") and slot.get("degrade_if_missing")
            for slot in (slots_result.get("slots") or {}).values()
        )
        optional_degraded = optional_degraded or bool(collection.get("warnings")) or bool(rule_set.get("warnings"))
        status = "degraded" if optional_degraded else "ready"
    if version_conflict and status != "failed":
        status = "failed"
    affected_steps = sorted({step for query in missing_queries for step in query.get("affected_steps", [])})
    if not affected_steps:
        affected_steps = [step["step_id"] for step in plan.get("steps", [])]
    actual_versions = clone(collection.get("actual_versions", []))
    if rule_set:
        actual_versions.append({
            "requirement_id": "rule:set",
            "category": "rule",
            "record_id": None,
            "record_version": rule_set.get("ruleset_version"),
            "version_source": rule_set.get("version_source"),
            "content_hash": rule_set.get("ruleset_sha256"),
            "rule_ids": rule_set.get("rule_order", []),
        })
    logic_versions = plan.get("logic", [])
    for logic in logic_versions:
        actual_versions.append({
            "requirement_id": logic["requirement_id"], "category": "logic",
            "record_id": logic.get("record_id"), "record_version": logic.get("version"),
            "logic_id": logic.get("logic_id"), "entrypoint": logic.get("entrypoint"),
            "runtime": logic.get("runtime"), "source_sha256": logic.get("source_sha256"),
            "source": logic.get("source"), "requested_version": logic.get("version"),
            "declared": True, "loaded": False,
        })
    status_reason = {
        "ready": "all required inputs are available and compatible",
        "degraded": "execution may continue only with explicit warnings and missing optional data",
        "waiting_supplement": "required data or a retryable read is unresolved within supplement budget",
        "waiting_user": "an unambiguous user selection or confirmation is required",
        "failed": "permanent validation/version failure or exhausted supplement budget",
    }[status]
    return {
        "status": status,
        "execution_allowed": status in {"ready", "degraded"},
        "pseudo_success_allowed": False,
        "reason": status_reason,
        "missing": unique_queries(missing_queries),
        "missing_queries": unique_queries(missing_queries),
        "issues": issues,
        "warnings": clone(collection.get("warnings", [])) + clone(rule_set.get("warnings", [])),
        "actual_versions": actual_versions,
        "affected_steps": affected_steps,
        "plan_sha256": plan.get("plan_sha256"),
        "ruleset_version": rule_set.get("ruleset_version"),
        "ruleset_sha256": rule_set.get("ruleset_sha256"),
        "policy_sha256": plan.get("policy_sha256"),
        "supplement": {
            "attempts": supplement_attempts,
            "max": max_supplements,
            "exhausted": bool(budget_exhausted),
        },
    }


def unique_queries(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort and deduplicate standardized missing queries deterministically."""
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for query in queries:
        identity = canonical_json(query)
        if identity in seen:
            continue
        seen.add(identity)
        result.append(clone(query))
    result.sort(key=lambda query: (
        str(query.get("query_id")), str(query.get("reason")),
        canonical_json(query.get("keys", [])), str(query.get("record_id") or ""),
    ))
    return result


def _execution_rule_layers(records: Iterable[Any]) -> list[dict[str, Any]]:
    """Extract original declarative rule layers from selected record envelopes."""
    layers: list[dict[str, Any]] = []
    for raw in records:
        document, _ = _rule_document(raw)
        raw_layers = document.get("layers")
        if isinstance(raw_layers, list):
            layers.extend(clone(layer) for layer in raw_layers if isinstance(layer, dict))
            continue
        if isinstance(document.get("rules"), list):
            layers.append({
                "layer": document.get("layer", 1),
                "priority": document.get("priority", 0),
                "enabled": document.get("enabled", True),
                "rules": clone(document["rules"]),
            })
            continue
        if "rule_id" in document or "conditions" in document or "actions" in document:
            layers.append({
                "layer": document.get("layer", 1),
                "priority": document.get("priority", 0),
                "enabled": document.get("enabled", True),
                "rules": [clone(document)],
            })
    return layers


def build_execution_input(prepared: dict[str, Any], input: Any = None) -> dict[str, Any]:
    """Materialize the exact prepared values for the local capability.

    The built-in segmentation/spacetime entrypoints cannot accept a preparation
    result directly.  This adapter copies only filled operation slots and
    selected rule records into their ordinary input shape, so an explicitly
    prepared run does not re-query the store and silently mix newer versions.
    The original caller input is never modified.
    """
    base = _command_payload(input) if input is not None else {}
    result = clone(base)
    values = prepared.get("slots", {}).get("values", {})
    if not isinstance(values, dict):
        raise StableError("OBJECT_INVALID", "prepared slot values must be an object", "/prepared/slots/values")
    for name in ("text", "a", "b", "side", "overflow_policy"):
        if (name not in result or result[name] is None) and values.get(name) is not None:
            result[name] = clone(values[name])
    if result.get("dictionary") is None and result.get("entries") is None and values.get("dictionary") is not None:
        result["dictionary"] = clone(values["dictionary"])
    if result.get("rules") is None and result.get("rule_set") is None:
        rule_records: list[Any] = []
        for requirement in prepared.get("plan", {}).get("requirements", []):
            if requirement.get("category") != "rule":
                continue
            rule_records.extend(prepared.get("collection", {}).get("records", {}).get(requirement["requirement_id"], []))
        layers = _execution_rule_layers(rule_records)
        if layers:
            result["rules"] = {"layers": layers}
    return result


def prepare_execution(
    capability: str | None = None,
    command: dict[str, Any] | None = None,
    *,
    input: Any = None,
    records: Any = None,
    store: Any = None,
    requirements: Iterable[Any] | None = None,
    extra_requirements: Iterable[Any] | None = None,
    slots: Iterable[Any] | None = None,
    rule_set: Any = None,
    rules: Any = None,
    explicit_refs: dict[str, Any] | list[Any] | None = None,
    allow_nondefault: bool = False,
    versions: dict[str, Any] | None = None,
    policy: dict[str, Any] | None = None,
    knowledge_versions: dict[str, Any] | None = None,
    capability_available: bool = True,
    user_required: bool = False,
    supplement_attempts: int = 0,
    max_supplements: int = 3,
    budget_exhausted: bool | None = None,
    strict_slots: bool = False,
    steps: Iterable[Any] | None = None,
) -> dict[str, Any]:
    """Run the complete pure preparation pipeline for one command.

    Invalid declarations and rule operators raise StableError.  Missing or
    unreadable *data* is represented in readiness, allowing the task engine to
    query or supplement it without entering execution.
    """
    if input is None:
        input = command
    plan = build_collection_plan(
        capability, command=command, requirements=requirements,
        extra_requirements=extra_requirements, versions=versions, policy=policy,
        steps=steps,
    )
    collection = collect_records(plan, store=store, records=records, explicit_refs=explicit_refs, allow_nondefault=allow_nondefault)
    definitions = slot_definitions(plan=plan, extra_slots=slots)
    default_record = None
    record_sources: dict[str, Any] = {}
    for rid, candidates in collection["records"].items():
        if candidates:
            record_sources[rid] = candidates
    if len(collection["records"]) == 1:
        default_record = next(iter(collection["records"].values()))[-1]
    filled = fill_slots(definitions, input=input, record=default_record, sources=record_sources, plan=plan, strict=strict_slots)
    # Knowledge role-specific sources fill the A/B/dictionary slots when the
    # caller supplied records rather than inline input values.
    for definition in definitions:
        name = definition["slot"]
        if name in filled["slots"] and filled["slots"][name]["filled"]:
            continue
        source_key = None
        if name == "a":
            source_key = "knowledge:a"
        elif name == "b":
            source_key = "knowledge:b"
        elif name in {"dictionary", "pos", "hierarchy", "description"}:
            source_key = "knowledge:" + name
        if source_key and collection["records"].get(source_key):
            source = collection["records"][source_key][-1]
            single = fill_slots([definition], input=input, record=source, strict=False)
            entry = single["slots"][name]
            if entry["filled"]:
                filled["slots"][name] = entry
                filled["values"][name] = entry["value"]
                for issue in list(filled["issues"]):
                    if issue.get("details", {}).get("slot") == name and issue in single["issues"]:
                        filled["issues"].remove(issue)
                # Rebuild the target tree deterministically after late fills.
                filled["tree"] = {}
                for slot_name, slot in sorted(filled["slots"].items()):
                    if slot["filled"]:
                        _assign_target(filled["tree"], slot["target"], slot["value"])
    input_payload = _command_payload(input) if input is not None else {}
    raw_rules = rule_set if rule_set is not None else rules
    if raw_rules is None and input_payload.get("rules") is not None:
        raw_rules = input_payload["rules"]
    if raw_rules is None:
        rule_records: list[Any] = []
        rule_rids = {item["requirement_id"] for item in plan["requirements"] if item["category"] == "rule"}
        for rid in sorted(rule_rids):
            rule_records.extend(collection["records"].get(rid, []))
        raw_rules = rule_records if rule_records else []
    try:
        version_map = dict(knowledge_versions or {})
        for ref in collection["actual_versions"]:
            if ref["category"] != "knowledge" or ref["record_version"] is None:
                continue
            for key in (ref["requirement_id"], ref.get("logical_key"), "knowledge:" + str(ref.get("kind"))):
                if key and not str(key).endswith(":None"):
                    version_map[str(key)] = ref["record_version"]
        explicit_rule_nondefault = allow_nondefault or any(
            ref.get("category") == "rule" and ref.get("explicit")
            for ref in collection.get("actual_versions", [])
        )
        prepared_rules = collect_rules(
            raw_rules, scenario=plan["capability"], capability=plan["capability"],
            knowledge_versions=version_map,
            explicit_nondefault=explicit_rule_nondefault,
        )
    except StableError as exc:
        prepared_rules = {
            "rules": [], "rule_order": [], "count": 0, "issues": [_error_from_exception(exc, required=True)],
            "warnings": [], "ruleset_version": None, "ruleset_sha256": None, "version_source": "unavailable",
        }
    result_readiness = readiness(
        plan, collection=collection, slots=filled, rules=prepared_rules,
        capability_available=capability_available, user_required=user_required,
        supplement_attempts=supplement_attempts, max_supplements=max_supplements,
        budget_exhausted=budget_exhausted,
    )
    prepared = {
        "schema_version": PREPARATION_VERSION,
        "capability": plan["capability"],
        "plan": plan,
        "collection": collection,
        "slots": filled,
        "rules": prepared_rules,
        "readiness": result_readiness,
        "versions": result_readiness["actual_versions"],
        "execution_allowed": result_readiness["execution_allowed"],
    }
    # Stable top-level aliases make the five requested artifacts easy to
    # persist in task extensions without interpreting internal subtrees.
    prepared["collection_manifest"] = clone(plan)
    prepared["slot_mapping"] = {
        "fill_order": clone(filled["fill_order"]),
        "slots": clone(filled["slots"]),
        "tree": clone(filled["tree"]),
        "input_sha256": filled["input_sha256"],
    }
    prepared["rule_order"] = list(prepared_rules.get("rule_order", []))
    prepared["knowledge_versions"] = clone(version_map)
    return prepared


class PreparationService:
    """Small reusable object facade; the store remains caller-owned."""

    def __init__(self, store: Any = None, *, max_supplements: int = 3) -> None:
        self.store = store
        self.max_supplements = max_supplements

    def plan(self, capability: str, **kwargs: Any) -> dict[str, Any]:
        return build_collection_plan(capability, **kwargs)

    def prepare(self, capability: str, command: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("store", self.store)
        kwargs.setdefault("max_supplements", self.max_supplements)
        return prepare_execution(capability, command, **kwargs)

    def fill(self, capability: str, **kwargs: Any) -> dict[str, Any]:
        return fill_slots(capability=capability, **kwargs)

    def rules(self, rules: Any, **kwargs: Any) -> dict[str, Any]:
        return collect_rules(rules, **kwargs)

    def hits(self, rules: Any, context: Any = None, **kwargs: Any) -> dict[str, Any]:
        return evaluate_rule_hits(rules, context, **kwargs)


def _version_binding(prepared: dict[str, Any]) -> dict[str, Any]:
    """Extract a stable, JSON-compatible version binding from preparation."""
    readiness_result = prepared.get("readiness", {})
    refs = prepared.get("versions", readiness_result.get("actual_versions", []))
    knowledge: dict[str, Any] = {}
    rules: dict[str, Any] = {}
    logic: dict[str, Any] = {}
    for ref in refs:
        category = ref.get("category")
        identity = ref.get("requirement_id") or ref.get("logical_key") or ref.get("record_id") or category
        binding = {
            "record_id": ref.get("record_id"),
            "version": ref.get("record_version"),
            "content_hash": ref.get("content_hash"),
            "source": ref.get("source"),
            "validation_status": ref.get("validation_status"),
            "kind": ref.get("kind"),
            "logical_key": ref.get("logical_key"),
        }
        if category == "knowledge":
            knowledge[str(identity)] = binding
        elif category == "rule":
            rules[str(identity)] = binding
        elif category == "logic":
            logic[str(identity)] = binding
    rule_set = prepared.get("rules", {})
    if rule_set:
        rules["set"] = {
            "version": rule_set.get("ruleset_version"),
            "content_hash": rule_set.get("ruleset_sha256"),
            "version_source": rule_set.get("version_source"),
            "rule_ids": rule_set.get("rule_order", []),
        }
    plan = prepared.get("plan", {})
    return {
        "input_sha256": prepared.get("input_sha256") or prepared.get("slots", {}).get("input_sha256"),
        "knowledge": knowledge,
        "rules": rules,
        "logic": logic,
        "policy_sha256": plan.get("policy_sha256"),
        "plan_sha256": plan.get("plan_sha256"),
        "compatibility": clone(plan.get("compatibility", {})),
    }


def create_run_context(
    prepared: dict[str, Any],
    *,
    run_id: str | None = None,
    task_id: str | None = None,
    step_id: str | None = None,
    checkpoint: Any = None,
    completed_steps: Iterable[str] | None = None,
    completed_results: Any = None,
    input_ref: str | None = None,
) -> dict[str, Any]:
    """Freeze input, knowledge, rule, logic and policy versions for one run.

    The returned context owns deep copies.  Later collection or store changes
    cannot mutate it.  Its deterministic ID is derived from the binding, not
    from a clock or random source.
    """
    if not isinstance(prepared, dict):
        raise StableError("OBJECT_INVALID", "prepared result must be an object", "/prepared")
    plan = require_object(prepared.get("plan", {}), "/prepared/plan")
    steps = _normalize_steps(plan.get("steps", []))
    completed = set(_string_list(completed_steps, "/completed_steps"))
    known_steps = {step["step_id"] for step in steps}
    unknown_completed = completed - known_steps
    if unknown_completed:
        raise StableError("FIELD_REQUIRED", "completed step is not in the execution plan", "/completed_steps", details={"steps": sorted(unknown_completed)})
    result_refs: dict[str, Any] = {}
    if completed_results:
        raw_results = completed_results.values() if isinstance(completed_results, dict) else completed_results
        if not isinstance(raw_results, Iterable) or isinstance(raw_results, (str, bytes)):
            raise StableError("FIELD_TYPE_INVALID", "completed_results must be an array or object", "/completed_results")
        for result in raw_results:
            if not isinstance(result, dict) or result.get("step_id") not in known_steps:
                raise StableError("FIELD_TYPE_INVALID", "each completed result needs a known step_id", "/completed_results")
            result_refs[result["step_id"]] = clone(result)
    completed_result_list = [
        result_refs.get(sid, {"step_id": sid, "valid": True, "result_ref": None})
        for sid in sorted(completed)
    ]
    bindings = _version_binding(prepared)
    core = {
        "schema_version": PREPARATION_VERSION,
        "run_id": run_id,
        "task_id": task_id,
        "step_id": step_id,
        "input_ref": input_ref,
        "versions": bindings,
        "binding_sha256": content_hash(bindings),
        "steps": steps,
        "completed_steps": sorted(completed),
        "completed_results": completed_result_list,
        "checkpoint": clone(checkpoint),
        "allow_explicit_nondefault": any(ref.get("explicit") for ref in prepared.get("versions", [])),
        "execution_allowed": prepared.get("execution_allowed", prepared.get("readiness", {}).get("execution_allowed", False)),
        "readiness_status": prepared.get("readiness", {}).get("status"),
    }
    context_hash = content_hash(core)
    return {
        **core,
        "context_version": context_hash,
        "context_id": "context-" + context_hash[:24],
        "parent_context_version": None,
        "change_set": [],
        "recompute_required": False,
        "recompute_steps": [],
    }


def verify_run_context(context: dict[str, Any]) -> dict[str, Any]:
    """Verify that frozen version bindings were not modified in place."""
    obj = require_object(context, "/context")
    expected = obj.get("binding_sha256")
    actual = content_hash(obj.get("versions", {}))
    if expected is not None and expected != actual:
        raise StableError(
            "RECORD_HASH_MISMATCH", "run context version binding was modified after it was frozen",
            "/context/versions", details={"expected": expected, "actual": actual},
        )
    return {"valid": True, "binding_sha256": actual, "context_version": obj.get("context_version")}


def _step_impact_map(steps: list[dict[str, Any]], capability: str) -> dict[str, set[str]]:
    """Map changed binding categories/requirements to declared step uses."""
    impact: dict[str, set[str]] = {}
    for step in steps:
        sid = step["step_id"]
        for use in step["uses"]:
            impact.setdefault(use, set()).add(sid)
            if ":" in use:
                category = use.split(":", 1)[0]
                impact.setdefault(category, set()).add(sid)
            elif use in {"input", "knowledge", "rule", "logic", "policy"}:
                impact.setdefault(use, set()).add(sid)
    # Capability execution always depends on all five binding groups even if
    # a custom plan omitted the corresponding explicit use token.
    execution = next((step["step_id"] for step in steps if step["step_id"] == capability), None)
    if execution:
        for group in ("input", "knowledge", "rule", "logic", "policy"):
            impact.setdefault(group, set()).add(execution)
    return impact


def _downstream(affected: set[str], steps: list[dict[str, Any]]) -> set[str]:
    """Propagate invalidation along declared depends_on edges."""
    by_id = {step["step_id"]: step for step in steps}
    changed = True
    result = set(affected)
    while changed:
        changed = False
        for step in steps:
            sid = step["step_id"]
            if sid in result:
                continue
            if any(parent in result for parent in step["depends_on"]):
                result.add(sid)
                changed = True
    # Steps producing the affected execution's result also include their own
    # validation/memory successors through normal dependency propagation.
    for sid in list(result):
        for parent in by_id.get(sid, {}).get("depends_on", []):
            if parent in result:
                continue
    return result


def _diff_binding(old: dict[str, Any], new: dict[str, Any]) -> list[dict[str, Any]]:
    """Compare version groups and return stable per-requirement changes."""
    changes: list[dict[str, Any]] = []
    description_kinds = {"description", "descriptions", "remarks", "notes", "example", "examples", "metadata"}
    for group in ("input", "knowledge", "rules", "logic", "policy", "plan"):
        if group == "input":
            before, after = old["versions"].get("input_sha256"), new["versions"].get("input_sha256")
            if before != after:
                changes.append({"group": "input", "requirement_id": "input", "old": before, "new": after, "fields": ["input"], "impact": "operational"})
            continue
        if group in {"policy", "plan"}:
            if group == "plan":
                # Plan hash changes often mirror a requirement version pin;
                # the concrete requirement diffs below carry the impact.
                continue
            before, after = old["versions"].get("policy_sha256"), new["versions"].get("policy_sha256")
            if before != after:
                changes.append({
                    "group": "policy", "requirement_id": "policy_sha256",
                    "old": before, "new": after, "fields": ["policy_sha256"],
                    "impact": "operational",
                })
            continue
        before_group = old["versions"].get(group, {})
        after_group = new["versions"].get(group, {})
        for rid in sorted(set(before_group) | set(after_group)):
            before = before_group.get(rid)
            after = after_group.get(rid)
            if before == after:
                continue
            fields = []
            if isinstance(before, dict) and isinstance(after, dict):
                fields = sorted({difference["path"].strip("/") for difference in canonical_compare(before, after)})
            impact = "operational"
            kind = (after or before).get("kind") if isinstance(after or before, dict) else None
            if kind in description_kinds:
                impact = "metadata_only"
            elif fields and all(field.startswith(("description", "remarks", "notes", "source")) for field in fields):
                impact = "metadata_only"
            changes.append({
                "group": "rule" if group == "rules" else group,
                "requirement_id": rid,
                "kind": kind,
                "old": clone(before),
                "new": clone(after),
                "fields": fields,
                "impact": impact,
            })
    return changes


def refresh_run_context(
    old_context: dict[str, Any],
    new_prepared: dict[str, Any],
    *,
    changes: list[dict[str, Any]] | None = None,
    checkpoint: Any = None,
) -> dict[str, Any]:
    """Create a new context version and a recomputation/invalidation plan.

    The old context is never modified.  A change explicitly marked
    ``impact='none'`` or detected as metadata-only yields a new binding but no
    recompute steps.  Operational changes identify affected candidates,
    invalidated completed results, pending affected steps and downstream
    recomputation steps.
    """
    old = require_object(clone(old_context), "/old_context")
    verify_run_context(old)
    new = create_run_context(
        new_prepared,
        run_id=old.get("run_id"), task_id=old.get("task_id"), step_id=old.get("step_id"),
        checkpoint=old.get("checkpoint"), completed_steps=old.get("completed_steps", []),
        completed_results=old.get("completed_results", []), input_ref=old.get("input_ref"),
    )
    prior_changes = old.get("change_set", [])
    if prior_changes:
        new["previous_changes"] = clone(prior_changes)
        new["context_version"] = content_hash({
            "base_context_version": new["context_version"],
            "previous_changes": prior_changes,
        })
        new["context_id"] = "context-" + new["context_version"][:24]
    detected = _diff_binding(old, new)
    explicit_changes = clone(changes or [])
    for change in explicit_changes:
        if not isinstance(change, dict) or "requirement_id" not in change:
            raise StableError("FIELD_REQUIRED", "each change needs requirement_id", "/changes")
    # Explicit annotations refine/override a detected change for the same
    # requirement instead of reporting the same version update twice.
    merged_changes: dict[tuple[str, str], dict[str, Any]] = {}
    for change in detected + explicit_changes:
        group = str(change.get("group", str(change["requirement_id"]).split(":", 1)[0]))
        key = (group, str(change["requirement_id"]))
        if key in merged_changes:
            merged_changes[key] = {**merged_changes[key], **change}
        else:
            merged_changes[key] = change
    all_changes = [merged_changes[key] for key in sorted(merged_changes)]
    steps = old.get("steps", [])
    capability = new_prepared.get("capability", "")
    impact_map = _step_impact_map(steps, capability)
    affected: set[str] = set()
    candidate_impacts: list[dict[str, Any]] = []
    for change in all_changes:
        impact = change.get("impact", "operational")
        if change.get("kind") in {"description", "descriptions", "remarks", "notes", "example", "examples", "metadata"}:
            impact = "metadata_only"
        rid = str(change.get("requirement_id"))
        group = str(change.get("group", rid.split(":", 1)[0] if ":" in rid else rid))
        candidate_impacts.append({
            "requirement_id": rid,
            "group": group,
            "old": clone(change.get("old")),
            "new": clone(change.get("new")),
            "fields": clone(change.get("fields", [])),
            "impact": impact,
        })
        if impact in {"none", "metadata_only"}:
            continue
        matched_uses = {rid, group}
        if ":" in rid:
            matched_uses.add(rid.split(":", 1)[0])
            matched_uses.add(rid.split(":", 1)[1])
        kind = change.get("kind")
        if kind:
            matched_uses.add(str(kind))
            matched_uses.add(group + ":" + str(kind))
        for use in matched_uses:
            affected.update(impact_map.get(use, set()))
        # Explicit affected_steps may name steps directly.
        for sid in change.get("affected_steps", []):
            if any(step["step_id"] == sid for step in steps):
                affected.add(sid)
    if affected:
        affected = _downstream(affected, steps)
    order = [step["step_id"] for step in steps]
    affected_steps = [sid for sid in order if sid in affected]
    completed = set(old.get("completed_steps", []))
    invalidated = [sid for sid in affected_steps if sid in completed]
    pending = [sid for sid in affected_steps if sid not in completed]
    recompute = affected_steps if any(sid in completed for sid in affected_steps) else pending
    # Even before a step completed, a changed binding means the pending step
    # must use the new context; it is included as recompute/preparation work.
    resume_from = affected_steps[0] if affected_steps else None
    new["parent_context_version"] = old["context_version"]
    new["change_set"] = prior_changes + candidate_impacts
    new["recompute_required"] = bool(recompute)
    new["recompute_steps"] = recompute
    new["affected_steps"] = affected_steps
    new["invalidated_completed_steps"] = invalidated
    old_results = {
        result.get("step_id"): result for result in old.get("completed_results", [])
        if isinstance(result, dict)
    }
    new["invalidated_results"] = [
        {**old_results.get(sid, {}), "step_id": sid, "reason": "dependency_version_changed", "valid": False}
        for sid in invalidated
    ]
    new["affected_candidates"] = [
        {"step_id": sid, "requirement_ids": sorted({change["requirement_id"] for change in candidate_impacts if change["impact"] not in {"none", "metadata_only"}})}
        for sid in affected_steps
    ]
    new["completed_steps"] = [sid for sid in order if sid in completed and sid not in invalidated]
    new["completed_results"] = [
        result for result in old.get("completed_results", [])
        if result.get("step_id") not in invalidated
    ]
    new["affected_pending_steps"] = pending
    new["candidate_impacts"] = candidate_impacts
    new["unaffected_steps"] = [sid for sid in order if sid not in affected]
    new["resume_from"] = resume_from
    new["checkpoint"] = clone(checkpoint) if checkpoint is not None else clone(old.get("checkpoint"))
    new["recompute_policy"] = "new_context_version_only_old_context_immutable"
    new["base_context_version"] = new["context_version"]
    new["context_version"] = content_hash({
        key: value for key, value in new.items() if key not in {"context_version", "context_id"}
    })
    new["context_id"] = "context-" + new["context_version"][:24]
    return new


def record_run_progress(
    old_context: dict[str, Any],
    step_id: str,
    result_ref: Any = None,
    *,
    checkpoint: Any = None,
) -> dict[str, Any]:
    """Return a new context after one step's result has been durably stored.

    The previous context remains byte-for-byte unchanged.  Replaying the same
    step and result reference is idempotent and returns a deep copy of the
    current context rather than manufacturing another version.
    """
    old = require_object(clone(old_context), "/old_context")
    verify_run_context(old)
    step_id = require_string(step_id, "/step_id", allow_empty=False)
    known_steps = {step["step_id"] for step in old.get("steps", []) if isinstance(step, dict)}
    if step_id not in known_steps:
        raise StableError("FIELD_REQUIRED", "completed step is not in the execution plan", "/step_id", details={"step_id": step_id})
    prior_results = [clone(item) for item in old.get("completed_results", []) if isinstance(item, dict)]
    existing = next((item for item in prior_results if item.get("step_id") == step_id), None)
    if step_id in old.get("completed_steps", []) and existing is not None and canonical_json(existing.get("result_ref")) == canonical_json(result_ref):
        return old
    result_entry = {"step_id": step_id, "valid": True, "result_ref": clone(result_ref)}
    if existing is None:
        prior_results.append(result_entry)
    else:
        prior_results = [result_entry if item.get("step_id") == step_id else item for item in prior_results]
    order = [step["step_id"] for step in old.get("steps", [])]
    completed = set(old.get("completed_steps", [])) | {step_id}
    new = clone(old)
    new["completed_steps"] = [sid for sid in order if sid in completed]
    by_step = {item.get("step_id"): item for item in prior_results}
    new["completed_results"] = [by_step[sid] for sid in new["completed_steps"] if sid in by_step]
    new["parent_context_version"] = old.get("context_version")
    if checkpoint is not None:
        new["checkpoint"] = clone(checkpoint)
    new["recompute_required"] = False
    new["recompute_steps"] = []
    new["invalidated_completed_steps"] = []
    new["invalidated_results"] = []
    new["affected_pending_steps"] = [sid for sid in order if sid not in completed]
    new["resume_from"] = next((sid for sid in order if sid not in completed), None)
    new["context_version"] = content_hash({
        key: value for key, value in new.items() if key not in {"context_version", "context_id"}
    })
    new["context_id"] = "context-" + new["context_version"][:24]
    return new


def supplement_context(
    old_context: dict[str, Any],
    new_prepared: dict[str, Any],
    *,
    changes: list[dict[str, Any]] | None = None,
    checkpoint: Any = None,
) -> dict[str, Any]:
    """Alias for mid-run supplemental knowledge/rule/logic versions."""
    return refresh_run_context(old_context, new_prepared, changes=changes, checkpoint=checkpoint)


def recomputation_plan(
    old_context: dict[str, Any],
    new_prepared: dict[str, Any],
    *,
    changes: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return only the deterministic impact/recompute portion of a refresh."""
    refreshed = refresh_run_context(old_context, new_prepared, changes=changes)
    return {
        "parent_context_version": refreshed["parent_context_version"],
        "context_version": refreshed["context_version"],
        "candidate_impacts": refreshed["candidate_impacts"],
        "affected_steps": refreshed["affected_steps"],
        "invalidated_completed_steps": refreshed["invalidated_completed_steps"],
        "completed_steps": refreshed["completed_steps"],
        "affected_pending_steps": refreshed["affected_pending_steps"],
        "recompute_steps": refreshed["recompute_steps"],
        "unaffected_steps": refreshed["unaffected_steps"],
        "resume_from": refreshed["resume_from"],
        "recompute_required": refreshed["recompute_required"],
    }


# Descriptive aliases for host task-engine integration.
generate_collection_manifest = build_collection_plan
map_slots = fill_slots
check_readiness = readiness
snapshot_run_context = create_run_context
refresh_context = refresh_run_context
plan_recomputation = recomputation_plan
collect_rule_set = collect_rules
prepare = prepare_execution


__all__ = [
    "ACTION_OPS",
    "CONDITION_OPS",
    "PreparationService",
    "build_collection_plan",
    "build_execution_input",
    "generate_collection_manifest",
    "map_slots",
    "check_readiness",
    "snapshot_run_context",
    "refresh_context",
    "plan_recomputation",
    "collect_rule_set",
    "prepare",
    "capability_name",
    "capability_spec",
    "collect_records",
    "collect_rules",
    "create_run_context",
    "evaluate_rule_hits",
    "explain_rule_hits",
    "fill_slots",
    "merge_tree",
    "prepare_execution",
    "readiness",
    "record_run_progress",
    "recomputation_plan",
    "refresh_run_context",
    "resolve_pointer",
    "slot_definitions",
    "supplement_context",
    "verify_run_context",
]
