"""Six-slot validation and explicitly bounded spacetime operations.

Only basic coordinate translation, exact same-shape add/sub, explicit
single-target cross-dimension updates and 1D discrete-grid set operations
have formulas here.  General collision, high-dimensional penetration and
hyper-operation semantics remain ``SPEC_REQUIRED``.
"""
from __future__ import annotations

import json
import os
from decimal import InvalidOperation, ROUND_HALF_EVEN, localcontext
from pathlib import Path
from typing import Any, Iterable

from .contracts import UINT64_MAX, Decimal, StableError, canonical_json, content_hash, decimal_divide, decimal_value, integer
from .util import clone, get_path, path_string, require_array, require_object, require_string, set_path

SIX_NAMES = ("time_base", "time_coefficient", "time_range", "space_base", "space_coefficient", "space_range")
SIX_CHINESE = ("时间基数", "时间系数", "时间范围", "空间基数", "空间系数", "空间范围")
SIDES = {"time": ("time", "时间"), "space": ("space", "空间")}
DIRECTIONS = {
    "上": (0, 1, 0), "+Y": (0, 1, 0),
    "下": (0, -1, 0), "-Y": (0, -1, 0),
    "左": (-1, 0, 0), "-X": (-1, 0, 0),
    "右": (1, 0, 0), "+X": (1, 0, 0),
    "前": (0, 0, 1), "+Z": (0, 0, 1),
    "后": (0, 0, -1), "-Z": (0, 0, -1),
}
OPPOSITE_DIRECTION = {
    "+X": "-X", "-X": "+X", "+Y": "-Y", "-Y": "+Y", "+Z": "-Z", "-Z": "+Z",
    "右": "左", "左": "右", "上": "下", "下": "上", "前": "后", "后": "前",
}
UNDEFINED_OPERATIONS = {
    "*", "/", "×", "÷", "↑", "↓", "↑↑", "↓↓", "hyper", "hyperoperation",
    "expand", "shrink", "multiply", "divide", "乘", "除", "扩大", "缩小",
}
SUPPLEMENT_PROFILE = "sup-v1"
SUP_DECIMAL_PRECISION = 28
DEFAULT_MAX_CELLS = 1_048_576
EXPAND_OPERATIONS = {"expand", "扩大", "↑", "spacetime.expand"}
EXPAND_REPEAT_OPERATIONS = {"↑↑", "expand.repeat", "spacetime.expand_repeat"}
SHRINK_OPERATIONS = {"shrink", "缩小", "↓", "spacetime.shrink"}
SHRINK_REPEAT_OPERATIONS = {"↓↓", "shrink.repeat", "spacetime.shrink_repeat"}
EVENT_SCHEMA_VERSION = "spacetime.event.v1"
SESSION_VERSION = "spacetime-session-v1"


def six_validate(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate exactly six operational slots and their explicit metadata.

    Values may be missing (never replaced by zero).  A slot can be a scalar or
    an object carrying ``value/value_type/unit/min/max/source``.  Numeric slots
    use the exact decimal parser; host floats, NaN and infinity are rejected
    unless a string/boolean/any type is explicitly declared.  The six-element
    formula itself remains undefined even when all six values are present.
    """
    payload = require_object(payload, "/payload")
    if payload.get("calculate") is True or payload.get("formula") not in (None, ""):
        raise StableError("SPEC_REQUIRED", "formal six-element calculation formula is not defined", "/payload/formula", details={"spec": "00-06"})
    units = payload.get("units")
    if units is not None:
        require_array(units, "/payload/units")
        validated = [_validate_unit(item, f"/payload/units/{index}", payload) for index, item in enumerate(units)]
    else:
        raw = payload.get("unit", payload.get("record", payload.get("elements", payload)))
        validated = [_validate_unit(raw, "/payload/unit", payload)]
    if payload.get("require_complete") is True:
        for index, unit in enumerate(validated):
            if unit["missing_slots"]:
                raise StableError("SIX_ELEMENT_MISSING", "require_complete=true and six slots are incomplete", f"/payload/units/{index}", details={"missing_slots": unit["missing_slots"]})
    return {
        "valid": True,
        "element_count": 6,
        "fixed_elements": list(SIX_NAMES),
        "fixed_elements_chinese": list(SIX_CHINESE),
        "units": validated,
        "formula_status": "SPEC_REQUIRED",
    }


def _slot_source(value: Any, unit: dict[str, Any]) -> Any:
    """Select slot-level provenance, then unit-level provenance."""
    if isinstance(value, dict) and value.get("source") is not None:
        return value["source"]
    return unit.get("source")


def _validate_source(source: Any, path: str, *, required: bool) -> Any:
    """Validate an input pointer/reference without fetching external data."""
    if source is None:
        if required:
            raise StableError("SOURCE_INVALID", "an operational value requires source provenance", path)
        return None
    if isinstance(source, str):
        return require_string(source, path, allow_empty=False)
    source = require_object(source, path)
    pointer = source.get("input_path", source.get("source_path"))
    if pointer is not None:
        require_string(pointer, f"{path}/input_path", allow_empty=False)
    for key in ("source_ref", "record_id", "unit_ref"):
        if source.get(key) is not None:
            require_string(source[key], f"{path}/{key}", allow_empty=False)
    if required and not any(source.get(key) is not None for key in ("input_path", "source_path", "source_ref", "record_id", "input_span", "evidence")):
        raise StableError("SOURCE_INVALID", "source needs an input pointer, reference, record ID or evidence", path)
    return clone(source)


def _json_number(value: Any) -> Any:
    """Keep validated decimal values lossless in JSON-facing reports."""
    if isinstance(value, Decimal):
        return format(value, "f")
    return clone(value)


def _validate_slot_range(value: Any, name: str, path: str) -> dict[str, Any] | None:
    """Validate an explicit two-end time/space range without inferring units."""
    endpoints: Any = None
    if isinstance(value, list):
        if len(value) != 2:
            raise StableError("BOUNDS_INVALID", "a range array must contain exactly [start,end]", path)
        endpoints = value
    elif isinstance(value, dict) and any(key in value for key in ("start", "end", "minimum", "maximum", "min_value", "max_value")):
        start = value.get("start", value.get("minimum", value.get("min_value")))
        end = value.get("end", value.get("maximum", value.get("max_value")))
        if start is None or end is None:
            raise StableError("BOUNDS_INVALID", "range requires both start and end", path)
        endpoints = [start, end]
    if endpoints is None:
        return None
    left = decimal_value(endpoints[0], path=f"{path}/0")
    right = decimal_value(endpoints[1], path=f"{path}/1")
    if left > right:
        raise StableError("BOUNDS_INVALID", "range start must not exceed range end", path, details={"slot": name})
    return {"start": _json_number(left), "end": _json_number(right), "half_open": bool(value.get("half_open", False)) if isinstance(value, dict) else False}


def _validate_unit(raw: Any, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Validate one unit while allowing dimensional metadata around six slots."""
    payload = payload or {}
    if isinstance(raw, list):
        if len(raw) != 6:
            raise StableError("SIX_ELEMENT_COUNT_INVALID", "six-element list must contain exactly six values", path)
        unit: dict[str, Any] = dict(zip(SIX_NAMES, raw))
    else:
        unit = require_object(raw, path)
    require_source = payload.get("require_source") is True or unit.get("require_source") is True
    default_types = payload.get("slot_types", {})
    if default_types is not None:
        default_types = require_object(default_types, "/payload/slot_types")
    slot_bounds = payload.get("bounds", {})
    if slot_bounds is not None:
        slot_bounds = require_object(slot_bounds, "/payload/bounds")
    missing: list[str] = []
    present: list[str] = []
    values: dict[str, Any] = {}
    sources: dict[str, Any] = {}
    types: dict[str, Any] = {}
    units: dict[str, Any] = {}
    for name, chinese in zip(SIX_NAMES, SIX_CHINESE):
        slot_path = f"{path}/{name}"
        value = unit.get(name, unit.get(chinese))
        descriptor = value if isinstance(value, dict) else {}
        if isinstance(value, dict) and "value" in value:
            value = value.get("value")
        if name.endswith("_range") and isinstance(value, dict) and "value" not in value and any(key in value for key in ("start", "end", "minimum", "maximum", "min_value", "max_value")):
            value = clone(value)
        if value is None:
            missing.append(name)
            values[name] = None
            continue
        present.append(name)
        declared_type = descriptor.get("value_type", descriptor.get("type", default_types.get(name, payload.get("value_type"))))
        if declared_type is not None:
            declared_type = require_string(declared_type, f"{slot_path}/value_type", allow_empty=False)
        range_report = _validate_slot_range(value, name, slot_path) if name.endswith("_range") else None
        kind = declared_type or ("range" if range_report is not None else "exact_number")
        types[name] = kind
        if range_report is not None:
            if kind not in {"range", "int", "integer", "decimal", "number", "numeric", "exact_number"}:
                raise StableError("VALUE_TYPE_MISMATCH", "range endpoints are numeric and cannot use the declared scalar type", f"{slot_path}/value_type")
            checked = None
        elif kind in {"int", "integer"}:
            checked = integer(value, name=name, path=slot_path)
        elif kind in {"decimal", "number", "numeric", "exact_number"}:
            checked = decimal_value(value, path=slot_path)
        elif kind in {"string", "text"}:
            checked = require_string(value, slot_path)
        elif kind in {"boolean", "bool"}:
            if not isinstance(value, bool):
                raise StableError("VALUE_TYPE_MISMATCH", "slot requires boolean", slot_path)
            checked = value
        elif kind in {"any", "json"}:
            checked = clone(value)
        else:
            raise StableError("VALUE_TYPE_MISMATCH", "unsupported six-slot declared type", f"{slot_path}/value_type", details={"value_type": kind})
        bound = slot_bounds.get(name, {})
        if bound is not None:
            bound = require_object(bound, f"/payload/bounds/{name}")
        minimum = descriptor.get("min_value", descriptor.get("minimum", bound.get("min_value", bound.get("minimum"))))
        maximum = descriptor.get("max_value", descriptor.get("maximum", bound.get("max_value", bound.get("maximum"))))
        if range_report is not None:
            minimum = maximum = None
        if minimum is not None or maximum is not None:
            low = decimal_value(minimum, path=f"{slot_path}/minimum") if minimum is not None else None
            high = decimal_value(maximum, path=f"{slot_path}/maximum") if maximum is not None else None
            if low is not None and high is not None and low > high:
                raise StableError("BOUNDS_INVALID", "slot minimum exceeds maximum", slot_path)
            comparable = decimal_value(checked, path=slot_path) if checked is not None and kind in {"int", "integer", "decimal", "number", "numeric", "exact_number"} else None
            if comparable is not None and high is not None and comparable > high:
                raise StableError("NUMBER_OUT_OF_RANGE", "six-slot value exceeds its maximum", slot_path, details={"slot": name})
            if comparable is not None and low is not None and comparable < low:
                raise StableError("NUMBER_OUT_OF_RANGE", "six-slot value is below its minimum", slot_path, details={"slot": name})
        values[name] = _json_number(checked) if range_report is None else range_report
        if descriptor.get("unit") is not None or unit.get("unit") is not None:
            units[name] = _unit(descriptor.get("unit", unit.get("unit")), f"{slot_path}/unit")
        source = _validate_source(_slot_source(descriptor, unit), f"{slot_path}/source", required=require_source)
        if source is not None:
            sources[name] = source
        if "dimension" in descriptor:
            _dimension(descriptor, slot_path)
    attributes = unit.get("attributes")
    if attributes is not None:
        require_object(attributes, f"{path}/attributes")
    known = set(SIX_NAMES) | set(SIX_CHINESE) | {
        "id", "unit_ref", "dimension", "shape", "coordinates", "coordinate",
        "attributes", "value_type", "type", "time", "space", "source", "unit",
        "layer_id", "layer_index", "require_source", "record_id", "record_version",
    }
    for key in unit:
        if key not in known and (key.endswith("_base") or key.endswith("_coefficient") or key.endswith("_range")):
            raise StableError("SIX_ELEMENT_COUNT_INVALID", "unknown operational element would exceed six slots", f"{path}/{key}")
    dimension = None
    if "dimension" in unit:
        dimension = _dimension(unit, path)
    layer_id = unit.get("layer_id", unit.get("layer"))
    if layer_id is not None:
        layer_id = require_string(layer_id, f"{path}/layer_id", allow_empty=False)
    result = {
        "element_count": 6,
        "present": present,
        "missing_slots": missing,
        "status": "complete" if not missing else "partial",
    }
    detailed = payload.get("include_details") is True or require_source or attributes is not None or dimension is not None or layer_id is not None or bool(units) or bool(sources) or any(isinstance(unit.get(name, unit.get(chinese)), dict) for name, chinese in zip(SIX_NAMES, SIX_CHINESE))
    if detailed:
        result.update({
            "values": values,
            "value_types": types,
            "slot_units": units,
            "sources": sources,
            "source_preserved": not require_source or len(sources) == len(present),
            **({"dimension": dimension} if dimension is not None else {}),
            **({"layer_id": layer_id} if layer_id is not None else {}),
            "attributes": clone(attributes) if attributes is not None else {},
        })
    return result


def _supplement_profile(payload: dict[str, Any], *, required: bool = False) -> str:
    """Read the versioned supplement profile; ``none`` keeps legacy behavior."""
    raw = payload.get("profile", "none")
    if isinstance(raw, dict):
        raw = raw.get("id", raw.get("name", "none"))
    if raw is None or raw == "":
        raw = "none"
    if not isinstance(raw, str) or raw not in {"none", SUPPLEMENT_PROFILE}:
        raise StableError("POLICY_INVALID", "profile must be none or sup-v1", "/payload/profile")
    if required and raw != SUPPLEMENT_PROFILE:
        raise StableError(
            "SPEC_REQUIRED",
            "this operation is defined only under the explicit sup-v1 profile",
            "/payload/profile",
            details={"spec": "00-06", "required_profile": SUPPLEMENT_PROFILE, "actual_profile": raw},
        )
    return raw


def _six_values(component: dict[str, Any], path: str) -> dict[str, Any]:
    """Validate one six-slot unit and return slot values/ranges including nulls."""
    report = _validate_unit(component, path, {"include_details": True})
    return report.get("values", {})


def _six_pair(payload: dict[str, Any], side: str) -> tuple[dict[str, Any], str, dict[str, Any], str]:
    """Apply same-side dimension/type/unit/shape preconditions to A and B."""
    a, apath = _scene(payload, "a")
    b, bpath = _scene(payload, "b")
    ac, acp = _component(a, side, apath)
    bc, bcp = _component(b, side, bpath)
    adim = _dimension(ac, acp)
    bdim = _dimension(bc, bcp)
    if adim != bdim:
        raise StableError("DIMENSION_MISMATCH", "six-slot arithmetic requires equal same-side dimensions", f"{bcp}/dimension", details={"source_dimension": adim, "target_dimension": bdim})
    atype = _value_type(ac, acp) or _value_type(a, apath)
    btype = _value_type(bc, bcp) or _value_type(b, bpath)
    if atype is not None and btype is not None and atype != btype:
        raise StableError("VALUE_TYPE_MISMATCH", "six-slot value types differ", f"{bcp}/value_type", details={"source_type": atype, "target_type": btype})
    aunit = _unit(ac.get("unit"), f"{acp}/unit")
    bunit = _unit(bc.get("unit"), f"{bcp}/unit")
    if aunit is not None and bunit is not None and _unit_key(aunit) != _unit_key(bunit):
        raise StableError("UNIT_MISMATCH", "six-slot units differ without a declared conversion", f"{bcp}/unit")
    a_shape = ac.get("shape") if isinstance(ac.get("shape"), list) else None
    b_shape = bc.get("shape") if isinstance(bc.get("shape"), list) else None
    if a_shape is not None and b_shape is not None and a_shape != b_shape:
        raise StableError("SHAPE_INCOMPATIBLE", "six-slot shapes differ", f"{bcp}/shape", details={"source_shape": a_shape, "target_shape": b_shape})
    return ac, acp, bc, bcp


def six_add_subtract(payload: dict[str, Any], op: str) -> dict[str, Any]:
    """Add/subtract six slots under sup-v1, including interval slots (ST-R3).

    Scalar slots use the existing exact-integer rule.  Interval slots combine
    endpoints: add ``[a.start+b.start, a.end+b.end]``; subtract
    ``[a.start-b.end, a.end-b.start]``.  Slot-specific bounds and the
    overflow policy are applied per endpoint before the result is returned.
    """
    payload = require_object(payload, "/payload")
    profile = _supplement_profile(payload, required=True)
    if op in {"add", "+", "plus"}:
        normalized = "add"
    elif op in {"subtract", "sub", "-", "minus"}:
        normalized = "subtract"
    else:
        raise StableError("OPERATION_UNKNOWN", "six-slot arithmetic supports add/subtract only", "/payload/op")
    side = _selected_side(payload)
    ac, acp, bc, bcp = _six_pair(payload, side)
    left = _six_values(ac, acp)
    right = _six_values(bc, bcp)
    low, high, policy = _numeric_bounds(payload)
    values: dict[str, Any] = {}
    warnings: list[dict[str, Any]] = []
    leaves: list[dict[str, Any]] = []
    for name in SIX_NAMES:
        slot_path = f"{bcp}/{name}"
        a_value = left.get(name)
        b_value = right.get(name)
        if a_value is None and b_value is None:
            values[name] = None
            continue
        if a_value is None or b_value is None:
            raise StableError("SIX_ELEMENT_MISSING", "both sides must provide a slot used in arithmetic", slot_path, details={"slot": name, "source_missing": a_value is None, "target_missing": b_value is None})
        if isinstance(a_value, dict) != isinstance(b_value, dict):
            raise StableError("VALUE_TYPE_MISMATCH", "range and scalar slots cannot be mixed", slot_path, details={"slot": name})
        if isinstance(a_value, dict):
            if normalized == "add":
                start, first_warnings = _exact_binop(a_value["start"], b_value["start"], "add", low, high, policy, f"{slot_path}/start")
                end, second_warnings = _exact_binop(a_value["end"], b_value["end"], "add", low, high, policy, f"{slot_path}/end")
            else:
                start, first_warnings = _exact_binop(a_value["start"], b_value["end"], "subtract", low, high, policy, f"{slot_path}/start")
                end, second_warnings = _exact_binop(a_value["end"], b_value["start"], "subtract", low, high, policy, f"{slot_path}/end")
            warnings.extend(first_warnings)
            warnings.extend(second_warnings)
            if start > end:
                raise StableError("BOUNDS_INVALID", "slot interval start exceeds end after the operation", slot_path, details={"slot": name, "start": str(start), "end": str(end)})
            values[name] = [start, end]
            leaves.append({"slot": name, "kind": "range", "operation": normalized, "operand_a": clone(a_value), "operand_b": clone(b_value), "result": [start, end], "exact": True})
        else:
            value, new_warnings = _exact_binop(a_value, b_value, normalized, low, high, policy, slot_path)
            warnings.extend(new_warnings)
            values[name] = value
            leaves.append({"slot": name, "kind": "scalar", "operation": normalized, "operand_a": clone(a_value), "operand_b": clone(b_value), "result": value, "exact": True})
    return {
        "operation": normalized,
        "side": side,
        "six_elements": values,
        "present": [name for name in SIX_NAMES if values[name] is not None],
        "missing_slots": [name for name in SIX_NAMES if values[name] is None],
        "dimension": _dimension(bc, bcp),
        "overflow_policy": policy,
        "warnings": warnings,
        "leaf_operations": leaves,
        "profile": profile,
        "exact_integer": True,
        "formula_status": "defined_six_slot_interval_add_sub_sup_v1",
    }


def _decimal_limits(payload: dict[str, Any]) -> tuple[Decimal | None, Decimal | None, str]:
    """Read optional exact-decimal bounds and the shared overflow policy."""
    policy = payload.get("overflow_policy", payload.get("overflow", "error"))
    if isinstance(policy, dict):
        minimum = policy.get("min_value", policy.get("minimum"))
        maximum = policy.get("max_value", policy.get("maximum"))
        mode = policy.get("policy", "error")
    else:
        minimum = payload.get("min_value", payload.get("minimum"))
        maximum = payload.get("max_value", payload.get("maximum"))
        mode = policy
    if mode not in {"error", "saturate"}:
        raise StableError("POLICY_INVALID", "overflow_policy must be error or saturate", "/payload/overflow_policy")
    low = None if minimum is None else decimal_value(minimum, path="/payload/min_value")
    high = None if maximum is None else decimal_value(maximum, path="/payload/max_value")
    if low is not None and high is not None and low > high:
        raise StableError("BOUNDS_INVALID", "min_value must not exceed max_value", "/payload/min_value")
    return low, high, mode


def _decimal_apply(value: Decimal, low: Decimal | None, high: Decimal | None, mode: str, path: str) -> tuple[Decimal, list[dict[str, Any]]]:
    """Clamp or reject one exact decimal result without binary rounding."""
    original = value
    warnings: list[dict[str, Any]] = []
    if high is not None and value > high:
        if mode == "error":
            raise StableError("SPACETIME_OVERFLOW", "decimal result exceeds max_value", path, details={"result": _json_number(original), "max_value": _json_number(high)})
        value = high
    if low is not None and value < low:
        if mode == "error":
            raise StableError("SPACETIME_UNDERFLOW", "decimal result is below min_value", path, details={"result": _json_number(original), "min_value": _json_number(low)})
        value = low
    if value != original:
        warnings.append({"code": "SPACETIME_SATURATED", "path": path, "details": {"unclamped": _json_number(original), "stored": _json_number(value)}})
    return value, warnings


def _scaled_json(value: Decimal) -> Any:
    """Render a scaled decimal as an exact integer when possible, else text."""
    if value == value.to_integral_value():
        return int(value)
    return format(value, "f")


def _scale_decimal(value: Any, scalar: Decimal, op: str, path: str) -> Decimal:
    """Multiply/divide one exact decimal with 28 significant digits, half-even."""
    left = decimal_value(value, path=path)
    if op == "divide":
        return decimal_divide(left, scalar, precision=SUP_DECIMAL_PRECISION, rounding="half_even", path="/payload/scalar")
    with localcontext() as context:
        context.prec = SUP_DECIMAL_PRECISION
        context.rounding = ROUND_HALF_EVEN
        try:
            return left * scalar
        except (InvalidOperation, OverflowError):
            raise StableError("NUMBER_OUT_OF_RANGE", "exact decimal multiplication overflowed", path) from None


def six_scale(payload: dict[str, Any], op: str) -> dict[str, Any]:
    """Multiply/divide six slots by one scalar under sup-v1 (ST-R5).

    Non-scalar multipliers (tensor/matrix products) remain ``SPEC_REQUIRED``.
    Division by zero returns ``NUMBER_INVALID``.  Results use 28 significant
    digits with ``ROUND_HALF_EVEN``; interval endpoints are swapped when the
    scalar is negative.
    """
    payload = require_object(payload, "/payload")
    profile = _supplement_profile(payload, required=True)
    if op in {"multiply", "mul", "×", "*", "乘"}:
        normalized = "multiply"
    elif op in {"divide", "div", "÷", "/", "除"}:
        normalized = "divide"
    else:
        raise StableError("OPERATION_UNKNOWN", "six-slot scaling supports multiply/divide only", "/payload/op")
    side = _selected_side(payload)
    scene, spath = _scene(payload, "a")
    component, cpath = _component(scene, side, spath)
    _dimension(component, cpath)
    scalar = payload.get("scalar", payload.get("by", payload.get("s")))
    if scalar is None:
        raise StableError("FIELD_REQUIRED", "six-slot scaling requires scalar", "/payload/scalar")
    if isinstance(scalar, (list, dict)):
        raise StableError("SPEC_REQUIRED", "non-scalar multiplication/division is not defined", "/payload/scalar", details={"spec": "00-06"})
    scalar_value = decimal_value(scalar, path="/payload/scalar")
    if normalized == "divide" and scalar_value.is_zero():
        raise StableError("NUMBER_INVALID", "division by zero is undefined", "/payload/scalar", details={"reason": "division_by_zero"})
    low, high, policy = _decimal_limits(payload)
    raw = _six_values(component, cpath)
    values: dict[str, Any] = {}
    warnings: list[dict[str, Any]] = []
    leaves: list[dict[str, Any]] = []
    for name in SIX_NAMES:
        slot_path = f"{cpath}/{name}"
        current = raw.get(name)
        if current is None:
            values[name] = None
            continue
        if isinstance(current, dict):
            start = _scale_decimal(current["start"], scalar_value, normalized, f"{slot_path}/start")
            end = _scale_decimal(current["end"], scalar_value, normalized, f"{slot_path}/end")
            if scalar_value < 0:
                start, end = end, start
            start, first_warnings = _decimal_apply(start, low, high, policy, f"{slot_path}/start")
            end, second_warnings = _decimal_apply(end, low, high, policy, f"{slot_path}/end")
            warnings.extend(first_warnings)
            warnings.extend(second_warnings)
            if start > end:
                raise StableError("BOUNDS_INVALID", "slot interval start exceeds end after scaling", slot_path, details={"slot": name, "start": _json_number(start), "end": _json_number(end)})
            values[name] = [_scaled_json(start), _scaled_json(end)]
            leaves.append({"slot": name, "kind": "range", "operation": normalized, "operand": clone(current), "scalar": _scaled_json(scalar_value), "result": values[name], "exact": False, "rounding": "half_even", "precision": SUP_DECIMAL_PRECISION})
        else:
            result = _scale_decimal(current, scalar_value, normalized, slot_path)
            result, new_warnings = _decimal_apply(result, low, high, policy, slot_path)
            warnings.extend(new_warnings)
            values[name] = _scaled_json(result)
            leaves.append({"slot": name, "kind": "scalar", "operation": normalized, "operand": clone(current), "scalar": _scaled_json(scalar_value), "result": values[name], "exact": False, "rounding": "half_even", "precision": SUP_DECIMAL_PRECISION})
    return {
        "operation": normalized,
        "side": side,
        "six_elements": values,
        "present": [name for name in SIX_NAMES if values[name] is not None],
        "missing_slots": [name for name in SIX_NAMES if values[name] is None],
        "dimension": _dimension(component, cpath),
        "scalar": _scaled_json(scalar_value),
        "precision": SUP_DECIMAL_PRECISION,
        "rounding": "half_even",
        "overflow_policy": policy,
        "warnings": warnings,
        "leaf_operations": leaves,
        "profile": profile,
        "formula_status": "defined_six_slot_scalar_multiply_divide_sup_v1",
    }


def _dimension(obj: dict[str, Any], path: str) -> int:
    """Read an explicit positive dimension; shape length cannot infer it."""
    value = obj.get("dimension", obj.get("维度"))
    if value is None:
        raise StableError("DIMENSION_MISSING", "explicit dimension is required; it cannot be inferred from shape", f"{path}/dimension")
    dimension = integer(value, name="dimension", path=f"{path}/dimension", minimum=0, maximum=UINT64_MAX)
    if dimension == 0:
        raise StableError("DIMENSION_MISSING", "dimension=0 does not declare a data dimension; provide a positive explicit dimension", f"{path}/dimension")
    if "shape" in obj and obj["shape"] is not None:
        shape = require_array(obj["shape"], f"{path}/shape")
        if len(shape) != dimension:
            raise StableError("SHAPE_INCOMPATIBLE", "shape rank does not equal explicit dimension", f"{path}/shape", details={"dimension": dimension, "shape_rank": len(shape)})
        for index, extent in enumerate(shape):
            integer(extent, name="shape extent", path=f"{path}/shape/{index}", minimum=0, maximum=UINT64_MAX)
    return dimension


def _value_type(obj: dict[str, Any], path: str) -> str | None:
    """Read an optional declared value type without guessing from values."""
    value = obj.get("value_type", obj.get("type"))
    if value is None:
        return None
    return require_string(value, f"{path}/value_type", allow_empty=False)


def _unit(value: Any, path: str) -> str | dict[str, Any] | None:
    """Validate a unit reference or a structured unit definition."""
    if value is None:
        return None
    if isinstance(value, str):
        return require_string(value, path, allow_empty=False)
    obj = require_object(value, path)
    if "unit_ref" in obj:
        require_string(obj["unit_ref"], f"{path}/unit_ref", allow_empty=False)
    elif "canonical" in obj:
        require_string(obj["canonical"], f"{path}/canonical", allow_empty=False)
    else:
        raise StableError("UNIT_INVALID", "structured unit needs unit_ref or canonical", path)
    return clone(value)


def _unit_key(value: Any) -> str | None:
    """Canonicalize units for equality checks."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return canonical_json(value)


def _validate_cell_coordinates(component: dict[str, Any], path: str, dimension: int) -> None:
    """Check explicit sparse-cell coordinate rank and known shape bounds.

    Missing coordinates are not treated as zero.  A scalar coordinate is only
    valid in 1D; higher-dimensional cells must supply one integer per declared
    axis.  Without an explicit shape, unbounded integer coordinates are kept.
    """
    shape = component.get("shape") if isinstance(component.get("shape"), list) else None
    declared_coordinates = component.get("coordinates")
    if declared_coordinates is not None:
        declared_coordinates = require_array(declared_coordinates, f"{path}/coordinates")
        for index, raw_coordinate in enumerate(declared_coordinates):
            coordinate_path = f"{path}/coordinates/{index}"
            coordinates = raw_coordinate if isinstance(raw_coordinate, list) else [raw_coordinate]
            if any(value is None for value in coordinates):
                # Missing coordinates stay explicit nulls for mapping/guard
                # preflight; grid arithmetic rejects them when they are used.
                continue
            if len(coordinates) != dimension:
                raise StableError("COORDINATE_DIMENSION_MISMATCH", "declared coordinate rank differs from explicit dimension", coordinate_path, details={"dimension": dimension, "coordinate_rank": len(coordinates)})
            for axis, value in enumerate(coordinates):
                coordinate = integer(value, name="coordinate", path=f"{coordinate_path}/{axis}")
                if component.get("validate_bounds") is True and shape is not None and axis < len(shape) and shape[axis] is not None:
                    extent = integer(shape[axis], name="shape extent", path=f"{path}/shape/{axis}", minimum=0)
                    if coordinate < 0 or coordinate >= extent:
                        raise StableError("COORDINATE_OUT_OF_BOUNDS", "declared coordinate lies outside the shape", f"{coordinate_path}/{axis}", details={"axis": axis, "coordinate": coordinate, "extent": extent})
    raw_cells = component.get("cells", component.get("occupied"))
    if raw_cells is None:
        return
    cells = require_array(raw_cells, f"{path}/cells")
    for index, cell in enumerate(cells):
        cell_path = f"{path}/cells/{index}"
        raw = cell
        if isinstance(cell, dict):
            if "coordinate" not in cell and "x" not in cell:
                continue
            raw = cell.get("coordinate", cell.get("x"))
        coordinates = raw if isinstance(raw, list) else [raw]
        if any(value is None for value in coordinates):
            # Adapter-produced cells may retain unknown coordinates; explicit
            # absence is valid metadata and must not be converted to zero.
            continue
        if len(coordinates) != dimension:
            raise StableError(
                "COORDINATE_DIMENSION_MISMATCH",
                "cell coordinate rank differs from explicit dimension",
                cell_path,
                details={"dimension": dimension, "coordinate_rank": len(coordinates)},
            )
        for axis, value in enumerate(coordinates):
            coordinate = integer(value, name="coordinate", path=f"{cell_path}/{axis}")
            if component.get("validate_bounds") is True and shape is not None and axis < len(shape) and shape[axis] is not None:
                extent = integer(shape[axis], name="shape extent", path=f"{path}/shape/{axis}", minimum=0)
                if coordinate < 0 or coordinate >= extent:
                    raise StableError(
                        "COORDINATE_OUT_OF_BOUNDS",
                        "cell coordinate lies outside the declared shape",
                        f"{cell_path}/{axis}",
                        details={"axis": axis, "coordinate": coordinate, "extent": extent},
                    )


def _component(scene: dict[str, Any], side: str, scene_path: str) -> tuple[dict[str, Any], str]:
    """Extract time or space from an A/B scene, or treat a component directly."""
    for alias in SIDES[side]:
        if alias in scene:
            raw = scene[alias]
            if raw is None:
                raise StableError("DIMENSION_MISSING", f"{side} component is missing", f"{scene_path}/{alias}")
            return require_object(raw, f"{scene_path}/{alias}"), f"{scene_path}/{alias}"
    if "dimension" in scene or "values" in scene or "cells" in scene:
        return scene, scene_path
    raise StableError("DIMENSION_MISSING", f"A/B must explicitly contain {side}.dimension", f"{scene_path}/{side}")


def _scene(payload: dict[str, Any], which: str = "a") -> tuple[dict[str, Any], str]:
    """Read A/source or B/target from a command payload."""
    keys = ("a", "source") if which == "a" else ("b", "target")
    for key in keys:
        if key in payload:
            return require_object(payload[key], f"/payload/{key}"), f"/payload/{key}"
    raise StableError("FIELD_REQUIRED", f"missing {which} scene", f"/payload/{keys[0]}")


def guard(
    payload: dict[str, Any],
    *,
    apply_mapping: bool = False,
    sides: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Check independent time/space dimensions, shapes, types and units.

    A differing dimension is accepted only with an explicit, unique target
    mapping.  ``apply_mapping`` additionally validates and executes that
    mapping only for the selected target leaf.
    """
    payload = require_object(payload, "/payload")
    a, apath = _scene(payload, "a")
    b, bpath = _scene(payload, "b")
    mapping = payload.get("cross_dimension_mapping", payload.get("mapping"))
    if mapping is not None:
        mapping = require_object(mapping, "/payload/cross_dimension_mapping")
        if mapping.get("allow_broadcast") is True:
            raise StableError("CROSS_DIMENSION_TARGET_REQUIRED", "broadcast is forbidden; name one target item", "/payload/cross_dimension_mapping/allow_broadcast")
    enabled_sides = ("time", "space") if sides is None else tuple(sides)
    if not enabled_sides or any(side not in SIDES for side in enabled_sides) or len(set(enabled_sides)) != len(enabled_sides):
        raise StableError("SIDE_INVALID", "sides must be a nonempty unique subset of time,space", "/payload/sides")
    checks: list[dict[str, Any]] = []
    mismatch_sides: list[str] = []
    dimensions: dict[str, int] = {}
    same_all = True
    for side in enabled_sides:
        ac, acp = _component(a, side, apath)
        bc, bcp = _component(b, side, bpath)
        adim = _dimension(ac, acp)
        bdim = _dimension(bc, bcp)
        atype = _value_type(ac, acp) or _value_type(a, apath)
        btype = _value_type(bc, bcp) or _value_type(b, bpath)
        aunit = _unit(ac.get("unit"), f"{acp}/unit")
        bunit = _unit(bc.get("unit"), f"{bcp}/unit")
        if atype is not None and btype is not None and atype != btype:
            raise StableError("VALUE_TYPE_MISMATCH", "A/B value types differ", f"{bcp}/value_type", details={"source_type": atype, "target_type": btype, "side": side})
        if aunit is not None and bunit is not None and _unit_key(aunit) != _unit_key(bunit):
            raise StableError("UNIT_MISMATCH", "A/B units differ without a declared conversion", f"{bcp}/unit", details={"source_unit": aunit, "target_unit": bunit, "side": side})
        same = adim == bdim
        same_all = same_all and same
        dimensions[side] = bdim
        if not same:
            mismatch_sides.append(side)
        if not same and mapping is None:
            raise StableError("CROSS_DIMENSION_TARGET_REQUIRED", "cross-dimension operation requires one explicit target; no implicit broadcast", acp, details={"side": side, "source_dimension": adim, "target_dimension": bdim})
        a_shape = ac.get("shape") if isinstance(ac.get("shape"), list) else None
        b_shape = bc.get("shape") if isinstance(bc.get("shape"), list) else None
        if same and a_shape is not None and b_shape is not None and a_shape != b_shape:
            raise StableError("SHAPE_INCOMPATIBLE", "same-dimension shapes differ", f"{bcp}/shape", details={"source_shape": a_shape, "target_shape": b_shape})
        _validate_cell_coordinates(ac, acp, adim)
        _validate_cell_coordinates(bc, bcp, bdim)
        checks.append({"side": side, "source_dimension": adim, "target_dimension": bdim, "compatible": same, "value_type": btype, "unit": bunit, "source_coordinate_status": ac.get("coordinate_status"), "target_coordinate_status": bc.get("coordinate_status"), "result_dimension": bdim if not same else "same"})
    if mismatch_sides and mapping is not None:
        declared_side = mapping.get("side")
        if declared_side is not None and declared_side not in SIDES:
            raise StableError("SIDE_INVALID", "mapping side must be time or space", "/payload/cross_dimension_mapping/side")
        if declared_side is None:
            if len(mismatch_sides) > 1:
                raise StableError("TARGET_AMBIGUOUS", "time and space both differ; one mapping cannot silently cover both", "/payload/cross_dimension_mapping/side", details={"unresolved_sides": mismatch_sides})
            mapping = {**mapping, "side": mismatch_sides[0]}
        elif declared_side not in mismatch_sides:
            unresolved = [side for side in mismatch_sides if side != declared_side]
            if unresolved:
                raise StableError("CROSS_DIMENSION_TARGET_REQUIRED", "the mapping does not cover every mismatched time/space side", "/payload/cross_dimension_mapping/side", details={"mapped_side": declared_side, "unresolved_sides": unresolved})
    result = {
        "allowed": True,
        "checked_sides": list(enabled_sides),
        "same_dimensions": same_all,
        "result_dimension": "target" if not same_all else "same",
        "result_dimensions": dimensions,
        "mismatch_sides": mismatch_sides,
        "checks": checks,
        "formula_status": "guard_only",
        "mapping_applied": False,
    }
    if apply_mapping:
        if mapping is None:
            raise StableError("TARGET_NOT_FOUND", "cross-dimension apply requires mapping", "/payload/cross_dimension_mapping")
        result.update(apply_cross_mapping(payload, a, b, mapping))
    return result


FACE_ALIASES = {
    **{name: name for name in DIRECTIONS},
    "top": "+Y", "bottom": "-Y", "left": "-X", "right": "+X",
    "front": "+Z", "back": "-Z", "north": "+Y", "south": "-Y",
}


def _canonical_direction(value: Any, path: str) -> tuple[str, tuple[int, int, int]]:
    """Return one unique canonical vector for Chinese/English direction aliases."""
    direction = require_string(value, path, allow_empty=False)
    if direction in {"in", "out", "进来", "出去"}:
        raise StableError("SPEC_REQUIRED", "in/out direction interpretation is not defined", path, details={"spec": "00-06"})
    vector = DIRECTIONS.get(direction)
    if vector is None and direction in FACE_ALIASES:
        vector = DIRECTIONS[FACE_ALIASES[direction]]
    if vector is None:
        raise StableError("DIRECTION_UNKNOWN", "expected one of six directions or ±X/±Y/±Z", path)
    canonical = next(name for name in ("+X", "-X", "+Y", "-Y", "+Z", "-Z") if DIRECTIONS[name] == vector)
    return canonical, vector


def _same_object(a: dict[str, Any], b: dict[str, Any]) -> tuple[bool, Any]:
    """Detect explicit same-object collisions without treating equal values as identity."""
    a_id = a.get("object_id", a.get("record_id", a.get("unit_ref")))
    b_id = b.get("object_id", b.get("record_id", b.get("unit_ref")))
    if a_id is None or b_id is None or a_id != b_id:
        return False, None
    a_version = a.get("record_version", a.get("version"))
    b_version = b.get("record_version", b.get("version"))
    if a_version is not None and b_version is not None and a_version != b_version:
        return False, a_id
    return True, a_id


def _empty_status(component: dict[str, Any]) -> tuple[bool, bool]:
    """Distinguish a declared empty dataset from absent operational data."""
    found = False
    for key in ("cells", "occupied", "values", "data"):
        if key in component:
            found = True
            raw = component[key]
            if key in {"cells", "occupied"}:
                require_array(raw, f"/{key}")
            if raw is None or raw == []:
                return True, True
    if "value" in component:
        found = True
        if component["value"] in ([], None):
            return True, True
    if "interval" in component:
        found = True
        interval = require_array(component["interval"], "/interval")
        if len(interval) != 2:
            raise StableError("GRID_INTERVAL_INVALID", "interval must be [start,end)", "/interval")
        if integer(interval[0], path="/interval/0") == integer(interval[1], path="/interval/1"):
            return True, True
    return False, found


def prepare_ab(payload: dict[str, Any]) -> dict[str, Any]:
    """Prepare A=source and B=current with explicit direction/face policy.

    This is a narrow preflight, not a general collision formula.  For
    ``source_movement`` the source face follows the direction and B's declared
    target face must be its opposite.  For ``intrusion_face`` the explicit
    collision face must equal the direction.  Mismatches fail before any merge;
    declared empty data and explicit same-object repeat collisions become
    deterministic non-merge statuses.  High-dimensional geometry remains
    SPEC_REQUIRED.
    """
    payload = require_object(payload, "/payload")
    a, apath = _scene(payload, "a")
    b, bpath = _scene(payload, "b")
    side = _selected_side(payload)
    direction_value = payload.get("direction", payload.get("movement_direction", payload.get("intrusion_face")))
    canonical, vector = _canonical_direction(direction_value, "/payload/direction")
    role = payload.get("direction_role")
    if role is None:
        if payload.get("movement_direction") is not None and payload.get("intrusion_face") is None:
            role = "source_movement"
        elif payload.get("intrusion_face") is not None and payload.get("movement_direction") is None:
            role = "intrusion_face"
        else:
            raise StableError("DIRECTION_UNKNOWN", "direction_role=source_movement or intrusion_face is required; mixed interpretations are forbidden", "/payload/direction_role", details={"spec": "00-06"})
    if role not in {"source_movement", "intrusion_face"}:
        raise StableError("DIRECTION_UNKNOWN", "direction_role must be source_movement or intrusion_face", "/payload/direction_role")
    if payload.get("movement_direction") is not None and payload.get("intrusion_face") is not None:
        left, _ = _canonical_direction(payload["movement_direction"], "/payload/movement_direction")
        right, _ = _canonical_direction(payload["intrusion_face"], "/payload/intrusion_face")
        if left != right:
            raise StableError("INPUT_INVALID", "movement direction and intrusion face give conflicting interpretations", "/payload", details={"movement_direction": left, "intrusion_face": right})
    ac, acp = _component(a, side, apath)
    bc, bcp = _component(b, side, bpath)
    dimension = _dimension(ac, acp)
    target_dimension = _dimension(bc, bcp)
    if dimension != target_dimension and payload.get("allow_cross_dimension_preview") is not True:
        raise StableError("DIMENSION_MISMATCH", "A/B direction preparation requires the same selected side dimension", f"{bcp}/dimension", details={"source_dimension": dimension, "target_dimension": target_dimension})
    if dimension > 3:
        raise StableError("SPEC_REQUIRED", "high-dimensional A/B face and collision semantics are not defined", acp, details={"dimension": dimension, "spec": "00-06-high-dimensional-collision"})
    _validate_cell_coordinates(ac, acp, dimension)
    _validate_cell_coordinates(bc, bcp, target_dimension)
    source_face = payload.get("source_face", ac.get("source_face", ac.get("face")))
    target_face = payload.get("target_face", b.get("target_face", b.get("collision_face", bc.get("target_face", bc.get("collision_face")))))
    collision_face = payload.get("collision_face")
    if collision_face is not None:
        face, _ = _canonical_direction(collision_face, "/payload/collision_face")
        if role == "intrusion_face":
            target_face = face
        elif target_face is None:
            target_face = face
    if source_face is not None:
        source_canonical, _ = _canonical_direction(source_face, "/payload/source_face")
        if role == "source_movement" and source_canonical != canonical:
            raise StableError("INPUT_INVALID", "source face does not match the declared movement direction", "/payload/source_face", details={"direction": canonical, "source_face": source_canonical, "reason": "direction_mismatch"})
    expected_direction = payload.get("expected_direction")
    if expected_direction is not None:
        expected_direction, _ = _canonical_direction(expected_direction, "/payload/expected_direction")
        if expected_direction != canonical:
            raise StableError("INPUT_INVALID", "A/B direction does not match the expected direction; no merge performed", "/payload/direction", details={"direction": canonical, "expected_direction": expected_direction, "reason": "direction_mismatch", "merge_performed": False})
    face_relation = payload.get("face_relation")
    if face_relation not in (None, "same", "opposite"):
        raise StableError("POLICY_INVALID", "face_relation must be same, opposite or omitted", "/payload/face_relation")
    expected_target = payload.get("expected_target_face")
    if face_relation is not None:
        expected_target = canonical if face_relation == "same" else OPPOSITE_DIRECTION[canonical]
    elif expected_target is not None:
        expected_target, _ = _canonical_direction(expected_target, "/payload/expected_target_face")
    face_match_status = "not_declared" if target_face is None else "declared_without_relation"
    if target_face is not None:
        target_canonical, _ = _canonical_direction(target_face, "/payload/target_face")
        if expected_target is not None and target_canonical != expected_target:
            raise StableError("INPUT_INVALID", "target collision face does not match the explicit relation; no merge performed", "/payload/target_face", details={"direction": canonical, "expected_target_face": expected_target, "target_face": target_canonical, "face_relation": face_relation, "reason": "collision_face_mismatch", "merge_performed": False})
        if expected_target is not None:
            face_match_status = "matched"
    source_empty, source_data = _empty_status(ac)
    target_empty, target_data = _empty_status(bc)
    same_object, object_id = _same_object(a, b)
    seen = payload.get("seen_collision_keys", [])
    require_array(seen, "/payload/seen_collision_keys")
    collision_key = str(payload.get("collision_key") or content_hash({"a": a, "b": b, "side": side, "direction": canonical, "role": role, "layer_id": payload.get("layer_id")}))
    repeated = collision_key in {str(item) for item in seen}
    empty_policy = payload.get("empty_policy", "no_op")
    if empty_policy not in {"no_op", "error"}:
        raise StableError("POLICY_INVALID", "empty_policy must be no_op or error", "/payload/empty_policy")
    if (source_empty or target_empty or not source_data or not target_data) and empty_policy == "error":
        raise StableError("VALUES_MISSING", "A/B data is empty or absent", "/payload", details={"source_empty": source_empty, "target_empty": target_empty, "source_data_present": source_data, "target_data_present": target_data})
    status = "ready"
    next_action = "guard_then_merge"
    can_merge = True
    if not source_data or not target_data:
        status = "data_unspecified"
        next_action = "provide_a_b_data"
        can_merge = False
    elif source_empty or target_empty:
        status = "empty_source" if source_empty and not target_empty else "empty_target" if target_empty and not source_empty else "empty_both"
        next_action = "stop_empty_input_without_merge"
        can_merge = False
    elif same_object and payload.get("allow_self_collision") is not True:
        status = "same_object_repeat"
        next_action = "deduplicate_or_explicitly_allow_self_collision"
        can_merge = False
    elif repeated and payload.get("allow_repeated_collision") is not True:
        status = "repeated_collision"
        next_action = "idempotent_no_op"
        can_merge = False
    guard_result = guard(payload, sides=[side]) if dimension == target_dimension else {"allowed": False, "formula_status": "cross_dimension_mapping_required"}
    return {
        "status": status,
        "source_role": "A", "target_role": "B", "side": side,
        "direction": canonical, "direction_alias": direction_value,
        "vector": list(vector), "axis": "XYZ"[next(index for index, value in enumerate(vector) if value)],
        "direction_role": role,
        "source_face": source_face, "target_face": target_face,
        "face_relation": face_relation,
        "expected_target_face": expected_target,
        "face_match_status": face_match_status,
        "direction_match": True,
        "empty": {"source": source_empty, "target": target_empty, "source_data_present": source_data, "target_data_present": target_data},
        "same_object": same_object, "object_id": object_id,
        "repeated_collision": repeated, "collision_key": collision_key,
        "can_merge": can_merge, "merge_performed": False, "next_action": next_action,
        "input_hashes": {"a": content_hash(a), "b": content_hash(b)},
        "source_refs": {"a": clone(a.get("source", ac.get("source"))), "b": clone(b.get("source", bc.get("source")))},
        "guard": guard_result,
        "formula_status": "explicit_ab_direction_face_preflight_v1",
        "general_collision_status": "SPEC_REQUIRED",
    }


def _selected_side(payload: dict[str, Any]) -> str:
    """Read which independent time/space component an operation affects."""
    side = payload.get("side", "space")
    if side not in SIDES:
        raise StableError("SIDE_INVALID", "side must be time or space", "/payload/side")
    return side


def _numeric_bounds(payload: dict[str, Any]) -> tuple[int | None, int | None, str]:
    """Read optional exact-integer bounds and the overflow policy."""
    policy = payload.get("overflow_policy", payload.get("overflow", "error"))
    if isinstance(policy, dict):
        minimum = policy.get("min_value", policy.get("minimum"))
        maximum = policy.get("max_value", policy.get("maximum"))
        mode = policy.get("policy", "error")
    else:
        minimum = payload.get("min_value", payload.get("minimum"))
        maximum = payload.get("max_value", payload.get("maximum"))
        mode = policy
    if mode not in {"error", "saturate"}:
        raise StableError("POLICY_INVALID", "overflow_policy must be error or saturate", "/payload/overflow_policy")
    low = None if minimum is None else integer(minimum, name="min_value", path="/payload/min_value")
    high = None if maximum is None else integer(maximum, name="max_value", path="/payload/max_value")
    if low is not None and high is not None and low > high:
        raise StableError("BOUNDS_INVALID", "min_value must not exceed max_value", "/payload/min_value")
    return low, high, mode


def _exact_binop(left: Any, right: Any, op: str, low: int | None, high: int | None, mode: str, path: str) -> tuple[int, list[dict[str, Any]]]:
    """Add/subtract integers exactly and check supplied bounds after operation."""
    a = integer(left, name="left", path=path, decimal_strings=True)
    b = integer(right, name="right", path=path, decimal_strings=True)
    value = a + b if op == "add" else a - b
    warnings: list[dict[str, Any]] = []
    original = value
    if high is not None and value > high:
        if mode == "error":
            raise StableError("SPACETIME_OVERFLOW", "integer result exceeds max_value", path, details={"result": str(value), "max_value": str(high)})
        value = high
    if low is not None and value < low:
        if mode == "error":
            raise StableError("SPACETIME_UNDERFLOW", "integer result is below min_value", path, details={"result": str(value), "min_value": str(low)})
        value = low
    if value != original:
        warnings.append({"code": "SPACETIME_SATURATED", "path": path, "details": {"unclamped": str(original), "stored": str(value)}})
    return value, warnings


def _values(component: dict[str, Any], path: str) -> Any:
    """Read scalar or array values under a component."""
    for key in ("values", "data", "value"):
        if key in component:
            return component[key]
    raise StableError("VALUES_MISSING", "component requires value/values/data for arithmetic", path)


def add_subtract(payload: dict[str, Any], op: str) -> dict[str, Any]:
    """Apply exact elementwise add/subtract to same-dimension typed values."""
    if op in UNDEFINED_OPERATIONS:
        raise StableError("SPEC_REQUIRED", "multiplication/division/hyperoperation semantics are not defined", "/payload/op", details={"spec": "00-06", "operation": op})
    if op not in {"add", "subtract", "sub", "+", "-"}:
        raise StableError("OPERATION_UNKNOWN", "unsupported spacetime operation", "/payload/op")
    normalized = "add" if op in {"add", "+"} else "subtract"
    payload = require_object(payload, "/payload")
    side = _selected_side(payload)
    a, apath = _scene(payload, "a")
    b, bpath = _scene(payload, "b")
    ac, acp = _component(a, side, apath)
    bc, bcp = _component(b, side, bpath)
    adim = _dimension(ac, acp)
    bdim = _dimension(bc, bcp)
    if adim != bdim:
        raise StableError("DIMENSION_MISMATCH", "same-dimension add/subtract requires equal dimensions; use explicit cross mapping", f"{bcp}/dimension", details={"source_dimension": adim, "target_dimension": bdim})
    atype = _value_type(ac, acp) or _value_type(a, apath)
    btype = _value_type(bc, bcp) or _value_type(b, bpath)
    if atype != btype and atype is not None and btype is not None:
        raise StableError("VALUE_TYPE_MISMATCH", "add/subtract value types differ", f"{bcp}/value_type")
    aunit = _unit(ac.get("unit"), f"{acp}/unit")
    bunit = _unit(bc.get("unit"), f"{bcp}/unit")
    if _unit_key(aunit) != _unit_key(bunit) and aunit is not None and bunit is not None:
        raise StableError("UNIT_MISMATCH", "add/subtract units differ", f"{bcp}/unit")
    if ac.get("shape") != bc.get("shape") and (ac.get("shape") is not None or bc.get("shape") is not None):
        raise StableError("SHAPE_INCOMPATIBLE", "add/subtract requires identical shapes", f"{bcp}/shape")
    _validate_cell_coordinates(ac, acp, adim)
    _validate_cell_coordinates(bc, bcp, bdim)
    low, high, policy = _numeric_bounds(payload)
    left = _values(ac, acp)
    right = _values(bc, bcp)
    warnings: list[dict[str, Any]] = []
    leaf_operations: list[dict[str, Any]] = []
    result = clone(right)

    def walk(l: Any, r: Any, out: Any, path: str) -> Any:
        """Recursively combine equal-shape scalar leaves and record operands."""
        nonlocal warnings
        if isinstance(l, list) or isinstance(r, list):
            if not isinstance(l, list) or not isinstance(r, list) or len(l) != len(r):
                raise StableError("SHAPE_INCOMPATIBLE", "nested value arrays differ in rank/length", path)
            return [walk(lv, rv, ov, f"{path}/{i}") for i, (lv, rv, ov) in enumerate(zip(l, r, out))]
        value, new_warnings = _exact_binop(l, r, normalized, low, high, policy, path)
        warnings.extend(new_warnings)
        leaf_operations.append({
            "path": path, "operation": normalized,
            "operand_a": clone(l), "operand_b": clone(r), "result": value,
            "exact": True,
        })
        return value

    result = walk(left, right, result, f"{bcp}/values")
    output_scene = clone(b)
    target = output_scene
    for alias in SIDES[side]:
        if alias in target:
            target = target[alias]
            break
    else:
        pass
    if "values" in target:
        target["values"] = result
    elif "data" in target:
        target["data"] = result
    else:
        target["value"] = result
    return {
        "operation": normalized,
        "side": side,
        "result": output_scene,
        "result_component": result,
        "dimension": bdim,
        "shape": bc.get("shape"),
        "value_type": btype,
        "unit": bunit,
        "exact_integer": True,
        "overflow_policy": policy,
        "warnings": warnings,
        "operands": {
            "a": clone(left), "b": clone(right),
            "source_refs": {"a": clone(a.get("source", ac.get("source"))), "b": clone(b.get("source", bc.get("source")))},
            "data_versions": clone(payload.get("data_versions", {})),
        },
        "leaf_operations": leaf_operations,
        "source_preserved": True,
        "reversible": policy != "saturate" and not any(w["code"] == "SPACETIME_SATURATED" for w in warnings),
        "inverse_operation": "subtract" if normalized == "add" else "add",
        "formula_status": "defined_same_shape_integer_add_sub_v1",
        "algebra_properties": {
            "exact_unbounded_integers": {"commutative_add": True, "associative_add": True, "commutative_subtract": False, "associative_subtract": False},
            "bounded_or_saturated": {"commutative_add": False, "associative_add": False, "reason": "bounds/saturation depend on expression grouping and order; overflow fails instead when policy=error"},
            "scope": "elementwise same-shape integer leaves; no unit conversion or missing-value identity",
        },
    }


def apply_cross_mapping(payload: dict[str, Any], a: dict[str, Any], b: dict[str, Any], mapping: dict[str, Any]) -> dict[str, Any]:
    """Modify exactly one existing target leaf and retain target dimension."""
    side = mapping.get("side", _selected_side(payload))
    if side not in SIDES:
        raise StableError("SIDE_INVALID", "mapping side must be time or space", "/payload/cross_dimension_mapping/side")
    target_path = mapping.get("target_path", mapping.get("target"))
    if target_path is None:
        raise StableError("TARGET_NOT_FOUND", "cross-dimension mapping requires target_path", "/payload/cross_dimension_mapping/target_path")
    if not isinstance(target_path, (str, list)):
        raise StableError("TARGET_AMBIGUOUS", "target_path must identify exactly one item", "/payload/cross_dimension_mapping/target_path")
    if isinstance(target_path, str) and ("*" in target_path or target_path in {"", "/"}):
        raise StableError("TARGET_AMBIGUOUS", "wildcard/root target would cause broadcasting", "/payload/cross_dimension_mapping/target_path")
    ac, acp = _component(a, side, "/payload/a")
    bc, bcp = _component(b, side, "/payload/b")
    adim = _dimension(ac, acp)
    bdim = _dimension(bc, bcp)
    atype = _value_type(ac, acp) or _value_type(a, "/payload/a")
    btype = _value_type(bc, bcp) or _value_type(b, "/payload/b")
    if atype is not None and btype is not None and atype != btype:
        raise StableError("VALUE_TYPE_MISMATCH", "cross-dimension mapping cannot skip type checking", "/payload/cross_dimension_mapping")
    aunit = _unit(ac.get("unit"), f"{acp}/unit")
    bunit = _unit(bc.get("unit"), f"{bcp}/unit")
    if aunit is not None and bunit is not None and _unit_key(aunit) != _unit_key(bunit):
        raise StableError("UNIT_MISMATCH", "cross-dimension source/target units differ", "/payload/cross_dimension_mapping")
    source_path = mapping.get("source_path", mapping.get("source"))
    if source_path is None:
        source = _values(ac, acp)
        if isinstance(source, list):
            if len(source) != 1:
                raise StableError("TARGET_AMBIGUOUS", "source_path required when source has multiple items", "/payload/cross_dimension_mapping/source_path")
            source = source[0]
    else:
        if isinstance(source_path, str) and source_path.startswith("/"):
            source = get_path(ac, source_path)
        elif isinstance(source_path, list):
            source = get_path(ac, source_path)
        else:
            source = mapping.get("source_value")
            if source is None:
                raise StableError("TARGET_NOT_FOUND", "source_path is not a valid pointer", "/payload/cross_dimension_mapping/source_path")
    target_component = clone(bc)
    if isinstance(target_path, list) and len(target_path) == 1 and isinstance(target_path[0], int):
        for values_key in ("values", "data"):
            if values_key in target_component:
                target_path = [values_key, target_path[0]]
                break
    old_target = get_path(target_component, target_path)
    if isinstance(old_target, (list, dict)):
        raise StableError("TARGET_ITEM_INVALID", "target_path must identify one scalar leaf, not a row/object or broadcast set", "/payload/cross_dimension_mapping/target_path")
    op = mapping.get("op", mapping.get("operation", payload.get("op", "add")))
    if op in UNDEFINED_OPERATIONS:
        raise StableError("SPEC_REQUIRED", "mapped operation formula is undefined", "/payload/cross_dimension_mapping/op")
    low, high, policy = _numeric_bounds({**payload, **({"overflow_policy": mapping["overflow_policy"]} if "overflow_policy" in mapping else {})})
    if op in {"add", "subtract", "sub", "+", "-"}:
        value, warnings = _exact_binop(old_target, source, "add" if op in {"add", "+"} else "subtract", low, high, policy, "/payload/cross_dimension_mapping/target_path")
    elif op in {"replace", "set", "copy"}:
        value = integer(source, name="source", path="/payload/cross_dimension_mapping/source_path")
        warnings = []
    else:
        raise StableError("OPERATION_UNKNOWN", "cross mapping supports add/subtract/replace only", "/payload/cross_dimension_mapping/op")
    set_path(target_component, target_path, value)
    result_scene = clone(b)
    for alias in SIDES[side]:
        if alias in result_scene:
            result_scene[alias] = target_component
            break
    else:
        result_scene = target_component
    return {
        "operation": "cross_dimension_" + str(op),
        "side": side,
        "result": result_scene,
        "result_dimension": bdim,
        "result_shape": bc.get("shape"),
        "source_dimension": adim,
        "target_dimension": bdim,
        "target_path": path_string(target_path),
        "modified_targets": [path_string(target_path)],
        "broadcast": False,
        "source_value": source,
        "old_target_value": old_target,
        "new_target_value": value,
        "source_path": mapping.get("source_path"),
        "source_ref": mapping.get("source_ref"),
        "source_record_id": mapping.get("source_record_id"),
        "source_version": mapping.get("source_version"),
        "target_record_id": mapping.get("target_record_id"),
        "target_version": mapping.get("target_version"),
        "target_coordinate": clone(mapping.get("target_coordinate")),
        "original_text": mapping.get("original_text", payload.get("original_text")),
        "language_evidence": clone(mapping.get("evidence", [])),
        "mapping": clone(mapping),
        "mapping_sha256": content_hash(mapping),
        "source_preserved": True,
        "warnings": warnings,
        "formula_status": "explicit_single_target_v1",
    }


def move(payload: dict[str, Any]) -> dict[str, Any]:
    """Translate an integer coordinate along one of the six confirmed axes."""
    payload = require_object(payload, "/payload")
    direction, vector = _canonical_direction(payload.get("direction"), "/payload/direction")
    direction_alias = payload.get("direction")
    raw_coordinates = payload.get("coordinates", payload.get("position"))
    coordinates = require_array(raw_coordinates, "/payload/coordinates", nonempty=True)
    if len(coordinates) > 3:
        raise StableError("SPEC_REQUIRED", "coordinate translation beyond three axes is not defined", "/payload/coordinates", details={"spec": "00-06-high-dimensional-coordinates"})
    coords = [integer(value, name="coordinate", path=f"/payload/coordinates/{index}") for index, value in enumerate(coordinates)]
    if payload.get("dimension") is not None:
        dimension = integer(payload["dimension"], name="dimension", path="/payload/dimension", minimum=1)
        if dimension != len(coords):
            raise StableError("DIMENSION_MISMATCH", "coordinate rank differs from explicit dimension", "/payload/coordinates")
    steps = integer(payload.get("steps", 1), name="steps", path="/payload/steps", minimum=1)
    axis = next(index for index, value in enumerate(vector) if value)
    if axis >= len(coords):
        raise StableError("DIMENSION_MISMATCH", "direction axis exceeds coordinate rank; implicit zero padding is forbidden", "/payload/coordinates", details={"axis": "XYZ"[axis], "dimension": len(coords)})
    low, high, policy = _numeric_bounds(payload)
    old = coords[axis]
    delta = steps * vector[axis]
    new = old + delta
    saturated = False
    if high is not None and new > high:
        if policy == "error":
            raise StableError("COORDINATE_OVERFLOW", "movement exceeds max_value", "/payload/coordinates", details={"axis": "XYZ"[axis], "result": str(new)})
        new = high
        saturated = True
    if low is not None and new < low:
        if policy == "error":
            raise StableError("COORDINATE_OVERFLOW", "movement is below min_value", "/payload/coordinates", details={"axis": "XYZ"[axis], "result": str(new)})
        new = low
        saturated = True
    new_coords = list(coords)
    new_coords[axis] = new
    source = payload.get("source", payload.get("source_ref"))
    knowledge_source = payload.get("knowledge_source")
    return {
        "direction": direction_alias,
        "canonical_direction": direction,
        "direction_alias": direction_alias,
        "opposite_direction": OPPOSITE_DIRECTION[direction],
        "vector": list(vector),
        "steps": steps,
        "original_coordinates": coords,
        "new_coordinates": new_coords,
        "axis": "XYZ"[axis],
        "delta": delta,
        "source": clone(source),
        "knowledge_source": clone(knowledge_source),
        "original_source": clone(payload.get("original_source")),
        "source_preserved": source is not None or knowledge_source is not None,
        "reversible": not saturated,
        "inverse": {"operation": "move", "direction": OPPOSITE_DIRECTION[direction], "steps": steps} if not saturated else None,
        "saturated": saturated,
        "lost_knowledge": False,
        "collision_status": "not_checked",
        "formula_status": "coordinate_translation_v1",
    }


def _space_component(payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Locate the explicit space component that owns the shape and cells."""
    for key in ("space", "component", "scene"):
        value = payload.get(key)
        if isinstance(value, dict):
            return value, f"/payload/{key}"
    if "shape" in payload or "cells" in payload or "dimension" in payload:
        return payload, "/payload"
    raise StableError("DIMENSION_MISSING", "expand/shrink requires an explicit space component with shape", "/payload/space")


def _axis_index(value: Any, dimension: int, path: str = "/payload/axis") -> int:
    """Resolve X/Y/Z or a zero-based index against the declared dimension."""
    if isinstance(value, str) and value.upper() in {"X", "Y", "Z"}:
        index = "XYZ".index(value.upper())
    else:
        index = integer(value, name="axis", path=path, minimum=0, maximum=UINT64_MAX)
    if index >= dimension:
        raise StableError("DIMENSION_MISMATCH", "axis index exceeds the explicit dimension", path, details={"axis_index": index, "dimension": dimension})
    return index


def expand_shrink(payload: dict[str, Any], op: str) -> dict[str, Any]:
    """Expand or shrink one space axis under sup-v1 (ST-R6/ST-R7).

    Expand maps every existing coordinate ``c`` to ``c*k`` (repeated ``n``
    times for ``↑↑``) and leaves new cells missing; values are never copied.
    Shrink keeps indices below ``floor(L/k)`` and reports the discarded count.
    Any expanded shape whose total cell count exceeds ``max_cells`` fails with
    ``SPACETIME_OVERFLOW`` before producing a partial result.
    """
    payload = require_object(payload, "/payload")
    profile = _supplement_profile(payload, required=True)
    if op in EXPAND_REPEAT_OPERATIONS:
        canonical, expanding, repeated = "expand.repeat", True, True
    elif op in SHRINK_REPEAT_OPERATIONS:
        canonical, expanding, repeated = "shrink.repeat", False, True
    elif op in EXPAND_OPERATIONS:
        canonical, expanding, repeated = "expand", True, False
    elif op in SHRINK_OPERATIONS:
        canonical, expanding, repeated = "shrink", False, False
    else:
        raise StableError("OPERATION_UNKNOWN", "expand/shrink operation is unknown", "/operation")
    component, cpath = _space_component(payload)
    dimension = _dimension(component, cpath)
    raw_shape = component.get("shape")
    if not isinstance(raw_shape, list):
        raise StableError("SHAPE_INCOMPATIBLE", "expand/shrink requires an explicit shape array", f"{cpath}/shape")
    extents = [integer(item, name="shape extent", path=f"{cpath}/shape/{index}", minimum=1) for index, item in enumerate(raw_shape)]
    axis = _axis_index(payload.get("axis", component.get("axis", 0)), dimension)
    k = integer(payload.get("k"), name="k", path="/payload/k", minimum=2, maximum=UINT64_MAX)
    max_cells = integer(payload.get("max_cells", DEFAULT_MAX_CELLS), name="max_cells", path="/payload/max_cells", minimum=1, maximum=UINT64_MAX)
    supplied_n = payload.get("n")
    if repeated:
        repeats = integer(1 if supplied_n is None else supplied_n, name="n", path="/payload/n", minimum=1, maximum=UINT64_MAX)
    else:
        if supplied_n is not None and integer(supplied_n, name="n", path="/payload/n", minimum=1) != 1:
            raise StableError("POLICY_INVALID", "n applies only to ↑↑/↓↓ repeated operations", "/payload/n")
        repeats = 1
    old_length = extents[axis]
    if expanding:
        new_length = old_length
        for _ in range(repeats):
            if new_length > max_cells // k:
                raise StableError("SPACETIME_OVERFLOW", "expanded axis length exceeds max_cells", "/payload/max_cells", details={"axis_length": str(old_length), "k": str(k), "repeat": str(repeats), "max_cells": str(max_cells)})
            new_length *= k
        factor: int | None = new_length // old_length
    else:
        new_length = old_length
        for _ in range(repeats):
            if new_length == 0:
                break
            new_length //= k
        factor = None
    new_extents = list(extents)
    new_extents[axis] = new_length
    old_total = 1
    for extent in extents:
        old_total *= extent
    new_total = 1
    for extent in new_extents:
        new_total *= extent
    if expanding and new_total > max_cells:
        raise StableError("SPACETIME_OVERFLOW", "expanded shape exceeds max_cells", "/payload/max_cells", details={"old_shape": extents, "new_shape": new_extents, "max_cells": str(max_cells)})
    raw_cells = component.get("cells", component.get("occupied"))
    kept: list[dict[str, Any]] = []
    dropped_occupied = 0
    if raw_cells is not None:
        cells = require_array(raw_cells, f"{cpath}/cells")
        for index, cell in enumerate(cells):
            cell_path = f"{cpath}/cells/{index}"
            if isinstance(cell, dict):
                raw_coordinate = cell.get("coordinate", cell.get("x"))
                value = clone(cell.get("value", True))
                provenance = clone(cell.get("source", component.get("source")))
            else:
                raw_coordinate = cell
                value = True
                provenance = clone(component.get("source"))
            coordinates = raw_coordinate if isinstance(raw_coordinate, list) else [raw_coordinate]
            if len(coordinates) != dimension:
                raise StableError("COORDINATE_DIMENSION_MISMATCH", "cell coordinate rank differs from the explicit dimension", cell_path, details={"dimension": dimension, "coordinate_rank": len(coordinates)})
            numbers = [integer(item, name="coordinate", path=f"{cell_path}/{coordinate_index}") for coordinate_index, item in enumerate(coordinates)]
            for axis_index, number in enumerate(numbers):
                if number < 0 or number >= extents[axis_index]:
                    raise StableError("COORDINATE_OUT_OF_BOUNDS", "cell coordinate lies outside the shape", f"{cell_path}/{axis_index}", details={"axis": axis_index, "coordinate": number, "extent": extents[axis_index]})
            entry = {"coordinate": numbers, "value": value, "source_index": index, "missing": False}
            if provenance is not None:
                entry["provenance"] = provenance
            if expanding:
                mapped = list(numbers)
                mapped[axis] = numbers[axis] * factor
                entry["coordinate"] = mapped
                kept.append(entry)
            elif numbers[axis] < new_length:
                kept.append(entry)
            else:
                dropped_occupied += 1
    return {
        "operation": canonical,
        "operator": op,
        "profile": profile,
        "version": "sup-v1",
        "parameters": {"k": k, "n": repeats, "axis_index": axis},
        "side": "space",
        "axis": "XYZ"[axis] if axis < 3 else str(axis),
        "axis_index": axis,
        "k": k,
        "repeat": repeats,
        "factor": factor,
        "old_shape": extents,
        "new_shape": new_extents,
        "old_cell_count": old_total,
        "new_cell_count": new_total,
        "kept_cells": kept,
        "kept_count": len(kept),
        "missing_cell_count": new_total - len(kept),
        "dropped_cells": 0 if expanding else old_total - new_total,
        "dropped_occupied_cells": dropped_occupied,
        "lossy": not expanding,
        "max_cells": max_cells,
        "warnings": [],
        "formula_status": "defined_space_axis_expand_sup_v1" if expanding else "defined_space_axis_shrink_sup_v1",
    }


def _grid(component: dict[str, Any], path: str) -> dict[int, Any]:
    """Normalize a declared 1D discrete grid to coordinate→cell value.

    Accepted representations are ``cells`` as integer coordinates,
    ``occupied`` as coordinates, an ``interval`` ``[start,end)``, or
    ``values`` with optional ``origin`` and one-dimensional shape.
    """
    dimension = _dimension(component, path)
    if dimension != 1:
        raise StableError("SPEC_REQUIRED", "this grid operation is defined only for dimension=1", f"{path}/dimension", details={"dimension": dimension})
    result: dict[int, Any] = {}
    if "cells" in component or "occupied" in component:
        raw = component.get("cells", component.get("occupied"))
        require_array(raw, f"{path}/cells")
        for index, cell in enumerate(raw):
            if isinstance(cell, dict):
                coordinate = integer(cell.get("coordinate", cell.get("x")), name="coordinate", path=f"{path}/cells/{index}/coordinate")
                result[coordinate] = cell.get("value", True)
            else:
                coordinate = integer(cell, name="cell", path=f"{path}/cells/{index}")
                result[coordinate] = True
    elif "interval" in component:
        interval = require_array(component["interval"], f"{path}/interval")
        if len(interval) != 2:
            raise StableError("GRID_INTERVAL_INVALID", "interval must be [start,end)", f"{path}/interval")
        start = integer(interval[0], path=f"{path}/interval/0")
        end = integer(interval[1], path=f"{path}/interval/1")
        if end < start:
            raise StableError("GRID_INTERVAL_INVALID", "interval end precedes start", f"{path}/interval")
        max_cells = integer(component.get("max_cells", 1_000_000), name="max_cells", path=f"{path}/max_cells", minimum=1, maximum=10_000_000)
        if end - start > max_cells:
            raise StableError("LIMIT_EXCEEDED", "interval contains too many discrete cells", f"{path}/max_cells")
        for coordinate in range(start, end):
            result[coordinate] = True
    elif "values" in component or "data" in component:
        raw = _values(component, path)
        require_array(raw, f"{path}/values")
        origin = integer(component.get("origin", 0), name="origin", path=f"{path}/origin")
        for index, value in enumerate(raw):
            result[origin + index] = value
    else:
        raise StableError("GRID_REQUIRED", "1D grid needs cells, occupied, interval or values", path)
    return result


def intersect(payload: dict[str, Any]) -> dict[str, Any]:
    """Return sorted common cells of two declared 1D discrete grids.

    ``remaining`` is only the exact 1D source/target set difference.  It is not
    a geometric remaining boundary for multidimensional or continuous objects.
    """
    payload = require_object(payload, "/payload")
    side = _selected_side(payload)
    guard_result = guard(payload, sides=[side])
    a, apath = _scene(payload, "a")
    b, bpath = _scene(payload, "b")
    ac, acp = _component(a, side, apath)
    bc, bcp = _component(b, side, bpath)
    left = _grid(ac, acp)
    right = _grid(bc, bcp)
    common = sorted(set(left) & set(right))
    layer_id = payload.get("layer_id", ac.get("layer_id", bc.get("layer_id")))
    layer_index = payload.get("layer_index", ac.get("layer_index", bc.get("layer_index")))
    source_only = sorted(set(left) - set(right))
    target_only = sorted(set(right) - set(left))
    return {
        "side": side,
        "coordinates": common,
        "intersection_cells": [{"coordinate": coordinate, "source_value": clone(left[coordinate]), "target_value": clone(right[coordinate])} for coordinate in common],
        "count": len(common),
        "source_count": len(left),
        "target_count": len(right),
        "current_layer": {"layer_id": layer_id, "layer_index": layer_index},
        "next_step": "continue_to_next_declared_layer_or_stop" if common else "no_common_cell_at_this_layer",
        "remaining": {
            "source_only_coordinates": source_only,
            "target_only_coordinates": target_only,
            "status": "defined_1d_set_difference_only",
            "geometric_boundary_status": "SPEC_REQUIRED",
        },
        "source_refs": {"a": clone(a.get("source", ac.get("source"))), "b": clone(b.get("source", bc.get("source")))},
        "input_hashes": {"a": content_hash(a), "b": content_hash(b)},
        "guard": guard_result,
        "metrics": {"candidate_keys": len(set(left) | set(right)), "lookup": "exact_integer_coordinate_dict", "general_spatial_pruning": "not_claimed"},
        "formula_status": "defined_1d_discrete_set_intersection_v1",
    }


def _layer_grid(
    raw_layer: Any,
    path: str,
) -> tuple[int, tuple[int, ...], dict[tuple[int, ...], Any]]:
    """Read one explicit discrete layer with dimension/shape/cells."""
    layer = require_object(raw_layer, path)
    if "geometry" in layer:
        raise StableError(
            "SPEC_REQUIRED", "continuous geometry boundaries are not defined",
            f"{path}/geometry", details={"spec": "40-06", "continuous_boundary": True},
        )
    dimension = integer(layer.get("dimension"), name="dimension", path=f"{path}/dimension", minimum=1)
    if dimension > 3:
        raise StableError(
            "SPEC_REQUIRED", "layer intersection is defined only for 1-3 dimensions",
            f"{path}/dimension", details={"dimension": dimension},
        )
    raw_shape = require_array(layer.get("shape"), f"{path}/shape")
    if len(raw_shape) != dimension:
        raise StableError(
            "SHAPE_INCOMPATIBLE", "shape rank does not equal the declared dimension",
            f"{path}/shape", details={"dimension": dimension, "shape_rank": len(raw_shape)},
        )
    shape = tuple(
        integer(value, name="shape", path=f"{path}/shape/{index}", minimum=1)
        for index, value in enumerate(raw_shape)
    )
    raw_cells = layer.get("cells", layer.get("occupied"))
    if raw_cells is None:
        raise StableError("GRID_REQUIRED", "layer requires explicit discrete cells", f"{path}/cells")
    cells = require_array(raw_cells, f"{path}/cells")
    grid: dict[tuple[int, ...], Any] = {}
    for index, raw_cell in enumerate(cells):
        cell_path = f"{path}/cells/{index}"
        if isinstance(raw_cell, dict):
            raw_coordinates = raw_cell.get("coordinates", raw_cell.get("coordinate"))
            if raw_coordinates is None:
                raise StableError("GRID_REQUIRED", "cell requires coordinates", f"{cell_path}/coordinates")
            value = clone(raw_cell.get("value", True))
        else:
            raw_coordinates = raw_cell
            value = True
        if not isinstance(raw_coordinates, list):
            if dimension == 1:
                raw_coordinates = [raw_coordinates]
            else:
                raise StableError("COORDINATE_DIMENSION_MISMATCH", "cell coordinates must be an array", f"{cell_path}/coordinates")
        if len(raw_coordinates) != dimension:
            raise StableError(
                "COORDINATE_DIMENSION_MISMATCH", "cell coordinate rank differs from the declared dimension",
                f"{cell_path}/coordinates", details={"dimension": dimension, "coordinate_rank": len(raw_coordinates)},
            )
        coordinates = tuple(
            integer(value, name="coordinate", path=f"{cell_path}/coordinates/{axis}", minimum=0)
            for axis, value in enumerate(raw_coordinates)
        )
        for axis, coordinate in enumerate(coordinates):
            if coordinate >= shape[axis]:
                raise StableError(
                    "GRID_INTERVAL_INVALID", "cell coordinate lies outside the declared shape",
                    cell_path, details={"coordinate": list(coordinates), "shape": list(shape), "axis": axis},
                )
        if coordinates in grid:
            raise StableError(
                "GRID_INTERVAL_INVALID", "duplicate cell coordinate in one layer",
                cell_path, details={"coordinate": list(coordinates)},
            )
        grid[coordinates] = value
    return dimension, shape, grid


def intersect_layers(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute SUP-40-06 layered 1-3D discrete intersections.

    Each pair of same-dimension/same-shape layers is evaluated independently;
    outer results are never copied inward.  Only discrete set differences are
    produced.  Continuous geometric boundaries remain ``SPEC_REQUIRED``.
    """
    payload = require_object(payload, "/payload")
    raw_a = require_array(payload.get("a_layers"), "/payload/a_layers")
    raw_b = require_array(payload.get("b_layers"), "/payload/b_layers")
    if len(raw_a) != len(raw_b):
        raise StableError(
            "SHAPE_INCOMPATIBLE", "both side layer sequences must have the same length",
            "/payload/a_layers", details={"a_layers": len(raw_a), "b_layers": len(raw_b)},
        )
    prepared: list[tuple[int, int, tuple[int, ...], dict[tuple[int, ...], Any], dict[tuple[int, ...], Any], dict[str, Any]]] = []
    for index, (raw_layer_a, raw_layer_b) in enumerate(zip(raw_a, raw_b)):
        apath, bpath = f"/payload/a_layers/{index}", f"/payload/b_layers/{index}"
        layer_a = require_object(raw_layer_a, apath)
        layer_b = require_object(raw_layer_b, bpath)
        declared_a = integer(layer_a.get("layer_index", index), name="layer_index", path=f"{apath}/layer_index", minimum=0)
        declared_b = integer(layer_b.get("layer_index", index), name="layer_index", path=f"{bpath}/layer_index", minimum=0)
        if declared_a != index or declared_b != index:
            raise StableError(
                "GRID_INTERVAL_INVALID", "layer_index must equal the outer-to-inner position",
                apath, details={"position": index, "a_layer_index": declared_a, "b_layer_index": declared_b},
            )
        dimension_a, shape_a, grid_a = _layer_grid(layer_a, apath)
        dimension_b, shape_b, grid_b = _layer_grid(layer_b, bpath)
        if dimension_a != dimension_b:
            raise StableError(
                "DIMENSION_MISMATCH", "both layers must declare the same dimension",
                apath, details={"a_dimension": dimension_a, "b_dimension": dimension_b, "layer_index": index},
            )
        if shape_a != shape_b:
            raise StableError(
                "SHAPE_INCOMPATIBLE", "both layers must declare the same shape",
                apath, details={"a_shape": list(shape_a), "b_shape": list(shape_b), "layer_index": index},
            )
        prepared.append((index, dimension_a, shape_a, grid_a, grid_b, layer_a))
    start_layer = integer(payload.get("start_layer", 0), name="start_layer", path="/payload/start_layer", minimum=0)
    if start_layer >= len(prepared):
        raise StableError("TARGET_NOT_FOUND", "start_layer is outside the declared layer sequence", "/payload/start_layer")
    step_size = integer(payload.get("step_size", 1), name="step_size", path="/payload/step_size", minimum=1)
    max_layers = integer(payload.get("max_layers", len(prepared)), name="max_layers", path="/payload/max_layers", minimum=1)
    stop_on_hit = payload.get("stop_on_hit", False)
    stop_on_miss = payload.get("stop_on_miss", False)
    if not isinstance(stop_on_hit, bool) or not isinstance(stop_on_miss, bool):
        raise StableError("POLICY_INVALID", "stop_on_hit/stop_on_miss must be booleans", "/payload")
    sequence = list(range(start_layer, len(prepared), step_size))[:max_layers]
    full_sequence = list(range(start_layer, len(prepared), step_size))
    layers: list[dict[str, Any]] = []
    stopped_reason = "innermost_layer_reached"
    for visited, index in enumerate(sequence, 1):
        _, dimension, shape, grid_a, grid_b, layer_a = prepared[index]
        common = sorted(set(grid_a) & set(grid_b))
        source_only = sorted(set(grid_a) - set(grid_b))
        target_only = sorted(set(grid_b) - set(grid_a))
        hit = bool(common)
        layers.append({
            "step": visited,
            "layer_index": index,
            "layer_id": str(layer_a.get("layer_id", layer_a.get("id", f"layer-{index}"))),
            "dimension": dimension,
            "shape": list(shape),
            "intersection": [list(coordinate) for coordinate in common],
            "intersection_cells": [
                {
                    "coordinates": list(coordinate),
                    "source_value": clone(grid_a[coordinate]),
                    "target_value": clone(grid_b[coordinate]),
                }
                for coordinate in common
            ],
            "source_only": [list(coordinate) for coordinate in source_only],
            "target_only": [list(coordinate) for coordinate in target_only],
            "count": len(common),
            "hit": hit,
        })
        if hit and stop_on_hit:
            stopped_reason = "stop_on_hit"
            break
        if not hit and stop_on_miss:
            stopped_reason = "stop_on_miss"
            break
    if stopped_reason == "innermost_layer_reached" and len(sequence) < len(full_sequence):
        stopped_reason = "max_layers"
    incomplete = stopped_reason == "max_layers"
    return {
        "layers": layers,
        "visited_layers": len(layers),
        "stopped_reason": stopped_reason,
        "incomplete": incomplete,
        "start_layer": start_layer,
        "step_size": step_size,
        "max_layers": max_layers,
        "next_layer_index": full_sequence[len(layers)] if incomplete and len(layers) < len(full_sequence) else None,
        "cross_layer_merge": "explicit_merge_only",
        "continuous_boundary_status": "SPEC_REQUIRED",
        "formula_status": "defined_1d_to_3d_discrete_layer_intersection_sup_v1",
    }


def penetrate(payload: dict[str, Any]) -> dict[str, Any]:
    """Traverse ordered 1D layers, stopping on miss or first hit when asked.

    ``layers`` are outer-to-inner objects with the same grid representation.
    This is a discrete-layer protocol, not a general continuous collision
    formula.  At most ``max_layers`` supplied layers are visited.
    """
    payload = require_object(payload, "/payload")
    raw_layers = require_array(payload.get("layers"), "/payload/layers")
    if not raw_layers:
        if payload.get("allow_empty") is True:
            return {"trajectory": [], "hits": [], "visited_layers": 0, "stopped_reason": "empty_layers", "incomplete": False, "formula_status": "defined_1d_ordered_layers_v1", "general_collision_status": "SPEC_REQUIRED"}
        raise StableError("LAYERS_EMPTY", "at least one layer is required; allow_empty=true returns an explicit empty result", "/payload/layers")
    stop_on_hit = payload.get("stop_on_hit", True)
    stop_on_miss = payload.get("stop_on_miss", False)
    if not isinstance(stop_on_hit, bool) or not isinstance(stop_on_miss, bool):
        raise StableError("POLICY_INVALID", "stop_on_hit/stop_on_miss must be booleans", "/payload")
    max_layers = integer(payload.get("max_layers", len(raw_layers)), name="max_layers", path="/payload/max_layers", minimum=1)
    step_size = integer(payload.get("step_size", 1), name="step_size", path="/payload/step_size", minimum=1)
    start_layer = integer(payload.get("start_layer", 0), name="start_layer", path="/payload/start_layer", minimum=0)
    if start_layer >= len(raw_layers):
        raise StableError("TARGET_NOT_FOUND", "start_layer is outside the declared layer sequence", "/payload/start_layer")
    hits: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []
    stopped_reason = "max_layers"
    sequence = list(range(start_layer, len(raw_layers), step_size))[:max_layers]
    for visited, index in enumerate(sequence, 1):
        raw_layer = raw_layers[index]
        layer = require_object(raw_layer, f"/payload/layers/{index}")
        layer_id = layer.get("layer_id", layer.get("id", f"layer-{index}"))
        grid = _grid(layer, f"/payload/layers/{index}")
        coordinates = sorted(grid)
        hit = bool(coordinates)
        next_index = sequence[visited] if visited < len(sequence) else (index + step_size if index + step_size < len(raw_layers) else None)
        event = {
            "step": visited, "layer_index": index, "layer_id": str(layer_id),
            "hit": hit, "coordinates": coordinates,
            "next_layer_index": next_index,
            "next_step": "available_if_continuation_is_allowed" if next_index is not None else "no_next_declared_layer",
            "source": clone(layer.get("source")),
            "input_path": f"/payload/layers/{index}",
        }
        trajectory.append(event)
        if hit:
            hits.append(event)
            if stop_on_hit:
                stopped_reason = "stop_on_hit"
                break
        elif stop_on_miss:
            stopped_reason = "stop_on_miss"
            break
    else:
        if len(sequence) >= max_layers and len(raw_layers) > start_layer + (len(sequence) - 1) * step_size + step_size:
            stopped_reason = "max_layers"
        elif hits:
            stopped_reason = "innermost_layer_reached"
        else:
            stopped_reason = "innermost_layer_without_hit"
    incomplete = stopped_reason == "max_layers"
    return {
        "trajectory": trajectory,
        "hits": hits,
        "visited_layers": len(trajectory),
        "stopped_reason": stopped_reason,
        "incomplete": incomplete,
        "next_layer_index": trajectory[-1].get("next_layer_index") if incomplete and trajectory else None,
        "max_layers": max_layers,
        "step_size": step_size,
        "start_layer": start_layer,
        "formula_status": "defined_1d_ordered_layers_v1",
        "state_machine_status": "ordered_1d_steps_only_general_penetration_SPEC_REQUIRED",
        "general_collision_status": "SPEC_REQUIRED",
    }


def _grid_provenance(component: dict[str, Any], path: str) -> dict[int, Any]:
    """Map explicit 1D coordinates to their source metadata when supplied."""
    result: dict[int, Any] = {}
    raw_cells = component.get("cells", component.get("occupied"))
    if isinstance(raw_cells, list):
        for index, cell in enumerate(raw_cells):
            if isinstance(cell, dict):
                raw_coordinate = cell.get("coordinate", cell.get("x"))
                if raw_coordinate is None:
                    continue
                coordinate = integer(raw_coordinate, path=f"{path}/cells/{index}/coordinate")
                result[coordinate] = clone(cell.get("source", component.get("source")))
            else:
                coordinate = integer(cell, path=f"{path}/cells/{index}")
                result[coordinate] = clone(component.get("source"))
    elif isinstance(component.get("values", component.get("data")), list):
        raw_values = component.get("values", component.get("data"))
        origin = integer(component.get("origin", 0), path=f"{path}/origin")
        for index, cell in enumerate(component.get("cells", [])) if isinstance(component.get("cells"), list) else []:
            if isinstance(cell, dict) and cell.get("source") is not None and index < len(raw_values):
                result[origin + index] = clone(cell["source"])
        for index in range(len(raw_values)):
            result.setdefault(origin + index, clone(component.get("source")))
    return result


def _penetration_checkpoint(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Read one inline SUP-40-07 checkpoint; no implicit persistent store."""
    raw = payload.get("checkpoint")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise StableError(
            "CHECKPOINT_NOT_FOUND", "checkpoint references require an inline checkpoint object",
            "/payload/checkpoint",
        )
    required = ("trajectory_id", "seq", "layer_index", "coordinate", "direction", "hits")
    missing = [key for key in required if key not in raw]
    if missing:
        raise StableError(
            "CHECKPOINT_CORRUPT", "checkpoint is missing required fields",
            "/payload/checkpoint", details={"missing": missing},
        )
    coordinate = require_array(raw["coordinate"], "/payload/checkpoint/coordinate")
    hits = raw["hits"]
    if not isinstance(hits, list):
        raise StableError("CHECKPOINT_CORRUPT", "checkpoint hits must be an array", "/payload/checkpoint/hits")
    direction = require_string(raw["direction"], "/payload/checkpoint/direction", allow_empty=False)
    canonical, _ = _canonical_direction(direction, "/payload/checkpoint/direction")
    return {
        "trajectory_id": require_string(raw["trajectory_id"], "/payload/checkpoint/trajectory_id", allow_empty=False),
        "seq": integer(raw["seq"], name="seq", path="/payload/checkpoint/seq", minimum=0),
        "layer_index": integer(raw["layer_index"], name="layer_index", path="/payload/checkpoint/layer_index", minimum=0),
        "coordinate": [integer(value, name="coordinate", path=f"/payload/checkpoint/coordinate/{index}", minimum=0) for index, value in enumerate(coordinate)],
        "direction": canonical,
        "hits": clone(hits),
        "steps_executed": integer(raw.get("steps_executed", raw["seq"]), name="steps_executed", path="/payload/checkpoint/steps_executed", minimum=0),
    }


def penetrate_steps(payload: dict[str, Any]) -> dict[str, Any]:
    """Run the SUP-40-07 stepwise discrete penetration state machine.

    The machine emits ``enter_layer -> step -> check_stop -> next_layer|halt``
    events, honours ``max_steps``/``max_layers`` and can resume from an inline
    checkpoint without repeating already executed steps.
    """
    payload = require_object(payload, "/payload")
    raw_layers = require_array(payload.get("layers"), "/payload/layers")
    if not raw_layers:
        if payload.get("allow_empty") is True:
            return {
                "trajectory": [], "hits": [], "visited_layers": 0,
                "stopped_reason": "empty_layers", "incomplete": False,
                "checkpoint": None,
                "formula_status": "defined_stepwise_1d_to_3d_discrete_penetration_sup_v1",
                "general_collision_status": "SPEC_REQUIRED",
            }
        raise StableError("LAYERS_EMPTY", "at least one layer is required; allow_empty=true returns an explicit empty result", "/payload/layers")
    direction_value = payload.get("direction", "+X")
    canonical_direction, vector3 = _canonical_direction(direction_value, "/payload/direction")
    step_size = integer(payload.get("step_size", 1), name="step_size", path="/payload/step_size", minimum=1)
    max_steps = integer(payload.get("max_steps", 1_000_000), name="max_steps", path="/payload/max_steps", minimum=1)
    max_layers = integer(payload.get("max_layers", len(raw_layers)), name="max_layers", path="/payload/max_layers", minimum=1)
    start_layer = integer(payload.get("start_layer", 0), name="start_layer", path="/payload/start_layer", minimum=0)
    if start_layer >= len(raw_layers):
        raise StableError("TARGET_NOT_FOUND", "start_layer is outside the declared layer sequence", "/payload/start_layer")
    stop_on_hit = payload.get("stop_on_hit", False)
    stop_on_miss = payload.get("stop_on_miss", False)
    reset_direction = payload.get("reset_direction", False)
    if not isinstance(stop_on_hit, bool) or not isinstance(stop_on_miss, bool) or not isinstance(reset_direction, bool):
        raise StableError("POLICY_INVALID", "stop_on_hit/stop_on_miss/reset_direction must be booleans", "/payload")
    checkpoint = _penetration_checkpoint(payload)
    prepared: list[tuple[int, tuple[int, ...], dict[tuple[int, ...], Any], dict[str, Any]]] = []
    for index, raw_layer in enumerate(raw_layers):
        layer = require_object(raw_layer, f"/payload/layers/{index}")
        dimension, shape, grid = _layer_grid(layer, f"/payload/layers/{index}")
        prepared.append((dimension, shape, grid, layer))
    resume_layer = start_layer
    resume_coordinate_source: list[int] | None = None
    if checkpoint is not None:
        resume_layer = checkpoint["layer_index"]
        if resume_layer >= len(prepared):
            raise StableError("CHECKPOINT_CORRUPT", "checkpoint layer_index is outside the declared layers", "/payload/checkpoint/layer_index")
        resume_coordinate_source = checkpoint["coordinate"]
    trajectory_id = checkpoint["trajectory_id"] if checkpoint else str(
        payload.get("trajectory_id") or "pen-" + content_hash({"direction": canonical_direction, "layers": len(raw_layers), "start": start_layer})[:16]
    )
    sequence = list(range(resume_layer, len(prepared)))[:max_layers]
    hits: list[dict[str, Any]] = list(checkpoint["hits"]) if checkpoint else []
    events: list[dict[str, Any]] = []
    steps_executed = checkpoint["steps_executed"] if checkpoint else 0
    seq = checkpoint["seq"] if checkpoint else 0
    stopped_reason = "innermost_layer_reached"
    incomplete = False
    halted = False
    visited_layers = 0
    last_checkpoint: dict[str, Any] | None = None
    active_direction = canonical_direction
    for visited, index in enumerate(sequence, 1):
        dimension, shape, grid, layer = prepared[index]
        vector = vector3[:dimension]
        if not any(vector):
            raise StableError("DIRECTION_UNKNOWN", "declared direction is zero on this layer's dimensions", "/payload/direction")
        layer_start: Any = resume_coordinate_source if (checkpoint is not None and index == resume_layer) else layer.get("start_coordinate", payload.get("start_coordinate", payload.get("start")))
        if layer_start is None:
            layer_start = [0] * dimension
        if not isinstance(layer_start, list) or len(layer_start) != dimension:
            raise StableError("COORDINATE_DIMENSION_MISMATCH", "start_coordinate rank does not match the layer dimension", f"/payload/layers/{index}/start_coordinate")
        current = [
            integer(value, name="coordinate", path=f"/payload/layers/{index}/start_coordinate/{axis}", minimum=0)
            for axis, value in enumerate(layer_start)
        ]
        for axis, coordinate in enumerate(current):
            if coordinate >= shape[axis]:
                raise StableError("GRID_INTERVAL_INVALID", "start_coordinate lies outside the layer shape", f"/payload/layers/{index}/start_coordinate")
        visited_layers += 1
        enter_reason = "resume_from_checkpoint" if (checkpoint is not None and index == resume_layer) else "layer_entered"
        enter_event = {
            "state": "enter_layer", "step_no": seq, "layer_index": index,
            "layer_id": str(layer.get("layer_id", layer.get("id", f"layer-{index}"))),
            "coordinate": list(current), "direction": active_direction, "reason": enter_reason,
        }
        events.append(enter_event)
        last_checkpoint = {
            "trajectory_id": trajectory_id, "seq": seq, "layer_index": index,
            "coordinate": list(current), "direction": active_direction,
            "hits": clone(hits), "steps_executed": steps_executed,
        }
        while True:
            if steps_executed >= max_steps:
                stopped_reason = "max_steps"
                incomplete = True
                events.append({"state": "halt", "step_no": seq, "layer_index": index, "coordinate": list(current), "direction": active_direction, "reason": "max_steps"})
                halted = True
                break
            target = [current[axis] + vector[axis] * step_size for axis in range(dimension)]
            if any(target[axis] < 0 or target[axis] >= shape[axis] for axis in range(dimension)):
                events.append({"state": "halt", "step_no": seq, "layer_index": index, "coordinate": list(current), "direction": active_direction, "reason": "layer_boundary_reached"})
                break
            seq += 1
            steps_executed += 1
            hit = tuple(target) in grid
            events.append({
                "state": "step", "step_no": seq, "layer_index": index,
                "coordinate": list(target), "direction": active_direction,
                "hit": hit, "reason": "hit" if hit else "miss",
            })
            if hit:
                hits.append({
                    "step_no": seq, "layer_index": index, "coordinate": list(target),
                    "value": clone(grid[tuple(target)]),
                })
            events.append({"state": "check_stop", "step_no": seq, "layer_index": index, "coordinate": list(target), "direction": active_direction, "reason": "hit" if hit else "miss"})
            last_checkpoint = {
                "trajectory_id": trajectory_id, "seq": seq, "layer_index": index,
                "coordinate": list(target), "direction": active_direction,
                "hits": clone(hits), "steps_executed": steps_executed,
            }
            if hit and stop_on_hit:
                stopped_reason = "stop_on_hit"
                events.append({"state": "halt", "step_no": seq, "layer_index": index, "coordinate": list(target), "direction": active_direction, "reason": "stop_on_hit"})
                halted = True
                break
            if not hit and stop_on_miss:
                stopped_reason = "stop_on_miss"
                events.append({"state": "halt", "step_no": seq, "layer_index": index, "coordinate": list(target), "direction": active_direction, "reason": "stop_on_miss"})
                halted = True
                break
            current = target
        if halted:
            break
        if index != sequence[-1]:
            events.append({"state": "next_layer", "step_no": seq, "layer_index": index, "coordinate": list(current), "direction": active_direction, "reason": "layer_boundary_reached"})
            if reset_direction:
                active_direction = canonical_direction
                resume_coordinate_source = None
    if not halted and len(sequence) < len(list(range(resume_layer, len(prepared)))):
        stopped_reason = "max_layers"
        incomplete = True
    return {
        "trajectory": events,
        "hits": hits,
        "visited_layers": visited_layers,
        "stopped_reason": stopped_reason,
        "incomplete": incomplete,
        "steps_executed": steps_executed,
        "max_steps": max_steps,
        "max_steps_respected": steps_executed <= max_steps,
        "direction": active_direction,
        "step_size": step_size,
        "resumed": checkpoint is not None,
        "checkpoint": last_checkpoint,
        "formula_status": "defined_stepwise_1d_to_3d_discrete_penetration_sup_v1",
        "general_collision_status": "SPEC_REQUIRED",
    }


def merge(payload: dict[str, Any]) -> dict[str, Any]:
    """Merge 1D cell values with explicit coexist/source/target conflict policy.

    Directional intrusion, priorities, high-dimensional overlays and persistent
    operation-ID deduplication are not defined here.  A caller may pass the
    prior result for the same operation ID; exact input fingerprints then make
    a retry return that result without applying it again.
    """
    payload = require_object(payload, "/payload")
    policy = payload.get("conflict_policy", "coexist")
    if policy not in {"coexist", "source_wins", "target_wins"}:
        raise StableError("CONFLICT_POLICY_INVALID", "conflict_policy must be coexist, source_wins or target_wins", "/payload/conflict_policy")
    side = _selected_side(payload)
    guard_result = guard(payload, sides=[side])
    a, apath = _scene(payload, "a")
    b, bpath = _scene(payload, "b")
    ac, acp = _component(a, side, apath)
    bc, bcp = _component(b, side, bpath)
    operation_id = payload.get("operation_id")
    if operation_id is not None:
        require_string(operation_id, "/payload/operation_id", allow_empty=False)
    fingerprint = content_hash({
        "a": a, "b": b, "side": side, "policy": policy,
        "operation_id": operation_id,
        "source_version": payload.get("source_version", a.get("record_version")),
        "target_version": payload.get("target_version", b.get("record_version")),
    })
    prior = payload.get("prior_result")
    if prior is not None:
        prior = require_object(prior, "/payload/prior_result")
        if prior.get("operation_id") != operation_id or prior.get("input_hash") != fingerprint:
            raise StableError("IDEMPOTENCY_CONFLICT", "same merge retry state has a different operation or input", "/payload/prior_result")
        duplicate = clone(prior)
        duplicate.update({"duplicate": True, "applied": False, "retry_matched": True})
        return duplicate
    preparation = None
    if payload.get("direction") is not None or payload.get("direction_role") is not None:
        preparation = prepare_ab(payload)
        if not preparation["can_merge"]:
            return {
                "side": side, "cells": [], "conflict_count": 0,
                "conflict_policy": policy, "operation_id": operation_id,
                "input_hash": fingerprint, "duplicate": False, "applied": False,
                "merge_performed": False, "status": preparation["status"],
                "preparation": preparation, "source_preserved": True,
                "formula_status": "ab_preflight_no_merge_v1",
                "intrusion_merge_status": "SPEC_REQUIRED",
            }
    source = _grid(ac, acp)
    target = _grid(bc, bcp)
    source_refs = _grid_provenance(ac, acp)
    target_refs = _grid_provenance(bc, bcp)
    coordinates = sorted(set(source) | set(target))
    cells: list[dict[str, Any]] = []
    conflicts = 0
    discarded_values = 0
    for coordinate in coordinates:
        in_source = coordinate in source
        in_target = coordinate in target
        a_source = source_refs.get(coordinate, ac.get("source"))
        b_source = target_refs.get(coordinate, bc.get("source"))
        if in_source and in_target and source[coordinate] != target[coordinate]:
            conflicts += 1
            if policy == "source_wins":
                value: Any = source[coordinate]
                resolution = "source_wins"
                discarded_values += 1
            elif policy == "target_wins":
                value = target[coordinate]
                resolution = "target_wins"
                discarded_values += 1
            else:
                value = [
                    {"source": "b", "value": clone(target[coordinate]), "provenance": clone(b_source)},
                    {"source": "a", "value": clone(source[coordinate]), "provenance": clone(a_source)},
                ]
                resolution = "coexist"
            cells.append({"coordinate": coordinate, "value": value, "conflict": True, "resolution": resolution, "sources": {"a": clone(a_source), "b": clone(b_source)}})
        elif in_target:
            cells.append({"coordinate": coordinate, "value": clone(target[coordinate]), "conflict": False, "resolution": "target", "sources": {"b": clone(b_source)}})
        else:
            cells.append({"coordinate": coordinate, "value": clone(source[coordinate]), "conflict": False, "resolution": "source", "sources": {"a": clone(a_source)}})
    return {
        "side": side,
        "cells": cells,
        "conflict_count": conflicts,
        "conflict_policy": policy,
        "source_preserved": True,
        "provenance_preserved": True,
        "conflict_values_discarded": discarded_values,
        "operation_id": operation_id,
        "input_hash": fingerprint,
        "idempotency_key": fingerprint,
        "duplicate": False,
        "applied": True,
        "idempotent": True,
        "idempotency_scope": "same operation_id/source/target/input with supplied prior_result; persistent lookup is the caller trajectory store",
        "preparation": preparation,
        "guard": guard_result,
        "formula_status": "defined_1d_cell_merge_v1",
        "intrusion_merge_status": "SPEC_REQUIRED",
    }


def merge_intrusion(payload: dict[str, Any]) -> dict[str, Any]:
    """Merge SUP-40-08 intrusion cells with the declared conflict policy.

    Policies are ``coexist`` (default), ``source_wins``, ``target_wins`` and
    the sup-v1 extensions ``overlay``/``reject``.  Values are never summed.
    Repeated calls require the same ``operation_id`` and input fingerprint.
    """
    payload = require_object(payload, "/payload")
    policy = payload.get("conflict_policy", "coexist")
    if policy not in {"coexist", "source_wins", "target_wins", "overlay", "reject"}:
        raise StableError(
            "CONFLICT_POLICY_INVALID", "conflict_policy must be coexist, source_wins, target_wins, overlay or reject",
            "/payload/conflict_policy", details={"policy": policy},
        )
    side = payload.get("side", payload.get("component", "space"))
    require_string(side, "/payload/side", allow_empty=False)
    a = require_object(payload.get("a"), "/payload/a")
    b = require_object(payload.get("b"), "/payload/b")
    dimension_a, shape_a, grid_a = _layer_grid(a, "/payload/a")
    dimension_b, shape_b, grid_b = _layer_grid(b, "/payload/b")
    if dimension_a != dimension_b:
        raise StableError(
            "DIMENSION_MISMATCH", "both merge sides must have the same dimension",
            "/payload/a", details={"a_dimension": dimension_a, "b_dimension": dimension_b},
        )
    if shape_a != shape_b:
        raise StableError(
            "SHAPE_INCOMPATIBLE", "both merge sides must have the same shape",
            "/payload/a", details={"a_shape": list(shape_a), "b_shape": list(shape_b)},
        )
    operation_id = payload.get("operation_id")
    if operation_id is not None:
        operation_id = require_string(operation_id, "/payload/operation_id", allow_empty=False)
    direction = payload.get("direction")
    canonical_direction: str | None = None
    if direction is not None:
        canonical_direction, vector3 = _canonical_direction(direction, "/payload/direction")
        if not any(vector3[:dimension_a]):
            raise StableError("DIRECTION_UNKNOWN", "declared direction is zero on this merge's dimensions", "/payload/direction")
    elif policy == "overlay":
        raise StableError("DIRECTION_UNKNOWN", "overlay policy requires an explicit direction", "/payload/direction")
    fingerprint = content_hash({
        "a": a, "b": b, "side": side, "policy": policy,
        "direction": canonical_direction,
        "operation_id": operation_id,
        "source_version": payload.get("source_version", a.get("version")),
        "target_version": payload.get("target_version", b.get("version")),
    })
    prior = payload.get("prior_result")
    if prior is not None:
        prior = require_object(prior, "/payload/prior_result")
        if prior.get("operation_id") != operation_id or prior.get("input_hash") != fingerprint:
            raise StableError("IDEMPOTENCY_CONFLICT", "same merge retry state has a different operation or input", "/payload/prior_result")
        duplicate = clone(prior)
        duplicate.update({"duplicate": True, "applied": False, "retry_matched": True})
        return duplicate
    source_refs = a.get("source")
    target_refs = b.get("source")
    coordinates = sorted(set(grid_a) | set(grid_b))
    cells: list[dict[str, Any]] = []
    conflict_list: list[dict[str, Any]] = []
    discarded_values = 0
    for coordinate in coordinates:
        in_source = coordinate in grid_a
        in_target = coordinate in grid_b
        source_value = clone(grid_a.get(coordinate))
        target_value = clone(grid_b.get(coordinate))
        common = in_source and in_target
        conflict = common and source_value != target_value
        if conflict:
            conflict_list.append({
                "coordinates": list(coordinate),
                "source_value": source_value,
                "target_value": target_value,
            })
        if policy == "reject" and conflict:
            continue
        if common and not conflict:
            cells.append({
                "coordinates": list(coordinate), "value": source_value,
                "conflict": False, "resolution": "same",
                "sources": {"a": clone(source_refs), "b": clone(target_refs)},
            })
        elif conflict and policy == "source_wins":
            discarded_values += 1
            cells.append({
                "coordinates": list(coordinate), "value": source_value,
                "conflict": True, "resolution": "source_wins",
                "sources": {"a": clone(source_refs), "b": clone(target_refs)},
                "discarded": {"source": "b", "value": target_value},
            })
        elif conflict and policy == "target_wins":
            discarded_values += 1
            cells.append({
                "coordinates": list(coordinate), "value": target_value,
                "conflict": True, "resolution": "target_wins",
                "sources": {"a": clone(source_refs), "b": clone(target_refs)},
                "discarded": {"source": "a", "value": source_value},
            })
        elif conflict and policy == "overlay":
            discarded_values += 1
            cells.append({
                "coordinates": list(coordinate), "value": target_value,
                "conflict": True, "resolution": "overlay",
                "applied_direction": canonical_direction,
                "sources": {"a": clone(source_refs), "b": clone(target_refs)},
                "overwritten": {"source": "a", "value": source_value},
            })
        elif conflict:
            cells.append({
                "coordinates": list(coordinate),
                "value": [
                    {"source": "a", "value": source_value, "provenance": clone(source_refs)},
                    {"source": "b", "value": target_value, "provenance": clone(target_refs)},
                ],
                "conflict": True, "resolution": "coexist",
                "sources": {"a": clone(source_refs), "b": clone(target_refs)},
            })
        elif in_target:
            cells.append({
                "coordinates": list(coordinate), "value": target_value,
                "conflict": False, "resolution": "target",
                "sources": {"b": clone(target_refs)},
            })
        else:
            cells.append({
                "coordinates": list(coordinate), "value": source_value,
                "conflict": False, "resolution": "source",
                "sources": {"a": clone(source_refs)},
            })
    applied = not (policy == "reject" and conflict_list)
    return {
        "side": side,
        "cells": cells,
        "conflict_count": len(conflict_list),
        "conflicts": conflict_list,
        "conflict_policy": policy,
        "policy": policy,
        "applied_direction": canonical_direction,
        "operation_id": operation_id,
        "input_hash": fingerprint,
        "idempotency_key": fingerprint,
        "duplicate": False,
        "applied": applied,
        "status": "rejected" if not applied else "merged",
        "source_preserved": True,
        "provenance_preserved": True,
        "conflict_values_discarded": discarded_values,
        "sources": {"a": clone(source_refs), "b": clone(target_refs)},
        "formula_status": "defined_1d_to_3d_intrusion_merge_sup_v1",
        "physical_response_status": "SPEC_REQUIRED",
    }


def reasoning_flow(payload: dict[str, Any]) -> dict[str, Any]:
    """Run an explicit bounded sequence of already-defined spacetime steps.

    Knowledge collection is caller-supplied inline data/references; this core
    does not fetch memory or infer causality.  Every intermediate result and
    rule reference is retained.  A failed/undefined step returns an incomplete
    or blocked report with the stable error instead of a pseudo-success.
    """
    payload = require_object(payload, "/payload")
    knowledge = payload.get("knowledge", payload.get("prerequisites", []))
    require_array(knowledge, "/payload/knowledge")
    steps = payload.get("steps", payload.get("operations"))
    if steps is None:
        raise StableError("FIELD_REQUIRED", "reasoning_flow requires explicit ordered steps", "/payload/steps")
    steps = require_array(steps, "/payload/steps")
    max_steps = integer(payload.get("max_steps", len(steps)), name="max_steps", path="/payload/max_steps", minimum=0)
    side = _selected_side(payload)
    scene = clone(payload.get("scene")) if payload.get("scene") is not None else None
    if scene is None and "a" in payload and "b" in payload:
        scene = {"a": clone(payload["a"]), "b": clone(payload["b"])}
    preparation = None
    if payload.get("validate_scene") is True:
        if "a" not in payload or "b" not in payload:
            raise StableError("FIELD_REQUIRED", "validate_scene=true requires a and b", "/payload/a")
        if payload.get("direction") is not None or payload.get("direction_role") is not None:
            preparation = prepare_ab(payload)
        else:
            preparation = guard(payload, sides=[side])
    rule_versions = clone(payload.get("rule_versions", {}))
    intermediates: list[dict[str, Any]] = []
    rule_hits: list[dict[str, Any]] = []
    final_scene: Any = scene
    status = "completed"
    failure: dict[str, Any] | None = None
    cursor = 0
    for index, raw_step in enumerate(steps[:max_steps]):
        step_path = f"/payload/steps/{index}"
        step = require_object(raw_step, step_path)
        operation = require_string(step.get("operation"), f"{step_path}/operation", allow_empty=False)
        operation_payload = require_object(step.get("payload", {}), f"{step_path}/payload")
        merged_payload = {**operation_payload}
        if "side" not in merged_payload:
            merged_payload["side"] = side
        try:
            result = execute_operation(operation, merged_payload, record=False)
        except StableError as exc:
            status = "blocked_spec" if exc.code == "SPEC_REQUIRED" else "failed"
            failure = {
                "step_index": index, "step_id": step.get("step_id", f"step-{index + 1}"),
                "operation": operation, "code": exc.code, "message": exc.message,
                "path": exc.path, "details": clone(exc.details),
            }
            break
        cursor = index + 1
        step_id = str(step.get("step_id") or f"step-{index + 1}")
        intermediates.append({
            "step_index": index, "step_id": step_id, "operation": operation,
            "status": "succeeded", "input_sha256": content_hash(operation_payload),
            "result": clone(result), "formula_status": result.get("formula_status"),
        })
        rule_ref = {
            "step_id": step_id,
            "rule_id": clone(step.get("rule_id", result.get("formula_status"))),
            "rule_version": clone(step.get("rule_version", rule_versions.get("spacetime"))),
        }
        rule_hits.append(rule_ref)
        if isinstance(result.get("result"), dict):
            final_scene = clone(result["result"])
        elif "cells" in result:
            final_scene = {"cells": clone(result["cells"])}
        elif "coordinates" in result:
            final_scene = {"coordinates": clone(result["coordinates"])}
        else:
            final_scene = clone(result)
    else:
        if len(steps) > max_steps:
            status = "incomplete"
            failure = {"code": "TASK_STEP_BUDGET_EXCEEDED", "executed_steps": cursor, "remaining_steps": len(steps) - cursor}
    if status == "completed" and cursor != len(steps):
        status = "incomplete"
        failure = {"code": "TASK_STEP_BUDGET_EXCEEDED", "executed_steps": cursor, "remaining_steps": len(steps) - cursor}
    return {
        "status": status,
        "success": status == "completed",
        "knowledge": clone(knowledge),
        "knowledge_count": len(knowledge),
        "scene": scene,
        "preparation": preparation,
        "intermediate_states": intermediates,
        "rule_hits": rule_hits,
        "final_knowledge": final_scene,
        "executed_steps": cursor,
        "total_steps": len(steps),
        "failure": failure,
        "unprocessed_reasons": [] if failure is None else [failure],
        "rule_versions": rule_versions,
        "source_refs": clone(payload.get("source_refs", [])),
        "deterministic": True,
        "semantic_inference_status": "not_performed_explicit_rules_only",
    }


class TrajectoryStore:
    """Append operation events and checkpoint JSON below a caller-owned root."""

    SESSION_VERSION = "spacetime-session-v1"

    def __init__(self, root: str | os.PathLike[str]) -> None:
        """Initialize trajectory storage; writes occur only on record/save."""
        self.root = Path(root)
        self.path = self.root / "spacetime_trajectory.jsonl"
        self.checkpoint_path = self.root / "spacetime_checkpoints.json"
        self.session_path = self.root / "spacetime_sessions.json"

    def record(
        self,
        trajectory_id: str,
        operation: str,
        payload: dict[str, Any],
        result: dict[str, Any],
        *,
        frame: dict[str, Any] | None = None,
        rule_versions: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append a hash-linked deterministic operation event.

        ``frame`` and ``rule_versions`` are optional additive audit fields.
        New events carry ``extensions.event_schema_version``; legacy events
        without that field remain readable and hash-valid.
        """
        require_string(trajectory_id, "/payload/trajectory_id", allow_empty=False)
        self.root.mkdir(parents=True, exist_ok=True)
        previous_hash = "0" * 64
        sequence = 0
        existing = list(self._events(trajectory_id)) if self.path.exists() else []
        if existing:
            sequence = integer(existing[-1].get("sequence"), name="sequence", minimum=1)
            previous_hash = existing[-1]["event_hash"]
        sequence += 1
        body = {"trajectory_id": trajectory_id, "sequence": sequence, "operation": operation, "payload": clone(payload), "result": clone(result), "previous_hash": previous_hash}
        if frame is not None:
            body["frame"] = clone(frame)
        if rule_versions is not None:
            body["rule_versions"] = clone(rule_versions)
        body["extensions"] = {
            "event_schema_version": EVENT_SCHEMA_VERSION,
            "formula_status": result.get("formula_status"),
            "operation_formula": result.get("formula_status"),
        }
        event_hash = content_hash(body)
        event = {**body, "event_hash": event_hash}
        with self.path.open("ab") as handle:
            handle.write((canonical_json(event) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        return {"trajectory_id": trajectory_id, "sequence": sequence, "event_hash": event_hash}

    def save_checkpoint(self, checkpoint_id: str, trajectory_id: str, sequence: int | None, state: Any) -> dict[str, Any]:
        """Save a named checkpoint containing state and replay position."""
        require_string(checkpoint_id, "/payload/checkpoint_id", allow_empty=False)
        checkpoints = self._read_checkpoints()
        if sequence is None:
            sequence = self._last_sequence(trajectory_id)
        position = integer(sequence, name="sequence", minimum=0)
        if trajectory_id and position > 0:
            events = list(self._events(trajectory_id))
            if not any(event["sequence"] == position for event in events):
                raise StableError("TRAJECTORY_CORRUPT", "checkpoint sequence does not exist in trajectory", "/payload/sequence", details={"trajectory_id": trajectory_id, "sequence": position})
        checkpoints[checkpoint_id] = {
            "checkpoint_id": checkpoint_id, "trajectory_id": trajectory_id,
            "sequence": position, "state": clone(state), "state_hash": content_hash(state),
            "extensions": {"checkpoint_schema_version": "spacetime.checkpoint.v1"},
        }
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / ".spacetime_checkpoints.tmp"
        temporary.write_text(canonical_json(checkpoints), encoding="utf-8")
        os.replace(temporary, self.checkpoint_path)
        return checkpoints[checkpoint_id]

    def _read_checkpoints(self) -> dict[str, Any]:
        """Read the checkpoint map, treating a missing file as empty."""
        if not self.checkpoint_path.exists():
            return {}
        value = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
        return require_object(value, "/checkpoints")

    def _last_sequence(self, trajectory_id: str) -> int:
        """Find the last valid sequence for one trajectory."""
        last = 0
        for event in self._events(trajectory_id):
            last = event["sequence"]
        return last

    def _events(self, trajectory_id: str) -> Iterable[dict[str, Any]]:
        """Stream and verify hash-linked events for one trajectory."""
        if not self.path.exists():
            return []
        events: list[dict[str, Any]] = []
        previous = "0" * 64
        expected_sequence = 1
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    raise StableError("TRAJECTORY_CORRUPT", "trajectory contains a damaged line", "/trajectory", details={"line": line_number})
                if not isinstance(event, dict):
                    raise StableError("TRAJECTORY_CORRUPT", "trajectory event must be a JSON object", "/trajectory", details={"line": line_number})
                if event.get("trajectory_id") != trajectory_id:
                    continue
                event_hash = event.pop("event_hash", None)
                expected = content_hash(event)
                event["event_hash"] = event_hash
                sequence = event.get("sequence")
                if sequence != expected_sequence:
                    raise StableError("TRAJECTORY_CORRUPT", "trajectory event sequence has a gap or duplicate", "/trajectory", details={"line": line_number, "expected_sequence": expected_sequence, "actual_sequence": sequence})
                if event_hash != expected or event.get("previous_hash") != previous:
                    raise StableError("TRAJECTORY_HASH_MISMATCH", "trajectory hash chain verification failed", "/trajectory", details={"line": line_number, "sequence": sequence})
                previous = event_hash
                expected_sequence += 1
                events.append(event)
        return events

    def replay(
        self,
        trajectory_id: str,
        *,
        from_sequence: int = 0,
        verify: bool = True,
        checkpoint_id: str | None = None,
        expected_rule_versions: dict[str, Any] | None = None,
        expected_final_state: Any = None,
    ) -> dict[str, Any]:
        """Return ordered events, intermediate results and optional version checks.

        Recomputation uses the recorded command payload and compares its full
        result to the stored result; it does not call external services.  A
        checkpoint selects the exact suffix and supplies the initial state.
        Missing sequence gaps and hash/result mismatches are fatal.  Unsupported
        event schema versions and mismatched expected rule versions are rejected.
        """
        from_sequence = integer(from_sequence, name="from_sequence", path="/payload/from_sequence", minimum=0)
        checkpoint = None
        initial_state = None
        if checkpoint_id is not None:
            checkpoint = self.restore_checkpoint(checkpoint_id)
            if checkpoint["trajectory_id"] != trajectory_id:
                raise StableError("CHECKPOINT_CORRUPT", "checkpoint belongs to another trajectory", "/checkpoint/trajectory_id")
            if from_sequence not in (0, checkpoint["sequence"]):
                raise StableError("REPLAY_MISMATCH", "from_sequence differs from checkpoint position", "/payload/from_sequence")
            from_sequence = checkpoint["sequence"]
            initial_state = clone(checkpoint["state"])
        events = list(self._events(trajectory_id))
        if from_sequence < 0 or (from_sequence > 0 and (not events or from_sequence > events[-1]["sequence"])):
            raise StableError("TRAJECTORY_CORRUPT", "replay position is beyond the trajectory", "/payload/from_sequence", details={"from_sequence": from_sequence, "last_sequence": events[-1]["sequence"] if events else 0})
        expected_rule_versions = require_object(expected_rule_versions, "/payload/expected_rule_versions") if expected_rule_versions is not None else None
        selected = [event for event in events if event["sequence"] > from_sequence]
        replayed: list[dict[str, Any]] = []
        intermediate_states: list[dict[str, Any]] = []
        final_state = initial_state
        for event in selected:
            extensions = event.get("extensions") or {}
            event_schema = extensions.get("event_schema_version")
            if event_schema is not None and event_schema != EVENT_SCHEMA_VERSION:
                raise StableError("SCHEMA_VERSION_UNSUPPORTED", "trajectory event schema version is not supported", "/trajectory/extensions/event_schema_version", details={"expected": EVENT_SCHEMA_VERSION, "actual": event_schema, "sequence": event["sequence"]})
            if expected_rule_versions is not None:
                actual_versions = event.get("rule_versions") or {}
                for key, expected in expected_rule_versions.items():
                    if actual_versions.get(key) != expected:
                        raise StableError("KNOWLEDGE_VERSION_INCOMPATIBLE", "event rule version differs from the required replay version", "/trajectory/rule_versions", details={"sequence": event["sequence"], "rule": key, "expected": expected, "actual": actual_versions.get(key)})
            matches = None
            if verify:
                recomputed = execute_operation(event["operation"], event["payload"], record=False)
                matches = canonical_json(recomputed) == canonical_json(event["result"])
                if not matches:
                    raise StableError("REPLAY_MISMATCH", "recomputed result differs from recorded event", "/trajectory", details={"sequence": event["sequence"]})
            result = clone(event["result"])
            if isinstance(result.get("result"), dict):
                final_state = clone(result["result"])
            else:
                final_state = result
            intermediate_states.append({"sequence": event["sequence"], "state": clone(final_state), "result_hash": content_hash(event["result"])})
            replayed.append({
                "sequence": event["sequence"], "operation": event["operation"],
                "event_hash": event["event_hash"], "recomputed": matches,
                "result": result,
                "frame": clone(event.get("frame")),
                "rule_versions": clone(event.get("rule_versions")),
                "event_schema_version": event_schema or "legacy_unversioned",
            })
        if expected_final_state is not None and content_hash(final_state) != content_hash(expected_final_state):
            raise StableError("REPLAY_MISMATCH", "replayed final state differs from expected state", "/trajectory/final_state")
        return {
            "trajectory_id": trajectory_id, "events": replayed, "count": len(replayed),
            "verified": verify, "status": "replayed",
            "from_sequence": from_sequence,
            "checkpoint": clone(checkpoint),
            "initial_state": initial_state,
            "intermediate_states": intermediate_states,
            "final_state": clone(final_state),
            "final_sequence": events[-1]["sequence"] if events else 0,
            "event_schema_version": EVENT_SCHEMA_VERSION,
        }

    def restore_checkpoint(self, checkpoint_id: str) -> dict[str, Any]:
        """Read one checkpoint and its exact replay sequence."""
        checkpoints = self._read_checkpoints()
        if checkpoint_id not in checkpoints:
            raise StableError("CHECKPOINT_NOT_FOUND", "checkpoint does not exist", "/payload/checkpoint_id")
        checkpoint = checkpoints[checkpoint_id]
        extensions = checkpoint.get("extensions") or {}
        checkpoint_schema = extensions.get("checkpoint_schema_version")
        if checkpoint_schema is not None and checkpoint_schema != "spacetime.checkpoint.v1":
            raise StableError("SCHEMA_VERSION_UNSUPPORTED", "checkpoint schema version is not supported", "/checkpoint/extensions/checkpoint_schema_version", details={"expected": "spacetime.checkpoint.v1", "actual": checkpoint_schema})
        if content_hash(checkpoint["state"]) != checkpoint["state_hash"]:
            raise StableError("CHECKPOINT_CORRUPT", "checkpoint state hash mismatch", "/checkpoint")
        return checkpoint

    # ------------------------------------------------------------------
    # Bounded multi-step sessions.  A plan is an explicit ordered list of
    # already-defined operations; no implicit collision or high-dimensional
    # formula is inferred between steps.
    # ------------------------------------------------------------------

    def _read_sessions(self) -> dict[str, Any]:
        """Read persisted session snapshots."""
        if not self.session_path.exists():
            return {}
        return require_object(json.loads(self.session_path.read_text(encoding="utf-8")), "/sessions")

    def _save_sessions(self, sessions: dict[str, Any]) -> None:
        """Atomically persist all session snapshots."""
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / ".spacetime_sessions.tmp"
        temporary.write_text(canonical_json(sessions), encoding="utf-8")
        os.replace(temporary, self.session_path)

    @staticmethod
    def _session_command(session: dict[str, Any]) -> list[str]:
        """List controls legal for the current durable session status."""
        status = session["status"]
        commands = ["session.view"]
        if status in {"ready", "paused"}:
            commands.extend(["session.resume", "session.step", "session.cancel", "session.checkpoint"])
        elif status == "running":
            commands.extend(["session.pause", "session.cancel", "session.checkpoint"])
        elif status == "completed":
            commands.append("session.replay")
        return commands

    def _session_view(self, session: dict[str, Any], *, duplicate: bool = False, applied: bool = False) -> dict[str, Any]:
        """Return a serializable projection without exposing internal maps."""
        view = clone(session)
        total = len(session["steps"])
        view.update({
            "remaining_steps": max(0, total - session["cursor"]),
            "next_step": clone(session["steps"][session["cursor"]]) if session["cursor"] < total else None,
            "completed_steps": [step["step_id"] for step in session["steps"][:session["cursor"]]],
            "executed_step_count": session["executed_steps"],
            "available_commands": self._session_command(session),
            "duplicate": duplicate,
            "applied": applied,
            "general_collision_status": "SPEC_REQUIRED",
        })
        return view

    def create_session(
        self,
        session_id: str,
        steps: list[dict[str, Any]],
        *,
        trajectory_id: str | None = None,
        max_steps: int | None = None,
        step_budget: int | None = None,
        rule_versions: dict[str, Any] | None = None,
        overwrite: bool = False,
    ) -> dict[str, Any]:
        """Create a deterministic ordered operation plan and total step cap.

        ``max_steps``/``step_budget`` bound executions across all resumes.  A
        per-call ``steps`` argument to :meth:`resume_session` only bounds that
        invocation and pauses afterwards; it does not reset the total budget.
        """
        require_string(session_id, "/payload/session_id", allow_empty=False)
        raw_steps = require_array(steps, "/payload/steps")
        normalized: list[dict[str, Any]] = []
        for index, raw in enumerate(raw_steps):
            step = require_object(raw, f"/payload/steps/{index}")
            operation = require_string(step.get("operation"), f"/payload/steps/{index}/operation", allow_empty=False)
            payload = require_object(step.get("payload", {}), f"/payload/steps/{index}/payload")
            normalized.append({
                "step_index": index,
                "step_id": str(step.get("step_id") or f"frame-{index + 1}"),
                "operation": operation,
                "payload": clone(payload),
                "frame": clone(step.get("frame")) if isinstance(step.get("frame"), dict) else None,
                "rule_versions": clone(step.get("rule_versions")) if isinstance(step.get("rule_versions"), dict) else {},
            })
        if max_steps is not None and step_budget is not None:
            raise StableError("CONFIG_ALIAS_CONFLICT", "specify only max_steps or step_budget", "/payload/max_steps")
        requested_budget = step_budget if max_steps is None else max_steps
        budget = len(normalized) if requested_budget is None else integer(
            requested_budget, name="max_steps", path="/payload/max_steps", minimum=0,
        )
        if rule_versions is not None:
            rule_versions = require_object(rule_versions, "/payload/rule_versions")
        else:
            rule_versions = {"spacetime": "defined_1d_operations_v1", "plan": "ordered_explicit_steps_v1"}
        sessions = self._read_sessions()
        trajectory_id = trajectory_id or f"trajectory-{session_id}"
        initial = {
            "schema_version": self.SESSION_VERSION,
            "session_id": session_id,
            "trajectory_id": trajectory_id,
            "base_trajectory_id": trajectory_id,
            "parent_checkpoint_id": None,
            "restore_count": 0,
            "steps": normalized,
            "cursor": 0,
            "executed_steps": 0,
            "max_steps": budget,
            "status": "ready",
            "stopped_reason": "created",
            "pause_reason": None,
            "cancel_reason": None,
            "last_sequence": 0,
            "last_result": None,
            "rule_versions": clone(rule_versions),
            "control_events": [],
        }
        existing = sessions.get(session_id)
        if existing is not None and not overwrite:
            comparable = {key: value for key, value in initial.items() if key != "control_events"}
            existing_comparable = {key: value for key, value in existing.items() if key != "control_events"}
            if comparable == existing_comparable:
                return self._session_view(existing, duplicate=True, applied=False)
            raise StableError("IDEMPOTENCY_CONFLICT", "session_id already exists with a different plan", "/payload/session_id")
        initial["control_events"].append({
            "event_seq": 1, "action": "create", "from_status": None,
            "to_status": "ready", "cursor": 0, "reason": "plan_created",
        })
        sessions[session_id] = initial
        self._save_sessions(sessions)
        return self._session_view(initial, applied=True)

    def get_session(self, session_id: str) -> dict[str, Any]:
        """Read one session projection."""
        session = self._read_sessions().get(session_id)
        if session is None:
            raise StableError("CHECKPOINT_NOT_FOUND", "spacetime session does not exist", "/payload/session_id")
        return self._session_view(session)

    def _record_control(self, session: dict[str, Any], action: str, source: str, reason: str) -> None:
        """Append one deterministic pause/resume/cancel/checkpoint fact."""
        events = session.setdefault("control_events", [])
        events.append({
            "event_seq": len(events) + 1,
            "action": action,
            "from_status": source,
            "to_status": session["status"],
            "cursor": session["cursor"],
            "executed_steps": session["executed_steps"],
            "reason": reason,
        })

    def pause_session(self, session_id: str, reason: str = "user_pause") -> dict[str, Any]:
        """Pause a ready/paused session between deterministic frames."""
        sessions = self._read_sessions()
        session = sessions.get(session_id)
        if session is None:
            raise StableError("CHECKPOINT_NOT_FOUND", "spacetime session does not exist", "/payload/session_id")
        if session["status"] == "paused":
            return self._session_view(session, duplicate=True, applied=False)
        if session["status"] not in {"ready", "running"}:
            raise StableError("TASK_STATE_TRANSITION_INVALID", "only a ready/running session can pause", "/session/status", details={"status": session["status"]})
        source = session["status"]
        session["status"] = "paused"
        session["pause_reason"] = require_string(reason, "/payload/reason", allow_empty=False)
        session["stopped_reason"] = "paused"
        self._record_control(session, "pause", source, session["pause_reason"])
        self._save_sessions(sessions)
        return self._session_view(session, applied=True)

    def cancel_session(self, session_id: str, reason: str = "user_cancel") -> dict[str, Any]:
        """Cancel a nonterminal session; cancellation is idempotent."""
        sessions = self._read_sessions()
        session = sessions.get(session_id)
        if session is None:
            raise StableError("CHECKPOINT_NOT_FOUND", "spacetime session does not exist", "/payload/session_id")
        if session["status"] == "cancelled":
            return self._session_view(session, duplicate=True, applied=False)
        if session["status"] in {"completed", "budget_exhausted"}:
            raise StableError("TASK_STATE_TRANSITION_INVALID", "completed/budget-exhausted session cannot be cancelled", "/session/status", details={"status": session["status"]})
        source = session["status"]
        session["status"] = "cancelled"
        session["cancel_reason"] = require_string(reason, "/payload/reason", allow_empty=False)
        session["stopped_reason"] = "cancelled"
        self._record_control(session, "cancel", source, session["cancel_reason"])
        self._save_sessions(sessions)
        return self._session_view(session, applied=True)

    def _advance_session(
        self,
        session_id: str,
        *,
        count: int | None,
        invocation: str,
        pause_after: bool,
    ) -> dict[str, Any]:
        """Execute at most ``count`` frames while preserving the total budget."""
        sessions = self._read_sessions()
        session = sessions.get(session_id)
        if session is None:
            raise StableError("CHECKPOINT_NOT_FOUND", "spacetime session does not exist", "/payload/session_id")
        if session["status"] in {"completed", "cancelled", "budget_exhausted"}:
            return self._session_view(session, duplicate=True, applied=False)
        if session["status"] not in {"ready", "paused"}:
            raise StableError("TASK_STATE_TRANSITION_INVALID", "session cannot be resumed from its current state", "/session/status", details={"status": session["status"]})
        if count is not None:
            count = integer(count, name="steps", path="/payload/steps", minimum=1)
        source = session["status"]
        session["status"] = "running"
        session["pause_reason"] = None
        self._record_control(session, invocation, source, "resume_requested")
        executed_now = 0
        while session["cursor"] < len(session["steps"]):
            if session["executed_steps"] >= session["max_steps"]:
                session["status"] = "budget_exhausted"
                session["stopped_reason"] = "step_budget_exhausted"
                self._record_control(session, "budget_exhausted", "running", f"max_steps={session['max_steps']}")
                self._save_sessions(sessions)
                return self._session_view(session, applied=executed_now > 0)
            if count is not None and executed_now >= count:
                break
            index = session["cursor"]
            step = session["steps"][index]
            payload = step["payload"]
            result = execute_operation(step["operation"], payload, record=False)
            rule_versions = {**session.get("rule_versions", {}), **step.get("rule_versions", {})}
            rule_versions.setdefault("operation_formula", result.get("formula_status"))
            frame = {
                "frame_index": index,
                "step_index": index,
                "step_id": step["step_id"],
                "operation": step["operation"],
                "a": clone(payload.get("a")),
                "b": clone(payload.get("b")),
                "direction": clone(payload.get("direction")),
                "layer_id": clone(payload.get("layer_id")),
                "input_sha256": content_hash(payload),
                **(step.get("frame") or {}),
            }
            event_ref = self.record(
                session["trajectory_id"], step["operation"], payload, result,
                frame=frame, rule_versions=rule_versions,
            )
            session["cursor"] = index + 1
            session["executed_steps"] += 1
            session["last_sequence"] = event_ref["sequence"]
            session["last_result"] = clone(result)
            executed_now += 1
            # Persist each frame so a caller-owned checkpoint can resume even
            # if the process stops between operations.
            self._save_sessions(sessions)
        if session["cursor"] >= len(session["steps"]):
            session["status"] = "completed"
            session["stopped_reason"] = "plan_complete"
        elif count is not None and executed_now >= count:
            session["status"] = "paused"
            session["stopped_reason"] = "invocation_step_limit"
            session["pause_reason"] = "batch_complete"
        elif pause_after:
            session["status"] = "paused"
            session["stopped_reason"] = "paused_after_batch"
            session["pause_reason"] = "pause_after"
        else:
            session["status"] = "paused"
            session["stopped_reason"] = "paused"
            session["pause_reason"] = "batch_boundary"
        self._record_control(session, "pause" if session["status"] == "paused" else "complete", "running", session["stopped_reason"])
        self._save_sessions(sessions)
        return self._session_view(session, applied=executed_now > 0)

    def resume_session(self, session_id: str, *, steps: int | None = None, max_steps: int | None = None, pause_after: bool = False) -> dict[str, Any]:
        """Resume from the durable cursor, optionally for a bounded batch."""
        if steps is not None and max_steps is not None:
            raise StableError("CONFIG_ALIAS_CONFLICT", "specify only steps or max_steps for this invocation", "/payload/steps")
        count = steps if steps is not None else max_steps
        return self._advance_session(session_id, count=count, invocation="resume", pause_after=pause_after)

    def step_session(self, session_id: str) -> dict[str, Any]:
        """Execute exactly one next frame and pause unless the plan ends."""
        return self._advance_session(session_id, count=1, invocation="step", pause_after=True)

    def save_session_checkpoint(self, session_id: str, checkpoint_id: str) -> dict[str, Any]:
        """Save the complete session cursor and result as a normal checkpoint."""
        session = self._read_sessions().get(session_id)
        if session is None:
            raise StableError("CHECKPOINT_NOT_FOUND", "spacetime session does not exist", "/payload/session_id")
        state = {"session": clone(session), "cursor": session["cursor"], "executed_steps": session["executed_steps"]}
        checkpoint = self.save_checkpoint(
            checkpoint_id, session["trajectory_id"], session["last_sequence"], state,
        )
        sessions = self._read_sessions()
        current = sessions[session_id]
        current["last_checkpoint_id"] = checkpoint_id
        self._record_control(current, "checkpoint", current["status"], checkpoint_id)
        self._save_sessions(sessions)
        return checkpoint

    def restore_session_checkpoint(self, checkpoint_id: str, *, new_trajectory_id: str | None = None) -> dict[str, Any]:
        """Restore a session cursor and continue on a fresh trajectory branch.

        The old hash-linked events are never truncated or rewritten.  Resuming
        after a rewind therefore starts a new branch whose parent checkpoint
        and base sequence remain explicit.
        """
        checkpoint = self.restore_checkpoint(checkpoint_id)
        state = checkpoint["state"]
        session = require_object(state.get("session"), "/checkpoint/state/session")
        session_id = session["session_id"]
        sessions = self._read_sessions()
        restore_count = integer(sessions.get(session_id, session).get("restore_count", 0), minimum=0) + 1
        restored = clone(session)
        restored["restore_count"] = restore_count
        restored["parent_checkpoint_id"] = checkpoint_id
        restored["base_sequence"] = checkpoint["sequence"]
        restored["trajectory_id"] = new_trajectory_id or f"{session['base_trajectory_id']}:checkpoint:{checkpoint_id}:{restore_count}"
        restored["status"] = "paused"
        restored["stopped_reason"] = "checkpoint_restored"
        restored["pause_reason"] = "checkpoint_restored"
        restored["last_result"] = clone(state.get("session", {}).get("last_result"))
        self._record_control(restored, "restore", restored["status"], checkpoint_id)
        sessions[session_id] = restored
        self._save_sessions(sessions)
        return {"checkpoint": checkpoint, "session": self._session_view(restored, applied=True), "applied": True}


def collision_trajectory_view(payload: dict[str, Any]) -> dict[str, Any]:
    """Project persisted collision steps into the SUP-80-07 read-only view.

    The view never recomputes or upgrades statuses.  ``seek`` replays only the
    committed prefix up to the requested sequence using the nearest checkpoint
    reference at or before it.
    """
    payload = require_object(payload, "/payload")
    projection = payload.get("projection", "default")
    if projection != "default":
        raise StableError("SPEC_REQUIRED", "only the default read-only projection is defined", "/payload/projection")
    trajectory_id = require_string(payload.get("trajectory_id"), "/payload/trajectory_id", allow_empty=False)
    raw_steps = require_array(payload.get("steps"), "/payload/steps")
    axis_names = payload.get("axis_names")
    if axis_names is not None:
        axis_names = [require_string(name, "/payload/axis_names", allow_empty=False) for name in require_array(axis_names, "/payload/axis_names")]
    statuses = {"done", "paused", "blocked", "failed"}
    steps: list[dict[str, Any]] = []
    for index, raw_step in enumerate(raw_steps):
        path = f"/payload/steps/{index}"
        step = require_object(raw_step, path)
        seq = integer(step.get("seq"), name="seq", path=f"{path}/seq", minimum=1)
        if seq != index + 1:
            raise StableError(
                "TRAJECTORY_CORRUPT", "view step seq must be continuous from 1",
                f"{path}/seq", details={"expected": index + 1, "actual": seq},
            )
        status = step.get("status", "done")
        if status not in statuses:
            raise StableError(
                "TRAJECTORY_CORRUPT", "view status must be done, paused, blocked or failed",
                f"{path}/status", details={"status": status},
            )
        coordinate = step.get("coordinate")
        if coordinate is not None:
            coordinate = require_array(coordinate, f"{path}/coordinate")
            if axis_names is None:
                raise StableError(
                    "SPEC_REQUIRED", "view coordinates require axis_names from the 70-07 profile",
                    f"{path}/coordinate",
                )
            if len(coordinate) != len(axis_names):
                raise StableError(
                    "TRAJECTORY_CORRUPT", "coordinate rank differs from axis_names",
                    f"{path}/coordinate", details={"coordinate_rank": len(coordinate), "axis_rank": len(axis_names)},
                )
        checkpoint_ref = step.get("checkpoint_ref")
        if checkpoint_ref is not None:
            checkpoint_ref = require_string(checkpoint_ref, f"{path}/checkpoint_ref", allow_empty=False)
        steps.append({
            "seq": seq,
            "phase": clone(step.get("phase")),
            "layer_index": clone(step.get("layer_index")),
            "a_ref": clone(step.get("a_ref")),
            "b_ref": clone(step.get("b_ref")),
            "direction": clone(step.get("direction")),
            "coordinate": clone(coordinate),
            "axis_names": clone(axis_names),
            "hits": clone(step.get("hits", [])),
            "conflicts": clone(step.get("conflicts", [])),
            "operations": clone(step.get("operations", [])),
            "checkpoint_ref": checkpoint_ref,
            "status": status,
        })
    computed_hash = content_hash({"trajectory_id": trajectory_id, "steps": steps, "axis_names": axis_names})
    declared_hash = payload.get("source_hash")
    if declared_hash is not None:
        declared_hash = require_string(declared_hash, "/payload/source_hash", allow_empty=False)
        if declared_hash != computed_hash:
            raise StableError(
                "TRAJECTORY_HASH_MISMATCH", "declared source_hash differs from the view steps",
                "/payload/source_hash", details={"declared": declared_hash, "computed": computed_hash},
            )
    chunk_size = integer(payload.get("chunk_size", 1000), name="chunk_size", path="/payload/chunk_size", minimum=1)
    chunks: list[dict[str, Any]] = []
    for start in range(0, len(steps), chunk_size):
        block = steps[start:start + chunk_size]
        chunks.append({
            "index": start // chunk_size,
            "start_seq": block[0]["seq"],
            "end_seq": block[-1]["seq"],
            "count": len(block),
            "digest": content_hash(block),
        })
    chunked = len(steps) > chunk_size
    status_counts = {status: 0 for status in ("done", "paused", "blocked", "failed")}
    hit_count = 0
    conflict_count = 0
    for step in steps:
        status_counts[step["status"]] += 1
        hit_count += len(step["hits"])
        conflict_count += len(step["conflicts"])
    summary = {
        "step_count": len(steps),
        "last_seq": steps[-1]["seq"] if steps else 0,
        "status_counts": status_counts,
        "hit_count": hit_count,
        "conflict_count": conflict_count,
        "chunk_count": len(chunks),
        "chunked": chunked,
    }
    seek_result = None
    seek_sequence = payload.get("seek")
    if seek_sequence is not None:
        seek_sequence = integer(seek_sequence, name="seek", path="/payload/seek", minimum=1)
        if seek_sequence > len(steps):
            raise StableError("TARGET_NOT_FOUND", "seek is beyond the trajectory", "/payload/seek")
        seek_step = steps[seek_sequence - 1]
        checkpoint_ref = None
        for candidate in steps[:seek_sequence]:
            if candidate["checkpoint_ref"] is not None:
                checkpoint_ref = candidate["checkpoint_ref"]
        requested_checkpoint = payload.get("seek_checkpoint_ref")
        if requested_checkpoint is not None:
            known = {step["checkpoint_ref"] for step in steps if step["checkpoint_ref"] is not None}
            if requested_checkpoint not in known:
                raise StableError("CHECKPOINT_NOT_FOUND", "seek checkpoint does not exist in this view", "/payload/seek_checkpoint_ref")
            checkpoint_ref = requested_checkpoint
        seek_result = {
            "seq": seek_sequence,
            "step": clone(seek_step),
            "steps_returned": seek_sequence,
            "replayed_from_checkpoint": checkpoint_ref is not None,
            "checkpoint_ref": checkpoint_ref,
        }
    controls = {
        "play": True,
        "pause": True,
        "step": True,
        "seek": {"min": 1, "max": len(steps), "unit": "seq"},
        "load_chunk": chunked,
    }
    result = {
        "view_version": "1.0.0",
        "trajectory_id": trajectory_id,
        "source_hash": computed_hash,
        "steps": [] if chunked else steps,
        "index": {"by_seq": {str(step["seq"]): index for index, step in enumerate(steps)}},
        "summary": summary,
        "chunks": chunks,
        "controls": controls,
        "seek": seek_result,
        "status": "projected",
        "read_only": True,
        "recomputed": False,
        "projection": "default",
        "formula_status": "defined_collision_trajectory_view_sup_v1",
    }
    return result


def execute_operation(operation: str, payload: dict[str, Any], *, record: bool = True) -> dict[str, Any]:
    """Dispatch a named pure spacetime operation and optionally record it."""
    payload = require_object(payload, "/payload")
    if operation in {"guard", "spacetime.guard"}:
        result = guard(payload)
    elif operation in {"add", "subtract", "sub", "+", "-", "spacetime.add", "spacetime.sub"}:
        result = add_subtract(payload, "add" if operation in {"add", "+", "spacetime.add"} else "subtract")
    elif operation in {"move", "direction.transform", "spacetime.move"}:
        result = move(payload)
    elif operation in {"cross_dimension", "spacetime.cross_dimension"}:
        result = guard(payload, apply_mapping=True)
    elif operation in {"intersect", "spacetime.intersect"}:
        result = intersect(payload)
    elif operation in {"intersect_layers", "intersect.layers", "spacetime.intersect_layers"}:
        result = intersect_layers(payload)
    elif operation in {"trajectory_view", "collision.trajectory_view", "spacetime.trajectory_view"}:
        result = collision_trajectory_view(payload)
    elif operation in {"penetrate_steps", "penetrate.steps", "spacetime.penetrate_steps"}:
        result = penetrate_steps(payload)
    elif operation in {"penetrate", "spacetime.penetrate"}:
        result = penetrate(payload)
    elif operation in {"merge_intrusion", "merge.intrusion", "spacetime.merge_intrusion"}:
        result = merge_intrusion(payload)
    elif operation in {"merge", "spacetime.merge"}:
        result = merge(payload)
    elif operation in {"ab.prepare", "spacetime.ab_prepare", "spacetime.prepare_ab"}:
        result = prepare_ab(payload)
    elif operation in {"reasoning.flow", "spacetime.reasoning_flow", "spacetime.compose"}:
        result = reasoning_flow(payload)
    elif operation in {"six.validate", "six_validate"}:
        result = six_validate(payload)
    elif operation in {"six.add", "six_add", "spacetime.six_add"}:
        result = six_add_subtract(payload, "add")
    elif operation in {"six.subtract", "six_sub", "six_subtract", "spacetime.six_subtract"}:
        result = six_add_subtract(payload, "subtract")
    elif operation in {"six.multiply", "six_mul", "spacetime.six_multiply"}:
        result = six_scale(payload, "multiply")
    elif operation in {"six.divide", "six_div", "spacetime.six_divide"}:
        result = six_scale(payload, "divide")
    elif operation in {"multiply", "×", "*", "乘", "spacetime.multiply"}:
        result = six_scale(payload, "multiply")
    elif operation in {"divide", "÷", "/", "除", "spacetime.divide"}:
        result = six_scale(payload, "divide")
    elif operation in EXPAND_OPERATIONS | EXPAND_REPEAT_OPERATIONS:
        result = expand_shrink(payload, operation)
    elif operation in SHRINK_OPERATIONS | SHRINK_REPEAT_OPERATIONS:
        result = expand_shrink(payload, operation)
    elif operation in UNDEFINED_OPERATIONS:
        raise StableError("SPEC_REQUIRED", "operation formula is not defined", "/payload/op", details={"operation": operation, "spec": "00-06"})
    else:
        raise StableError("OPERATION_UNKNOWN", "unknown spacetime operation", "/operation")
    if record and payload.get("trajectory_id"):
        root = payload.get("state_root", payload.get("root"))
        if root is None:
            raise StableError("STATE_ROOT_REQUIRED", "trajectory recording requires state_root", "/payload/state_root")
        ref = TrajectoryStore(str(root)).record(str(payload["trajectory_id"]), operation, payload, result)
        result["trajectory_event"] = ref
    return result
