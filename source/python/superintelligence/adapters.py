"""Decoded multimodal mapping, deterministic references and view projections.

No media decoding, OCR, speech recognition or semantic model inference is
performed.  Inputs must already be JSON-decoded text/pixels/samples/frames.
"""
from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any

from .contracts import StableError, SCHEMA_VERSION, canonical_json, codepoint_offsets, content_hash, integer, parse_json
from .storage import RecordStore
from .util import clone, require_array, require_object, require_string

SIX_SLOTS = ("time_base", "time_coefficient", "time_range", "space_base", "space_coefficient", "space_range")
SIX_CHINESE = ("时间基数", "时间系数", "时间范围", "空间基数", "空间系数", "空间范围")
MISSING = object()
MODALITY_DEFAULTS = {
    "text": {"time": 1, "space": None},
    "image": {"time": None, "space": 2},
    "audio": {"time": 1, "space": None},
    "video": {"time": 1, "space": 2},
}


def _six_values(
    raw: Any,
    defaults: dict[str, Any] | None = None,
    path: str = "/payload",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read exactly the six operational slots; absent values stay ``None``.

    When ``details`` is supplied, the winning descriptor's declared unit,
    source and value type are retained separately instead of being discarded
    with the descriptor wrapper.
    """
    defaults = defaults or {}
    containers = []
    if isinstance(defaults, dict):
        containers.append(defaults)
    if isinstance(raw, dict):
        for key in ("elements", "six_elements", "slots"):
            nested = raw.get(key)
            if isinstance(nested, list):
                if len(nested) != 6:
                    raise StableError("SIX_ELEMENT_COUNT_INVALID", "six_elements list must contain exactly six values", f"{path}/{key}")
                containers.append(dict(zip(SIX_SLOTS, nested)))
            elif nested is not None:
                containers.append(require_object(nested, f"{path}/{key}"))
        containers.append(raw)
    values: dict[str, Any] = {}
    if details is not None:
        details.setdefault("units", {})
        details.setdefault("sources", {})
        details.setdefault("value_types", {})
    for name, chinese in zip(SIX_SLOTS, SIX_CHINESE):
        value: Any = None
        for container in containers:
            if name in container:
                value = container[name]
            elif chinese in container:
                value = container[chinese]
        descriptor = value if isinstance(value, dict) else None
        if isinstance(value, dict) and "value" in value:
            value = value["value"]
        if details is not None and descriptor is not None:
            if descriptor.get("unit") is not None:
                details["units"][name] = clone(descriptor["unit"])
            if descriptor.get("source") is not None:
                details["sources"][name] = clone(descriptor["source"])
            declared_type = descriptor.get("value_type", descriptor.get("type"))
            if declared_type is not None:
                details["value_types"][name] = clone(declared_type)
        values[name] = clone(value)
    if isinstance(raw, dict):
        known = set(SIX_SLOTS) | set(SIX_CHINESE) | {"elements", "six_elements", "slots"}
        containers_to_check = [raw]
        for key in ("elements", "six_elements", "slots"):
            if isinstance(raw.get(key), dict):
                containers_to_check.append(raw[key])
        internal_controls = {
            "_source_item_offset", "_source_text_offset", "_source_row_offset",
            "_text_base", "_chunk_id", "_spans_are_absolute",
        }
        for container in containers_to_check:
            allowed = known if container is raw else set(SIX_SLOTS) | set(SIX_CHINESE)
            for key in container:
                if container is raw and key in internal_controls:
                    continue
                if key not in allowed and (key.endswith("_base") or key.endswith("_coefficient") or key.endswith("_range")):
                    raise StableError(
                        "SIX_ELEMENT_COUNT_INVALID",
                        "unknown operational element would exceed the fixed six slots",
                        f"{path}/{key}",
                    )
    return values


def _unit(ref: str, raw: Any = None, defaults: dict[str, Any] | None = None, path: str = "/payload") -> dict[str, Any]:
    """Create a unit with exactly six operational values and explicit missing slots."""
    details: dict[str, Any] = {}
    elements = _six_values(raw, defaults, path, details)
    missing = [name for name in SIX_SLOTS if elements[name] is None]
    unit = {
        "unit_ref": str(ref),
        **elements,
        "elements": clone(elements),
        "six_elements": [clone(elements[name]) for name in SIX_SLOTS],
        "element_count": 6,
        "fixed_elements": list(SIX_SLOTS),
        "status": "complete" if not missing else "partial",
        "missing_slots": missing,
    }
    if any(details.values()):
        unit["slot_metadata"] = {key: clone(value) for key, value in details.items() if value}
    return unit


def _dimension_meta(payload: dict[str, Any], side: str, modality: str) -> dict[str, Any]:
    """Read independent time/space metadata without inferring rank from arrays."""
    raw = payload.get(side, MISSING)
    explicit = raw is not MISSING or f"{side}_dimension" in payload or f"{side}_shape" in payload
    if raw is MISSING or raw is None:
        raw = {}
    component = require_object(raw, f"/payload/{side}")
    if f"{side}_dimension" in payload:
        dimension_value = payload[f"{side}_dimension"]
    elif "dimension" in component:
        dimension_value = component["dimension"]
    elif isinstance(payload.get("dimensions"), dict) and side in payload["dimensions"]:
        declared = payload["dimensions"][side]
        dimension_value = declared.get("dimension") if isinstance(declared, dict) else declared
    elif explicit:
        dimension_value = None
    else:
        dimension_value = MODALITY_DEFAULTS[modality][side]
    if dimension_value is None:
        dimension = None
        dimension_status = "missing" if explicit else "not_applicable"
    else:
        if dimension_value == 0:
            raise StableError("DIMENSION_MISSING", "dimension=0 does not declare a data dimension; use null for unknown", f"/payload/{side}/dimension")
        dimension = integer(dimension_value, name="dimension", path=f"/payload/{side}/dimension", minimum=1)
        dimension_status = "declared" if explicit else "adapter_coordinate_default"
    if dimension is not None and dimension > 3:
        dimension_status += "_high_dimension_organization_only"
    shape_value = payload.get(f"{side}_shape", component.get("shape", MISSING))
    shape_explicit = shape_value is not MISSING
    if shape_value is MISSING or shape_value is None:
        shape = None
    else:
        shape = require_array(shape_value, f"/payload/{side}/shape")
        normalized_shape: list[int | None] = []
        for axis, extent in enumerate(shape):
            if extent is None:
                normalized_shape.append(None)
            else:
                normalized_shape.append(integer(extent, name="shape extent", path=f"/payload/{side}/shape/{axis}", minimum=0))
        shape = normalized_shape
        if dimension is None:
            raise StableError(
                "DIMENSION_MISSING",
                "an explicit shape requires an explicit positive dimension; rank cannot be inferred from the array",
                f"/payload/{side}/dimension",
                details={"side": side, "shape_rank": len(shape)},
            )
        if len(shape) != dimension:
            raise StableError(
                "SHAPE_INCOMPATIBLE",
                "shape rank must equal the explicit time/space dimension",
                f"/payload/{side}/shape",
                details={"side": side, "dimension": dimension, "shape_rank": len(shape)},
            )

    def read_axes(field: str) -> list[str] | None:
        """Validate named axes without using array nesting to infer dimension."""
        value = component.get(field, payload.get(f"{side}_{field}", MISSING))
        if value is MISSING and isinstance(payload.get("axes"), dict):
            value = payload["axes"].get(side, MISSING)
        if value is MISSING or value is None:
            return None
        axes = require_array(value, f"/payload/{side}/{field}")
        normalized: list[str] = []
        for index, name in enumerate(axes):
            normalized.append(require_string(name, f"/payload/{side}/{field}/{index}", allow_empty=False))
        if dimension is None:
            raise StableError("DIMENSION_MISSING", f"{field} requires an explicit {side}.dimension", f"/payload/{side}/dimension")
        if len(normalized) != dimension:
            raise StableError(
                "SHAPE_INCOMPATIBLE",
                f"{field} rank must equal the explicit {side} dimension",
                f"/payload/{side}/{field}",
                details={"side": side, "dimension": dimension, "axes_rank": len(normalized), "reason": "axes_rank"},
            )
        if len(set(normalized)) != len(normalized):
            raise StableError("INPUT_INVALID", "axis names must be unique within one component", f"/payload/{side}/{field}", details={"reason": "duplicate_axis"})
        return normalized

    axes = read_axes("axes")
    coordinate_axes = read_axes("coordinate_axes")
    raw_shape_axes = component.get("shape_axes")
    if raw_shape_axes is not None:
        raw_shape_axes = require_array(raw_shape_axes, f"/payload/{side}/shape_axes")
        if dimension is None or len(raw_shape_axes) != dimension:
            raise StableError("SHAPE_INCOMPATIBLE", "shape_axes rank must equal the explicit dimension", f"/payload/{side}/shape_axes")
        raw_shape_axes = [require_string(name, f"/payload/{side}/shape_axes/{i}", allow_empty=False) for i, name in enumerate(raw_shape_axes)]
    coordinate_order = coordinate_axes or axes
    return {
        "raw": component,
        "dimension": dimension,
        "dimension_status": dimension_status,
        "shape": shape,
        "shape_explicit": shape_explicit,
        "axes": axes,
        "coordinate_axes": coordinate_axes,
        "shape_axes": raw_shape_axes,
        "coordinate_order": coordinate_order,
        "side": side,
    }


def _axis_family(name: str) -> str:
    """Treat row/y and column/x aliases as the same geometric axis."""
    return {"row": "y", "y": "y", "column": "x", "col": "x", "x": "x"}.get(name, name)


def _coordinate(value: Any, path: str, *, minimum: int = 0) -> int | None:
    """Read an optional coordinate; absence remains null rather than zero."""
    if value is MISSING or value is None:
        return None
    return integer(value, name="coordinate", path=path, minimum=minimum)


def _normalize_axis(values: list[Any], dimension: int | None, path: str) -> list[Any]:
    """Pad known object axes with nulls only when a dimension was declared."""
    if dimension is None:
        return values
    if len(values) > dimension:
        raise StableError(
            "COORDINATE_DIMENSION_MISMATCH",
            "coordinate supplies more axes than the declared dimension",
            path,
            details={"dimension": dimension, "coordinate_rank": len(values)},
        )
    return values + [None] * (dimension - len(values))


def _check_bounds(
    values: list[Any],
    meta: dict[str, Any],
    path: str,
    *,
    minimum: int | None = 0,
    shape_axes: list[int] | None = None,
) -> None:
    """Check known coordinates against known extents using an explicit axis order."""
    shape = meta["shape"]
    if shape is None:
        return
    for axis, value in enumerate(values):
        shape_axis = shape_axes[axis] if shape_axes is not None and axis < len(shape_axes) else axis
        if value is None or shape_axis >= len(shape) or shape[shape_axis] is None:
            continue
        extent = shape[shape_axis]
        if (minimum is not None and value < minimum) or value >= extent:
            raise StableError(
                "COORDINATE_OUT_OF_BOUNDS",
                "coordinate exceeds the declared shape extent",
                f"{path}/{axis}",
                details={"side": meta["side"], "axis": axis, "shape_axis": shape_axis, "coordinate": value, "extent": extent},
            )


def _source_info(
    payload: dict[str, Any],
    input_path: str,
    *,
    input_index: int,
    span: Any = MISSING,
    frame_index: int | None = None,
    frame_number: int | None = None,
) -> dict[str, Any]:
    """Build a deterministic pointer back to the already-decoded input."""
    source_ref = payload.get("source_ref", payload.get("original_ref", payload.get("input_ref")))
    record_id = payload.get("record_id", payload.get("original_record_id"))
    record_version = payload.get("record_version", payload.get("version"))
    source: dict[str, Any] = {
        "source_ref": clone(source_ref) if source_ref is not None else input_path,
        "source_ref_type": "original_reference" if source_ref is not None else "input_json_pointer",
        "record_id": clone(record_id),
        "record_version": clone(record_version),
        "input_path": input_path,
        "input_index": input_index,
        "input_span": None,
        "span_status": "missing",
    }
    if span is not MISSING:
        source["input_span"] = clone(span)
        source["span_status"] = "provided_or_verified_input_index"
    if frame_index is not None:
        source["frame_ref"] = {
            "frame_index": frame_index,
            "frame_number": frame_number,
            "input_path": f"/payload/frames/{frame_index}",
        }
    return source


def _sample_rate(payload: dict[str, Any]) -> int | float | None:
    """Validate an optional finite positive sample rate without calculating time."""
    value = payload.get("sample_rate")
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise StableError("SAMPLE_RATE_INVALID", "sample_rate must be a finite positive number or null", "/payload/sample_rate")
    return value


def _optional_extent(value: Any, path: str) -> int | None:
    """Read width/height; absent and null both mean unknown, not zero."""
    if value is MISSING or value is None:
        return None
    return integer(value, name="extent", path=path, minimum=0)


def _positive_rate(value: Any, path: str, field: str) -> int | float | None:
    """Validate an optional decoded media rate without choosing a time unit."""
    if value is MISSING or value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise StableError("SAMPLE_RATE_INVALID" if field == "sample_rate" else "INPUT_INVALID", f"{field} must be a finite positive number or null", path, details={"field": field})
    return value


def _media_parameters(payload: dict[str, Any], modality: str) -> dict[str, Any]:
    """Retain only decoded media parameters, never the encoded media bytes.

    Spectrum bins are not copied into the parameter report.  A host may supply
    their already-decoded structure through ``spectrum``/``spectrogram``; this
    adapter records its declared shape and explicitly performs no FFT.
    """
    sample_rate = _positive_rate(payload.get("sample_rate"), "/payload/sample_rate", "sample_rate")
    frame_rate = _positive_rate(payload.get("frame_rate"), "/payload/frame_rate", "frame_rate")
    channels_value = payload.get("channels", payload.get("channel_count", MISSING))
    channels: Any = None
    channel_status = "not_applicable"
    if modality == "audio":
        channel_status = "missing"
        if channels_value is not MISSING and channels_value is not None:
            if isinstance(channels_value, list):
                require_array(channels_value, "/payload/channels")
                for index, channel in enumerate(channels_value):
                    if not isinstance(channel, (str, int, dict)) or isinstance(channel, bool):
                        raise StableError("INPUT_INVALID", "channel descriptor must be a string, integer or object", f"/payload/channels/{index}")
                channels = clone(channels_value)
                channel_status = "declared_list"
            else:
                channels = integer(channels_value, name="channel_count", path="/payload/channels", minimum=1)
                channel_status = "declared_count"
    spectrum_value = payload.get("spectrum", payload.get("spectrogram", MISSING))
    spectrum: dict[str, Any] | None = None
    if spectrum_value is not MISSING and spectrum_value is not None:
        if isinstance(spectrum_value, list):
            frames = require_array(spectrum_value, "/payload/spectrum")
            spectrum = {"format": "decoded_frames", "frame_count": len(frames), "bins_copied": False}
        else:
            raw = require_object(spectrum_value, "/payload/spectrum")
            frames = raw.get("frames", raw.get("bins"))
            frame_count = len(require_array(frames, "/payload/spectrum/frames")) if isinstance(frames, list) else None
            spectrum = {
                "format": clone(raw.get("format", "host_decoded")),
                "frame_count": frame_count,
                "axis_order": clone(raw.get("axes", raw.get("axis_order"))),
                "frequency_unit": clone(raw.get("frequency_unit")),
                "window_size": clone(raw.get("window_size")),
                "hop_size": clone(raw.get("hop_size")),
                "bins_copied": False,
            }
            if isinstance(raw.get("shape"), list):
                spectrum["shape"] = clone(raw["shape"])
        spectrum["spectrum_status"] = "host_decoded_parameters_only_no_fft"
    return {
        "encoding": clone(payload.get("encoding")),
        "encoding_status": "provided" if payload.get("encoding") is not None else "missing",
        "checksum": clone(payload.get("checksum", payload.get("content_hash"))),
        "checksum_status": "provided" if payload.get("checksum", payload.get("content_hash")) is not None else "missing",
        "sample_rate": sample_rate,
        "sample_rate_status": "provided" if sample_rate is not None else "missing",
        "frame_rate": frame_rate,
        "frame_rate_status": "provided" if frame_rate is not None else ("not_applicable" if modality != "video" else "missing"),
        "timestamp_unit": clone(payload.get("timestamp_unit")),
        "timestamp_unit_status": "provided" if payload.get("timestamp_unit") is not None else "unspecified_no_duration_inference",
        "channels": channels,
        "channel_status": channel_status,
        "spectrum": spectrum,
        "fft_performed": False,
        "decoder_performed": False,
        "physical_duration_status": "not_computed_without_versioned_time_unit_policy",
    }


def _ensure_finite_decoded(value: Any, path: str) -> None:
    """Reject NaN/infinity recursively before they enter JSON-facing output."""
    pending: list[tuple[Any, str]] = [(value, path)]
    while pending:
        current, current_path = pending.pop()
        if isinstance(current, float) and not math.isfinite(current):
            raise StableError("JSON_NON_FINITE", "decoded values must be finite JSON numbers", current_path)
        if isinstance(current, dict):
            pending.extend((child, f"{current_path}/{key}") for key, child in current.items())
        elif isinstance(current, list):
            pending.extend((child, f"{current_path}/{index}") for index, child in enumerate(current))


def _axis_values(raw: Any, path: str, default: list[Any] | None = None) -> list[Any]:
    """Normalize a scalar/list coordinate without inferring dimension from nesting."""
    if raw is MISSING:
        return list(default or [])
    if isinstance(raw, list):
        return list(raw)
    return [raw]


def _object_axes(
    obj: dict[str, Any],
    path: str,
    default: list[Any] | None = None,
    order: list[str] | None = None,
) -> list[Any]:
    """Read named x/y/z or explicit row/column/frequency axes.

    A coordinate array is already in the declared ``coordinate_order``.  Named
    scalar fields are reordered into that same order; without a declaration
    the historical x/y/z positions are retained.
    """
    coordinate = obj.get("space_coordinate", obj.get("coordinate", MISSING))
    axes = _axis_values(coordinate, f"{path}/coordinate", default)
    names = order or ["x", "y", "z"]
    for position, name in enumerate(names):
        aliases = {name}
        if name in {"row", "y"}:
            aliases |= {"row", "y"}
        if name in {"column", "col", "x"}:
            aliases |= {"column", "col", "x"}
        value = next((obj[alias] for alias in ("x", "y", "z", "row", "column", "col", "frequency", "channel") if alias in aliases and alias in obj), MISSING)
        if value is not MISSING:
            while len(axes) <= position:
                axes.append(None)
            axes[position] = value
    return axes


def _pixel_parts(raw: Any, path: str, order: list[str] | None = None) -> tuple[dict[str, Any] | None, list[Any], Any]:
    """Return optional unit fields, coordinate axes and intensity separately."""
    if isinstance(raw, list):
        if len(raw) < 2:
            raise StableError("PIXEL_INVALID", "pixel arrays need two coordinates and optional decoded channels", path)
        unit_fields = {"channels": clone(raw[2:])} if len(raw) > 3 else None
        return unit_fields, [raw[0], raw[1]], raw[2] if len(raw) > 2 else None
    pixel = require_object(raw, path)
    axes = _object_axes(pixel, path, order=order)
    value = pixel.get("intensity", pixel.get("value"))
    return pixel, axes, clone(value)


def _component(meta: dict[str, Any], *, coordinates: list[list[Any]], values: list[Any], cells: list[dict[str, Any]], status: str) -> dict[str, Any]:
    """Build one independent time/space component with explicit null metadata."""
    result = clone(meta["raw"])
    result["raw"] = clone(meta["raw"])
    result.update({
        "dimension": meta["dimension"],
        "dimension_status": meta["dimension_status"],
        "shape": clone(meta["shape"]),
        "axes": clone(meta["axes"]),
        "coordinate_axes": clone(meta["coordinate_axes"]),
        "coordinates": coordinates,
        "values": values,
        "cells": cells,
        "coordinate_status": status,
    })
    return result


def _check_known_shape_axes(a: dict[str, Any], b: dict[str, Any]) -> None:
    """Compare only known extents; null shape entries remain unknown."""
    for side in ("time", "space"):
        ac = a.get(side)
        bc = b.get(side)
        if not isinstance(ac, dict) or not isinstance(bc, dict):
            continue
        left = ac.get("shape")
        right = bc.get("shape")
        if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right):
            continue
        for axis, (low, high) in enumerate(zip(left, right)):
            if low is not None and high is not None and low != high:
                raise StableError(
                    "SHAPE_INCOMPATIBLE",
                    "known shape extents differ; unknown/null extents are not treated as zero",
                    f"/payload/{side}/shape/{axis}",
                    details={"side": side, "axis": axis, "source_extent": low, "target_extent": high},
                )


def _spacetime_scene(scene: dict[str, Any]) -> dict[str, Any]:
    """Project partially unknown shapes for the existing spacetime validator.

    The original list is retained as ``declared_shape``.  If any extent is
    null, the legacy validator cannot parse the list, so ``shape`` is omitted
    by setting it to null for that call.  Known-extent compatibility has
    already been checked by :func:`_check_known_shape_axes`; value ranks and
    coordinate validation remain active.
    """
    projected = clone(scene)
    for side in ("time", "space"):
        component = projected.get(side)
        if isinstance(component, dict) and isinstance(component.get("shape"), list) and any(extent is None for extent in component["shape"]):
            component["declared_shape"] = clone(component["shape"])
            component["shape"] = None
    return projected


def _arithmetic_scene(scene: dict[str, Any], modality: str) -> dict[str, Any]:
    """Describe which decoded channel can participate in exact arithmetic.

    This does not coerce text, floating samples or missing frame intensities.
    The status is advisory; :func:`multimodal_arithmetic` still validates every
    selected value immediately before calling the spacetime operation.
    """
    side = "time" if modality in {"text", "audio"} else "space"
    component = scene[side]
    values = component.get("values", [])
    numeric = bool(values) and all(
        not isinstance(value, bool) and isinstance(value, int)
        or isinstance(value, str) and value.strip().lstrip("-").isdigit()
        for value in values
    )
    return {
        "side": side,
        "status": "integer_values_ready" if numeric else "explicit_integer_values_required",
        "value_count": len(values) if isinstance(values, list) else None,
        "coercion": "none",
        "text_is_not_a_number": modality == "text",
        "missing_values_are_not_zero": True,
    }


def multimodal_arithmetic(
    payload: dict[str, Any],
    amount: int = 1,
    *,
    operation: str = "add",
    side: str | None = None,
) -> dict[str, Any]:
    """Guard and perform one real exact add/sub on decoded modal values.

    ``payload`` may be a decoded-input request or the result of
    :func:`multimodal_map`.  Text requires an explicit numeric token ``value``;
    ordinary token text is never parsed as a number.  Source records remain
    aligned by cell index and are copied into each recomputed result cell.
    """
    from .spacetime import add_subtract, guard

    require_object(payload, "/payload")
    mapped = payload if isinstance(payload.get("scene"), dict) and "units" in payload else multimodal_map(payload)
    selected_side = side or (mapped.get("arithmetic") or {}).get("side")
    if selected_side is None:
        selected_side = "time" if mapped["modality"] in {"text", "audio"} else "space"
    if selected_side not in {"time", "space"}:
        raise StableError("SIDE_INVALID", "arithmetic side must be time or space", "/payload/side")
    source_component = mapped["scene"][selected_side]
    raw_values = source_component.get("values")
    if not isinstance(raw_values, list) or not raw_values:
        raise StableError("VALUES_MISSING", "selected modality has no operational values; provide decoded numeric values", f"/scene/{selected_side}/values")
    values = [
        integer(value, name="operational value", path=f"/scene/{selected_side}/values/{index}", decimal_strings=True)
        for index, value in enumerate(raw_values)
    ]
    amount = integer(amount, name="amount", path="/payload/amount")
    source_cells = source_component.get("cells", [])
    if len(source_cells) != len(values):
        raise StableError("INPUT_INVALID", "every arithmetic value needs one aligned source cell", f"/scene/{selected_side}/cells")

    target_scene = clone(mapped["scene"])
    source_scene = clone(mapped["scene"])
    source_scene[selected_side]["values"] = [amount for _ in values]
    # Cells are provenance, not arithmetic operands.  Remove stale copies from
    # the operation inputs and reattach them to the output after calculation.
    for scene in (source_scene, target_scene):
        scene[selected_side].pop("cells", None)
        scene[selected_side].pop("coordinates", None)
    _check_known_shape_axes(source_scene, target_scene)
    source_scene = _spacetime_scene(source_scene)
    target_scene = _spacetime_scene(target_scene)
    checked_sides = [selected_side]
    other_side = "space" if selected_side == "time" else "time"
    if all(mapped["scene"][side].get("dimension") is not None for side in (selected_side, other_side)):
        checked_sides.append(other_side)
    guard_result = guard({"a": source_scene, "b": target_scene}, sides=checked_sides)
    result = add_subtract(
        {"side": selected_side, "a": source_scene, "b": target_scene},
        "add" if operation in {"add", "+"} else "subtract" if operation in {"subtract", "sub", "-"} else operation,
    )
    output_scene = result["result"]
    for side in ("time", "space"):
        component = output_scene.get(side)
        if isinstance(component, dict) and isinstance(component.get("declared_shape"), list):
            component["shape"] = clone(component["declared_shape"])
    output_component = output_scene[selected_side]
    output_component["cells"] = []
    source_records = []
    for index, (old, new, old_cell) in enumerate(zip(values, result["result_component"], source_cells)):
        provenance = clone(old_cell.get("source") or {})
        record = {
            "cell_index": index,
            "coordinate": clone(old_cell.get("coordinate")),
            "unit_ref": old_cell.get("unit_ref"),
            "input_value": old,
            "operand": amount,
            "result_value": new,
            "source": provenance,
        }
        source_records.append(record)
        output_component["cells"].append({
            "coordinate": clone(old_cell.get("coordinate")),
            "value": new,
            "input_value": old,
            "source": clone(provenance),
            "unit_ref": old_cell.get("unit_ref"),
        })
    result.update({
        "modality": mapped["modality"],
        "guard": guard_result,
        "source_records": source_records,
        "input_source": clone(mapped.get("source")),
        "source_preserved": True,
        "operations_executed": {"guard": 1, "arithmetic": 1},
        "decoded_input_only": True,
    })
    return result


def multimodal_map(payload: dict[str, Any]) -> dict[str, Any]:
    """Map decoded text/image/audio/video data to coordinates and units.

    Modality defaults describe only the basic coordinates emitted here.
    Explicit time/space metadata takes precedence and is checked independently.
    Unknown values remain ``None``; zero means a real supplied coordinate or
    shape extent, never a missing dimension or slot.
    """
    payload = require_object(payload, "/payload")
    modality = payload.get("modality")
    if modality is None:
        inferred = [
            {"text": "text", "pixels": "image", "regions": "image", "samples": "audio", "frames": "video"}[candidate]
            for candidate in ("text", "pixels", "regions", "samples", "frames") if candidate in payload
        ]
        if len(set(inferred)) > 1:
            raise StableError("INPUT_INVALID", "multiple modality arrays are present; declare modality and split independent audio/video inputs", "/payload/modality", details={"inferred_modalities": inferred})
        if inferred:
            modality = inferred[0]
        else:
            # 默认 1D：没有任何模态与内容指明时，按文本 1D（时间 1 维、空间缺省）
            # 产生空时空数据，与 数据.json __时空__ 的 1D 模板单元一致。
            modality = "text"
    if modality not in {"text", "image", "audio", "video"}:
        raise StableError("MODALITY_UNKNOWN", "modality must be text, image, audio or video", "/payload/modality")
    if payload.get("encoded_data") is not None or payload.get("base64") is not None:
        raise StableError("ENCODED_MEDIA_UNSUPPORTED", "adapters accept only already-decoded JSON data", "/payload")
    time_meta = _dimension_meta(payload, "time", modality)
    space_meta = _dimension_meta(payload, "space", modality)
    payload_elements = _six_values(payload, path="/payload")
    # Validate dedicated rates first so sample_rate=inf keeps its stable
    # field-specific code; remaining decoded floats must be finite JSON values.
    media = _media_parameters(payload, modality)
    _ensure_finite_decoded(payload, "/payload")
    item_offset = integer(payload.get("_source_item_offset", 0), name="source item offset", path="/payload/_source_item_offset", minimum=0)
    text_offset = integer(payload.get("_source_text_offset", item_offset), name="source text offset", path="/payload/_source_text_offset", minimum=0)
    row_offset = integer(payload.get("_source_row_offset", item_offset), name="source row offset", path="/payload/_source_row_offset", minimum=0)
    chunk_id = payload.get("_chunk_id")
    matrix_mode = modality == "image" and payload.get("pixel_format") == "matrix"

    def source_at(path: str, index: int, *, input_index: int | None = None, **kwargs: Any) -> dict[str, Any]:
        """Relocate a chunk-local pointer while preserving legacy input-index semantics."""
        offset = row_offset if matrix_mode and path.startswith("/payload/pixels/") else item_offset
        global_index = offset + index if input_index is None else input_index
        relocated_path = path
        for root in ("tokens", "pixels", "regions", "samples", "frames"):
            prefix = f"/payload/{root}/"
            if not path.startswith(prefix):
                continue
            remainder = path[len(prefix):]
            first, separator, tail = remainder.partition("/")
            if first.isdigit():
                relocated_path = f"{prefix}{int(first) + offset}" + (f"/{tail}" if separator else "")
            break
        if kwargs.get("frame_index") is not None:
            kwargs["frame_index"] = item_offset + kwargs["frame_index"]
        return _source_info(payload, relocated_path, input_index=global_index, **kwargs)

    space_shape_axes: list[int] | None = None
    if payload.get("space_shape_axes") is not None:
        raw_axes = require_array(payload["space_shape_axes"], "/payload/space_shape_axes")
        space_shape_axes = [integer(axis, name="shape axis", path=f"/payload/space_shape_axes/{i}", minimum=0) for i, axis in enumerate(raw_axes)]
        if len(space_shape_axes) != space_meta["dimension"] or sorted(space_shape_axes) != list(range(len(space_shape_axes))):
            raise StableError("SHAPE_INCOMPATIBLE", "space_shape_axes must permute each shape axis exactly once", "/payload/space_shape_axes")
    elif space_meta["coordinate_order"] is not None and space_meta["shape"] is not None:
        # shape.axes are named in shape order.  If omitted, explicit coordinate
        # names are matched to shape names by position; no cross-axis swap is
        # guessed.  The legacy unnamed default remains [height,width]->[x,y].
        names = space_meta["shape_axes"]
        if names is not None:
            if len(names) != space_meta["dimension"] or sorted(map(_axis_family, names)) != sorted(map(_axis_family, space_meta["coordinate_order"])):
                raise StableError("SHAPE_INCOMPATIBLE", "space shape_axes must name each coordinate axis exactly once", "/payload/space/shape_axes")
            by_family = {_axis_family(name): index for index, name in enumerate(names)}
            space_shape_axes = [by_family[_axis_family(name)] for name in space_meta["coordinate_order"]]
        elif space_meta["dimension"] == 2:
            space_shape_axes = [0, 1]
    elif space_meta["dimension"] == 2:
        # Legacy unnamed shape/matrix order is [height,width] for [x,y]
        # coordinates.  Explicit named axes were handled above.
        space_shape_axes = [1, 0]
    source_ref = payload.get("source_ref", payload.get("original_ref", payload.get("input_ref")))
    top_source = _source_info(payload, "/payload", input_index=-1)
    if modality == "audio":
        time_meta["raw"] = {
            **time_meta["raw"],
            "sample_rate": media["sample_rate"],
            "channels": clone(media["channels"]),
            "channel_status": media["channel_status"],
            "spectrum": clone(media["spectrum"]),
        }
    units: list[dict[str, Any]] = []
    coordinates: list[list[Any]] = []
    coordinate_records: list[dict[str, Any]] = []
    time_coordinates: list[list[Any]] = []
    space_coordinates: list[list[Any]] = []
    time_values: list[Any] = []
    space_values: list[Any] = []
    time_cells: list[dict[str, Any]] = []
    space_cells: list[dict[str, Any]] = []

    def add_unit(
        ref: str,
        *,
        raw_unit: Any,
        unit_path: str,
        t_axes: list[Any],
        s_axes: list[Any],
        value: Any,
        source: dict[str, Any],
        time_value: Any = MISSING,
        space_value: Any = MISSING,
    ) -> dict[str, Any]:
        """Append one unit with independent axes and an input source."""
        t_values = [_coordinate(item, f"{unit_path}/time_coordinate/{i}", minimum=None) for i, item in enumerate(t_axes)]
        s_values = [_coordinate(item, f"{unit_path}/space_coordinate/{i}") for i, item in enumerate(s_axes)]
        t_values = _normalize_axis(t_values, time_meta["dimension"], f"{unit_path}/time_coordinate")
        s_values = _normalize_axis(s_values, space_meta["dimension"], f"{unit_path}/space_coordinate")
        if space_meta["shape_explicit"]:
            _check_bounds(s_values, space_meta, f"{unit_path}/space_coordinate", shape_axes=space_shape_axes)
        full_coordinate = t_values + s_values
        unit = _unit(ref, raw_unit, payload_elements, unit_path)
        unit["coordinate"] = clone(full_coordinate)
        unit["time_coordinates"] = clone(t_values)
        unit["space_coordinates"] = clone(s_values)
        unit["source"] = clone(source)
        unit["decoded_value"] = clone(value)
        unit["input_path"] = source["input_path"]
        unit["input_span"] = clone(source.get("input_span"))
        if "frame_ref" in source:
            unit["frame_ref"] = clone(source["frame_ref"])
        if chunk_id is not None:
            source["chunk_id"] = clone(chunk_id)
            unit["chunk_id"] = clone(chunk_id)
        if isinstance(raw_unit, dict):
            if "channels" in raw_unit:
                unit["channels"] = clone(raw_unit["channels"])
            if "channel" in raw_unit:
                unit["channel"] = clone(raw_unit["channel"])
            if "frequency" in raw_unit:
                unit["frequency"] = clone(raw_unit["frequency"])
            if "intensity" in raw_unit:
                unit["intensity"] = clone(raw_unit["intensity"])
            if "hierarchy" in raw_unit or "layer_id" in raw_unit or "layer" in raw_unit:
                unit["hierarchy"] = clone(raw_unit.get("hierarchy", raw_unit.get("layer_id", raw_unit.get("layer"))))
                unit["hierarchy_status"] = "provided" if unit["hierarchy"] is not None else "missing"
            elif modality == "image":
                unit["hierarchy"] = None
                unit["hierarchy_status"] = "missing_semantic_hierarchy_knowledge"
        units.append(unit)
        coordinates.append(clone(full_coordinate))
        record = {
            "coordinate": clone(full_coordinate),
            "time_coordinate": clone(t_values),
            "space_coordinate": clone(s_values),
            "source": clone(source),
            "unit_ref": str(ref),
            "modality": modality,
        }
        coordinate_records.append(record)
        t_cell_value = value if time_value is MISSING else time_value
        s_cell_value = value if space_value is MISSING else space_value
        if t_values or time_meta["dimension"] is not None:
            time_coordinates.append(clone(t_values))
            time_values.append(clone(t_cell_value))
            time_cells.append({"coordinate": clone(t_values), "value": clone(t_cell_value), "source": clone(source), "unit_ref": str(ref)})
        if s_values or space_meta["dimension"] is not None:
            space_coordinates.append(clone(s_values))
            space_values.append(clone(s_cell_value))
            space_cells.append({"coordinate": clone(s_values), "value": clone(s_cell_value), "source": clone(source), "unit_ref": str(ref)})
        return record

    if modality == "text":
        raw_text = payload.get("text")
        text = "" if raw_text is None else require_string(raw_text, "/payload/text")
        text_base = integer(payload.get("_text_base", text_offset), name="text base", path="/payload/_text_base", minimum=0)
        tokens = payload.get("tokens")
        tokens_supplied = tokens is not None
        if tokens is None:
            tokens = [{"text": char, "start": index, "end": index + 1} for index, char in enumerate(text)]
        require_array(tokens, "/payload/tokens")
        for index, token in enumerate(tokens):
            token_path = f"/payload/tokens/{index}"
            token = require_object(token, token_path)
            has_start = "start" in token and token["start"] is not None
            has_end = "end" in token and token["end"] is not None
            absolute_spans = payload.get("_spans_are_absolute") is True
            if has_start != has_end:
                raise StableError("SPAN_INVALID", "token start/end must be supplied together", token_path)
            span = None
            if has_start and has_end:
                start = integer(token["start"], minimum=text_base if absolute_spans else 0, maximum=text_base + len(text) if absolute_spans else len(text), path=f"{token_path}/start")
                end = integer(token["end"], minimum=start, maximum=text_base + len(text) if absolute_spans else len(text), path=f"{token_path}/end")
                if absolute_spans:
                    span = [start, end]
                    local_start, local_end = start - text_base, end - text_base
                else:
                    span = [start + text_base, end + text_base]
                    local_start, local_end = start, end
                source_text = text[local_start:local_end]
                if "text" in token:
                    token_text = require_string(token["text"], f"{token_path}/text")
                    if token_text != source_text:
                        raise StableError("TOKEN_TEXT_MISMATCH", "token text must equal text at its source span", f"{token_path}/text")
            else:
                source_text = require_string(token["text"], f"{token_path}/text") if "text" in token else None
            global_token_index = item_offset + index
            axes = _axis_values(token.get("time_coordinate", token.get("coordinate", MISSING)), f"{token_path}/coordinate", [global_token_index])
            ref = token.get("token_id", f"text-{global_token_index}")
            source = source_at(token_path if tokens_supplied else "/payload/text", index, span=span if span is not None else MISSING)
            source["text"] = source_text
            # Text itself stays a string source.  An explicitly supplied
            # numeric ``value`` is a separate operational channel, never a
            # coercion of the characters or a fabricated six-slot number.
            operational_value = token.get("value", token.get("numeric_value", source_text))
            add_unit(str(ref), raw_unit=token, unit_path=token_path, t_axes=axes, s_axes=[], value=operational_value, source=source)
            units[-1]["text"] = source_text
            units[-1]["span"] = clone(span)
            units[-1]["logical_sequence"] = global_token_index
        time_status = "logical_sequence_not_duration"
        space_status = "not_applicable"
    elif modality == "image":
        if "pixels" in payload:
            pixels = require_array(payload.get("pixels"), "/payload/pixels")
        else:
            pixels = require_array(payload.get("regions"), "/payload/regions")
        input_field = "pixels" if "pixels" in payload else "regions"
        width = _optional_extent(payload.get("width"), "/payload/width")
        height = _optional_extent(payload.get("height"), "/payload/height")
        if space_meta["shape"] is None and (width is not None or height is not None):
            order = space_meta["coordinate_order"]
            if order is not None and order[:2] in (["column", "row"], ["x", "y"]):
                default_shape = [width, height]
            else:
                # Legacy unnamed width/height extents mean [height,width].
                default_shape = [height, width]
            space_meta["shape"] = default_shape
            space_meta["shape_explicit"] = True
        elif space_meta["shape"] is not None and space_meta["dimension"] == 2:
            order = space_meta["coordinate_order"] or ["y", "x"]
            width_axis = next((i for i, name in enumerate(order) if name in {"x", "column", "col"}), 1)
            height_axis = next((i for i, name in enumerate(order) if name in {"y", "row"}), 0)
            if width is not None and width_axis < len(space_meta["shape"]):
                if space_meta["shape"][width_axis] is None:
                    space_meta["shape"][width_axis] = width
                elif space_meta["shape"][width_axis] != width:
                    raise StableError("SHAPE_INCOMPATIBLE", "width disagrees with the declared space shape axis", "/payload/width")
            if height is not None and height_axis < len(space_meta["shape"]):
                if space_meta["shape"][height_axis] is None:
                    space_meta["shape"][height_axis] = height
                elif space_meta["shape"][height_axis] != height:
                    raise StableError("SHAPE_INCOMPATIBLE", "height disagrees with the declared space shape axis", "/payload/height")
        if matrix_mode:
            if space_meta["dimension"] not in (None, 2):
                raise StableError("DIMENSION_MISMATCH", "pixel_format=matrix maps rows/y and columns/x to 2D space", "/payload/space/dimension")
            matrix_width = None
            for row_index, row in enumerate(pixels):
                row = require_array(row, f"/payload/pixels/{row_index}")
                if matrix_width is None:
                    matrix_width = len(row)
                elif len(row) != matrix_width:
                    raise StableError("SHAPE_INCOMPATIBLE", "dense pixel matrix rows must have equal lengths", f"/payload/pixels/{row_index}")
            if space_meta["shape"] is None:
                space_meta["shape"] = [len(pixels), matrix_width]
                space_meta["shape_explicit"] = True
        for index, raw in enumerate(pixels):
            if matrix_mode:
                row = require_array(raw, f"/payload/pixels/{index}")
                for column, value in enumerate(row):
                    pixel_path = f"/payload/pixels/{index}/{column}"
                    source = source_at(pixel_path, index, input_index=column)
                    source["matrix_ref"] = {"row": row_offset + index, "column": column}
                    add_unit(f"pixel-{row_offset + index}-{column}", raw_unit=None, unit_path=pixel_path, t_axes=[], s_axes=[column, row_offset + index], value=value, source=source)
                continue
            pixel_path = f"/payload/{input_field}/{index}"
            pixel, axes, intensity = _pixel_parts(raw, pixel_path, space_meta["coordinate_order"])
            source = source_at(pixel_path, index)
            add_unit(f"pixel-{item_offset + index}", raw_unit=pixel, unit_path=pixel_path, t_axes=[], s_axes=axes, value=intensity, source=source)
        time_status = "not_applicable"
        space_status = "decoded_pixel_coordinates"
    elif modality == "audio":
        samples = require_array(payload.get("samples"), "/payload/samples")
        origin = integer(payload["origin"], path="/payload/origin") if payload.get("origin") is not None else None
        sample_rate = _sample_rate(payload)
        for index, raw in enumerate(samples):
            sample_path = f"/payload/samples/{index}"
            sample = raw
            axes = [origin + item_offset + index if origin is not None else item_offset + index]
            s_axes: list[Any] = []
            value: Any = raw
            if isinstance(raw, dict) and any(key in raw for key in ("value", "time_coordinate", "coordinate", "space_coordinate")):
                if "time_coordinate" in raw or "coordinate" in raw:
                    axes = _axis_values(raw.get("time_coordinate", raw.get("coordinate")), f"{sample_path}/coordinate", axes)
                s_axes = _axis_values(raw.get("space_coordinate", MISSING), f"{sample_path}/space_coordinate", [])
                order = space_meta["coordinate_order"] or []
                for position, axis_name in enumerate(order):
                    if axis_name not in raw:
                        continue
                    axis_value = raw[axis_name]
                    if isinstance(axis_value, int) and not isinstance(axis_value, bool):
                        while len(s_axes) <= position:
                            s_axes.append(None)
                        if s_axes[position] is None:
                            s_axes[position] = axis_value
                value = raw.get("value")
            global_sample = item_offset + index
            source = source_at(sample_path, index, span={"sample_index": global_sample, "range": [global_sample, global_sample + 1], "range_type": "sample_index_half_open"})
            add_unit(f"sample-{global_sample}", raw_unit=sample, unit_path=sample_path, t_axes=axes, s_axes=s_axes, value=value, source=source)
        time_meta["raw"] = {**time_meta["raw"], "sample_rate": sample_rate}
        time_meta["raw"]["duration_status"] = "missing_sample_rate" if sample_rate is None else "not_computed_without_explicit_time_base"
        time_status = "sample_sequence_not_duration"
        space_status = "waveform_has_no_space_axis"
    else:
        if payload.get("audio_samples") is not None or payload.get("samples") is not None:
            raise StableError(
                "INPUT_INVALID",
                "video audio samples must be supplied as a separate decoded audio input; only an audio_track reference/policy is retained here",
                "/payload/audio_samples",
                details={"reason": "video_audio_track_must_be_independent_audio_input"},
            )
        frames = require_array(payload.get("frames"), "/payload/frames")
        width = _optional_extent(payload.get("width"), "/payload/width")
        height = _optional_extent(payload.get("height"), "/payload/height")
        if space_meta["shape"] is None and (width is not None or height is not None):
            order = space_meta["coordinate_order"]
            if order is not None and order[:2] in (["x", "y"], ["column", "row"]):
                space_meta["shape"] = [width, height]
            else:
                space_meta["shape"] = [height, width]
            space_meta["shape_explicit"] = True
        for frame_index, raw_frame in enumerate(frames):
            frame_path = f"/payload/frames/{frame_index}"
            frame = require_object(raw_frame, frame_path)
            number = integer(frame.get("frame", frame.get("frame_number", item_offset + frame_index)), minimum=0, path=f"{frame_path}/frame")
            frame_width = _optional_extent(frame.get("width"), f"{frame_path}/width")
            frame_height = _optional_extent(frame.get("height"), f"{frame_path}/height")
            if frame_width is not None or frame_height is not None:
                order = space_meta["coordinate_order"]
                if order is None:
                    frame_shape = [frame_height, frame_width]
                else:
                    frame_shape = [frame_width, frame_height] if order[:2] in (["x", "y"], ["column", "row"]) else [frame_height, frame_width]
            else:
                frame_shape = None
            regions = require_array(frame.get("regions", frame.get("pixels", [])), f"{frame_path}/regions")
            if not regions:
                source = source_at(frame_path, frame_index, frame_index=frame_index, frame_number=number)
                if "timestamp" in frame:
                    source["frame_ref"]["timestamp"] = clone(frame["timestamp"])
                add_unit(f"frame-{number}", raw_unit=frame, unit_path=frame_path, t_axes=[number], s_axes=[], value=frame.get("value"), source=source, space_value=None)
            for region_index, raw_region in enumerate(regions):
                region_path = f"{frame_path}/regions/{region_index}"
                region, axes, intensity = _pixel_parts(raw_region, region_path, space_meta["coordinate_order"])
                if frame_shape is not None:
                    normalized = _normalize_axis(axes, space_meta["dimension"], f"{region_path}/space_coordinate")
                    _check_bounds(normalized, {**space_meta, "shape": frame_shape}, f"{region_path}/space_coordinate", shape_axes=space_shape_axes)
                source = source_at(region_path, frame_index, input_index=region_index, frame_index=frame_index, frame_number=number)
                if "timestamp" in frame:
                    source["frame_ref"]["timestamp"] = clone(frame["timestamp"])
                add_unit(f"frame-{number}-region-{region_index}", raw_unit=region, unit_path=region_path, t_axes=[number], s_axes=axes, value=intensity, source=source)
        time_status = "frame_sequence_not_duration"
        space_status = "decoded_frame_region_coordinates"
    scene = {
        "time": _component(time_meta, coordinates=time_coordinates, values=time_values, cells=time_cells, status=time_status),
        "space": _component(space_meta, coordinates=space_coordinates, values=space_values, cells=space_cells, status=space_status),
    }
    # Preserve the original decoded values as a separate source channel.
    # ``values`` above may therefore be strings for ordinary text; arithmetic
    # projection below selects only explicitly numeric operational values.
    if modality == "text" and scene["time"]["dimension"] == 1:
        for cell in scene["time"]["cells"]:
            if isinstance(cell["coordinate"], list) and len(cell["coordinate"]) == 1:
                cell["coordinate"] = cell["coordinate"][0]
    elif modality == "audio" and scene["time"]["dimension"] == 1:
        for cell in scene["time"]["cells"]:
            if isinstance(cell["coordinate"], list) and len(cell["coordinate"]) == 1:
                cell["coordinate"] = cell["coordinate"][0]
    elif modality == "video":
        scene["time"]["frame_numbers"] = sorted({
            record["source"]["frame_ref"]["frame_number"]
            for record in coordinate_records
            if record["source"].get("frame_ref") and record["source"]["frame_ref"].get("frame_number") is not None
        })
    primary_cells = time_cells if modality in {"text", "audio"} else space_cells
    high_dimensions = [side for side in ("time", "space") if (scene[side]["dimension"] or 0) > 3]
    arithmetic_scene = _arithmetic_scene(scene, modality)
    axis_policy = payload.get("axis_policy")
    if axis_policy is not None:
        axis_policy = require_object(axis_policy, "/payload/axis_policy")
    axis_report = {
        "declared": clone(payload.get("axes")),
        "policy": clone(axis_policy),
        "policy_version": clone(axis_policy.get("version", axis_policy.get("policy_version"))) if axis_policy else None,
        "coordinate_axes": {side: clone(scene[side].get("coordinate_axes") or scene[side].get("axes")) for side in ("time", "space")},
        "shape_axes": {
            "space": clone(space_shape_axes),
            "names": clone(space_meta.get("shape_axes")),
            "semantics": "indexed shape axis for each coordinate axis; unnamed legacy 2D shape [height,width] -> [x,y] uses [1,0]" if space_shape_axes is not None else None,
        },
        "frequency_not_space_direction": modality == "audio",
        "frequency_direction_status": "not_mapped_to_spatial_up_down",
        "motion_inference": "not_performed",
        "status": "explicit_input_axes_only_full_cross_modal_six_direction_mapping_SPEC_REQUIRED",
    }
    return {
        "modality": modality,
        "units": units,
        "coordinates": coordinates,
        "coordinate_records": coordinate_records,
        "cells": [{"coordinate": clone(cell["coordinate"]), "value": clone(cell["value"]), "source": clone(cell["source"])} for cell in primary_cells],
        "scene": scene,
        "arithmetic": arithmetic_scene,
        "media": clone(media),
        "audio_track_policy": (
            "separate_decoded_audio_input_required" if modality == "video" else None
        ),
        "audio_track_ref": clone(payload.get("audio_track_ref")) if modality == "video" else None,
        "axis_mapping": axis_report,
        "cell_count": len(units),
        "source": top_source,
        "source_ref": clone(source_ref) if source_ref is not None else "/payload",
        "record_id": clone(payload.get("record_id", payload.get("original_record_id"))),
        "record_version": clone(payload.get("record_version", payload.get("version"))),
        "unit": clone(payload.get("unit")),
        "unit_status": "provided" if payload.get("unit") is not None else "missing",
        "encoding": media["encoding"],
        "encoding_status": media["encoding_status"],
        "axes": clone(payload.get("axes")),
        "checksum": media["checksum"],
        "checksum_status": media["checksum_status"],
        "sample_rate": media["sample_rate"],
        "frame_rate": media["frame_rate"],
        "fixed_element_count": 6,
        "six_element_status": "missing_values_not_zero",
        "high_dimension_status": "organization_only_direction_and_collision_SPEC_REQUIRED" if high_dimensions else None,
        "decoded_input_only": True,
        "mapping_status": "deterministic_basic_coordinates_v3",
        "semantic_mapping_status": "SPEC_REQUIRED",
        "direction_mapping_status": "partial_explicit_axes_full_versioned_six_direction_policy_SPEC_REQUIRED",
    }


MULTIMODAL_MAPPING_VERSION = "deterministic_basic_coordinates_v3"
_CHUNK_CONTROL_KEYS = {"chunk_size", "overlap", "max_chunks", "checkpoint", "prior_result", "resume"}


def _chunk_unit_identity(unit: dict[str, Any]) -> str:
    """Identify the same decoded input unit across overlapping chunks."""
    return canonical_json([
        unit.get("input_path"), unit.get("coordinate"), unit.get("unit_ref"),
    ])


def _without_chunk_marker(value: dict[str, Any]) -> dict[str, Any]:
    """Remove only run-local chunk markers before duplicate conflict checks."""
    result = clone(value)
    result.pop("chunk_id", None)
    if isinstance(result.get("source"), dict):
        result["source"].pop("chunk_id", None)
    return result


def _chunk_state_hash(
    units: list[dict[str, Any]],
    records: list[dict[str, Any]],
    sides: dict[str, dict[str, list[Any]]],
    links: list[dict[str, Any]],
) -> str:
    """Fingerprint the exact accumulated state protected by a checkpoint."""
    return content_hash({
        "units": units,
        "coordinate_records": records,
        "sides": sides,
        "cross_chunk_links": links,
        "mapping_version": MULTIMODAL_MAPPING_VERSION,
    })


def multimodal_chunks(payload: dict[str, Any], chunks: list[Any] | None = None) -> dict[str, Any]:
    """Map bounded sequential decoded chunks with overlap and resumable cursors.

    This is deterministic JSON batching, not a media stream API.  ``chunk_size``
    and ``overlap`` count Unicode code points for text without tokens, or items
    in the selected decoded ``tokens/pixels/samples/frames`` array.  Repeated
    overlap units are deduplicated by original JSON pointer and coordinate;
    conflicting duplicate contents fail instead of choosing one silently.

    A checkpoint can resume only with the prior incomplete result supplied as
    ``prior_result``.  Without that accumulated state the caller receives an
    explicit ``recompute_required`` corruption error rather than a fake full
    result.  Cross-chunk links express adjacent input order only, not semantic,
    causal or object-motion relations.
    """
    payload = require_object(payload, "/payload")
    if chunks is None and "chunks" in payload:
        supplied_chunks = require_array(payload["chunks"], "/payload/chunks")
        return multimodal_chunks({key: clone(value) for key, value in payload.items() if key != "chunks"}, supplied_chunks)
    if payload.get("encoded_data") is not None or payload.get("base64") is not None:
        raise StableError("ENCODED_MEDIA_UNSUPPORTED", "chunking accepts only already-decoded JSON", "/payload")
    if chunks is not None:
        supplied = require_array(chunks, "/payload/chunks")
        if "text" in payload or "tokens" in payload or all(isinstance(chunk, str) for chunk in supplied):
            if not all(isinstance(chunk, str) for chunk in supplied):
                raise StableError("TEXT_INVALID", "text chunks must be decoded Unicode strings", "/payload/chunks")
            text = "".join(supplied)
            payload = {**payload, "text": text}
            payload.pop("tokens", None)
        else:
            kind = next((name for name in ("pixels", "regions", "samples", "frames") if name in payload), None)
            if kind is None:
                raise StableError("FIELD_REQUIRED", "chunk iterable requires pixels/regions/samples/frames", "/payload")
            payload = {**payload, kind: [item for chunk in supplied for item in require_array(chunk, "/payload/chunks")]}
    base = {key: clone(value) for key, value in payload.items()
            if key not in _CHUNK_CONTROL_KEYS and key != "chunks" and not key.startswith("_")}
    input_hash = content_hash(base)
    chunk_size = integer(payload.get("chunk_size"), name="chunk_size", path="/payload/chunk_size", minimum=1)
    overlap = integer(payload.get("overlap", 0), name="overlap", path="/payload/overlap", minimum=0)
    if overlap >= chunk_size:
        raise StableError("INPUT_INVALID", "overlap must be smaller than chunk_size so every chunk advances", "/payload/overlap")

    if "tokens" in payload:
        tokens = require_array(payload.get("tokens"), "/payload/tokens")
        text = require_string(payload.get("text"), "/payload/text")
        for index, token in enumerate(tokens):
            obj = require_object(token, f"/payload/tokens/{index}")
            if obj.get("start") is None or obj.get("end") is None:
                raise StableError("SPAN_INVALID", "token chunking requires both absolute start/end offsets", f"/payload/tokens/{index}")
            start = integer(obj["start"], minimum=0, maximum=len(text), path=f"/payload/tokens/{index}/start")
            end = integer(obj["end"], minimum=start, maximum=len(text), path=f"/payload/tokens/{index}/end")
            if "text" in obj and require_string(obj["text"], f"/payload/tokens/{index}/text") != text[start:end]:
                raise StableError("TOKEN_TEXT_MISMATCH", "token text must match its original source span", f"/payload/tokens/{index}/text")
        kind = "tokens"
        total = len(tokens)
    elif "text" in payload:
        text = require_string(payload.get("text"), "/payload/text")
        kind = "text"
        total = len(text)
    else:
        kind = next((name for name in ("pixels", "regions", "samples", "frames") if name in payload), None)
        if kind is None:
            raise StableError("FIELD_REQUIRED", "chunks require text, tokens, pixels, regions, samples or frames", "/payload")
        total = len(require_array(payload.get(kind), f"/payload/{kind}"))

    descriptors: list[tuple[int, int, int, int | None]] = []
    start = 0
    chunk_index = 0
    while True:
        end = min(start + chunk_size, total)
        if kind == "tokens" and total:
            char_start = integer(tokens[start]["start"], minimum=0, path=f"/payload/tokens/{start}/start")
            char_end = integer(tokens[end - 1]["end"], minimum=char_start, path=f"/payload/tokens/{end - 1}/end")
        else:
            char_start, char_end = start, end
        descriptors.append((start, end, char_start, char_end if kind == "tokens" else None))
        chunk_index += 1
        if end >= total:
            break
        start = end - overlap
    if not descriptors:
        descriptors.append((0, 0, 0, 0))

    # A dense matrix has one global shape.  Without this explicit derivation a
    # partial row chunk would incorrectly shrink the declared extent.
    if kind == "pixels" and payload.get("pixel_format") == "matrix":
        pixels = require_array(payload["pixels"], "/payload/pixels")
        widths: list[int] = []
        for row_index, row in enumerate(pixels):
            row = require_array(row, f"/payload/pixels/{row_index}")
            widths.append(len(row))
        if len(set(widths)) > 1:
            raise StableError("SHAPE_INCOMPATIBLE", "dense pixel matrix rows must have equal lengths", "/payload/pixels")
        if base.get("space") is None and base.get("space_shape") is None and base.get("width") is None and base.get("height") is None:
            base["space"] = {"dimension": 2, "shape": [len(pixels), widths[0] if widths else 0]}

    prior = payload.get("prior_result")
    if prior is not None:
        prior = require_object(prior, "/payload/prior_result")
    prior_chunking = prior.get("chunking") if prior is not None else None
    prior_chunking = require_object(prior_chunking, "/payload/prior_result/chunking") if isinstance(prior_chunking, dict) else {}
    checkpoint = payload.get("checkpoint")
    if checkpoint is None and prior_chunking:
        checkpoint = prior_chunking.get("checkpoint")
    if checkpoint is not None:
        checkpoint = require_object(checkpoint, "/payload/checkpoint")
        if checkpoint.get("input_hash") != input_hash:
            raise StableError("CHECKPOINT_CORRUPT", "checkpoint belongs to different decoded input or mapping parameters", "/payload/checkpoint/input_hash")
        if checkpoint.get("chunk_size") != chunk_size or checkpoint.get("overlap") != overlap:
            raise StableError("CHECKPOINT_CORRUPT", "checkpoint chunk_size/overlap differs from the resumed request", "/payload/checkpoint", details={"expected_chunk_size": chunk_size, "expected_overlap": overlap})
        if checkpoint.get("mapping_version") != MULTIMODAL_MAPPING_VERSION:
            raise StableError("SCHEMA_VERSION_UNSUPPORTED", "checkpoint mapping version is unsupported", "/payload/checkpoint/mapping_version")
    if prior is not None and prior_chunking:
        if prior_chunking.get("chunk_size") != chunk_size or prior_chunking.get("overlap") != overlap:
            raise StableError("CHECKPOINT_CORRUPT", "prior result chunk_size/overlap differs from the resumed request", "/payload/prior_result/chunking")
    next_index = integer(checkpoint.get("next_chunk_index", 0) if checkpoint else 0, name="next_chunk_index", path="/payload/checkpoint/next_chunk_index", minimum=0)
    if next_index > len(descriptors):
        raise StableError("CHECKPOINT_CORRUPT", "checkpoint cursor exceeds chunk count", "/payload/checkpoint/next_chunk_index")
    if prior is not None and isinstance(prior_chunking.get("checkpoint"), dict):
        expected_next = prior_chunking["checkpoint"].get("next_chunk_index")
        if expected_next != next_index:
            raise StableError("CHECKPOINT_CORRUPT", "checkpoint cursor differs from prior result", "/payload/checkpoint/next_chunk_index")
    if next_index > 0 and prior is None:
        raise StableError(
            "CHECKPOINT_CORRUPT",
            "stateless multimodal resume requires prior_result; restart from chunk 0 and recompute the prefix",
            "/payload/prior_result",
            details={"recompute_required": True, "next_chunk_index": next_index},
        )

    units: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    sides: dict[str, dict[str, list[Any]]] = {
        side: {"coordinates": [], "values": [], "cells": []} for side in ("time", "space")
    }
    links: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    if prior is not None:
        if prior_chunking.get("input_hash") != input_hash:
            raise StableError("CHECKPOINT_CORRUPT", "prior chunk result belongs to different decoded input or mapping parameters", "/payload/prior_result/chunking/input_hash")
        units = clone(require_array(prior.get("units"), "/payload/prior_result/units"))
        records = clone(require_array(prior.get("coordinate_records"), "/payload/prior_result/coordinate_records"))
        prior_scene = require_object(prior.get("scene"), "/payload/prior_result/scene")
        for side in ("time", "space"):
            component = require_object(prior_scene.get(side), f"/payload/prior_result/scene/{side}")
            for field in ("coordinates", "values", "cells"):
                sides[side][field] = clone(require_array(component.get(field, []), f"/payload/prior_result/scene/{side}/{field}"))
        links = clone(require_array(prior_chunking.get("cross_chunk_links", []), "/payload/prior_result/chunking/cross_chunk_links"))
        summaries = clone(require_array(prior_chunking.get("chunks", []), "/payload/prior_result/chunking/chunks"))
        expected_hash = checkpoint.get("state_hash") if checkpoint else prior_chunking.get("state_hash")
        actual_hash = _chunk_state_hash(units, records, sides, links)
        if expected_hash != actual_hash:
            raise StableError("CHECKPOINT_CORRUPT", "prior chunk state hash does not match checkpoint", "/payload/prior_result", details={"expected": expected_hash, "actual": actual_hash})

    unit_index: dict[str, int] = {}
    for index, unit in enumerate(units):
        unit_index[_chunk_unit_identity(require_object(unit, f"/units/{index}"))] = index
    record_index = {
        canonical_json([record.get("source", {}).get("input_path"), record.get("coordinate"), record.get("unit_ref")]): index
        for index, record in enumerate(records) if isinstance(record, dict)
    }
    side_indexes: dict[str, dict[str, int]] = {side: {} for side in sides}
    for side, state in sides.items():
        for index, cell in enumerate(state["cells"]):
            if not isinstance(cell, dict):
                continue
            key = canonical_json([cell.get("source", {}).get("input_path"), cell.get("coordinate"), cell.get("unit_ref")])
            side_indexes[side][key] = index

    previous_unit_ref = units[-1].get("unit_ref") if units else None
    start_index = next_index
    max_chunks = payload.get("max_chunks")
    if max_chunks is None:
        end_index = len(descriptors)
    else:
        limit = integer(max_chunks, name="max_chunks", path="/payload/max_chunks", minimum=1)
        end_index = min(len(descriptors), start_index + limit)
    processed_indexes: list[int] = [
        integer(item.get("chunk_index"), name="chunk_index", path="/payload/prior_result/chunking/chunks")
        for item in summaries if isinstance(item, dict) and item.get("chunk_index") is not None
    ]
    template: dict[str, Any] | None = clone(prior) if prior is not None else None

    for index in range(start_index, end_index):
        item_start, item_end, char_start, char_end = descriptors[index]
        chunk_payload = clone(base)
        chunk_payload["_source_item_offset"] = item_start
        chunk_payload["_chunk_id"] = f"chunk-{index}"
        if kind == "text":
            chunk_payload["text"] = text[item_start:item_end]
            chunk_payload["_text_base"] = item_start
        elif kind == "tokens":
            chunk_payload["text"] = text[char_start:char_end]
            chunk_payload["tokens"] = clone(tokens[item_start:item_end])
            chunk_payload["_text_base"] = char_start
            chunk_payload["_spans_are_absolute"] = True
        else:
            chunk_payload[kind] = clone(payload[kind][item_start:item_end])
            if kind == "pixels":
                chunk_payload["_source_row_offset"] = item_start
        mapped = multimodal_map(chunk_payload)
        if template is None:
            template = clone(mapped)
        first_new_ref = None
        for unit in mapped["units"]:
            identity = _chunk_unit_identity(unit)
            if identity in unit_index:
                existing = units[unit_index[identity]]
                if _without_chunk_marker(existing) != _without_chunk_marker(unit):
                    raise StableError("INPUT_INVALID", "overlapping chunk unit has conflicting content", unit.get("input_path"), details={"identity": identity, "reason": "overlap_conflict"})
                continue
            unit_index[identity] = len(units)
            units.append(clone(unit))
            if first_new_ref is None:
                first_new_ref = unit.get("unit_ref")
        for record in mapped["coordinate_records"]:
            key = canonical_json([record.get("source", {}).get("input_path"), record.get("coordinate"), record.get("unit_ref")])
            if key not in record_index:
                record_index[key] = len(records)
                records.append(clone(record))
        for side, state in sides.items():
            component = mapped["scene"][side]
            coordinates = component.get("coordinates", [])
            cells = component.get("cells", [])
            if len(coordinates) != len(cells):
                raise StableError("SEGMENTATION_GAP", "internal multimodal coordinate/cell alignment failed", f"/scene/{side}")
            for coordinate, cell in zip(coordinates, cells):
                key = canonical_json([cell.get("source", {}).get("input_path"), cell.get("coordinate"), cell.get("unit_ref")])
                if key in side_indexes[side]:
                    continue
                side_indexes[side][key] = len(state["cells"])
                state["coordinates"].append(clone(coordinate))
                state["cells"].append(clone(cell))
                state["values"].append(clone(cell.get("value")))
        if first_new_ref is not None and previous_unit_ref is not None:
            links.append({
                "from": previous_unit_ref,
                "to": first_new_ref,
                "chunk_index": index,
                "relation": "adjacent_input_sequence",
                "directed": True,
                "semantic_dependency": False,
                "causal_link": False,
            })
        if units:
            previous_unit_ref = units[-1].get("unit_ref")
        if index not in processed_indexes:
            processed_indexes.append(index)
        summaries.append({
            "chunk_index": index,
            "item_start": item_start,
            "item_end": item_end,
            "text_start": char_start if kind in {"text", "tokens"} else None,
            "text_end": char_end if kind == "tokens" else (item_end if kind == "text" else None),
            "unit_count": len(mapped["units"]),
            "input_path": f"/payload/{kind}/{item_start}:{item_end}" if kind != "text" else f"/payload/text[{item_start}:{item_end}]",
        })

    if template is None:
        template = multimodal_map({**base, kind: []} if kind != "text" else {**base, "text": ""})
    result = clone(template)
    result["units"] = units
    result["coordinates"] = [clone(unit.get("coordinate")) for unit in units]
    result["coordinate_records"] = records
    for side, state in sides.items():
        component = result["scene"][side]
        component["coordinates"] = state["coordinates"]
        component["values"] = state["values"]
        component["cells"] = state["cells"]
        if result["modality"] == "video" and side == "time":
            component["frame_numbers"] = sorted({
                cell["source"]["frame_ref"]["frame_number"]
                for cell in state["cells"]
                if cell.get("source", {}).get("frame_ref") and cell["source"]["frame_ref"].get("frame_number") is not None
            })
    primary_side = "time" if result["modality"] in {"text", "audio"} else "space"
    result["cells"] = [
        {"coordinate": clone(cell.get("coordinate")), "value": clone(cell.get("value")), "source": clone(cell.get("source"))}
        for cell in sides[primary_side]["cells"]
    ]
    result["cell_count"] = len(units)
    next_index = end_index
    complete = next_index >= len(descriptors)
    state_hash = _chunk_state_hash(units, records, sides, links)
    checkpoint = {
        "mapping_version": MULTIMODAL_MAPPING_VERSION,
        "input_hash": input_hash,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "next_chunk_index": next_index,
        "next_start": descriptors[next_index][0] if next_index < len(descriptors) else total,
        "total_chunks": len(descriptors),
        "processed_chunks": next_index,
        "total_units": len(units),
        "state_hash": state_hash,
        "complete": complete,
    }
    result["chunking"] = {
        "input_kind": kind,
        "total_input_items": total,
        "chunk_size": chunk_size,
        "overlap": overlap,
        "chunk_count": len(descriptors),
        "processed_chunk_indexes": processed_indexes,
        "resumed": prior is not None,
        "complete": complete,
        "cross_chunk_links": links,
        "cross_chunk_link_status": "adjacent_input_order_only_semantic_association_SPEC_REQUIRED",
        "chunks": summaries,
        "input_hash": input_hash,
        "state_hash": state_hash,
        "checkpoint": checkpoint,
        "resume_contract": "pass prior_result and checkpoint to continue; without prior_result explicit recompute is required",
    }
    result["mapping_status"] = MULTIMODAL_MAPPING_VERSION
    return result


def multimodal_collision(payload: dict[str, Any]) -> dict[str, Any]:
    """Run mapped A/B data through the shared guard/prepare/collision calls.

    ``operation`` is one of ``prepare``, ``intersect``, ``penetrate`` or
    ``merge``.  Only the existing 1D discrete-grid formulas are claimed for
    intersect/penetrate/merge; 2D image/video examples use ``prepare`` and
    explicitly retain general collision as ``SPEC_REQUIRED``.  Optional
    trajectory recording uses the existing :class:`spacetime.TrajectoryStore`.
    """
    from .spacetime import TrajectoryStore, guard, intersect, merge, penetrate, prepare_ab

    require_object(payload, "/payload")
    operation = payload.get("operation", "prepare")
    if operation not in {"prepare", "intersect", "penetrate", "merge"}:
        raise StableError("OPERATION_UNKNOWN", "multimodal collision operation must be prepare, intersect, penetrate or merge", "/payload/operation")

    def mapped_scene(key: str) -> tuple[dict[str, Any], dict[str, Any] | None]:
        raw = payload.get(key)
        if raw is None:
            raise StableError("FIELD_REQUIRED", f"missing {key} decoded multimodal input or mapped result", f"/payload/{key}")
        if isinstance(raw, dict) and "scene" in raw and "units" in raw:
            return clone(raw), clone(raw)
        obj = require_object(raw, f"/payload/{key}")
        mapped = multimodal_map(obj)
        return mapped, None

    if operation == "penetrate":
        raw_layers = require_array(payload.get("layers"), "/payload/layers")
        mapped_layers: list[dict[str, Any]] = []
        layer_sources: list[Any] = []
        layer_modalities: list[str] = []
        advance_side = payload.get("side")
        for index, raw_layer in enumerate(raw_layers):
            layer = require_object(raw_layer, f"/payload/layers/{index}")
            layer_payload = layer.get("input", layer.get("payload", layer))
            mapped = multimodal_map(require_object(layer_payload, f"/payload/layers/{index}"))
            component = mapped["scene"]["time" if mapped["modality"] in {"text", "audio"} else "space"]
            mapped_layer = {
                "dimension": component["dimension"],
                "values": component["values"],
                "cells": component["cells"],
                "source": clone(mapped.get("source")),
                "layer_id": layer.get("layer_id", layer.get("id", f"layer-{index}")),
            }
            mapped_layers.append(mapped_layer)
            layer_modalities.append(mapped["modality"])
            if advance_side is not None and advance_side != ("time" if mapped["modality"] in {"text", "audio"} else "space"):
                raise StableError("SIDE_INVALID", "penetrate side disagrees with a mapped layer's primary axis", f"/payload/layers/{index}")
            layer_sources.append({"layer_index": index, "source": clone(mapped.get("source")), "unit_sources": [clone(unit.get("source")) for unit in mapped["units"]]})
        advance_side = advance_side or ("time" if layer_modalities and all(item in {"text", "audio"} for item in layer_modalities) else "space")
        if advance_side not in {"time", "space"}:
            raise StableError("SIDE_INVALID", "penetrate side must be time or space", "/payload/side")
        outcome = penetrate({
            **{key: clone(value) for key, value in payload.items() if key not in {"a", "b", "layers", "storage", "trajectory"}},
            "side": advance_side,
            "layers": mapped_layers,
        })
        result = {
            "operation": operation, "side": advance_side,
            "modality": {"layers": layer_modalities},
            "outcome": clone(outcome), "layer_sources": layer_sources,
            "source_preserved": True, "decoded_input_only": True,
            "general_collision_status": "SPEC_REQUIRED",
        }
        if payload.get("trajectory") is not None or payload.get("storage") is not None:
            from .spacetime import TrajectoryStore
            trajectory = require_object(payload.get("trajectory", {}), "/payload/trajectory")
            storage = require_object(payload.get("storage", {}), "/payload/storage") if payload.get("storage") is not None else {}
            root = trajectory.get("state_root", storage.get("root", payload.get("state_root")))
            trajectory_id = trajectory.get("trajectory_id")
            if root is None or trajectory_id is None:
                raise StableError("FIELD_REQUIRED", "trajectory recording requires state_root and trajectory_id", "/payload/trajectory")
            store = TrajectoryStore(str(root))
            replay_payload = {
                **{key: clone(value) for key, value in payload.items() if key not in {"a", "b", "layers", "storage", "trajectory"}},
                "side": advance_side, "layers": mapped_layers,
            }
            ref = store.record(str(trajectory_id), "penetrate", replay_payload, outcome, frame={"modality": layer_modalities, "side": advance_side}, rule_versions={"multimodal_mapping": MULTIMODAL_MAPPING_VERSION})
            result["trajectory_ref"] = ref
            result["trajectory_refs"] = [ref]
            checkpoint = trajectory.get("checkpoint")
            if isinstance(checkpoint, dict) and checkpoint.get("checkpoint_id"):
                saved = store.save_checkpoint(str(checkpoint["checkpoint_id"]), str(trajectory_id), ref["sequence"], {"operation_result": outcome, "modality": layer_modalities})
                result["checkpoint_ref"] = {"checkpoint_id": saved["checkpoint_id"], "trajectory_id": saved["trajectory_id"], "sequence": saved["sequence"], "state_hash": saved["state_hash"]}
        return result

    a_mapped, a_prior = mapped_scene("a")
    b_mapped, b_prior = mapped_scene("b")
    side = payload.get("side") or ("time" if a_mapped["modality"] in {"text", "audio"} else "space")
    if side not in {"time", "space"}:
        raise StableError("SIDE_INVALID", "collision side must be time or space", "/payload/side")
    for role, mapped in (("a", a_mapped), ("b", b_mapped)):
        dimension = mapped["scene"][side].get("dimension")
        if dimension is not None and dimension > 3:
            raise StableError(
                "SPEC_REQUIRED",
                "high-dimensional A/B face, direction and collision semantics are not defined",
                f"/payload/{role}/scene/{side}/dimension",
                details={"dimension": dimension, "side": side, "spec": "00-06-high-dimensional-collision"},
            )
    scene_payload = {
        **{key: clone(value) for key, value in payload.items() if key not in {"a", "b", "storage", "trajectory"}},
        "side": side,
        "a": a_mapped["scene"],
        "b": b_mapped["scene"],
    }
    _check_known_shape_axes(scene_payload["a"], scene_payload["b"])
    scene_payload["a"] = _spacetime_scene(scene_payload["a"])
    scene_payload["b"] = _spacetime_scene(scene_payload["b"])
    guard_result = guard(scene_payload, sides=[side])
    preparation = None
    if operation == "prepare" or payload.get("direction") is not None or payload.get("direction_role") is not None:
        preparation = prepare_ab(scene_payload)
    if operation == "prepare":
        outcome = preparation or {"status": "guard_only", "can_merge": True}
    elif operation == "intersect":
        outcome = intersect(scene_payload)
    else:
        outcome = merge(scene_payload)
    result = {
        "operation": operation,
        "side": side,
        "modality": {"a": a_mapped["modality"], "b": b_mapped["modality"]},
        "modalities": {"a": a_mapped["modality"], "b": b_mapped["modality"]},
        "guard": guard_result,
        "preparation": preparation,
        "outcome": clone(outcome),
        "source_refs": {
            "a": clone(a_mapped.get("source")),
            "b": clone(b_mapped.get("source")),
        },
        "source_records": {
            "a": [{"unit_ref": unit.get("unit_ref"), "source": clone(unit.get("source"))} for unit in a_mapped.get("units", [])],
            "b": [{"unit_ref": unit.get("unit_ref"), "source": clone(unit.get("source"))} for unit in b_mapped.get("units", [])],
        },
        "modality_metadata": {
            "a": {"media": clone(a_mapped.get("media")), "axis_mapping": clone(a_mapped.get("axis_mapping"))},
            "b": {"media": clone(b_mapped.get("media")), "axis_mapping": clone(b_mapped.get("axis_mapping"))},
        },
        "decoded_input_only": True,
        "general_collision_status": "SPEC_REQUIRED",
        "source_preserved": True,
    }
    trajectory = payload.get("trajectory")
    storage = payload.get("storage")
    if trajectory is not None or storage is not None:
        trajectory = require_object(trajectory or {}, "/payload/trajectory")
        storage = require_object(storage or {}, "/payload/storage")
        root = trajectory.get("state_root", storage.get("root", payload.get("state_root")))
        trajectory_id = trajectory.get("trajectory_id")
        if root is None or trajectory_id is None:
            raise StableError("FIELD_REQUIRED", "trajectory recording requires state_root and trajectory_id", "/payload/trajectory")
        store = TrajectoryStore(str(root))
        trajectory_refs: list[dict[str, Any]] = []

        def record_event(command: str, event_result: dict[str, Any]) -> None:
            """Record the raw spacetime result so replay can recompute it exactly."""
            ref = store.record(
                str(trajectory_id), command, scene_payload, event_result,
                frame={"modality": result["modality"], "side": side},
                rule_versions={"multimodal_mapping": MULTIMODAL_MAPPING_VERSION},
            )
            trajectory_refs.append(ref)

        # merge/intersect already include their guard result; prepare_ab also
        # includes its guard.  Recording only the actual dispatched command
        # keeps every trajectory event exactly replayable by execute_operation.
        record_event("ab.prepare" if operation == "prepare" else operation, outcome)
        result["trajectory_refs"] = trajectory_refs
        result["trajectory_ref"] = trajectory_refs[-1]
        checkpoint = trajectory.get("checkpoint")
        if isinstance(checkpoint, dict) and checkpoint.get("checkpoint_id"):
            saved = store.save_checkpoint(
                str(checkpoint["checkpoint_id"]), str(trajectory_id), trajectory_refs[-1]["sequence"],
                {"operation_result": outcome, "modality": result["modality"]},
            )
            result["checkpoint_ref"] = {
                "checkpoint_id": saved["checkpoint_id"],
                "trajectory_id": saved["trajectory_id"],
                "sequence": saved["sequence"],
                "state_hash": saved["state_hash"],
            }
    return result


def multimodal_export(payload: dict[str, Any]) -> dict[str, Any]:
    """Project a mapped/collision result to a bounded summary and chunk refs.

    No raw media bytes are accepted or emitted.  Full units/source records are
    split into deterministic logical chunks; when ``storage.root`` is given,
    each chunk is persisted as one memory envelope and replaced by a memory
    reference.  Without storage, chunks remain inline with content hashes and
    JSON Pointer references, allowing a later consumer to page them explicitly
    from the supplied result.  The default projection never expands every
    original record into the top-level summary.
    """
    require_object(payload, "/payload")
    result = payload.get("result")
    if result is None:
        # Shallow projection only: selecting units/chunks below must not make
        # a second deep copy of an already materialized full result.
        result = {key: value for key, value in payload.items() if key != "storage"}
    result = require_object(result, "/payload/result")
    chunk_size = integer(payload.get("chunk_size", 64), name="chunk_size", path="/payload/chunk_size", minimum=1)
    if chunk_size > 10_000:
        raise StableError("LIMIT_EXCEEDED", "export chunk_size must not exceed 10000", "/payload/chunk_size")
    include_units = payload.get("include_units", False) is True
    units = result.get("units")
    if units is None and isinstance(result.get("outcome"), dict):
        units = result["outcome"].get("cells", [])
    units = require_array(units or [], "/payload/result/units")
    source_records = result.get("source_records", result.get("coordinate_records", []))
    if isinstance(source_records, dict) and set(source_records) <= {"a", "b"}:
        source_records = [
            {"side": role, **record}
            for role in ("a", "b") for record in require_array(source_records[role], f"/payload/result/source_records/{role}")
        ]
    source_records = require_array(source_records or [], "/payload/result/source_records")
    explicit_result_hash = payload.get("result_hash", result.get("result_hash", result.get("input_hash")))
    chunks: list[dict[str, Any]] = []
    chunk_hashes: list[str] = []
    memory_refs: list[Any] = []
    root = None
    storage = payload.get("storage")
    if storage is not None:
        storage = require_object(storage, "/payload/storage")
        root = storage.get("root", storage.get("state_root"))
        if root is None:
            raise StableError("STATE_ROOT_REQUIRED", "export storage.root is required", "/payload/storage/root")
        store = RecordStore(str(root))
    total = max(len(units), len(source_records))
    requested_export_id = payload.get("export_id")
    include_inline = root is None and payload.get("include_inline_data", False) is True
    preliminary: list[tuple[int, int, dict[str, Any], str]] = []
    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        # Hash the content without a caller-supplied export ID so the final
        # ID can cover every chunk, not merely the first chunk.
        chunk = {
            "schema_version": SCHEMA_VERSION,
            "kind": "multimodal.export_chunk",
            "chunk_index": len(preliminary),
            "range": {"start": start, "end": end, "half_open": True},
            "units": units[start:end],
            "source_records": source_records[start:end],
            "result_hash": clone(explicit_result_hash),
        }
        chunk_hash = content_hash(chunk)
        chunk_hashes.append(chunk_hash)
        preliminary.append((start, end, chunk, chunk_hash))
    manifest_hash = content_hash(chunk_hashes)
    export_id = str(requested_export_id) if requested_export_id is not None else f"export-{manifest_hash[:24]}"
    for chunk_index, (start, end, chunk, chunk_hash) in enumerate(preliminary):
        chunk["export_id"] = export_id
        # The stored/returned hash binds the final ID as well as the content.
        chunk_hash = content_hash(chunk)
        chunk["chunk_hash"] = chunk_hash
        descriptor: dict[str, Any] = {
            "chunk_index": chunk_index,
            "start": start,
            "end": end,
            "count": end - start,
            "chunk_hash": chunk_hash,
            "inline_path": f"/inline_chunks/{chunk_index}" if include_inline else None,
            "status": "stored" if root is not None else "inline" if include_inline else "hash_only",
        }
        if root is not None:
            envelope = {
                "schema_version": SCHEMA_VERSION,
                "kind": "memory.multimodal_export_chunk",
                "id": f"{export_id}-chunk-{chunk_index}",
                "payload": chunk,
                "extensions": {"export_id": export_id, "chunk_index": chunk_index},
            }
            appended = store.append_memory(envelope, source="multimodal.export", idempotency_key=f"{export_id}:{chunk_index}")
            descriptor["memory_ref"] = clone(appended["memory_ref"])
            memory_refs.append(clone(appended["memory_ref"]))
        else:
            descriptor["data"] = clone(chunk) if include_inline else None
        chunks.append(descriptor)
    manifest_hash = content_hash([descriptor["chunk_hash"] for descriptor in chunks])
    checkpoint_ref = result.get("checkpoint_ref")
    if checkpoint_ref is None and isinstance(result.get("chunking"), dict):
        checkpoint = result["chunking"].get("checkpoint")
        if isinstance(checkpoint, dict):
            checkpoint_ref = {
                "kind": "multimodal.mapping_checkpoint",
                "state_hash": checkpoint.get("state_hash"),
                "next_chunk_index": checkpoint.get("next_chunk_index"),
                "complete": checkpoint.get("complete"),
            }
    summary_keys = (
        "modality", "modalities", "side", "cell_count", "status", "operation",
        "guard", "preparation", "failure", "general_collision_status",
        "source_preserved", "mapping_status", "semantic_mapping_status",
        "direction_mapping_status", "high_dimension_status", "decoded_input_only",
        "source_ref", "record_id", "record_version", "checksum", "checksum_status",
    )
    summary = {key: clone(result[key]) for key in summary_keys if key in result}
    if isinstance(result.get("outcome"), dict):
        outcome = result["outcome"]
        summary["outcome_summary"] = {
            key: clone(outcome[key]) for key in (
                "status", "applied", "merge_performed", "count", "conflict_count",
                "stopped_reason", "incomplete", "formula_status", "general_collision_status",
            ) if key in outcome
        }
    export = {
        "schema_version": SCHEMA_VERSION,
        "kind": "multimodal.export",
        "export_id": export_id,
        "source_result_hash": clone(explicit_result_hash),
        "chunk_manifest_hash": manifest_hash,
        "summary": summary,
        "unit_count": len(units),
        "source_record_count": len(source_records),
        "chunk_size": chunk_size,
        "chunk_count": len(chunks),
        "chunks": chunks,
        "memory_refs": memory_refs,
        "checkpoint_ref": clone(checkpoint_ref),
        "trajectory_ref": clone(result.get("trajectory_ref")),
        "view": {
            "projection": "summary_plus_chunk_refs",
            "full_units_in_summary": False,
            "units_included": include_units,
            "expand_request": "select a chunk by index or memory_ref; no implicit full expansion",
            "json_serializable": True,
        },
        "raw_media_included": False,
        "summary_expands_all_records": False,
        "deep_copy_of_full_result": False,
        "record_payloads_included_in_chunks": True,
        "lazy_source_pagination": False,
    }
    if include_units:
        export["units"] = clone(units)
    if root is None and payload.get("include_inline_data", False) is True:
        export["inline_chunks"] = [descriptor.pop("data") for descriptor in chunks]
    return export


_LANGUAGE_RULE_VERSION = "deterministic-language-slots-v1"
_LANGUAGE_CATEGORIES: dict[str, tuple[tuple[str, ...], str, str]] = {
    "order": (("首先", "先", "然后", "接着", "随后", "最后", "刚才", "后面", "之前", "之后", "第一步", "第二步"), "time.order", "time_order_candidate"),
    "direction": (("上", "下", "左", "右", "前", "后", "进来", "出去", "进入", "退出"), "ab.direction", "direction_candidate"),
    "hierarchy": (("木", "林", "森", "小层级", "中层级", "大层级", "小范围", "同范围", "大范围"), "space.hierarchy", "hierarchy_candidate"),
    "degree": (("有点", "稍微", "很", "非常", "十分", "加深", "减弱", "增强", "降低"), "space.coefficient", "degree_candidate"),
}
_NUMBER_WORDS = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_QUANTITY_UNITS = ("个", "项", "条", "次", "帧", "秒", "毫秒", "分钟", "小时", "米", "厘米", "毫米", "千克", "克", "像素", "层", "步", "天", "日")
_QUANTITY_UNIT_RE = re.compile("|".join(re.escape(unit) for unit in sorted(_QUANTITY_UNITS, key=len, reverse=True)))
_ENTITY_POS = {"名词", "实体", "地点", "object", "noun", "nr", "ns", "nt", "nz"}
_NON_DIRECTION_CONTEXTS = {"下": ("放下", "掉下", "停下", "留下", "坐下")}


def _token_pos(token: dict[str, Any]) -> set[str]:
    """Return declared POS candidates without inventing a noun tag."""
    values = token.get("pos_candidates", [])
    if not isinstance(values, list):
        values = []
    if token.get("pos") is not None:
        values = [*values, token.get("pos")]
    return {str(value).lower() for value in values if value is not None}


def _quantity_at(text: str, start: int) -> tuple[int, str, str] | None:
    """Parse one small Arabic/Chinese quantity and its explicit unit."""
    match = re.match(r"([0-9]+|[一二两三四五六七八九十]+)\s*", text[start:])
    if not match or match.end() == len(text[start:]):
        return None
    raw_number = match.group(1)
    unit_match = _QUANTITY_UNIT_RE.match(text, start + match.end())
    if not unit_match:
        return None
    raw_unit = unit_match.group(0)
    value = int(raw_number) if raw_number.isdigit() else _NUMBER_WORDS.get(raw_number)
    if value is None:
        return None
    end = unit_match.end()
    return value, raw_unit, text[start:end]


AXIS_DIRECTION_WORDS = {
    "右": (0, 1), "right": (0, 1),
    "左": (0, -1), "left": (0, -1),
    "上": (1, 1), "up": (1, 1),
    "下": (1, -1), "down": (1, -1),
    "前": (2, 1), "front": (2, 1), "forward": (2, 1),
    "后": (2, -1), "back": (2, -1),
}


def map_axis_profile(payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve SUP-70-07 modality axes without flipping or broadcasting.

    Text ticks are token indices, image rows/columns are y/x aliases without an
    automatic flip, audio/video keep an explicit tick axis, and ``上/下`` needs
    an explicit profile sign whenever space versus frequency is ambiguous.
    """
    payload = require_object(payload, "/payload")
    modality = payload.get("modality")
    if modality not in {"text", "image", "audio", "video"}:
        raise StableError("MODALITY_UNKNOWN", "modality must be text, image, audio or video", "/payload/modality")
    profile = payload.get("axis_profile", payload.get("profile", {}))
    profile = require_object(profile, "/payload/axis_profile")
    profile_id = profile.get("profile_id", profile.get("id"))
    if profile_id is not None:
        profile_id = require_string(profile_id, "/payload/axis_profile/profile_id", allow_empty=False)
    sample_rate = _positive_rate(profile.get("sample_rate"), "/payload/axis_profile/sample_rate", "sample_rate")
    frame_rate = _positive_rate(profile.get("frame_rate"), "/payload/axis_profile/frame_rate", "frame_rate")
    warnings: list[dict[str, Any]] = []
    direction_word = payload.get("direction")
    if direction_word is not None:
        direction_word = require_string(direction_word, "/payload/direction", allow_empty=False)
    direction = None
    coordinate = None
    if modality == "text":
        text_length = payload.get("length")
        if text_length is None:
            raw_text_shape = payload.get("shape")
            if isinstance(raw_text_shape, list) and raw_text_shape:
                text_length = raw_text_shape[0]
        dimension, shape = 1, [0 if text_length is None else integer(text_length, name="length", path="/payload/length", minimum=0)]
        axis_names = ["t"]
        unit, tick_step = "token", 1
        if direction_word is not None:
            raise StableError("DIRECTION_UNKNOWN", "text ticks do not have spatial directions", "/payload/direction")
    elif modality == "image":
        raw_shape = payload.get("shape", [1, 1])
        raw_shape = require_array(raw_shape, "/payload/shape")
        if len(raw_shape) != 2:
            raise StableError("SHAPE_INCOMPATIBLE", "image shape requires [height, width]", "/payload/shape")
        shape = [integer(value, name="shape", path=f"/payload/shape/{index}", minimum=1) for index, value in enumerate(raw_shape)]
        order = profile.get("axis_order", ["x", "y"])
        order = require_array(order, "/payload/axis_profile/axis_order")
        axis_names = [_axis_family(require_string(name, "/payload/axis_profile/axis_order")) for name in order]
        if axis_names != ["x", "y"]:
            raise StableError("SHAPE_INCOMPATIBLE", "image axis_order must be x,y (row/column alias only)", "/payload/axis_profile/axis_order")
        dimension, unit, tick_step = 2, "pixel", 1
        raw_pixel = payload.get("pixel", [0, 0])
        raw_pixel = require_array(raw_pixel, "/payload/pixel")
        if len(raw_pixel) != 2:
            raise StableError("PIXEL_INVALID", "pixel requires [row, column]", "/payload/pixel")
        row = integer(raw_pixel[0], name="row", path="/payload/pixel/0", minimum=0, maximum=shape[0] - 1)
        column = integer(raw_pixel[1], name="column", path="/payload/pixel/1", minimum=0, maximum=shape[1] - 1)
        # row/column are y/x aliases; no automatic row-number flip.
        coordinate = [column, row]
        if direction_word in {"上", "下", "up", "down"}:
            positive_y = profile.get("positive_y", profile.get("y_positive"))
            if positive_y not in {"up", "down"}:
                raise StableError(
                    "TARGET_AMBIGUOUS", "image 上/下 requires an explicit profile positive_y sign",
                    "/payload/axis_profile/positive_y",
                )
            axis_index, sign = 1, (1 if direction_word in {"上", "up"} else -1)
            if positive_y == "down":
                sign = -sign
            direction = {"word": direction_word, "axis_index": axis_index, "axis_name": "y", "sign": sign}
        elif direction_word in {"左", "右", "left", "right"}:
            axis_index, sign = AXIS_DIRECTION_WORDS[direction_word]
            direction = {"word": direction_word, "axis_index": axis_index, "axis_name": "x", "sign": sign}
        elif direction_word is not None:
            raise StableError("DIRECTION_UNKNOWN", "image direction must be 上/下/左/右", "/payload/direction")
    elif modality == "audio":
        declared = profile.get("axis_order")
        frequency_axis = profile.get("frequency_axis") is True
        if declared is None:
            declared = ["tick", "frequency"] if frequency_axis else ["tick"]
        declared = require_array(declared, "/payload/axis_profile/axis_order")
        axis_names = [require_string(name, "/payload/axis_profile/axis_order") for name in declared]
        dimension = len(axis_names)
        unit = "tick" if dimension == 1 else ("tick" if axis_names[0] in {"tick", "t"} else "unknown")
        tick_step = 1
        shape = payload.get("shape")
        if shape is not None:
            raw_audio_shape = require_array(shape, "/payload/shape")
            if len(raw_audio_shape) != dimension:
                raise StableError("SHAPE_INCOMPATIBLE", "audio shape rank must match the axis order", "/payload/shape")
            shape = [
                integer(value, name="shape", path=f"/payload/shape/{index}", minimum=1)
                for index, value in enumerate(raw_audio_shape)
            ]
        if direction_word in {"上", "下", "up", "down"}:
            if not frequency_axis:
                raise StableError(
                    "TARGET_AMBIGUOUS", "audio 上/下 requires an explicit frequency axis; space and frequency must not mix",
                    "/payload/axis_profile/frequency_axis",
                )
            direction = {
                "word": direction_word, "axis_index": 1, "axis_name": "f",
                "sign": 1 if direction_word in {"上", "up"} else -1,
            }
        elif direction_word is not None:
            raise StableError("DIRECTION_UNKNOWN", "audio direction must be 上/下 with a frequency axis", "/payload/direction")
        if payload.get("physical_time") is True and sample_rate is None:
            raise StableError("SAMPLE_RATE_INVALID", "physical time requires a declared sample_rate", "/payload/axis_profile/sample_rate")
    elif modality == "video":
        axis_names = ["t", "y", "x"]
        dimension, unit, tick_step = 3, "tick", 1
        raw_shape = payload.get("shape")
        if raw_shape is None:
            shape = None
        else:
            raw_video_shape = require_array(raw_shape, "/payload/shape")
            if len(raw_video_shape) != 3:
                raise StableError("SHAPE_INCOMPATIBLE", "video shape requires [frames, height, width]", "/payload/shape")
            shape = [
                integer(value, name="shape", path=f"/payload/shape/{index}", minimum=1)
                for index, value in enumerate(raw_video_shape)
            ]
        if payload.get("physical_time") is True and frame_rate is None:
            raise StableError("SAMPLE_RATE_INVALID", "physical time requires a declared frame_rate", "/payload/axis_profile/frame_rate")
        if direction_word is not None:
            if direction_word not in AXIS_DIRECTION_WORDS:
                raise StableError("DIRECTION_UNKNOWN", "video direction must be 上/下/左/右/前/后", "/payload/direction")
            axis_index, sign = AXIS_DIRECTION_WORDS[direction_word]
            if axis_index >= dimension:
                raise StableError("DIRECTION_UNKNOWN", "video direction is outside the 3-axis frame", "/payload/direction")
            if direction_word in {"前", "后", "front", "back", "forward"}:
                raise StableError("DIRECTION_UNKNOWN", "frame displacement is only along the tick axis", "/payload/direction")
            direction = {"word": direction_word, "axis_index": axis_index, "axis_name": axis_names[axis_index], "sign": sign}
    else:  # pragma: no cover - guarded by the modality check above
        raise StableError("MODALITY_UNKNOWN", "modality must be text, image, audio or video", "/payload/modality")
    cross_modal = payload.get("cross_modal")
    cross_modal_result = None
    if cross_modal is not None:
        cross_modal = require_object(cross_modal, "/payload/cross_modal")
        required = ("source_axis", "target_axis")
        if any(key not in cross_modal for key in required) or cross_modal.get("sample_rate") in (None, ""):
            raise StableError(
                "SPEC_REQUIRED", "cross-modal mapping requires explicit source_axis, target_axis and sample conversion",
                "/payload/cross_modal",
            )
        cross_modal_result = {
            "source_axis": require_string(cross_modal["source_axis"], "/payload/cross_modal/source_axis", allow_empty=False),
            "target_axis": require_string(cross_modal["target_axis"], "/payload/cross_modal/target_axis", allow_empty=False),
            "sample_rate": _positive_rate(cross_modal.get("sample_rate"), "/payload/cross_modal/sample_rate", "sample_rate"),
            "implicit_broadcast": False,
            "implicit_interpolation": False,
        }
    if profile.get("sample_rate") is None and modality in {"audio", "video"}:
        warnings.append({"code": "SAMPLE_RATE_MISSING", "message": "sample/frame rate is missing but only affects physical time conversion"})
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "axis.profile_mapping",
        "modality": modality,
        "dimension": dimension,
        "shape": shape,
        "axis_names": axis_names,
        "unit": unit,
        "tick_step": tick_step,
        "profile_id": profile_id,
        "coordinate": coordinate,
        "direction": direction,
        "sample_rate": sample_rate,
        "sample_rate_status": "provided" if sample_rate is not None else ("not_applicable" if modality == "text" else "missing"),
        "frame_rate": frame_rate,
        "frame_rate_status": "provided" if frame_rate is not None else ("not_applicable" if modality != "video" else "missing"),
        "cross_modal": cross_modal_result,
        "implicit_broadcast": False,
        "implicit_interpolation": False,
        "warnings": warnings,
        "formula_status": "defined_axis_profile_sup_v1",
    }


def _mapping_priority(candidate: dict[str, Any]) -> int:
    """Return the SUP-70-02 evidence priority of one mapping candidate."""
    if candidate.get("status") == "explicit":
        return 3
    if candidate.get("model_version"):
        return 2 if candidate.get("confirmed") else 0
    if candidate.get("confidence") == "deterministic_lexical":
        return 1
    return 2


def _normalized_mapping(candidate: dict[str, Any]) -> dict[str, Any]:
    """Project one candidate onto the TXT-R3 mapping record shape."""
    source = candidate.get("source") or {}
    value = candidate.get("value")
    value_or_ref = value if value is not None else candidate.get("value_or_ref", candidate.get("ref"))
    unit = candidate.get("unit")
    evidence: list[dict[str, Any]] = []
    if source.get("rule"):
        evidence.append({"rule_id": source["rule"], "rule_version": source.get("rule_version")})
    if candidate.get("model_version"):
        evidence.append({"model_version": candidate["model_version"]})
    if candidate.get("evidence_rule"):
        evidence.append({"rule_id": candidate["evidence_rule"]})
    return {
        "text_span": {
            "start": source.get("start"), "end": source.get("end"), "text": source.get("text"),
        },
        "token_index": source.get("token_index"),
        "target_slot": candidate.get("target_slot"),
        "value_or_ref": clone(value_or_ref),
        "unit": clone(unit),
        "confidence": candidate.get("confidence"),
        "evidence": evidence,
        "priority": _mapping_priority(candidate),
        "status": candidate.get("status"),
        "adoptable": candidate.get("slot_status") != "candidate_requires_explicit_target",
        "missing_reason": "unit_missing" if value_or_ref is not None and unit is None else None,
    }


def _adopt_mappings(mappings: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select the highest-priority mapping per slot, preserving conflicts."""
    by_slot: dict[str, list[dict[str, Any]]] = {}
    for mapping in mappings:
        slot = mapping.get("target_slot")
        if slot not in SIX_SLOTS or mapping.get("value_or_ref") is None:
            continue
        if mapping.get("priority") == 0 or not mapping.get("adoptable", True):
            # External model output stays a candidate until confirmed, and an
            # unbound quantity stays a candidate until its target is explicit.
            continue
        by_slot.setdefault(slot, []).append(mapping)
    adopted: dict[str, Any] = {}
    questions: list[dict[str, Any]] = []
    for slot in SIX_SLOTS:
        items = by_slot.get(slot)
        if not items:
            adopted[slot] = None
            continue
        top_priority = max(item["priority"] for item in items)
        top_items = [item for item in items if item["priority"] == top_priority]
        distinct = {canonical_json(item["value_or_ref"]) for item in top_items}
        if len(distinct) > 1:
            adopted[slot] = None
            questions.append({
                "code": "TARGET_AMBIGUOUS", "reason": "same_priority_slot_conflict",
                "field": slot, "candidates": [clone(item["value_or_ref"]) for item in top_items],
                "question": f"{slot} 存在同级多个候选，请确认采用哪一个。",
            })
        else:
            winner = top_items[0]
            adopted[slot] = {
                "value_or_ref": clone(winner["value_or_ref"]),
                "unit": clone(winner["unit"]),
                "priority": top_priority,
                "evidence": clone(winner["evidence"]),
                "missing_reason": winner.get("missing_reason"),
            }
    return adopted, questions


def map_language_scene(payload: dict[str, Any]) -> dict[str, Any]:
    """Map explicit language evidence to candidate spacetime slots.

    The mapper is intentionally conservative:

    * order words become time/step ordering evidence, not a causal chain;
    * entities stay in object/POS/description slots unless an explicit number,
      unit and target make a six-slot value well supported;
    * directions remain A/B direction candidates until source-vs-movement vs
      collision-face role is unambiguous;
    * hierarchy/degree produce comparison/coefficient candidates only and
      never fabricated numeric multipliers;
    * ambiguous referents/directions produce ``must_clarify`` questions.
    """
    payload = require_object(payload, "/payload")
    text = require_string(payload.get("text", payload.get("original_text")), "/payload/text")
    raw_tokens = payload.get("tokens")
    if raw_tokens is None:
        raw_tokens = [{"text": char, "start": index, "end": index + 1} for index, char in enumerate(text)]
    tokens = require_array(raw_tokens, "/payload/tokens")
    offsets = codepoint_offsets(text)
    candidates: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    six_slots = {name: {"value": None, "status": "missing", "evidence": [], "candidate_only": True} for name in SIX_SLOTS}
    entities: list[dict[str, Any]] = []
    sequence: list[dict[str, Any]] = []
    quantities: list[dict[str, Any]] = []
    used_spans: set[tuple[int, int]] = set()

    def evidence(token: dict[str, Any], start: int, end: int, rule: str) -> dict[str, Any]:
        """Build one source span with token and parser provenance."""
        return {
            "text": text[start:end], "start": start, "end": end,
            "utf8_start": offsets[start], "utf8_end": offsets[end],
            "token_index": token.get("index"), "token_id": token.get("token_id"),
            "rule_version": _LANGUAGE_RULE_VERSION, "rule": rule,
        }

    def add_category(category: str, target_slot: str, token: dict[str, Any], start: int, end: int, **extra: Any) -> None:
        """Append one deterministic candidate and optional slot evidence."""
        rule = f"lexical.{category}.v1"
        source = evidence(token, start, end, rule)
        candidate = {
            "category": category,
            "target_slot": target_slot,
            "status": "candidate",
            "value": extra.pop("value", None),
            "confidence": "deterministic_lexical",
            "source": source,
            "input_path": f"/payload/text[{start}:{end}]",
            **clone(extra),
        }
        candidates.append(candidate)
        if category == "order":
            sequence.append(candidate)
        if category == "quantity":
            quantities.append(candidate)
        if target_slot in six_slots and category == "quantity" and candidate.get("slot_status") == "supported":
            six_slots[target_slot].update({
                "value": candidate["value"], "status": "candidate_value",
                "evidence": [source], "unit": candidate.get("unit"),
                "basis": "explicit_number_unit_and_target",
            })

    token_spans: list[tuple[dict[str, Any], int, int, str]] = []
    for index, raw_token in enumerate(tokens):
        token = require_object(raw_token, f"/payload/tokens/{index}")
        token_text = token.get("text")
        if not isinstance(token_text, str):
            continue
        start = token.get("start")
        end = token.get("end")
        if start is None or end is None:
            found = text.find(token_text)
            if found < 0:
                raise StableError("SPAN_INVALID", "token without offsets cannot be located in source text", f"/payload/tokens/{index}")
            start, end = found, found + len(token_text)
        start = integer(start, minimum=0, maximum=len(text), path=f"/payload/tokens/{index}/start")
        end = integer(end, minimum=start, maximum=len(text), path=f"/payload/tokens/{index}/end")
        if text[start:end] != token_text:
            raise StableError("TOKEN_TEXT_MISMATCH", "language token text must match its source span", f"/payload/tokens/{index}")
        token_spans.append((token, start, end, token_text))

    lexical_matches = []
    for token, start, _end, token_text in token_spans:
        for category, (words, target_slot, _) in _LANGUAGE_CATEGORIES.items():
            for word in words:
                for match in re.finditer(re.escape(word), token_text):
                    absolute_start = start + match.start()
                    if category == "direction" and any(
                        text.startswith(phrase, absolute_start - len(phrase) + 1)
                        for phrase in _NON_DIRECTION_CONTEXTS.get(word, ())
                    ):
                        continue
                    lexical_matches.append({
                        "category": category, "target_slot": target_slot, "word": word,
                        "start": start + match.start(), "end": start + match.end(), "token": token,
                    })
    # Longest explicit phrase wins; at equal spans order evidence takes
    # precedence over the single directional character inside “然后/后面”.
    category_priority = {"order": 0, "degree": 1, "hierarchy": 2, "direction": 3}
    lexical_matches.sort(key=lambda item: (
        item["start"], -(item["end"] - item["start"]),
        category_priority[item["category"]], item["word"],
    ))
    selected_matches = []
    for match in lexical_matches:
        if any(match["start"] < chosen["end"] and match["end"] > chosen["start"] for chosen in selected_matches):
            continue
        selected_matches.append(match)
    selected_matches.sort(key=lambda item: (item["start"], item["category"], item["word"]))
    for match in selected_matches:
        category = match["category"]
        word = match["word"]
        word_start, word_end = match["start"], match["end"]
        token = match["token"]
        extra: dict[str, Any] = {}
        if category == "direction":
            vector = {
                "上": (0, 1, 0), "下": (0, -1, 0), "左": (-1, 0, 0),
                "右": (1, 0, 0), "前": (0, 0, 1), "后": (0, 0, -1),
            }.get(word)
            role = payload.get("direction_role")
            if role not in {"source_movement", "intrusion_face", None}:
                raise StableError("INPUT_INVALID", "direction_role must be source_movement or intrusion_face", "/payload/direction_role")
            extra.update({"direction": word, "vector": list(vector) if vector else None,
                          "role": role or "ambiguous", "role_status": "resolved_by_context" if role else "must_clarify"})
            if role is None:
                questions.append({"code": "TARGET_AMBIGUOUS", "reason": "direction_role_ambiguous", "field": "direction_role",
                                  "question": f"“{word}”表示来源移动方向还是 A/B 碰撞面方向？",
                                  "source": evidence(token, word_start, word_end, "lexical.direction.v1")})
        elif category == "hierarchy":
            level = {"木": "small", "林": "same", "森": "large", "小层级": "small", "小范围": "small",
                     "中层级": "same", "同范围": "same", "大层级": "large", "大范围": "large"}.get(word)
            extra.update({"hierarchy": level, "numeric_value": None, "numeric_value_status": "not_inferred"})
        elif category == "degree":
            extra.update({"strength": word, "multiplier": None, "multiplier_status": "SPEC_REQUIRED_confirmed_mapping_needed"})
        elif category == "order":
            extra.update({"order_value": word, "causal_link": False, "chain_status": "language_order_only"})
        add_category(category, match["target_slot"], token, word_start, word_end, **extra)
        used_spans.add((word_start, word_end))

    for token, start, end, token_text in token_spans:
        if any(start < used_end and end > used_start for used_start, used_end in used_spans):
            continue
        pos = _token_pos(token)
        word_type = str(token.get("word_type", "")).lower()
        if pos & _ENTITY_POS or word_type in {"noun", "entity", "place", "person", "object"}:
            entity = {
                "category": "entity", "target_slot": "space.objects", "value": token_text,
                "status": "retained_as_object_not_numeric_element",
                "source": evidence(token, start, end, "entity.pos.v1"),
                "pos_candidates": sorted(pos),
                "attributes": clone(token.get("attributes", {})),
                "six_values_fabricated": False,
            }
            entities.append(entity)
            candidates.append(entity)

    # Quantities are recognized in the original text and tied to overlapping
    # token evidence.  A quantity without an explicit unit/target remains a
    # candidate and asks for clarification rather than selecting a slot.
    for match in re.finditer(r"[0-9]+|[一二两三四五六七八九十]+", text):
        parsed = _quantity_at(text, match.start())
        if parsed is None:
            continue
        value, unit, phrase = parsed
        start, end = match.start(), match.start() + len(phrase)
        if any(start < used_end and end > used_start for used_start, used_end in used_spans):
            continue
        token_index = next((index for index, token in enumerate(tokens)
                            if token.get("start") is not None and token.get("end") is not None
                            and integer(token["start"], minimum=0) <= start < integer(token["end"], minimum=0)), None)
        token = tokens[token_index] if token_index is not None else {"index": None, "token_id": None}
        if unit in {"秒", "毫秒", "分钟", "小时", "天", "日", "次", "步", "帧"}:
            target_slot = "time_range" if unit in {"秒", "毫秒", "分钟", "小时", "天", "日"} else "time_coefficient"
            side = "time"
        elif unit in {"米", "厘米", "毫米", "千克", "克", "像素", "层", "个", "项", "条"}:
            target_slot = "space_base" if unit in {"米", "厘米", "毫米", "千克", "克", "像素"} else "space_range"
            side = "space"
        else:
            target_slot = None
            side = None
        explicit_target = payload.get("quantity_target")
        if explicit_target is None:
            explicit_target = next((item.get("slot") for item in payload.get("slot_bindings", []) or []
                                    if isinstance(item, dict) and item.get("value") == value), None)
        supported = bool(explicit_target and explicit_target == target_slot)
        if target_slot is None:
            questions.append({"code": "TARGET_AMBIGUOUS", "reason": "quantity_unit_ambiguous", "field": "quantity_target",
                              "question": f"数量“{phrase}”的单位应映射到哪个时间/空间分量？",
                              "source": evidence(token, start, end, "lexical.quantity.v1")})
        elif not supported:
            questions.append({"code": "TARGET_AMBIGUOUS", "reason": "quantity_target_ambiguous", "field": "quantity_target",
                              "question": f"数量“{phrase}”是否填入 {target_slot}？请给出明确目标；不会按名词自动选择。",
                              "candidate_slot": target_slot,
                              "source": evidence(token, start, end, "lexical.quantity.v1")})
        add_category(
            "quantity", target_slot or "unresolved.quantity", token, start, end,
            value=value, unit=unit, phrase=phrase, side=side,
            slot_status="supported" if supported else "candidate_requires_explicit_target",
        )

    # Explicit, already-parsed numeric bindings are accepted only with a
    # declared slot and source span; they never come from a noun by themselves.
    for index, binding in enumerate(payload.get("slot_bindings", []) or []):
        item = require_object(binding, f"/payload/slot_bindings/{index}")
        slot = item.get("slot")
        if slot not in SIX_SLOTS:
            raise StableError("SIX_ELEMENT_COUNT_INVALID", "slot binding must name one of the fixed six slots", f"/payload/slot_bindings/{index}/slot")
        if "value" not in item or item["value"] is None:
            raise StableError("SIX_ELEMENT_MISSING", "explicit slot binding requires a value", f"/payload/slot_bindings/{index}/value")
        start = integer(item.get("start", 0), minimum=0, maximum=len(text), path=f"/payload/slot_bindings/{index}/start")
        end = integer(item.get("end", start), minimum=start, maximum=len(text), path=f"/payload/slot_bindings/{index}/end")
        source = {"text": text[start:end], "start": start, "end": end,
                  "utf8_start": offsets[start], "utf8_end": offsets[end],
                  "token_index": item.get("token_index"), "token_id": item.get("token_id"),
                  "rule_version": str(item.get("rule_version") or _LANGUAGE_RULE_VERSION),
                  "rule": "explicit.slot_binding.v1"}
        six_slots[slot] = {"value": clone(item["value"]), "status": "explicit_value",
                           "evidence": [source], "unit": clone(item.get("unit")),
                           "basis": "explicit_user_or_confirmed_rule_binding"}
        candidates.append({"category": "quantity", "target_slot": slot, "status": "explicit",
                           "value": clone(item["value"]), "source": source,
                           "confidence": "explicit_binding"})

    for index, raw_candidate in enumerate(payload.get("model_candidates", []) or []):
        item = require_object(raw_candidate, f"/payload/model_candidates/{index}")
        slot = item.get("target_slot", item.get("slot"))
        if slot not in SIX_SLOTS:
            raise StableError(
                "SPEC_REQUIRED", "unregistered mapping category",
                f"/payload/model_candidates/{index}/target_slot", details={"slot": slot},
            )
        model_version = require_string(item.get("model_version"), f"/payload/model_candidates/{index}/model_version", allow_empty=False)
        confirmed = item.get("confirmed") is True
        start = integer(item.get("start", 0), minimum=0, maximum=len(text), path=f"/payload/model_candidates/{index}/start")
        end = integer(item.get("end", start), minimum=start, maximum=len(text), path=f"/payload/model_candidates/{index}/end")
        source = {
            "text": text[start:end], "start": start, "end": end,
            "utf8_start": offsets[start], "utf8_end": offsets[end],
            "token_index": item.get("token_index"), "token_id": item.get("token_id"),
            "rule_version": model_version, "rule": "model.candidate.v1",
        }
        candidate = {
            "category": "model", "target_slot": slot,
            "status": "confirmed_model_candidate" if confirmed else "model_candidate",
            "value": clone(item.get("value_or_ref", item.get("value"))),
            "unit": clone(item.get("unit")),
            "model_version": model_version,
            "confidence": "external_model_candidate",
            "confirmed": confirmed,
            "source": source,
        }
        candidates.append(candidate)
        if confirmed and candidate["value"] is not None:
            six_slots[slot].update({
                "value": clone(candidate["value"]), "status": "confirmed_model_candidate",
                "evidence": [source], "unit": clone(candidate.get("unit")),
                "basis": "external_model_confirmed",
            })
    mappings = [_normalized_mapping(candidate) for candidate in candidates]
    adopted_mapping, adoption_questions = _adopt_mappings(mappings)
    for question in adoption_questions:
        if question not in questions:
            questions.append(question)
    missing = [
        {"slot": slot, "value": None, "missing_reason": "no_evidence"}
        for slot in SIX_SLOTS if adopted_mapping.get(slot) is None
    ]
    must_clarify = bool(questions)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "spacetime.mapping_candidates",
        "original_text": text,
        "mapping_version": _LANGUAGE_RULE_VERSION,
        "candidates": candidates,
        "mappings": mappings,
        "adopted_mapping": adopted_mapping,
        "missing": missing,
        "mapping_priority": ["explicit_value_unit", "registered_rule_or_confirmed_model", "ordinal_bucket", "unconfirmed_model_candidate"],
        "entities": entities,
        "order": sequence,
        "quantities": quantities,
        "six_slots": six_slots,
        "fixed_elements": list(SIX_SLOTS),
        "element_count": 6,
        "must_clarify": must_clarify,
        "clarification_questions": questions,
        "questions": questions,
        "status": "needs_clarification" if must_clarify else "candidate_mapping",
        "executable": False,
        "executable_status": "candidates_require_guard_and_explicit_operation",
        "source_preserved": True,
        "no_noun_to_six_values": True,
        "semantic_chain_status": "explicit_language_order_only_not_causal",
        "high_dimension_status": "not_inferred",
    }


_ORDINAL = re.compile(r"第\s*([0-9一二三四五六七八九十]+)\s*(?:个|项|条记录|条|区域|帧|采样)?")
_RECENT = re.compile(r"刚才那条|刚才那个|刚才|最近|那条|那个|这个值|这个|上述")
_ACTION = re.compile(r"放到|放在|放入|加到|加上|加至|减去|减到|复制到|写入|移到|移动到")


def _candidate_list(value: Any, path: str, *, require_ref: bool = True) -> list[dict[str, Any]]:
    """Normalize explicit records while retaining version and context data."""
    if value is None:
        return []
    raw_items = require_array(value, path)
    result: list[dict[str, Any]] = []
    for position, raw in enumerate(raw_items):
        item_path = f"{path}/{position}"
        if isinstance(raw, str):
            raw = {"memory_ref": raw, "id": raw}
        outer = require_object(raw, item_path)
        nested = outer.get("record", outer.get("record_ref"))
        candidate = clone(require_object(nested, f"{item_path}/record")) if isinstance(nested, dict) else clone(outer)
        for key, value in outer.items():
            if key not in {"record", "record_ref"} and key not in candidate:
                candidate[key] = clone(value)
        ref = candidate.get("memory_ref", candidate.get("record_id", candidate.get("id", candidate.get("ref"))))
        if ref is None:
            if require_ref:
                raise StableError("CANDIDATE_REF_INVALID", "candidate requires memory_ref/record_id/id/ref", item_path)
            ref = f"context:{item_path}"
            candidate["context_only"] = True
        candidate["ref"] = ref
        candidate["context_ref"] = outer.get("context_ref", item_path)
        candidate["position"] = position + 1
        index_declared = "index" in candidate or "ordinal" in candidate
        candidate.setdefault("index", position)
        candidate["index_declared"] = index_declared
        candidate["_path"] = item_path
        result.append(candidate)
    return result


def _context_candidates(payload: dict[str, Any]) -> tuple[list[dict[str, Any]], list[Any]]:
    """Read only explicitly supplied context/memory references."""
    refs: list[Any] = []
    for key in ("context_refs", "memory_refs"):
        if key in payload:
            refs.extend(clone(require_array(payload[key], f"/payload/{key}")))
    context = payload.get("context")
    raw_records: Any = []
    context_path = "/payload/context"
    if "context_records" in payload:
        raw_records = require_array(payload["context_records"], "/payload/context_records")
        context_path = "/payload/context_records"
    if isinstance(context, list):
        raw_records = [*raw_records, *context]
    elif isinstance(context, dict):
        for key in ("records", "candidates", "memory", "history"):
            if key in context:
                raw_records = [*raw_records, *require_array(context[key], f"/payload/context/{key}")]
                if "context_records" not in payload:
                    context_path = f"/payload/context/{key}"
                break
        for key in ("refs", "memory_refs"):
            if key in context:
                refs.extend(clone(require_array(context[key], f"/payload/context/{key}")))
    if "memory" in payload:
        memory = payload["memory"]
        if isinstance(memory, list):
            raw_records = [*raw_records, *memory]
        elif isinstance(memory, dict):
            for key in ("records", "candidates", "items"):
                if key in memory:
                    raw_records = [*raw_records, *require_array(memory[key], f"/payload/memory/{key}")]
                    break
    records = _candidate_list(raw_records, context_path, require_ref=False) if raw_records else []
    for index, candidate in enumerate(records):
        candidate["context_ref"] = candidate.get("context_ref") or f"{context_path}/{index}"
        refs.append(candidate["context_ref"])
    return records, refs


def _merge_candidates(*groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate the same explicit record/version without hiding versions."""
    merged: list[dict[str, Any]] = []
    seen: dict[str, dict[str, Any]] = {}
    for group in groups:
        for candidate in group:
            record_id = candidate.get("record_id", candidate.get("id"))
            version = candidate.get("record_version", candidate.get("version"))
            identity = canonical_json(["record", record_id, version] if record_id is not None else ["ref", candidate.get("memory_ref"), candidate.get("ref")])
            if identity in seen:
                existing = seen[identity]
                context_refs = existing.setdefault("context_refs", [existing.get("context_ref", existing["_path"])])
                context_refs.append(candidate.get("context_ref", candidate["_path"]))
                for key in ("current", "selected", "source_path", "target_path", "value", "items"):
                    if key not in existing and key in candidate:
                        existing[key] = clone(candidate[key])
                continue
            candidate["context_refs"] = [candidate.get("context_ref", candidate["_path"])]
            seen[identity] = candidate
            merged.append(candidate)
    return merged


def _mentions(text: str, raw_mentions: Any) -> list[dict[str, Any]]:
    """Return exact user-text spans and explicit semantic roles when supplied."""
    if raw_mentions is not None:
        items = require_array(raw_mentions, "/payload/mentions")
        output: list[dict[str, Any]] = []
        for index, raw in enumerate(items):
            if isinstance(raw, str):
                value = raw
                start = text.find(value) if value and value in text else -1
                span = [start, start + len(value)] if start >= 0 else None
                role = None
            else:
                obj = require_object(raw, f"/payload/mentions/{index}")
                value = require_string(obj.get("text", obj.get("mention", "")), f"/payload/mentions/{index}/text")
                raw_span = obj.get("span", obj.get("input_span"))
                if raw_span is None:
                    start = text.find(value) if value and value in text else -1
                    span = [start, start + len(value)] if start >= 0 else None
                else:
                    require_array(raw_span, f"/payload/mentions/{index}/span")
                    if len(raw_span) != 2:
                        raise StableError("SPAN_INVALID", "mention span must contain start/end", f"/payload/mentions/{index}/span")
                    span = [integer(raw_span[0], minimum=0, maximum=len(text), path=f"/payload/mentions/{index}/span/0"), integer(raw_span[1], minimum=0, maximum=len(text), path=f"/payload/mentions/{index}/span/1")]
                    if span[1] < span[0]:
                        raise StableError("SPAN_INVALID", "mention end precedes start", f"/payload/mentions/{index}/span")
                role = obj.get("role")
                if role not in (None, "source", "target"):
                    raise StableError("MENTION_ROLE_INVALID", "mention role must be source or target", f"/payload/mentions/{index}/role")
            output.append({"text": value, "span": span, "role": role, "kind": "explicit"})
        return output
    matches: list[tuple[int, int, str, str]] = []
    for match in _ORDINAL.finditer(text):
        matches.append((match.start(), match.end(), match.group(0), "ordinal"))
    for match in _RECENT.finditer(text):
        matches.append((match.start(), match.end(), match.group(0), "recent"))
    matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    chosen: list[tuple[int, int, str, str]] = []
    occupied: list[tuple[int, int]] = []
    for match in matches:
        start, end, _, _ = match
        if any(start < stop and end > begin for begin, stop in occupied):
            continue
        chosen.append(match)
        occupied.append((start, end))
    chosen.sort(key=lambda item: item[0])
    action = next(iter(_ACTION.finditer(text)), None)
    if not chosen:
        if action is not None and action.end() < len(text):
            start, end = action.end(), len(text)
            return [{"text": text[start:end], "span": [start, end], "role": "target", "kind": "target_clause"}]
        return [{"text": text, "span": [0, len(text)], "role": None, "kind": "recent"}]
    output = []
    for start, end, value, kind in chosen:
        role = "target" if action is not None and start >= action.end() else "source" if action is not None else None
        output.append({"text": value, "span": [start, end], "role": role, "kind": kind})
    if action is not None and not any(item["role"] == "target" for item in output) and action.end() < len(text):
        start, end = action.end(), len(text)
        output.append({"text": text[start:end], "span": [start, end], "role": "target", "kind": "target_clause"})
    return output


def _candidate_refs(candidates: list[dict[str, Any]]) -> list[Any]:
    """Return stable refs for clarification without selecting one."""
    return [candidate.get("resolved_ref", candidate["ref"]) for candidate in candidates]


def _record_id(candidate: dict[str, Any] | None) -> Any:
    """Return the first explicitly supplied record identifier."""
    if candidate is None:
        return None
    for key in ("record_id", "id"):
        if candidate.get(key) is not None:
            return candidate[key]
    return None


def _record_fields(candidate: dict[str, Any] | None) -> dict[str, Any]:
    """Expose explicit record/version/reference fields without inventing an ID."""
    empty = {"resolved_ref": None, "memory_ref": None, "record_id": None, "record_version": None, "version": None}
    if candidate is None:
        return empty
    version = candidate.get("record_version", candidate.get("version"))
    resolved_ref = None if candidate.get("context_only") else candidate["ref"]
    return {
        "resolved_ref": resolved_ref,
        "memory_ref": candidate.get("memory_ref"),
        "record_id": _record_id(candidate),
        "record_version": version,
        "version": version,
    }


def _success(mention: dict[str, Any], text: str, candidate: dict[str, Any], role: str, evidence: list[str], confidence: str, context_refs: list[Any]) -> dict[str, Any]:
    """Build a unique executable record resolution."""
    return {
        "mention": mention["text"],
        "original_text": text,
        "input_span": clone(mention["span"]),
        "role": role,
        **_record_fields(candidate),
        "target_path": clone(candidate.get("target_path")),
        "target_coordinate": clone(candidate.get("target_coordinate")),
        "candidate_refs": [candidate["ref"]],
        "candidate": clone(candidate),
        "evidence": evidence,
        "confidence_level": confidence,
        "must_clarify": False,
        "code": None,
        "question": None,
        "executable": True,
        "context_refs": clone([*context_refs, *candidate.get("context_refs", [])]),
    }


def _clarification(mention: dict[str, Any] | str, candidates: list[dict[str, Any]], question: str, code: str, text: str = "", context_refs: list[Any] | None = None) -> dict[str, Any]:
    """Build a non-guessing ambiguous/missing resolution record."""
    if isinstance(mention, str):
        mention = {"text": mention, "span": None, "role": None}
    return {
        "mention": mention["text"],
        "original_text": text,
        "input_span": clone(mention.get("span")),
        "role": mention.get("role"),
        **_record_fields(None),
        "target_path": None,
        "target_coordinate": None,
        "candidate_refs": _candidate_refs(candidates),
        "candidate_details": [{"ref": c["ref"], "record_id": c.get("record_id", c.get("id")), "record_version": c.get("record_version", c.get("version")), "index": c.get("index"), "position": c.get("position")} for c in candidates],
        "evidence": [],
        "confidence_level": "low",
        "must_clarify": True,
        "question": question,
        "code": code,
        "executable": False,
        "context_refs": clone(context_refs or []),
    }


def _select_ordinal(candidates: list[dict[str, Any]], ordinal: int) -> tuple[dict[str, Any] | None, str | None]:
    """Select by declared zero-based index or one-based position, never by fuzzy ID."""
    selected: list[dict[str, Any]] = []
    for candidate in candidates:
        if candidate.get("index") == ordinal - 1 or candidate.get("ordinal") == ordinal or (not candidate.get("index_declared") and candidate.get("position") == ordinal):
            if candidate not in selected:
                selected.append(candidate)
    if not selected and not any(c.get("index_declared") for c in candidates) and 1 <= ordinal <= len(candidates):
        selected = [candidates[ordinal - 1]]
    if len(selected) == 1:
        return selected[0], None
    if len(selected) > 1:
        return None, "TARGET_AMBIGUOUS"
    return None, "TARGET_NOT_FOUND"


def _select_recent(candidates: list[dict[str, Any]], mention: str, original_text: str = "") -> tuple[dict[str, Any] | None, str | None, list[str]]:
    """Resolve a demonstrative only through explicit current/kind/uniqueness evidence."""
    pool = candidates
    evidence: list[str] = []
    suffix = original_text[original_text.find(mention) + len(mention):] if mention in original_text else ""
    action = _ACTION.search(suffix)
    if action is not None:
        suffix = suffix[:action.start()]
    if "规则" in suffix:
        filtered = [c for c in pool if "rule" in str(c.get("kind", c.get("type", ""))).lower() or "规则" in str(c.get("kind", c.get("type", "")))]
        if filtered:
            pool = filtered
            evidence.append("explicit_rule_kind_filter")
    elif "值" in mention or "值" in suffix:
        filtered = [c for c in pool if str(c.get("kind", c.get("type", ""))) in {"value", "数值"} or "value" in c]
        if filtered:
            pool = filtered
            evidence.append("explicit_value_kind_filter")
    current = [c for c in pool if c.get("current") is True or c.get("selected") is True]
    if len(current) == 1:
        evidence.append("unique_current_reference")
        return current[0], None, evidence
    if len(current) > 1:
        return None, "TARGET_AMBIGUOUS", evidence
    latest = [c for c in pool if c.get("latest") is True or c.get("most_recent") is True]
    if len(latest) == 1:
        evidence.append("unique_latest_reference")
        return latest[0], None, evidence
    if len(pool) == 1:
        evidence.append("single_candidate")
        return pool[0], None, evidence
    return None, "TARGET_NOT_FOUND" if not pool else "TARGET_AMBIGUOUS", evidence


def _target_record(payload: dict[str, Any], candidates: list[dict[str, Any]]) -> tuple[dict[str, Any] | None, str | None]:
    """Select one target record only when the caller made it unique."""
    explicit_version = payload.get("target_record_version", payload.get("target_version"))
    if explicit_version is not None:
        candidates = [c for c in candidates if str(c.get("record_version", c.get("version"))) == str(explicit_version)]
        if not candidates:
            return None, "TARGET_NOT_FOUND"
    explicit_id = payload.get("target_record_id", payload.get("target_memory_ref"))
    if explicit_id is not None:
        selected = [c for c in candidates if str(c.get("record_id", c.get("id", c["ref"]))) == str(explicit_id) or str(c["ref"]) == str(explicit_id)]
        if len(selected) == 1:
            return selected[0], None
        return None, "TARGET_NOT_FOUND" if not selected else "TARGET_AMBIGUOUS"
    current = [c for c in candidates if c.get("current") is True or c.get("selected") is True]
    if len(current) == 1:
        return current[0], None
    if len(current) > 1:
        return None, "TARGET_AMBIGUOUS"
    if len(candidates) == 1:
        return candidates[0], None
    return None, "TARGET_NOT_FOUND" if not candidates else "TARGET_AMBIGUOUS"


def _target_data(candidate: dict[str, Any] | None, payload: dict[str, Any]) -> dict[str, Any]:
    """Return supplied target scene/record data for existence checks."""
    for key in ("target_scene", "target_data"):
        if isinstance(payload.get(key), dict):
            return require_object(payload[key], f"/payload/{key}")
    if candidate is None:
        return {}
    for key in ("scene", "target_scene", "record", "payload"):
        value = candidate.get(key)
        if isinstance(value, dict):
            return value
    return candidate


def _target_component(data: dict[str, Any], payload: dict[str, Any], text: str, ordinal: int | None = None) -> tuple[dict[str, Any], str | None, str | None]:
    """Select the target component and remember its relative path prefix."""
    component, side, evidence = _component_for_target(data, payload, text, ordinal)
    prefix: list[Any] = []
    if side is not None and data.get(side) is component and "time" in data and "space" in data:
        prefix = [side]
    return component, side, evidence, prefix


def _registered_target_items(target: dict[str, Any]) -> list[dict[str, Any]]:
    """Read explicitly registered aliases/positions; unknown names stay unmapped."""
    raw = target.get("target_items", target.get("items"))
    if raw is None:
        return []
    items = require_array(raw, "/payload/target/items")
    result = []
    for position, value in enumerate(items):
        item = require_object(value, f"/payload/target/items/{position}")
        result.append({**item, "position": item.get("position", position + 1), "index": item.get("index", position), "_path": f"/payload/target/items/{position}"})
    return result


def _component_for_target(data: dict[str, Any], payload: dict[str, Any], text: str, ordinal: int | None = None) -> tuple[dict[str, Any], str | None, str | None]:
    """Choose a target side using explicit metadata or item existence."""
    target_declaration = payload.get("target", payload.get("target_record"))
    side = payload.get("side")
    if side is None and isinstance(target_declaration, dict):
        side = target_declaration.get("side")
    if side is None:
        declared_path = payload.get("target_path")
        first = declared_path[0] if isinstance(declared_path, list) and declared_path else declared_path.split("/")[1] if isinstance(declared_path, str) and declared_path.startswith("/") else None
        if first in {"time", "space"}:
            side = first
    if side is not None and side not in {"time", "space"}:
        raise StableError("SIDE_INVALID", "side must be time or space", "/payload/side")
    if side is not None:
        component = data.get(side, data)
        return require_object(component, f"/payload/target/{side}"), side, "explicit_side"
    if "time" in data or "space" in data:
        candidates = []
        for name in ("time", "space"):
            component = data.get(name)
            if isinstance(component, dict) and ("values" in component or "cells" in component):
                candidates.append((name, component))
        if len(candidates) == 1:
            return candidates[0][1], candidates[0][0], "unique_supplied_component"
        if ordinal is not None:
            containing = []
            for name, component in candidates:
                values = component.get("values", component.get("data"))
                cells = component.get("cells")
                count = len(values) if isinstance(values, list) else len(cells) if isinstance(cells, list) else 0
                if 1 <= ordinal <= count:
                    containing.append((name, component))
            if len(containing) == 1:
                return containing[0][1], containing[0][0], "unique_component_containing_ordinal"
            if len(containing) > 1:
                raise StableError("TARGET_AMBIGUOUS", "time and space both contain the ordinal target; side is required", "/payload/side", details={"candidate_sides": [name for name, _ in containing]})
        if "区域" in text or "图像" in text or "像素" in text or "空间" in text:
            component = require_object(data.get("space", {}), "/payload/target/space")
            return component, "space", "explicit_space_language"
        if "帧" in text or "采样" in text or "音频" in text or "时间" in text:
            component = require_object(data.get("time", {}), "/payload/target/time")
            return component, "time", "explicit_time_language"
        return data, None, "side_required"
    return data, None, "unwrapped_component"


def _normalized_explicit_path(path: Any, data: dict[str, Any]) -> Any:
    """Expand a single ordinal shorthand to an executable values/data path."""
    if isinstance(path, list) and len(path) == 1 and isinstance(path[0], int):
        if isinstance(data.get("values"), list):
            return ["values", path[0]]
        if isinstance(data.get("data"), list):
            return ["data", path[0]]
    if isinstance(path, str) and re.fullmatch(r"/[0-9]+", path):
        index = int(path[1:])
        if isinstance(data.get("values"), list):
            return f"/values/{index}"
        if isinstance(data.get("data"), list):
            return f"/data/{index}"
    return path


def _relative_component_path(path: Any, side: str | None, prefix: list[Any]) -> Any:
    """Remove the scene-level time/space prefix from a verified target path."""
    if not prefix or side is None:
        return path
    if isinstance(path, list) and path and path[0] == side:
        return path[len(prefix):]
    if isinstance(path, str) and path.startswith(f"/{side}/"):
        return "/" + path[len(side) + 2:]
    return path


def _path_exists(data: dict[str, Any], path: Any) -> bool:
    """Check a concrete scalar path in supplied target data without mutation."""
    current: Any = data
    parts: list[Any]
    if isinstance(path, str):
        if path in {"", "/"} or "*" in path or ".." in path:
            return False
        parts = [part.replace("~1", "/").replace("~0", "~") for part in path.strip("/").split("/")]
    elif isinstance(path, list):
        parts = path
    else:
        return False
    for part in parts:
        if isinstance(current, dict):
            key = str(part)
            if key not in current:
                return False
            current = current[key]
        elif isinstance(current, list):
            if isinstance(part, bool):
                return False
            try:
                index = int(part)
            except (TypeError, ValueError):
                return False
            if str(index) != str(part) or index < 0 or index >= len(current):
                return False
            current = current[index]
        else:
            return False
    return not isinstance(current, (list, dict))


def _resolve_target_item(payload: dict[str, Any], text: str, mention: dict[str, Any], record: dict[str, Any] | None, context_refs: list[Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Resolve one target path or return a stable clarification descriptor."""
    data = _target_data(record, payload)
    explicit_path = payload.get("target_path", record.get("target_path") if record else None)
    coordinate = payload.get("target_coordinate", record.get("target_coordinate") if record else None)
    ordinal = _ordinal(mention["text"])
    component, side, side_evidence, prefix = _target_component(data, payload, text, ordinal)
    registry = _registered_target_items(component)
    if registry:
        selected: list[dict[str, Any]] = []
        if ordinal is not None:
            selected = [item for item in registry if item.get("index") == ordinal - 1 or item.get("position") == ordinal]
            if not selected and 1 <= ordinal <= len(registry):
                selected = [registry[ordinal - 1]]
        else:
            for item in registry:
                aliases = item.get("aliases", [item.get("label", item.get("name"))])
                if isinstance(aliases, str):
                    aliases = [aliases]
                if any(alias is not None and str(alias) in text for alias in aliases):
                    selected.append(item)
            current = [item for item in registry if item.get("current") is True]
            if not selected and len(current) == 1:
                selected = current
        if len(selected) == 1:
            item = selected[0]
            path = item.get("target_path", item.get("path"))
            if path is None:
                return None, {"code": "TARGET_NOT_FOUND", "question": "该目标登记缺少 target_path，请补充位置映射。"}
            normalized_path = _normalized_explicit_path(path, component)
            relative_path = _relative_component_path(normalized_path, side, prefix)
            data_present = any(key in component for key in ("values", "data", "cells"))
            if data_present and not _path_exists(component, relative_path):
                return None, {"code": "TARGET_NOT_FOUND", "question": "指定目标项不存在，请确认第二项或提供有效区域。"}
            return {"target_path": clone(relative_path), "target_coordinate": clone(item.get("target_coordinate", item.get("coordinate"))), "side": item.get("side", side), "evidence": ["registered_target_item"], "target_data": data, "verified": data_present}, None
        code = "TARGET_AMBIGUOUS" if selected else "TARGET_NOT_FOUND"
        question = "目标位置有多个匹配，请选择唯一区域或序号。" if selected else "找不到所指目标位置，或该位置尚未登记坐标映射；请补充明确区域。"
        return None, {"code": code, "question": question}
    if explicit_path is not None:
        invalid_path = not isinstance(explicit_path, (str, list))
        if isinstance(explicit_path, str):
            invalid_path = explicit_path in {"", "/"} or "*" in explicit_path or ".." in explicit_path
        elif isinstance(explicit_path, list):
            invalid_path = not explicit_path or any(isinstance(part, (list, dict)) for part in explicit_path)
        if invalid_path:
            raise StableError("TARGET_PATH_INVALID", "target_path must identify one non-root, non-wildcard item", "/payload/target_path")
        normalized_path = _normalized_explicit_path(explicit_path, component)
        if prefix and isinstance(normalized_path, list) and normalized_path and normalized_path[0] == side:
            relative_path = normalized_path[len(prefix):]
        elif prefix and isinstance(normalized_path, str) and normalized_path.startswith(f"/{side}/"):
            relative_path = normalized_path[len(side) + 2:]
        else:
            relative_path = normalized_path
        data_present = any(key in component for key in ("values", "data", "cells"))
        if data_present and not _path_exists(component, relative_path):
            return None, {"code": "TARGET_NOT_FOUND", "question": "指定目标路径不存在，请确认目标记录和项目。"}
        return {"target_path": clone(relative_path), "target_coordinate": clone(coordinate), "side": side, "evidence": ["explicit_target_path"], "target_data": data, "verified": data_present}, None
    if coordinate is not None:
        return None, {"code": "TARGET_NOT_FOUND", "question": "目标坐标尚未绑定到具体值路径；请提供 target_items 或 target_path 映射。"}
    if ordinal is None:
        return None, {"code": "TARGET_NOT_FOUND", "question": "“这个区域”没有唯一的坐标映射，请选择已登记区域或第二项。"}
    values = component.get("values") if isinstance(component.get("values"), list) else component.get("data")
    cells = component.get("cells")
    if isinstance(values, list):
        if ordinal < 1 or ordinal > len(values):
            return None, {"code": "TARGET_NOT_FOUND", "question": f"目标只有 {len(values)} 项，找不到第 {ordinal} 项。"}
        value = values[ordinal - 1]
        if isinstance(value, (list, dict)):
            return None, {"code": "TARGET_ITEM_INVALID", "question": "序号指向一行或一个对象，不是单个目标值；请继续指定具体项。"}
        values_key = "values" if isinstance(component.get("values"), list) else "data"
        path: Any = [values_key, ordinal - 1]
        target_coordinate = None
    elif isinstance(cells, list):
        if ordinal < 1 or ordinal > len(cells):
            return None, {"code": "TARGET_NOT_FOUND", "question": f"目标只有 {len(cells)} 个单元，找不到第 {ordinal} 项。"}
        cell = require_object(cells[ordinal - 1], f"/payload/target/cells/{ordinal - 1}")
        if "value" not in cell:
            return None, {"code": "TARGET_NOT_FOUND", "question": "目标单元没有可执行的值路径。"}
        path = ["cells", ordinal - 1, "value"]
        target_coordinate = clone(cell.get("coordinate"))
    else:
        return None, {"code": "TARGET_NOT_FOUND", "question": "目标记录没有可核对的值/单元列表，无法把第几项解析为唯一 target_path。"}
    return {
        "target_path": path,
        "target_coordinate": target_coordinate,
        "side": side,
        "side_evidence": side_evidence,
        "evidence": ["ordinal_target_item", side_evidence],
        "target_data": data,
        "verified": True,
    }, None


def _operation(payload: dict[str, Any], text: str) -> str:
    """Read an explicit operation or a narrow deterministic action verb."""
    if payload.get("op") is not None:
        return str(payload["op"])
    if re.search(r"减|subtract", text):
        return "subtract"
    if re.search(r"加|add", text):
        return "add"
    if re.search(r"复制|copy", text):
        return "copy"
    if re.search(r"放|移|写入|set|replace", text):
        return "replace"
    return "add"


def _build_mapping(payload: dict[str, Any], text: str, source: dict[str, Any] | None, target: dict[str, Any], resolved: dict[str, Any], context_refs: list[Any]) -> dict[str, Any]:
    """Build the single-target mapping consumed by the spacetime guard/apply API."""
    source_path = source.get("source_path") if source else payload.get("source_path")
    source_value = source.get("source_value", source.get("value", MISSING)) if source else payload.get("source_value", MISSING)
    if source_path is None and source is not None and source.get("source_path") is not None:
        source_path = source["source_path"]
    side = resolved.get("side") or payload.get("side")
    if side is None:
        modality = payload.get("modality", (source or {}).get("modality"))
        if modality in {"text", "audio"}:
            side = "time"
        elif modality == "image":
            side = "space"
    mapping = {
        "side": side,
        "target_path": clone(resolved["target_path"]),
        "op": _operation(payload, text),
        "allow_broadcast": False,
        "broadcast": False,
        "result_dimension": "target",
        "source_path": clone(source_path),
        "source_ref": source["ref"] if source and not source.get("context_only") else payload.get("source_ref"),
        "source_record_id": _record_id(source) if source else payload.get("source_record_id"),
        "source_version": source.get("record_version", source.get("version")) if source else payload.get("source_version"),
        "target_ref": target["ref"] if target is not None and not target.get("context_only") else payload.get("target_ref"),
        "target_record_id": _record_id(target) if target is not None else payload.get("target_record_id"),
        "target_version": target.get("record_version", target.get("version")) if target is not None else payload.get("target_version"),
        "target_coordinate": clone(resolved.get("target_coordinate")),
        "original_text": text,
        "evidence": clone(resolved.get("evidence", [])),
        "context_refs": clone(context_refs),
        "target_path_status": "verified" if resolved.get("verified") else "declared_unverified",
        "target_path_verified": bool(resolved.get("verified", resolved.get("target_path_verified"))),
    }
    if source_value is not MISSING:
        mapping["source_value"] = clone(source_value)
    return mapping


def _reference_store(payload: dict[str, Any]) -> RecordStore | None:
    """Return the explicitly configured record store, if one was supplied."""
    storage = payload.get("storage")
    if isinstance(storage, dict):
        root = storage.get("root", storage.get("state_root", storage.get("storage_root")))
    else:
        root = payload.get("state_root", payload.get("storage_root", payload.get("root")))
    return RecordStore(str(root)) if root is not None else None


def _hydrate_candidate_records(payload: dict[str, Any], *groups: list[dict[str, Any]]) -> None:
    """Fill scene/value data for explicit record IDs before target parsing.

    Candidate identity and version remain authoritative.  Missing records are
    left for the deterministic resolution stage, which reports TARGET_NOT_FOUND
    instead of substituting a default pointer.
    """
    store = _reference_store(payload)
    if store is None:
        return
    for group in groups:
        for candidate in group:
            record_id = _record_id(candidate)
            if record_id is None or any(key in candidate for key in ("scene", "target_scene", "value", "source_value", "items", "target_items", "cells")):
                continue
            category = str(candidate.get("category") or payload.get("category") or "knowledge")
            record = None
            for candidate_category in dict.fromkeys((category, "knowledge", "rule", "logic")):
                try:
                    record = store.get(candidate_category, str(record_id), candidate.get("record_version", candidate.get("version")))
                    break
                except StableError as exc:
                    if exc.code != "RECORD_NOT_FOUND":
                        raise
            if record is None:
                continue
            value = record.get("record", {})
            if isinstance(value.get("original_record"), dict):
                value = value["original_record"]
            if isinstance(value, dict):
                for key, child in value.items():
                    if key not in candidate:
                        candidate[key] = clone(child)


def _attach_resolved_records(payload: dict[str, Any], result: dict[str, Any]) -> None:
    """Read unique explicit record/version references through RecordStore.

    Only records already selected by deterministic resolution are fetched.  A
    missing explicit record/version is reported as a clarification rather than
    silently replaced by a default/current pointer.
    """
    storage = payload.get("storage")
    if isinstance(storage, dict):
        root = storage.get("root", storage.get("state_root", storage.get("storage_root")))
    else:
        root = payload.get("state_root", payload.get("storage_root", payload.get("root")))
    if root is None:
        return
    store = RecordStore(str(root))
    unified = result.get("resolution") if isinstance(result.get("resolution"), dict) else {}
    selections: list[tuple[dict[str, Any], str]] = []
    for key in ("source_record", "target_record"):
        selection = unified.get(key)
        if isinstance(selection, dict) and selection.get("record_id") is not None:
            selections.append((selection, key))
    if not selections:
        for resolution in result.get("resolutions", []):
            if not resolution.get("must_clarify") and resolution.get("record_id") is not None:
                selections.append((resolution, "record"))
    fetched: list[dict[str, Any]] = []
    for selection, role in selections:
        record_id = str(selection["record_id"])
        if selection.get("category") in {"memory"} or str(selection.get("kind", "")).startswith("memory."):
            stored = store.get_memory(memory_id=record_id)
            record = {
                "record_id": record_id,
                "record_version": selection.get("record_version"),
                "record": stored["envelope"],
                "memory_ref": stored["memory_ref"],
            }
        else:
            category = str(selection.get("category") or payload.get("category") or "knowledge")
            try:
                record = store.get(category, record_id, selection.get("record_version"))
            except StableError as exc:
                if exc.code != "RECORD_NOT_FOUND":
                    raise
                for candidate in ("rule", "logic"):
                    try:
                        record = store.get(candidate, record_id, selection.get("record_version"))
                        category = candidate
                        break
                    except StableError as candidate_exc:
                        if candidate_exc.code != "RECORD_NOT_FOUND":
                            raise
                else:
                    resolution = next((
                        item for item in result.get("resolutions", [])
                        if item.get("record_id") == selection.get("record_id")
                    ), None)
                    if resolution is not None:
                        resolution.update({
                            "must_clarify": True, "executable": False,
                            "code": "TARGET_NOT_FOUND",
                            "question": "指定 record/version 不存在，请确认明确引用。",
                        })
                        result["must_clarify"] = True
                        result["clarification_questions"].append(resolution["question"])
                    continue
        stored_value = clone(record.get("record", record))
        if isinstance(stored_value.get("original_record"), dict):
            stored_value = clone(stored_value["original_record"])
        selection["stored_record"] = stored_value
        selection["storage_ref"] = {
            key: clone(record[key]) for key in (
                "record_id", "record_version", "received_seq", "file", "offset",
                "end_offset", "length", "coordinates", "raw_sha256", "source",
            ) if key in record
        }
        selection["category"] = category
        if role in {"source_record", "target_record"}:
            unified[role] = clone(selection)
            if isinstance(unified.get("mapping"), dict):
                mapping = unified["mapping"]
                if role == "source_record":
                    if isinstance(stored_value.get("scene"), dict):
                        mapping["source_scene"] = clone(stored_value["scene"])
                        scene_space = stored_value["scene"].get("space")
                        if isinstance(scene_space, dict) and isinstance(scene_space.get("values"), list) and scene_space["values"]:
                            mapping["source_value"] = clone(scene_space["values"][0])
                    if "value" in stored_value:
                        mapping["source_value"] = clone(stored_value["value"])
                    elif "source_value" in stored_value:
                        mapping["source_value"] = clone(stored_value["source_value"])
                elif isinstance(stored_value.get("scene"), dict):
                    mapping["target_scene"] = clone(stored_value["scene"])
            if unified.get("execution") and isinstance(unified["execution"].get("payload"), dict):
                execution_payload = unified["execution"]["payload"]
                if role == "source_record" and isinstance(stored_value.get("scene"), dict):
                    execution_payload["a"] = clone(stored_value["scene"])
                if role == "target_record" and isinstance(stored_value.get("scene"), dict):
                    execution_payload["b"] = clone(stored_value["scene"])
                if "a" in execution_payload and "b" in execution_payload:
                    unified["execution"]["ready_to_execute"] = True
                    unified["execution"]["requires_scenes"] = False
                    unified["executable"] = True
                    unified["mapping"] = clone(unified.get("mapping"))
                    result["mapping"] = clone(unified.get("mapping"))
        fetched.append({"role": role, **clone(selection["storage_ref"])})
    if fetched:
        result["resolved_records"] = fetched


def _append_resolution_memory(payload: dict[str, Any], result: dict[str, Any]) -> None:
    """Automatically persist original text, context refs and resolution audit.

    ``memory=false`` is an explicit opt-out for pure adapter calls.  Replaying
    the same input with the same optional ``memory_id`` is idempotent.  Memory
    is an audit record only; it is never appended to default knowledge.
    """
    if payload.get("memory") is False or payload.get("audit_memory") is False:
        return
    storage = payload.get("storage")
    if isinstance(storage, dict):
        root = storage.get("root", storage.get("state_root", storage.get("storage_root")))
    else:
        root = payload.get("state_root", payload.get("storage_root", payload.get("root")))
    if root is None:
        return
    task_id = payload.get("task_id")
    memory_id = payload.get("resolution_memory_id") or (
        f"reference-{task_id}-{content_hash({'text': result.get('original_text'), 'context_refs': result.get('context_refs'), 'resolution': result.get('resolution')})[:24]}"
        if task_id is not None else f"reference-{content_hash(payload)}"
    )
    audit = {
        "type": "reference.resolution",
        "original_text": result.get("original_text"),
        "context_refs": clone(result.get("context_refs", [])),
        "context_records": clone(payload.get("context_records", payload.get("context"))),
        "resolution": clone(result.get("resolution")),
        "resolutions": clone(result.get("resolutions", [])),
        "mapping": clone(result.get("mapping")),
        "must_clarify": result.get("must_clarify"),
        "clarification_questions": clone(result.get("clarification_questions", [])),
        "resolved_records": clone(result.get("resolved_records", [])),
        "task_id": task_id,
        "step_id": payload.get("step_id"),
        "source": "reference.resolve",
    }
    envelope = {
        "schema_version": SCHEMA_VERSION,
        "kind": "memory.reference_resolution",
        "id": str(memory_id),
        "payload": audit,
        "extensions": {
            "task_id": task_id, "step_id": payload.get("step_id"),
            "message_id": payload.get("message_id"),
            "version": payload.get("resolution_version", "1.0.0"),
            "version_source": "reference_resolution",
            "model_called": False,
        },
    }
    store = RecordStore(str(root))
    try:
        existing = store.get_memory(memory_id=str(memory_id))
    except StableError as exc:
        if exc.code != "MEMORY_NOT_FOUND":
            raise
        ref = store.append_memory(envelope, source="reference.resolve")["memory_ref"]
    else:
        if canonical_json(existing["envelope"]) != canonical_json(envelope):
            raise StableError("MEMORY_ID_CONFLICT", "resolution memory_id has different content", "/payload/resolution_memory_id")
        ref = existing["memory_ref"]
    result["memory_ref"] = ref
    result["memory_refs"] = [ref]
    result["automatic_memory_audit"] = True


def resolve_references(payload: dict[str, Any]) -> dict[str, Any]:
    """Resolve deterministic record/version/target references without guessing.

    Ordinals can select records or, in an explicit action clause, one target
    item.  Demonstratives require a unique current/latest/kind-qualified or
    sole candidate.  Ambiguity and missing targets are returned as structured
    clarifications while preserving the original text and context pointers.
    """
    payload = require_object(payload, "/payload")
    text = require_string(payload.get("text", payload.get("original_text", payload.get("mention", ""))), "/payload/text")
    raw_candidates = payload.get("candidates", payload.get("candidate_refs", []))
    candidates = _candidate_list(raw_candidates, "/payload/candidates")
    context, context_refs = _context_candidates(payload)
    candidates = _merge_candidates(candidates, context)
    if not candidates and context_refs:
        candidates = _candidate_list(context_refs, "/payload/context_refs")
    source_group = payload.get("source_candidates")
    source_candidates = _candidate_list(source_group, "/payload/source_candidates") if source_group is not None else candidates
    if source_group is not None:
        source_candidates = _merge_candidates(source_candidates, context)
    if payload.get("source_record") is not None:
        explicit_source_candidate = _candidate_list([payload["source_record"]], "/payload/source_record", require_ref=False)
        source_candidates = _merge_candidates(source_candidates, explicit_source_candidate)
    if payload.get("source_record_id") is not None:
        source_candidates = [c for c in source_candidates if str(c.get("record_id", c.get("id", c["ref"]))) == str(payload["source_record_id"]) or str(c["ref"]) == str(payload["source_record_id"])]
    if payload.get("source_record_version", payload.get("source_version")) is not None:
        source_version = payload.get("source_record_version", payload.get("source_version"))
        source_candidates = [c for c in source_candidates if str(c.get("record_version", c.get("version"))) == str(source_version)]
    target_raw = payload.get("target_candidates", payload.get("target_records", payload.get("targets")))
    if target_raw is None:
        explicit_target = payload.get("target", payload.get("target_record"))
        target_group = [explicit_target] if explicit_target is not None else []
        if not target_group and isinstance(payload.get("target_scene"), dict):
            target_group = [payload["target_scene"]]
        if not target_group and (payload.get("target_path") is not None or payload.get("target_coordinate") is not None):
            target_group = [{}]
    else:
        target_group = require_array(target_raw, "/payload/target_candidates")
    target_candidates = _candidate_list(target_group, "/payload/target", require_ref=False)
    _hydrate_candidate_records(payload, source_candidates, target_candidates)
    mentions = _mentions(text, payload.get("mentions"))
    resolutions: list[dict[str, Any]] = []
    questions: list[str] = []
    source_resolution: dict[str, Any] | None = None
    target_resolution: dict[str, Any] | None = None
    target_record: dict[str, Any] | None = None
    action_text = bool(_ACTION.search(text))
    target_payload_requested = bool(target_candidates) or "target_path" in payload or "target_coordinate" in payload

    for mention in mentions:
        ordinal = _ordinal(mention["text"])
        role = mention["role"]
        is_target = role == "target"
        if role is None and ordinal is not None and target_payload_requested and action_text:
            is_target = True
        if is_target:
            record, error = _target_record(payload, target_candidates)
            if record is None:
                code = error or "TARGET_AMBIGUOUS"
                question = "目标记录不唯一，请指定 target_record_id 或唯一 current 目标。" if code == "TARGET_AMBIGUOUS" else "目标记录不存在，请确认后重试。"
                resolution = _clarification(mention, target_candidates or candidates, question, code, text, context_refs)
            else:
                item, problem = _resolve_target_item(payload, text, mention, record, context_refs)
                if problem is not None:
                    resolution = _clarification(mention, [record], problem["question"], problem["code"], text, context_refs)
                else:
                    resolution = {
                        **_success(mention, text, record, "target", item["evidence"], "high", context_refs),
                        "target_path": clone(item["target_path"]),
                        "target_coordinate": clone(item.get("target_coordinate")),
                        "target_path_verified": bool(item.get("verified")),
                        "side": item.get("side"),
                    }
                    target_resolution = resolution
                    target_resolution["target"] = {
                        "record_id": resolution["record_id"],
                        "record_version": resolution["record_version"],
                        "memory_ref": resolution["memory_ref"],
                        "resolved_ref": resolution["resolved_ref"],
                        "target_path": clone(resolution["target_path"]),
                        "target_coordinate": clone(resolution["target_coordinate"]),
                        "side": resolution.get("side"),
                    }
                    target_record = record
            resolutions.append(resolution)
            if resolution["must_clarify"]:
                questions.append(resolution["question"])
            continue
        if ordinal is not None:
            selected, error = _select_ordinal(source_candidates, ordinal)
            evidence = ["explicit_ordinal"]
            confidence = "high"
        else:
            selected, error, evidence = _select_recent(source_candidates, mention["text"], text)
            confidence = "high" if evidence and evidence[-1] in {"unique_current_reference", "unique_latest_reference"} else "medium"
        if selected is None:
            if error == "TARGET_NOT_FOUND":
                question = f"找不到第 {ordinal} 项，请确认目标或提供更多限定。" if ordinal is not None else "所指记录不存在，请确认后提供更多限定。"
            else:
                question = "“刚才/这个”对应多个候选，请选择具体记录、版本或第二项。"
            resolution = _clarification(mention, source_candidates, question, error or "TARGET_AMBIGUOUS", text, context_refs)
            questions.append(question)
        else:
            resolution = _success(mention, text, selected, "source", evidence, confidence, context_refs)
            resolution["source"] = {**_record_fields(selected), "source_path": clone(selected.get("source_path")), "source_value": clone(selected.get("source_value", selected.get("value")))}
            if source_resolution is None:
                source_resolution = resolution
        resolutions.append(resolution)

    if source_resolution is None and not any(r["role"] == "source" for r in resolutions):
        explicit_source = payload.get("source_record")
        if explicit_source is not None:
            source = _candidate_list([explicit_source], "/payload/source_record", require_ref=False)[0]
            source_resolution = _success({"text": text, "span": [0, len(text)], "role": "source"}, text, source, "source", ["explicit_source"], "high", context_refs)
            resolutions.insert(0, source_resolution)

    mapping: dict[str, Any] | None = None
    if target_resolution is not None and target_resolution.get("target_path") is not None and source_resolution is not None and not source_resolution["must_clarify"]:
        source_candidate = next((c for c in source_candidates if c["ref"] == source_resolution["resolved_ref"]), None)
        mapping = _build_mapping(payload, text, source_candidate, target_record, target_resolution, context_refs)
        target_resolution["mapping"] = clone(mapping)
        target_resolution["executable"] = True
    elif target_resolution is not None:
        target_resolution["mapping"] = None

    must_clarify = bool(questions)
    if len([r for r in resolutions if r["role"] == "source" and not r["must_clarify"]]) > 1 and mapping is not None:
        must_clarify = True
        question = "解析出多个来源记录，无法唯一生成映射；请只保留一个来源。"
        questions.append(question)
        mapping = None
    unified: dict[str, Any] | None = None
    if not must_clarify and resolutions:
        primary = source_resolution or target_resolution or resolutions[0]
        unified = {
            "original_text": text,
            "input_span": [0, len(text)],
            "context_refs": clone(context_refs),
            **_record_fields(next((c for c in [*source_candidates, *target_candidates, *candidates] if c["ref"] == primary["resolved_ref"]), None)),
            "source_record": _record_fields(next((c for c in source_candidates if c["ref"] == source_resolution["resolved_ref"]), None)) if source_resolution else None,
            "target_record": _record_fields(target_record),
            "target_path": clone(target_resolution["target_path"]) if target_resolution else None,
            "target_coordinate": clone(target_resolution.get("target_coordinate")) if target_resolution else None,
            "side": target_resolution.get("side") if target_resolution else payload.get("side"),
            "mapping": clone(mapping),
            "evidence": sorted({item for resolution in resolutions for item in resolution["evidence"]}),
            "executable": True,
        }
        if mapping is not None and mapping.get("side") is None:
            unified["executable"] = False
            unified["execution_blocked_reason"] = "target_side_required_for_spacetime_apply"
        if mapping is not None:
            source_candidate = next((c for c in source_candidates if c["ref"] == source_resolution["resolved_ref"]), None) if source_resolution else None
            source_scene = payload.get("source_scene", source_candidate.get("scene") if source_candidate else None)
            target_scene = payload.get("target_scene", target_record.get("target_scene", target_record.get("scene")) if target_record else None)
            execution_payload = {"op": mapping["op"], "side": mapping.get("side"), "cross_dimension_mapping": clone(mapping)}
            def scene_ready(scene: Any) -> bool:
                """Check the two explicit component dimensions guard requires."""
                return isinstance(scene, dict) and all(
                    isinstance(scene.get(side), dict) and scene[side].get("dimension") not in (None, 0)
                    for side in ("time", "space")
                )

            scenes_ready = scene_ready(source_scene) and scene_ready(target_scene)
            if scenes_ready:
                execution_payload["a"] = clone(source_scene)
                execution_payload["b"] = clone(target_scene)
            unified["execution"] = {
                "command": "spacetime.cross_dimension",
                "payload": execution_payload,
                "requires_scenes": not scenes_ready,
                "ready_to_execute": scenes_ready and unified["executable"],
            }
        elif primary.get("record_id") is not None or primary.get("memory_ref") is not None:
            unified["execution"] = {
                "command": "storage.get" if primary.get("record_id") is not None else "memory.get",
                "payload": {key: clone(primary[key]) for key in ("record_id", "record_version", "memory_ref") if primary.get(key) is not None},
            }
    output = {
        "resolutions": resolutions,
        "resolution": unified,
        "mapping": clone(mapping),
        "original_text": text,
        "context_refs": clone(context_refs),
        "clarification_questions": questions,
        "must_clarify": must_clarify,
        "candidate_count": len(candidates),
        "semantic_reference_status": "deterministic_basic_only",
        "preserved": {"original_text": text, "context_refs": clone(context_refs)},
    }
    _attach_resolved_records(payload, output)
    _append_resolution_memory(payload, output)
    return output


def _ordinal(text: str) -> int | None:
    """Convert Chinese or Arabic ordinal numerals through ninety-nine."""
    match = _ORDINAL.search(text)
    if not match:
        return None
    value = match.group(1)
    if value.isdigit():
        return int(value)
    digits = {"一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
    if value == "十":
        return 10
    if "十" in value:
        left, right = value.split("十", 1)
        tens = digits.get(left, 1) if left else 1
        ones = digits.get(right, 0) if right else 0
        return tens * 10 + ones
    return digits.get(value)


INTERACTION_VIEW_VERSION = "interaction-view-v1"
SUBMISSION_COMMAND_VERSION = "task-submit-command-v1"
INTERACTION_STATE_MAP = {
    "draft": "draft",
    "validation_error": "validation_error",
    "received": "submitted",
    "queued": "submitted",
    "decomposing": "running",
    "ready": "submitted",
    "running": "running",
    "correcting": "running",
    "waiting_supplement": "waiting_supplement",
    "waiting_external": "waiting_external",
    "waiting_user": "waiting_confirmation",
    "succeeded": "completed",
    "completed": "completed",
    "failed": "failed",
    "terminated": "failed",
    "cancelled": "cancelled",
}
VIEW_COMMAND_FIELDS = {
    "task.get": ("task_id",), "task.view": ("task_id",),
    "task.submit": ("description", "task_type"),
    "task.submit.validate": ("description", "task_type"),
    "task.submit.edit": ("validation_errors",),
    "task.events": ("task_id",), "task.replay": ("task_id",),
    "task.execute": ("task_id",), "task.cancel": ("task_id", "reason?"),
    "task.terminate": ("task_id", "reason?"), "task.retry": ("task_id",),
    "task.retry_due": (), "task.receipt": ("task_id", "receipt_id", "status", "effect_id?", "step_id?"),
    "task.correct": ("task_id", "problem_key"), "task.snapshot": ("task_id", "snapshot_id"),
    "task.restore": ("snapshot_id",), "task.archive": ("task_id",),
    "task.cleanup": ("task_id",), "task.diagnostics": ("task_id",),
}


def _view_hash(prefix: str, value: Any) -> str:
    return f"{prefix}-{content_hash(value)[:24]}"


def validate_task_submission(payload: Any) -> dict[str, Any]:
    """Validate a host task draft without allocating IDs or touching storage.

    The returned normalized draft contains only portable JSON values.  It is
    deliberately stricter than the legacy direct ``submit_task`` shortcut:
    missing description/capability, unknown task types, non-integer priorities,
    overlong descriptions and unknown budget fields receive field-level errors
    before a submission command can be generated.
    """
    envelope = require_object(payload, "/payload")
    draft = require_object(envelope.get("draft", envelope), "/payload/draft")
    errors: list[dict[str, Any]] = []

    def issue(code: str, path: str, message: str, **details: Any) -> None:
        errors.append({"code": code, "path": path, "message": message, "retryable": False, "details": details})

    description = draft.get("description", draft.get("text"))
    if description is None or description == "":
        issue("FIELD_REQUIRED", "/draft/description", "description is required", missing=["description"])
    elif not isinstance(description, str):
        issue("TYPE_MISMATCH", "/draft/description", "description must be a string", expected="string", actual=type(description).__name__)
    else:
        maximum = 10_000
        if len(description) > maximum:
            issue("MAX_LENGTH", "/draft/description", "description exceeds the declared limit", maximum=maximum, actual_length=len(description))
        if "\x00" in description:
            issue("JSON_VALUE_INVALID", "/draft/description", "NUL is not allowed in a task description")
    task_type = draft.get("task_type", draft.get("capability", draft.get("command")))
    if task_type is None or task_type == "":
        issue("FIELD_REQUIRED", "/draft/task_type", "task_type or capability is required", missing=["task_type"])
    elif not isinstance(task_type, str) or not task_type.strip() or len(task_type) > 128:
        issue("INPUT_INVALID", "/draft/task_type", "task type must be a nonempty string of at most 128 characters")
    priority = draft.get("priority", 0)
    if isinstance(priority, bool) or not isinstance(priority, int):
        issue("TYPE_MISMATCH", "/draft/priority", "priority must be an integer", expected="integer", actual=type(priority).__name__)
    elif not -1_000_000 <= priority <= 1_000_000:
        issue("NUMBER_OUT_OF_RANGE", "/draft/priority", "priority is outside [-1000000,1000000]", minimum=-1_000_000, maximum=1_000_000)
    budget = draft.get("budget", {})
    if budget is None:
        budget = {}
    if not isinstance(budget, dict):
        issue("TYPE_MISMATCH", "/draft/budget", "budget must be an object")
        budget = {}
    allowed_budget = {
        "max_corrections_per_problem", "max_supplements", "max_external_effects",
        "max_total_corrections", "max_recomputed_steps", "max_steps", "max_effects",
        "base_backoff", "max_backoff", "max_attempts", "timeout_steps",
    }
    for key, value in budget.items():
        if key not in allowed_budget:
            issue("BUDGET_FIELD_UNKNOWN", f"/draft/budget/{key}", "unknown budget field", allowed=sorted(allowed_budget))
            continue
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
            issue("NUMBER_INVALID", f"/draft/budget/{key}", "budget values must be nonnegative integers or null")
    references = draft.get("logic_refs", draft.get("references", []))
    if references is None:
        references = []
    if not isinstance(references, list):
        issue("TYPE_MISMATCH", "/draft/logic_refs", "logic references must be an array")
    else:
        for index, ref in enumerate(references):
            if not isinstance(ref, (str, dict)):
                issue("SOURCE_INVALID", f"/draft/logic_refs/{index}", "a logic reference must be a record ID/version object or string")
            elif isinstance(ref, dict) and not (ref.get("record_id") or ref.get("logic_id") or ref.get("name")):
                issue("FIELD_REQUIRED", f"/draft/logic_refs/{index}", "logic reference requires record_id, logic_id or name")
    if errors:
        raise StableError(
            "SCHEMA_VALIDATION_FAILED", "task draft validation failed", "/payload/draft",
            details={"issues": errors, "field_errors": errors},
        )
    normalized = clone(draft)
    normalized["description"] = description
    normalized["task_type"] = task_type
    normalized["priority"] = priority
    normalized["budget"] = clone(budget)
    normalized["logic_refs"] = clone(references)
    return {"valid": True, "draft": normalized, "errors": [], "validation_version": "task-draft-v1"}


def build_submission_command(payload: Any, request_id: str | None = None) -> dict[str, Any]:
    """Validate first, then return a deterministic submit command/envelope.

    Repeated input and request ID produce the same ``command_id`` and command;
    no task is created.  A caller dispatches the command through the authoritative
    task.submit handler, which still performs idempotency and state checks.
    """
    validated = validate_task_submission(payload)
    draft = validated["draft"]
    request_id = request_id or draft.get("request_id") or draft.get("idempotency_key")
    if request_id is not None:
        require_string(request_id, "/payload/request_id", allow_empty=False)
    identity = {"request_id": request_id, "draft": draft}
    command_id = _view_hash("submit-cmd", identity)
    message = {
        "command": "task.submit",
        "command_id": command_id,
        "idempotency_key": draft.get("idempotency_key") or request_id or command_id,
        "request_id": request_id,
        "payload": clone(draft),
        "validation_version": validated["validation_version"],
        "authorized": False,
        "dispatch": "authoritative task.submit required",
    }
    return {**message, "valid": True, "duplicate_command_id": command_id}


def _interaction_state(task: dict[str, Any]) -> dict[str, Any]:
    raw = task.get("interaction_state")
    state = task.get("state")
    mapped = INTERACTION_STATE_MAP.get(state, "unknown")
    if raw is not None and raw != mapped:
        raise StableError("SCHEMA_VALIDATION_FAILED", "explicit interaction_state does not match task state", "/task/interaction_state", details={"issue_code": "ENUM_MISMATCH", "expected": mapped, "actual": raw})
    validation = task.get("validation_errors")
    if state == "received" and validation:
        mapped = "validation_error"
    return {
        "name": mapped,
        "task_state": state,
        "mapping_version": INTERACTION_VIEW_VERSION,
        "terminal": state in {"succeeded", "completed", "failed", "terminated", "cancelled"},
        "success": state in {"succeeded", "completed"},
        "failure": state in {"failed", "terminated"},
        "waiting": str(state or "").startswith("waiting_"),
    }


def _view_command_descriptors(task: dict[str, Any], commands: list[str], interaction: dict[str, Any]) -> list[dict[str, Any]]:
    descriptors = []
    event_position = (task.get("extensions") or {}).get("event_position") if isinstance(task.get("extensions"), dict) else task.get("event_position")
    for name in commands:
        effect_id = task.get("last_effect_id")
        command_id = _view_hash("cmd", {"task_id": task.get("task_id"), "command": name, "effect_id": effect_id, "step_id": task.get("step_id")})
        descriptors.append({
            "command": name,
            "command_id": command_id,
            "enabled": True,
            "required_fields": list(VIEW_COMMAND_FIELDS.get(name, ("task_id",))),
            "task_id": task.get("task_id"),
            "step_id": task.get("step_id"),
            "effect_id": effect_id if name == "task.receipt" else None,
            "event_position": event_position,
            "state": task.get("state"),
            "reason": "legal_for_projected_state",
            "authoritative_recheck_required": True,
        })
    return descriptors


def _decision_and_candidates(task: dict[str, Any], interaction: dict[str, Any], commands: list[str]) -> dict[str, Any]:
    capability = str(task.get("capability") or task.get("task_type") or "")
    local = capability in {"segment", "segmentation", "text.segment", "reference.resolve", "multimodal.map"} or capability.startswith(("spacetime.", "tree.", "storage."))
    candidates = [{
        "candidate_id": "capability:local" if local else "capability:external",
        "kind": "local" if local else "external",
        "capability": capability,
        "rank": 0,
        "deterministic_order": "declared_local_first_then_external_then_human",
        "processable_reason": "registered deterministic local capability" if local else "no local capability selected; host effect required",
        "missing_knowledge": [],
        "risks": [] if local else ["external_side_effect", "host_result_required"],
        "selected": True,
    }]
    error = task.get("error") if isinstance(task.get("error"), dict) else {}
    missing = error.get("missing") if isinstance(error.get("missing"), list) else []
    if missing or task.get("state") == "waiting_supplement":
        candidates.append({
            "candidate_id": "capability:knowledge-supplement", "kind": "knowledge_supplement",
            "capability": "knowledge.supplement", "rank": 1,
            "processable_reason": "required knowledge or source is missing",
            "missing_knowledge": clone(missing), "risks": ["supplement_budget"], "selected": False,
        })
    if task.get("state") == "waiting_user" or "approval" in capability or "decision" in capability:
        candidates.append({
            "candidate_id": "capability:human-decision", "kind": "human",
            "capability": "user.clarification" if task.get("state") == "waiting_user" else "external.approval",
            "rank": 2, "processable_reason": "ambiguous target or explicit human decision required",
            "missing_knowledge": clone(missing), "risks": ["human_wait", "stale_decision"], "selected": False,
        })
    state = task.get("state")
    pending = [effect for effect in task.get("pending_effects", []) if isinstance(effect, dict)]
    current_effect = next((effect for effect in reversed(pending) if effect.get("effect_id") == task.get("last_effect_id")), pending[-1] if pending else None)
    is_approval = "approval" in capability or "decision" in capability
    options = []
    if current_effect is not None and interaction["waiting"]:
        effect_id = current_effect.get("effect_id")
        if is_approval:
            options = [
                {"option_id": "approve", "decision": "approve", "command": "task.receipt", "receipt_status": "success", "result": {"approved": True}, "enabled": True},
                {"option_id": "reject", "decision": "reject", "command": "task.receipt", "receipt_status": "rejected", "enabled": True},
            ]
        elif state == "waiting_user":
            options = [
                {"option_id": "clarify", "decision": "clarify", "command": "task.receipt", "receipt_status": "clarification", "enabled": True},
                {"option_id": "cancel", "decision": "cancel", "command": "task.cancel", "enabled": "task.cancel" in commands},
            ]
        else:
            options = [{"option_id": "receipt", "decision": "submit_receipt", "command": "task.receipt", "receipt_status": "success", "enabled": True}]
        for option in options:
            option.update({"effect_id": effect_id, "step_id": current_effect.get("step_id") or task.get("step_id"), "task_id": task.get("task_id"), "expires_at": None})
    receipt_ids = {item.get("receipt_id") for item in task.get("receipts", []) if isinstance(item, dict)}
    notices = []
    if interaction["terminal"] and receipt_ids:
        notices.append({"code": "DECISION_OPTION_EXPIRED", "severity": "info", "message": "task is terminal; historical options are read-only"})
    for option in options:
        option["duplicate_decision"] = option.get("receipt_id") in receipt_ids if option.get("receipt_id") else False
    return {
        "candidates": candidates,
        "candidate_order": [item["candidate_id"] for item in candidates],
        "selection_rule": "rank_asc,candidate_id_asc; no host map iteration order",
        "human_decision": {
            "required": bool(options),
            "state": state,
            "effect": clone(current_effect),
            "options": options,
            "receipt_ids": sorted(str(item) for item in receipt_ids if item is not None),
            "notices": notices,
            "late_response_rule": "step/effect mismatch or terminal state returns late=true and never advances state",
            "duplicate_rule": "same receipt_id and fingerprint returns duplicate=true, applied=false",
        },
    }


def _event_progress(task: dict[str, Any]) -> dict[str, Any]:
    extensions = task.get("extensions") if isinstance(task.get("extensions"), dict) else {}
    raw_log = extensions.get("event_log") if isinstance(extensions.get("event_log"), list) else []
    sequences = []
    duplicates = []
    out_of_order = []
    previous = 0
    for event in raw_log:
        if not isinstance(event, dict) or event.get("event_seq") is None:
            continue
        try:
            seq = int(event["event_seq"])
        except (TypeError, ValueError):
            continue
        if seq in sequences:
            duplicates.append(seq)
        if seq < previous:
            out_of_order.append(seq)
        previous = max(previous, seq)
        sequences.append(seq)
    unique = sorted(set(sequences))
    gaps = [{"after": left, "next": right, "missing_count": right - left - 1} for left, right in zip(unique, unique[1:]) if right > left + 1]
    events = task.get("events") if isinstance(task.get("events"), list) else []
    stages = []
    for event in events:
        if not isinstance(event, dict):
            continue
        stages.append({
            "event_seq": event.get("event_seq"), "event_type": event.get("event_type"),
            "logical_time": event.get("logical_time"), "from": event.get("from"), "to": event.get("to"),
            "effect_id": event.get("effect_id"), "receipt_id": event.get("receipt_id"),
            "message_id": event.get("message_id") or event.get("task_message_id"),
            "step_id": event.get("step_id"), "task_id": event.get("task_id"),
            "run_id": event.get("run_id"), "trajectory_id": event.get("trajectory_id"),
        })
    return {
        "events": stages,
        "event_count": len(stages),
        "position": extensions.get("event_position", task.get("event_position", len(raw_log))),
        "gaps": gaps,
        "duplicate_sequences": sorted(set(duplicates)),
        "out_of_order_sequences": sorted(set(out_of_order)),
        "sequence_status": "gap" if gaps or duplicates or out_of_order else "ordered",
        "pagination": {
            "supported": True,
            "api": "TaskEngine.task_events(after_sequence,cursor,limit)",
            "default_limit": None,
            "max_limit": 1000,
            "checkpoint_field": "next_cursor",
            "state_frames_omitted_by_default": True,
        },
        "compaction": clone(extensions.get("event_compaction")),
    }


def _queue_and_path(task: dict[str, Any]) -> dict[str, Any]:
    history = [clone(item) for item in task.get("history", []) if isinstance(item, dict)]
    path = [{"sequence": item.get("logical_sequence", index + 1), "from": item.get("from"), "to": item.get("to"), "reason": item.get("reason"), "message_id": item.get("message_id")} for index, item in enumerate(history)]
    queue_rows = []
    queues = task.get("queues") if isinstance(task.get("queues"), dict) else {}
    target_message_ids = {task.get("message_id"), task.get("execution_message_id")}
    for queue_name, projection in sorted(queues.items()):
        if not isinstance(projection, dict):
            continue
        for position, message in enumerate(projection.get("messages", []), 1):
            if not isinstance(message, dict):
                continue
            if message.get("message_id") not in target_message_ids and message.get("task_id") != task.get("task_id"):
                continue
            queue_rows.append({
                "queue": queue_name, "position": position,
                "message_id": message.get("message_id"), "status": message.get("status"),
                "priority": message.get("priority"), "effective_priority": message.get("effective_priority"),
                "sequence": message.get("sequence"), "attempt": message.get("attempt"),
                "order": projection.get("message_order"),
            })
    return {
        "state_path": path,
        "state_path_reconstructable": bool(path) or task.get("state") == "received",
        "termination": {
            "terminal": task.get("state") in {"succeeded", "completed", "failed", "terminated", "cancelled"},
            "reason": task.get("terminal_reason") or ((task.get("extensions") or {}).get("cancel_reason") if isinstance(task.get("extensions"), dict) else None),
            "error": clone(task.get("terminal_error") or task.get("error")),
        },
        "queue_positions": queue_rows,
        "queue_snapshot": "task.queues deterministic aged priority,sequence,message_id projection",
    }


def _segmentation_explanation(result: dict[str, Any]) -> dict[str, Any]:
    trace = result.get("trace") if isinstance(result.get("trace"), list) else []
    by_position: dict[int, list[dict[str, Any]]] = {}
    backtracks: dict[int, list[dict[str, Any]]] = {}
    for event in trace:
        if not isinstance(event, dict) or event.get("position") is None:
            continue
        try:
            position = int(event["position"])
        except (TypeError, ValueError):
            continue
        if event.get("decision") == "backtrack":
            backtracks.setdefault(position, []).append(clone(event))
        else:
            by_position.setdefault(position, []).append(clone(event))
    units = []
    for token in result.get("tokens", []):
        if not isinstance(token, dict):
            continue
        start = token.get("start")
        candidates = by_position.get(start, []) if isinstance(start, int) else []
        selected = next((event for event in candidates if event.get("end") == token.get("end") and event.get("result") == "selected"), candidates[-1] if candidates else None)
        units.append({
            "token_id": token.get("token_id"), "text": token.get("text"),
            "input_span": {"start": start, "end": token.get("end"), "utf8_start": token.get("utf8_start"), "utf8_end": token.get("utf8_end")},
            "frequency": token.get("frequency"), "rank_frequency": token.get("rank_frequency"),
            "pos": token.get("pos"), "pos_candidates": clone(token.get("pos_candidates", [])),
            "rule_refs": clone(token.get("rule_refs", [])),
            "record_ref": {"record_id": token.get("record_id"), "record_version": token.get("record_version")} if token.get("record_id") is not None else None,
            "hit_layers": sorted({ref.split(":", 1)[0] for ref in token.get("rule_refs", []) if isinstance(ref, str)}),
            "candidates": candidates,
            "selection_reason": selected.get("reason") if selected else "final_token_path",
            "selected_rule_id": selected.get("rule_id") if selected else None,
            "backtracks": backtracks.get(start, []),
            "before_after_links": [link for link in result.get("links", []) if isinstance(link, dict) and token.get("token_id") in {link.get("from_token_id"), link.get("to_token_id")}],
        })
    return {
        "units": units,
        "tokens": clone(result.get("tokens", [])),
        "sentences": clone(result.get("sentences", [])),
        "links": clone(result.get("links", [])),
        "decision_basis": result.get("decision_basis"),
        "statistics": clone(result.get("statistics", {})),
        "source_text": result.get("text"),
        "render_format": "json",
        "host_reimplementation_required": False,
    }


def _trajectory_explanation(task: dict[str, Any], result: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    raw_trajectory = result.get("trajectory") if isinstance(result.get("trajectory"), list) else []
    steps = []
    for index, item in enumerate(raw_trajectory):
        if not isinstance(item, dict):
            item = {"value": item}
        steps.append({
            "index": index, "event_ref": item.get("event_ref") or item.get("event_hash") or item.get("sequence"),
            "checkpoint_ref": item.get("checkpoint_ref"), "direction": item.get("direction"),
            "layer": item.get("layer", {"layer_id": item.get("layer_id"), "layer_index": item.get("layer_index")}),
            "a": clone(item.get("a", item.get("side_a"))),
            "b": clone(item.get("b", item.get("side_b"))),
            "current": clone(item.get("current", item.get("state", {"hit": item.get("hit"), "coordinates": item.get("coordinates")}))),
            "conflicts": clone(item.get("conflicts", [])), "merge": clone(item.get("merge", item.get("merged"))),
            "payload": clone(item),
        })
    if not steps and (result.get("cells") or result.get("coordinates")):
        steps = [{"index": 0, "event_ref": task.get("last_effect_id"), "current": {"cells": clone(result.get("cells", [])), "coordinates": clone(result.get("coordinates"))}, "conflicts": clone(result.get("conflicts", [])), "merge": clone(result.get("merge"))}]
    chunk_size = options.get("chunk_size", 64)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or not 1 <= chunk_size <= 1000:
        raise StableError("NUMBER_OUT_OF_RANGE", "options.chunk_size must be an integer from 1 to 1000", "/payload/options/chunk_size")
    chunks = [{
        "chunk_index": start // chunk_size, "start_index": start,
        "end_index": min(start + chunk_size, len(steps)),
        "step_count": len(steps[start:start + chunk_size]),
        "summary": {"first_event_ref": steps[start]["event_ref"], "last_event_ref": steps[min(start + chunk_size, len(steps)) - 1]["event_ref"]},
        "steps": steps[start:start + chunk_size],
    } for start in range(0, len(steps), chunk_size)]
    events = task.get("events") if isinstance(task.get("events"), list) else []
    event_refs = [{"event_seq": event.get("event_seq"), "event_type": event.get("event_type")} for event in events if isinstance(event, dict)]
    return {
        "trajectory_id": (task.get("extensions") or {}).get("trajectory_id") if isinstance(task.get("extensions"), dict) else task.get("trajectory_id"),
        "steps": steps, "chunks": chunks, "chunk_size": chunk_size,
        "trajectory": clone(raw_trajectory), "hits": clone(result.get("hits", [])), "cells": clone(result.get("cells", [])),
        "step_count": len(steps), "current_step": task.get("step_id"),
        "playback": {
            "single_step": True, "play_pause": True, "drag": True,
            "index_field": "index", "event_refs": event_refs,
            "first_index": 0 if steps else None, "last_index": len(steps) - 1 if steps else None,
            "checkpoint_refs": [step["checkpoint_ref"] for step in steps if step["checkpoint_ref"]],
        },
        "stopped_reason": result.get("stopped_reason"),
        "general_collision_status": result.get("general_collision_status", "SPEC_REQUIRED"),
        "render_format": "json",
    }


def build_result_export(task: dict[str, Any], options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build a version-bound, chunkable JSON export without file download UI."""
    options = require_object(options or {}, "/payload/options")
    view = task_view(task, options=options)
    extensions = task.get("extensions") if isinstance(task.get("extensions"), dict) else {}
    result = task.get("result")
    result_version = extensions.get("result_version") or task.get("result_version")
    event_position = extensions.get("event_position", task.get("event_position"))
    task_version = content_hash({"task_id": task.get("task_id"), "event_position": event_position, "result": result, "result_version": result_version})
    expected = options.get("expected_task_version")
    if expected is not None and expected != task_version:
        raise StableError("STORAGE_VERSION_CONFLICT", "task changed after export version was issued", "/payload/options/expected_task_version", details={"expected": expected, "actual": task_version})
    chunk_size = options.get("result_chunk_size", 64)
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or not 1 <= chunk_size <= 1000:
        raise StableError("NUMBER_OUT_OF_RANGE", "result_chunk_size must be an integer from 1 to 1000", "/payload/options/result_chunk_size")
    array_field = next((key for key in ("tokens", "trajectory", "cells", "items") if isinstance(result, dict) and isinstance(result.get(key), list)), None)
    values = result.get(array_field, []) if array_field else []
    chunks = []
    if array_field and len(values) > chunk_size:
        for start in range(0, len(values), chunk_size):
            chunks.append({
                "chunk_index": start // chunk_size, "field": array_field,
                "start": start, "end": min(start + chunk_size, len(values)),
                "items": clone(values[start:start + chunk_size]),
            })
    memory_ref = extensions.get("current_memory_ref")
    if memory_ref is None:
        memory_refs = task.get("memory_refs") if isinstance(task.get("memory_refs"), list) else []
        memory_ref = memory_refs[-1] if memory_refs else None
    error_report = {"error": clone(task.get("error")), "terminal_error": clone(task.get("terminal_error")), "terminal_reason": task.get("terminal_reason"), "retry_history": clone(extensions.get("retry_history", []))}
    export = {
        "schema_version": "interaction-result-export-v1",
        "task_id": task.get("task_id"), "task_version": task_version,
        "task_state": task.get("state"), "result_version": result_version,
        "step_version": extensions.get("step_version"), "event_position": event_position,
        "final_result": clone(result) if not chunks else None,
        "result_summary": {"chunked": bool(chunks), "array_field": array_field, "item_count": len(values), "chunk_count": len(chunks)},
        "result_ref": clone(memory_ref),
        "source_refs": clone(task.get("result_refs", task.get("memory_refs", []))),
        "rule_versions": clone(extensions.get("versions", {})),
        "logic_ref": clone(extensions.get("logic_ref")),
        "trajectory": view["explanations"].get("collision"),
        "errors": error_report,
        "chunks": chunks,
        "chunk_access": "use chunks[*].start/end or rebuild with result_chunk_size; no file download semantics",
        "export_hash": None,
    }
    export["export_hash"] = content_hash(export)
    return export


def _legacy_available_commands(task: dict[str, Any]) -> list[str]:
    """Derive conservative commands for compact snapshots lacking engine view fields."""
    state = task.get("state")
    commands = ["task.get", "task.view"]
    active = {"received", "queued", "decomposing", "ready", "running", "correcting",
              "waiting_supplement", "waiting_external", "waiting_user"}
    if state in active:
        commands.extend(["task.cancel", "task.terminate", "task.correct"])
    if state not in {"completed", "terminated", "cancelled", "succeeded"}:
        commands.append("task.terminate")
    if state not in {"completed", "terminated", "cancelled", "succeeded"}:
        commands.append("task.correct")
    if state in {"queued", "ready", "decomposing"}:
        commands.append("task.execute")
    if str(state or "").startswith("waiting_"):
        commands.append("task.receipt")
    if state == "succeeded":
        commands.append("task.correct")
    if state == "failed":
        error = task.get("error") or {}
        extensions = task.get("extensions") if isinstance(task.get("extensions"), dict) else {}
        attempts = extensions.get("attempt", 0)
        policy = extensions.get("retry_policy") if isinstance(extensions.get("retry_policy"), dict) else {}
        max_attempts = policy.get("max_attempts", 3)
        next_retry_at = extensions.get("next_retry_at")
        if error.get("retryable") and attempts < max_attempts:
            if next_retry_at is not None:
                commands.append("task.retry_due")
            else:
                commands.append("task.retry")
    return list(dict.fromkeys(commands))


def task_view(task: dict[str, Any], options: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a deterministic, UI-independent interaction projection.

    The function is pure: it deep-copies all output and never changes task
    state.  Full engine projections retain their ordered event/queue fields;
    compact snapshots receive the same interaction-state and explanation rules.
    """
    task = require_object(task, "/payload/task")
    options = require_object(options or {}, "/payload/options")
    state = task.get("state")
    interaction = _interaction_state(task)
    waiting = interaction["waiting"]
    can_correct = state not in {"completed", "terminated", "cancelled", "succeeded"}
    correction_available = state not in {"completed", "terminated", "cancelled"}
    result = clone(task.get("result"))
    command_names = list(dict.fromkeys(task.get("available_commands") or task.get("commands") or _legacy_available_commands(task)))
    if state in {"draft", "validation_error"}:
        command_names = ["task.submit.validate", "task.submit"] if state == "draft" else ["task.submit.validate", "task.submit.edit"]
    if options.get("include_read_commands", True) and state not in {"draft", "validation_error"}:
        for name in ("task.get", "task.view", "task.events"):
            if name not in command_names:
                command_names.insert(2, name)
    descriptors = _view_command_descriptors(task, command_names, interaction)
    decision = _decision_and_candidates(task, interaction, command_names)
    progress = _event_progress(task)
    queue_path = _queue_and_path(task)
    explanations: dict[str, Any] = {}
    if isinstance(result, dict):
        if "tokens" in result:
            explanations["segmentation"] = _segmentation_explanation(result)
        if "trajectory" in result or "cells" in result or "coordinates" in result:
            explanations["collision"] = _trajectory_explanation(task, result, options)
    extensions = task.get("extensions") if isinstance(task.get("extensions"), dict) else {}
    error = clone(task.get("error"))
    terminal_error = clone(task.get("terminal_error"))
    waiting_reason = None
    if waiting:
        waiting_reason = {
            "code": (error or {}).get("code") or state,
            "message": (error or {}).get("message") or "host decision or effect result required",
            "missing": clone((error or {}).get("missing", [])),
            "effect_id": task.get("last_effect_id"),
            "options": decision["human_decision"]["options"],
        }
    created_at = extensions.get("created_at")
    logical_now = task.get("logical_now")
    elapsed = task.get("resource_usage", {}).get("logical_time_elapsed") if isinstance(task.get("resource_usage"), dict) else None
    if elapsed is None and isinstance(logical_now, int) and isinstance(created_at, int):
        elapsed = max(0, logical_now - created_at)
    detail = {
        "current_step": task.get("step_id") or task.get("latest_step"),
        "attempt": task.get("attempt", extensions.get("attempt", 0)),
        "retry_count": task.get("retry_count", extensions.get("retry_count", 0)),
        "logical_time_elapsed": elapsed,
        "result_ref": clone(extensions.get("current_memory_ref") or (task.get("result_refs") or task.get("memory_refs") or [None])[-1]),
        "result_refs": clone(task.get("result_refs", [])),
        "error": error,
        "terminal_error": terminal_error,
        "terminal_reason": task.get("terminal_reason"),
        "waiting_reason": waiting_reason,
        "budget": clone(task.get("budget", {})),
        "resource_usage": clone(task.get("resource_usage")),
    }
    return {
        "schema_version": INTERACTION_VIEW_VERSION,
        "task_id": task.get("task_id"),
        "root_task_id": task.get("root_task_id"),
        "parent_task_id": task.get("parent_task_id"),
        "state": state,
        "interaction_state": interaction,
        "state_label": task.get("state_label", interaction["name"]),
        "capability": task.get("capability"),
        "task_type": task.get("task_type"),
        "step_id": task.get("step_id"),
        "detail": detail,
        "can_correct": can_correct,
        "correction_available": correction_available,
        "waiting": waiting,
        "waiting_reason": waiting_reason,
        "pending_effects": clone(task.get("pending_effects", [])),
        "completed_effects": clone(task.get("completed_effects", [])),
        "result": result,
        "error": error,
        "terminal_error": terminal_error,
        "terminal_reason": task.get("terminal_reason"),
        "counts": clone(task.get("counts", {})),
        "problem_attempts": clone(task.get("problem_attempts", {})),
        "memory_refs": clone(task.get("memory_refs", [])),
        "timeline": clone(task.get("history", [])),
        "events": clone(task.get("events", task.get("event_sequence", task.get("history", [])))),
        "event_sequence": clone(task.get("event_sequence", task.get("events", task.get("history", [])))),
        "progress": progress,
        "state_path": queue_path["state_path"],
        "queue_positions": queue_path["queue_positions"],
        "termination": queue_path["termination"],
        "candidates": decision["candidates"],
        "candidate_order": decision["candidate_order"],
        "selection_rule": decision["selection_rule"],
        "human_decision": decision["human_decision"],
        "available_commands": command_names,
        "commands": command_names,
        "command_descriptors": descriptors,
        "queues": clone(task.get("queues", {})),
        "retry_due": task.get("retry_due"),
        "next_retry_at": task.get("next_retry_at", extensions.get("next_retry_at")),
        "budget": clone(task.get("budget", {})),
        "explanations": explanations,
        "export": {"api": "build_result_export", "version_bound": True, "chunkable": True},
        "host_binding": "none; standard JSON only",
        "serializable": True,
    }


def _organize_one_shift_group(payload: dict[str, Any]) -> dict[str, Any]:
    """Encode one group using signed deltas and nonnegative low remainders."""
    raw_values = require_array(payload.get("values"), "/payload/values")
    values = [integer(value, name="value", path=f"/payload/values/{index}") for index, value in enumerate(raw_values)]
    mode = payload.get("mode", "lossless")
    if mode not in {"lossless", "approximate"}:
        raise StableError("SHIFT_MODE_INVALID", "mode must be lossless or approximate", "/payload/mode")
    if not values:
        return {"mode": mode, "base": None, "shift": 0, "width": 0, "mask": 0,
                "stored": [], "remainders": [], "original_values": [],
                "original_refs": clone(payload.get("original_refs", [])),
                "approximate_storage": mode == "approximate",
                "precision_warning": None, "restored": [],
                "exact_restorable_from_remainders": True,
                "lossless_remainders_required": False, "negative_deltas": [],
                "encoding": "empty"}
    base = integer(payload["base"], name="base", path="/payload/base") if "base" in payload else min(values)
    deltas = [value - base for value in values]
    # Python's arithmetic shift and nonnegative bitmask also work for a
    # negative delta: e.g. -5 - (-10)=5, while -1 - (-10)=9.  If the caller
    # chooses a base above a value, retain the signed quotient instead of
    # wrapping modulo a fixed machine word.
    max_bits = max(abs(delta) for delta in deltas).bit_length()
    default_shift = 0
    if mode == "lossless" and payload.get("shift") is None and all(delta == 0 or (delta & 1) == 0 for delta in deltas):
        common = None
        for delta in deltas:
            trailing = (delta & -delta).bit_length() - 1 if delta else max_bits
            common = trailing if common is None else min(common, trailing)
        default_shift = common or 0
    requested_shift = payload["shift"] if payload.get("shift") is not None else default_shift
    shift = integer(requested_shift, name="shift", path="/payload/shift", minimum=0, maximum=max(64, max_bits))
    mask = (1 << shift) - 1
    stored = [delta >> shift for delta in deltas]
    remainders = [delta & mask for delta in deltas]
    restored_exact = [base + (stored[index] << shift) + remainders[index] for index in range(len(values))]
    approximate_values = [base + (stored[index] << shift) for index in range(len(values))]
    if restored_exact != values:
        raise StableError("SHIFT_LOSSLESS_VIOLATION", "internal error: signed quotient/remainder encoding did not restore values", "/payload")
    original_refs = payload.get("original_refs", [])
    require_array(original_refs, "/payload/original_refs")
    if original_refs and len(original_refs) != len(values):
        raise StableError("SHIFT_REMAINDER_LENGTH", "original_refs length must match values", "/payload/original_refs")
    return {
        "mode": mode,
        "base": base,
        "shift": shift,
        "width": max(1, max(abs(value) for value in stored).bit_length()) if stored else 0,
        "mask": mask,
        "stored": stored,
        "remainders": remainders,
        "original_values": values,
        "original_refs": clone(original_refs),
        "approximate_storage": mode == "approximate",
        "precision_warning": "low_bits_discarded_exact_calculation_forbidden" if mode == "approximate" else None,
        "restored": restored_exact if mode == "lossless" else approximate_values,
        "exact_restorable_from_remainders": True,
        "lossless_remainders_required": any(remainders) and mode == "lossless",
        "negative_deltas": [index for index, delta in enumerate(deltas) if delta < 0],
        "encoding": "arithmetic_signed_quotient_nonnegative_remainder_unbounded_integer_v1",
    }


def organize_shift(payload: dict[str, Any]) -> dict[str, Any]:
    """Organize one numeric group or persist category/logical-key groups.

    In-memory inputs retain the original single-group API.  When ``root`` is
    supplied, ``groups`` (or the top-level ``category`` + ``records``) are
    atomically persisted as JSON metadata and original-value references.  The
    on-disk representation is an integer encoding, not a claim of a binary
    compressed column format.
    """
    payload = require_object(payload, "/payload")
    disk_requested = "root" in payload or "groups" in payload or "records" in payload
    if not disk_requested:
        return _organize_one_shift_group(payload)

    root_value = payload.get("root")
    if root_value is None:
        raise StableError("STORAGE_ROOT_INVALID", "disk shift organization requires root", "/payload/root")
    root = Path(str(root_value))
    groups: list[dict[str, Any]] = []
    if "groups" in payload:
        raw_groups = require_array(payload.get("groups"), "/payload/groups")
        for index, raw_group in enumerate(raw_groups):
            group = require_object(raw_group, f"/payload/groups/{index}")
            groups.append(dict(group))
    else:
        category = payload.get("category", "knowledge")
        records = require_array(payload.get("records"), "/payload/records")
        grouped: dict[tuple[str, str], list[tuple[dict[str, Any], Any]]] = {}
        for index, raw_record in enumerate(records):
            record = require_object(raw_record, f"/payload/records/{index}")
            group_category = str(record.get("category", category))
            logical_key = record.get("logical_key", record.get("key"))
            if logical_key is None:
                raise StableError("RECORD_ID_REQUIRED", "each disk shift record needs logical_key or key", f"/payload/records/{index}/logical_key")
            grouped.setdefault((group_category, str(logical_key)), []).append((record, record.get("value", record.get("frequency"))))
        for (category_name, logical_key), items in sorted(grouped.items()):
            groups.append({
                "category": category_name,
                "logical_key": logical_key,
                "values": [value for _record, value in items],
                "original_refs": [clone(record.get("original_ref", {
                    "record_id": record.get("record_id"),
                    "record_version": record.get("record_version"),
                    "coordinates": record.get("coordinates"),
                })) for record, _value in items],
                "mode": payload.get("mode", "lossless"),
                **({"shift": payload["shift"]} if payload.get("shift") is not None else {}),
                **({"base": payload["base"]} if payload.get("base") is not None else {}),
            })

    organized_groups: list[dict[str, Any]] = []
    for index, group in enumerate(groups):
        category = str(group.get("category", payload.get("category", "knowledge")))
        logical_key = group.get("logical_key", group.get("group_id", f"group-{index}"))
        encoded = _organize_one_shift_group(group)
        encoded.update({
            "category": category,
            "logical_key": str(logical_key),
            "group_id": str(group.get("group_id", f"{category}:{logical_key}")),
            "original_refs": clone(group.get("original_refs", [])),
            "snapshot_compatible": True,
            "original_value_location": "manifest.original_values_and_refs",
        })
        organized_groups.append(encoded)

    result: dict[str, Any] = {
        "mode": payload.get("mode", "lossless"),
        "groups": organized_groups,
        "group_count": len(organized_groups),
        "value_count": sum(len(group["stored"]) for group in organized_groups),
        "persisted": False,
        "snapshot_compatible": True,
        "storage_format": "json_shift_group_manifest_v1",
        "limitations": [
            "JSON integer metadata; no binary inode/columnar compression is claimed",
            "original values are retained in the manifest for lossless/audit restore",
            "this does not rewrite or delete original record JSONL coordinates",
        ],
    }
    if not payload.get("persist", True):
        return result

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "kind": "record_store.shift_groups",
        "shift_version": 1,
        "authoritative": False,
        "groups": organized_groups,
    }
    manifest["manifest_sha256"] = content_hash(manifest)
    target = root / "shift-groups.json"
    temp_name = f".shift-groups.{os.getpid()}.tmp"
    temporary = root / temp_name
    backup_name = f"shift-groups.backup.{os.getpid()}.json"
    backup = root / backup_name
    root.mkdir(parents=True, exist_ok=True)
    old_raw: bytes | None = None
    if target.exists():
        old_raw = target.read_bytes()
    try:
        with temporary.open("wb") as handle:
            handle.write((canonical_json(manifest) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
        if old_raw is not None:
            os.replace(target, backup)
        try:
            os.replace(temporary, target)
            record_store = RecordStore(root)
            # Validate every group before declaring the commit successful.
            for group in organized_groups:
                restored = restore_shift(group)
                if group["mode"] == "lossless" and restored["values"] != group["original_values"]:
                    raise StableError("SHIFT_LOSSLESS_VIOLATION", "persisted group failed lossless verification", f"/groups/{group['group_id']}")
            record_store.query("knowledge", limit=1)
            record_store.query("rule", limit=1)
            record_store.query("logic", limit=1)
        except Exception:
            if target.exists():
                target.unlink()
            if old_raw is not None and backup.exists():
                os.replace(backup, target)
            raise
        if backup.exists():
            backup.unlink()
    except OSError as exc:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
        if old_raw is not None and not target.exists() and backup.exists():
            os.replace(backup, target)
        raise StableError("STORAGE_IO_ERROR", "shift group commit failed and the previous manifest was retained", "/payload/root", retryable=True, details={"reason": type(exc).__name__, "rolled_back": old_raw is not None}) from None
    except Exception:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass
        raise
    result.update({
        "persisted": True,
        "manifest": target.name,
        "manifest_sha256": manifest["manifest_sha256"],
        "bytes": target.stat().st_size,
        "rollback_tested": False,
        "default_queries_checked": True,
    })
    return result


def restore_shift(payload: dict[str, Any]) -> dict[str, Any]:
    """Restore exact values from signed base/stored/shift plus remainders.

    Approximate groups return the lossy projection by default.  Pass
    ``exact=True`` (or ``use_originals=True``) to recover retained original
    values/refs; the response then explicitly states that originals were used.
    """
    payload = require_object(payload, "/payload")
    base = integer(payload.get("base"), name="base", path="/payload/base")
    shift = integer(payload.get("shift", 0), name="shift", path="/payload/shift", minimum=0)
    stored = require_array(payload.get("stored"), "/payload/stored")
    remainders = payload.get("remainders", [0] * len(stored))
    require_array(remainders, "/payload/remainders")
    if len(remainders) != len(stored):
        raise StableError("SHIFT_REMAINDER_LENGTH", "remainders length must match stored", "/payload/remainders")
    approximate = bool(payload.get("approximate_storage", False))
    use_originals = bool(payload.get("exact", False) or payload.get("use_originals", False))
    if approximate and use_originals:
        originals = payload.get("original_values")
        require_array(originals, "/payload/original_values")
        if len(originals) != len(stored):
            raise StableError("SHIFT_REMAINDER_LENGTH", "original_values length must match stored", "/payload/original_values")
        values = [integer(value, path=f"/original_values/{index}") for index, value in enumerate(originals)]
        return {"values": values, "approximate_storage": True,
                "exact_with_remainders": True, "restored_from": "retained_original_values",
                "exact_calculation_allowed": True}
    values = [base + (integer(value, path=f"/stored/{index}") << shift) + integer(remainders[index], minimum=0, path=f"/remainders/{index}") for index, value in enumerate(stored)]
    if approximate:
        values = [base + (integer(value, path=f"/stored/{index}") << shift) for index, value in enumerate(stored)]
    return {"values": values, "approximate_storage": approximate,
            "exact_with_remainders": not approximate,
            "restored_from": "original_values" if use_originals else ("shifted_stored_values" if approximate else "stored_plus_remainders"),
            "exact_calculation_allowed": not approximate or use_originals}


def load_shift_groups(root: str | os.PathLike[str], *, category: str | None = None, logical_key: str | None = None) -> dict[str, Any]:
    """Load and integrity-check persisted shift groups from a storage root."""
    path = Path(root) / "shift-groups.json"
    try:
        raw = path.read_bytes()
        manifest = parse_json(raw.decode("utf-8"))
    except (OSError, StableError, UnicodeError):
        raise StableError("CHECKPOINT_NOT_FOUND", "shift group manifest is missing or unreadable", "/shift-groups.json") from None
    if not isinstance(manifest, dict) or manifest.get("kind") != "record_store.shift_groups":
        raise StableError("CHECKPOINT_CORRUPT", "wrong shift group manifest kind", "/manifest")
    expected = content_hash({key: value for key, value in manifest.items() if key != "manifest_sha256"})
    if manifest.get("manifest_sha256") != expected:
        raise StableError("RECORD_HASH_MISMATCH", "shift group manifest checksum does not match", "/manifest/manifest_sha256")
    groups = manifest.get("groups")
    if not isinstance(groups, list):
        raise StableError("CHECKPOINT_CORRUPT", "shift groups must be an array", "/groups")
    selected = []
    for group in groups:
        if not isinstance(group, dict):
            raise StableError("CHECKPOINT_CORRUPT", "shift group must be an object", "/groups")
        if category is not None and group.get("category") != category:
            continue
        if logical_key is not None and group.get("logical_key") != str(logical_key):
            continue
        restored = restore_shift(group)
        if group.get("mode") == "lossless" and restored["values"] != group.get("original_values"):
            raise StableError("SHIFT_LOSSLESS_VIOLATION", "persisted shift group failed restoration", "/groups")
        selected.append({**clone(group), "restored_values": restored["values"]})
    return {"groups": selected, "count": len(selected),
            "manifest": path.name, "manifest_sha256": manifest["manifest_sha256"],
            "snapshot_compatible": True}
