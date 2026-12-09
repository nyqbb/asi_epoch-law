"""JSON-lines/one-request command line dispatch for ``python -m superintelligence``."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

from . import adapters, logic_registry, paths, preparation, prompts, resource_report, spacetime, validation
from .contracts import (
    StableError,
    content_hash,
    envelope,
    error_result,
    integer,
    parse_json,
    binary_reference_to_json,
    binary_to_json,
    decimal_divide,
    decimal_to_json,
    fixed_to_json,
    numeric_from_json,
)
from .segmentation import segment, segment_stream, text_offsets
from .business_store import ensure_writable_runtime_root, open_store
from .storage import RecordStore, merge_frequency_updates
from .task_engine import TaskEngine, openai_to_task
from .util import clone, require_object, require_string

SUPPORTED_COMMANDS = [
    "ping", "text.offsets", "frequency.add", "frequency.merge",
    "config.normalize", "config.validate",
    "storage.append", "storage.get", "storage.query", "storage.rebuild",
    "storage.compact", "storage.compaction_status", "storage.snapshot_export", "storage.snapshot_verify", "storage.snapshot_import",
    "memory.append", "memory.get", "segment", "segmentation", "segment.stream",
    "preparation.plan", "preparation.prepare", "preparation.context",
    "prompt.registry", "prompt.render", "prompt.validate_candidate", "openai.request", "openai.enqueue",
    "spacetime.guard", "six.validate", "spacetime.add", "spacetime.subtract", "spacetime.move",
    "spacetime.cross_dimension", "spacetime.intersect", "spacetime.penetrate", "spacetime.merge",
    "spacetime.trajectory.save", "spacetime.trajectory.replay", "spacetime.checkpoint.save", "spacetime.checkpoint.restore",
    "queue.submit", "queue.claim", "queue.ack", "queue.recover", "queue.view",
    "task.submit", "task.get", "task.execute", "task.retry", "task.retry_due", "task.cancel", "task.terminate",
    "task.receipt", "task.snapshot", "task.restore", "task.correct", "task.view", "resource.report",
    "logic.register", "logic.invoke", "logic.verify",
    "worker",
    "multimodal.map", "reference.resolve", "view.task", "shift.organize", "shift.restore",
    "spacetime.operate", "test.vectors",
]

# Commands added by the 10-01/10-08/10-12 compatibility patch.  They are kept
# separate because shared/spec/entrypoints.json is intentionally immutable in
# this task; the legacy registry test compares SUPPORTED_COMMANDS with that
# file.  Dispatch accepts both lists.
FOUNDATION_V2_COMMANDS = [
    "numeric.encode", "numeric.decode", "numeric.divide",
    "tree.get", "tree.merge", "tree.diff", "tree.filter", "tree.update",
    "config.schema", "config.wiring", "config.validate_normalized", "numeric.field_policy",
    # Storage-20 additions are dispatch/CLI-only until entrypoints.json is
    # updated by the owner of that immutable registry.
    "storage.read_version", "storage.submission_get",
    "storage.submission_query", "storage.submission_lineage", "storage.scale_report",
]
CONTEXT_TASK_COMMANDS = ["context.describe", "task.events", "task.replay"]
ALL_COMMANDS = SUPPORTED_COMMANDS + FOUNDATION_V2_COMMANDS + CONTEXT_TASK_COMMANDS

BUILTIN_VECTORS = [
    {"name": "T01-empty", "command": "segment", "payload": {"text": ""}, "expect": {"text_length": 0, "tokens": []}},
    {"name": "T02-symbols", "command": "segment", "payload": {"text": "？？！"}, "expect": {"text_length": 3}},
    {"name": "T19-unicode", "command": "text.offsets", "payload": {"text": "A汉😀", "start": 1, "end": 3}, "expect": {"span": {"text": "汉😀", "utf8_start": 1, "utf8_end": 8}}},
    {"name": "storage-query-default", "command": "storage.query", "payload": {"category": "knowledge", "view": "default"}, "expect": {"view": "default"}},
    {"name": "six-fixed", "command": "six.validate", "payload": {"unit": {"time_base": 1}}, "expect": {"element_count": 6}},
    {"name": "cross-target-required", "command": "spacetime.guard", "payload": {"a": {"time": {"dimension": 1}, "space": {"dimension": 1}}, "b": {"time": {"dimension": 2}, "space": {"dimension": 1}}}, "expect_error": "CROSS_DIMENSION_TARGET_REQUIRED"},
    {"name": "prompt-registry", "command": "prompt.registry", "payload": {}, "expect": {"count": 16}},
]


def _runtime_root() -> str:
    """Return the writable runtime state root, never the business data root."""
    return str(paths.state_root())


def _root(payload: dict[str, Any], default: str | None = None) -> str:
    """Resolve caller-owned storage root without reading environment paths.

    Omitting a root means isolated runtime state under ``state/``.  Callers
    that explicitly want to query the authoritative Chinese files may pass
    ``storage_root=data``; the store opened by :func:`_store` is then read-only.
    """
    for key in ("state_root", "storage_root", "root"):
        if payload.get(key) is not None:
            return str(payload[key])
    return default or _runtime_root()


def _store(payload: dict[str, Any], *, category: str | None = None) -> Any:
    """Construct a store for one command (Chinese data is read-only).

    Explicit roots always win for test/host isolation.  For direct storage
    commands only, an omitted root selects the authoritative Chinese business
    files for knowledge/rule/logic reads and writable ``state/`` for the
    remaining runtime categories.  Segmentation keeps its historical explicit
    root requirement and therefore never triggers a 2.38 GB scan by accident.
    """
    storage = payload.get("storage")
    explicit = (
        (isinstance(storage, dict) and storage.get("root") is not None)
        or any(payload.get(key) is not None for key in ("state_root", "storage_root", "root"))
    )
    if explicit:
        if isinstance(storage, dict) and storage.get("root") is not None:
            root = str(storage["root"])
        else:
            root = _root(payload)
    elif category in {"knowledge", "rule", "logic"}:
        root = str(paths.data_root())
    else:
        root = _runtime_root()
    return open_store(root)


def _engine(payload: dict[str, Any]) -> TaskEngine:
    """Construct a task engine from explicit deterministic request context.

    Omitted ``now`` retains the compatibility logical-zero default.  Context
    commands can set ``strict_context=true`` to make missing time fail with
    ``MISSING_CONTEXT`` on mutations; queries never require these sources.
    """
    random_source = payload.get("random_seed", payload.get("random_source"))
    now_present = "now" in payload or "logical_time" in payload
    now = payload.get("now", payload.get("logical_time"))
    return TaskEngine(
        _root(payload),
        now=now if now_present else None,
        host=str(payload.get("host", "local")),
        id_time_base=str(payload.get("id_time_base", "logical")),
        strict_context=payload.get("strict_context", False) is True,
        random_source=random_source,
        microsecond=payload.get("microsecond", 0),
    )


def _first(payload: dict[str, Any], *keys: str, default: Any = None) -> Any:
    """Read the first present alias without resolving paths externally."""
    for key in keys:
        if key in payload:
            return payload[key]
    return default


def _preparation_options(payload: dict[str, Any], *, prepare: bool = False) -> dict[str, Any]:
    """Forward only options accepted by the selected preparation API."""
    keys = ["requirements", "extra_requirements", "versions", "version_pins", "policy", "steps"]
    if prepare:
        keys.extend([
            "slots", "rule_set", "rules", "explicit_refs", "allow_nondefault",
            "knowledge_versions", "capability_available", "user_required",
            "supplement_attempts", "budget_exhausted", "strict_slots",
        ])
    options: dict[str, Any] = {}
    for key in keys:
        if key in payload:
            target = "versions" if key == "version_pins" else key
            options[target] = clone(payload[key])
    if "max_supplements" in payload:
        options["max_supplements"] = payload["max_supplements"]
    elif "max_supplement_rounds" in payload:
        options["max_supplements"] = payload["max_supplement_rounds"]
    return options


def _logic_registry(payload: dict[str, Any]) -> logic_registry.LogicRegistry:
    """Construct a logic registry with empty execution trust by default."""
    root = _first(payload, "registry_root", "logic_root", default=_root(payload))
    source_roots = _first(payload, "source_roots")
    if source_roots is None and "source_root" in payload:
        source_roots = [payload["source_root"]]
    options: dict[str, Any] = {
        "trusted_roots": [],
        "source_roots": source_roots,
    }
    if payload.get("policy_path") is not None:
        options["policy_path"] = payload["policy_path"]
    return logic_registry.LogicRegistry(str(root), **options)


def _frequency_overflow_policy(payload: dict[str, Any]) -> str:
    """Resolve canonical on_overflow and its legacy policy alias.

    Equal aliases are accepted.  Different explicit values are ambiguous and
    rejected instead of letting one silently win.  Null behaves like an
    omitted optional policy, matching the Zig JSON reader.
    """
    supplied: list[tuple[str, str]] = []
    for key in ("on_overflow", "policy"):
        if key not in payload:
            continue
        policy = payload[key]
        if policy is None:
            policy = "error"
        if not isinstance(policy, str) or policy not in ("error", "saturate"):
            raise StableError("POLICY_INVALID", "on_overflow must be error or saturate", f"/payload/{key}")
        supplied.append((key, policy))
    if len(supplied) == 2 and supplied[0][1] != supplied[1][1]:
        raise StableError(
            "CONFIG_ALIAS_CONFLICT",
            "on_overflow and policy specify different overflow policies",
            "/payload/on_overflow",
            details={"canonical": "on_overflow", "alias": "policy"},
        )
    return supplied[0][1] if supplied else "error"


def _frequency_number(value: int) -> int | str:
    """Keep JavaScript-unsafe exact frequencies in decimal-string form."""
    return str(value) if value > 2**53 - 1 else value


def dispatch(command: str, payload: dict[str, Any], request_id: str = "") -> Any:
    """Dispatch one validated command to its real implementation."""
    payload = require_object(payload, "/payload")
    if command == "ping":
        return {"pong": True, "runtime": "python", "python_requirement": "3.15", "standard_library_only": True, "third_party": False, "supported_commands": ALL_COMMANDS, "scope": "defined baseline only; not all 154 parent tasks"}
    if command == "text.offsets":
        return text_offsets(payload.get("text"), payload.get("start", 0), payload.get("end"))
    if command == "frequency.add":
        from .contracts import checked_add
        policy = _frequency_overflow_policy(payload)
        maximum = integer(payload.get("maximum", 2**64 - 1), name="maximum", path="/payload/maximum", minimum=0)
        value, warnings = checked_add(payload.get("current", 0), payload.get("increment", 1), maximum=maximum, policy=policy, path="/payload/current")
        return {
            "frequency": _frequency_number(value),
            "updated_frequency": _frequency_number(value),
            "frequency_status": "saturated" if warnings else "ok",
            "overflow_policy": policy,
            "warnings": warnings,
            "exact": True,
        }
    if command == "frequency.merge":
        policy = _frequency_overflow_policy(payload)
        maximum = integer(payload.get("maximum", 2**64 - 1), name="maximum", path="/payload/maximum", minimum=0)
        result = merge_frequency_updates(
            payload.get("current", 0), payload.get("updates", []),
            mode=payload.get("mode", "last_value"), maximum=maximum, policy=policy,
        )
        value = result["frequency"]
        warnings = result["warnings"]
        return {
            **result,
            "frequency": _frequency_number(value),
            "updated_frequency": _frequency_number(value),
            "frequency_status": "saturated" if warnings else "ok",
            "overflow_policy": policy,
            "exact": True,
        }
    if command == "config.normalize":
        config = _first(payload, "config", "value", "configuration", default=payload)
        return validation.normalize_config(config)
    if command == "config.schema":
        policy = payload.get("unknown_fields", payload.get("policy", "reject"))
        return validation.config_schema(str(policy))
    if command == "config.wiring":
        return validation.config_wiring()
    if command == "config.validate_normalized":
        return validation.validate_normalized_config(payload.get("config", payload)).as_dict()
    if command == "config.validate":
        schema_value = _first(payload, "schema_name", "schema", default="config")
        if any(key in payload for key in ("config", "value", "configuration", "instance")):
            config = _first(payload, "config", "value", "configuration", "instance")
        else:
            excluded = {"schema", "schema_name", "max_errors", "max_depth", "allow_additional"}
            config = {key: value for key, value in payload.items() if key not in excluded}
        options = {
            key: payload[key]
            for key in ("max_errors", "max_depth", "allow_additional")
            if key in payload
        }
        if isinstance(schema_value, dict):
            report = validation.validate(config, schema_value, **options)
        else:
            report = validation.validate_named(config, str(schema_value), **options)
        return report.as_dict()
    if command == "numeric.field_policy":
        return validation.numeric_field_policy()
    if command == "numeric.encode":
        kind = str(payload.get("kind", payload.get("type", "decimal-v1")))
        if kind in {"binary-v1", "binary"}:
            if "data" in payload and isinstance(payload["data"], str):
                representation = {"$type": "binary-v1", "$version": "numeric-v1", "data": payload["data"]}
                if "media_type" in payload:
                    representation["media_type"] = payload["media_type"]
                raw = numeric_from_json(representation, path="/payload/data")
                return binary_to_json(raw, media_type=payload.get("media_type", "application/octet-stream"))
            return binary_reference_to_json(
                str(payload.get("uri", "")), sha256=str(payload.get("sha256", "")),
                length=integer(payload.get("length"), name="length", path="/payload/length", minimum=0),
                media_type=payload.get("media_type", "application/octet-stream"),
            )
        if kind == "fixed-v1":
            if "scale" not in payload:
                raise StableError("FIELD_REQUIRED", "fixed-v1 requires scale", "/payload/scale")
            return fixed_to_json(payload.get("value"), integer(payload["scale"], name="scale", path="/payload/scale", minimum=0, maximum=18), rounding=payload.get("rounding"), path="/payload/value")
        return decimal_to_json(payload.get("value"), kind="decimal-v1")
    if command == "numeric.decode":
        decoded = numeric_from_json(payload.get("value", payload.get("representation")), path="/payload/value")
        if isinstance(decoded, bytes):
            encoded = binary_to_json(decoded)["data"]
            return {"kind": "binary-v1", "base64": encoded, "length": len(decoded), "value": binary_to_json(decoded)}
        if isinstance(decoded, dict):
            return {"kind": "binary-v1", "reference": decoded}
        return {"kind": "decimal-v1", "decimal": format(decoded, "f"), "value": decimal_to_json(decoded)}
    if command == "numeric.divide":
        quotient = decimal_divide(
            payload.get("dividend", payload.get("left")), payload.get("divisor", payload.get("right")),
            precision=payload.get("precision", 34), rounding=str(payload.get("rounding", "half_even")), path="/payload/divisor",
        )
        return {"decimal": format(quotient, "f"), "value": decimal_to_json(quotient), "precision": payload.get("precision", 34), "rounding": payload.get("rounding", "half_even")}
    if command == "tree.get":
        return validation.tree_get(payload.get("root", payload.get("value")), str(payload.get("pointer", "")), max_depth=payload.get("max_depth", 128))
    if command == "tree.merge":
        options = {key: payload[key] for key in ("max_depth", "max_nodes", "max_bytes") if key in payload}
        return validation.merge_json(payload.get("base"), payload.get("patch"), **options)
    if command == "tree.diff":
        options = {key: payload[key] for key in ("max_depth", "max_nodes", "max_bytes") if key in payload}
        return validation.diff_json(payload.get("expected"), payload.get("actual"), **options)
    if command == "tree.filter":
        options = {key: payload[key] for key in ("max_depth", "max_nodes", "max_bytes") if key in payload}
        return validation.filter_tree(
            payload.get("root", payload.get("value")), payload.get("pointers"),
            where=payload.get("where"), **options,
        )
    if command == "tree.update":
        options = {key: payload[key] for key in ("max_depth", "max_nodes", "max_bytes", "create_missing") if key in payload}
        return validation.update_tree(payload.get("root", payload.get("value")), str(payload.get("pointer", "")), payload.get("new_value", payload.get("value_new")), **options)
    if command == "storage.append":
        if "record" in payload:
            record_value = payload["record"]
        elif "value" in payload:
            record_value = payload["value"]
        else:
            controls = {"category", "source", "status", "validation_status", "record_id", "record_version", "version", "logical_key", "idempotency_key", "expected_version", "expected_record_id", "expected_received_seq", "expected_content_hash", "expected_absent", "state_root", "storage_root", "root", "storage"}
            record_value = {key: value for key, value in payload.items() if key not in controls}
        return _store(payload, category=payload.get("category")).append(
            payload.get("category"), record_value,
            source=payload.get("source"),
            status=payload.get("status", payload.get("validation_status")),
            record_id=payload.get("record_id"),
            version=payload.get("record_version", payload.get("version")),
            logical_key=payload.get("logical_key"),
            idempotency_key=payload.get("idempotency_key"),
            expected_version=payload.get("expected_version"),
            expected_record_id=payload.get("expected_record_id"),
            expected_received_seq=payload.get("expected_received_seq"),
            expected_content_hash=payload.get("expected_content_hash"),
            expected_absent=payload.get("expected_absent", False),
        )
    if command == "storage.read_version":
        return _store(payload, category=payload.get("category")).read_version(
            payload.get("category"), logical_key=payload.get("logical_key"),
            record_id=payload.get("record_id"),
        )
    if command == "storage.submission_get":
        return _store(payload).get_submission(_first(payload, "submission_id", "submission_seq"))
    if command == "storage.submission_query":
        options = {key: payload[key] for key in (
            "submission_id", "task_id", "message_id", "root_task_id",
            "request_id", "idempotency_key", "limit",
        ) if key in payload}
        facts = _store(payload).submission_facts(**options)
        return {
            "facts": facts,
            "count": len(facts),
            "lookup": "streaming_jsonl_allowlisted_projection",
            "retention": "append_only_no_automatic_expiry",
            "capacity_policy": "ENOSPC_is_STORAGE_CAPACITY_EXHAUSTED_no_truncation",
        }
    if command == "storage.submission_lineage":
        options = {key: payload[key] for key in (
            "submission_id", "task_id", "message_id", "idempotency_key",
        ) if key in payload}
        return _store(payload).submission_lineage(**options)
    if command == "storage.scale_report":
        return _store(payload).scale_report(
            payload.get("category", "knowledge"),
            query_key=payload.get("query_key", payload.get("logical_key")),
            cache_entries=payload.get("report_cache_entries", 128),
        )
    if command == "storage.get":
        return _store(payload, category=payload.get("category")).get(payload.get("category"), str(payload.get("record_id")), payload.get("record_version", payload.get("version")))
    if command == "storage.query":
        return _store(payload, category=payload.get("category")).query(payload.get("category"), logical_key=payload.get("logical_key"), record_id=payload.get("record_id"), version=payload.get("record_version", payload.get("version")), source=payload.get("source"), status=payload.get("status", payload.get("validation_status")), view=payload.get("view", "default"), include_corrupt=payload.get("include_corrupt", False), limit=payload.get("limit", 1000))
    if command == "storage.rebuild":
        return _store(payload, category=payload.get("category")).rebuild_index(payload.get("category"))
    if command == "storage.compact":
        return _store(payload, category=payload.get("category")).compact(payload.get("category"))
    if command == "storage.compaction_status":
        return _store(payload, category=payload.get("category")).compaction_status(payload.get("category"))
    if command == "storage.snapshot_export":
        destination = _first(payload, "destination", "destination_path", "output", "snapshot_path", "path")
        return _store(payload, category=payload.get("category")).export_snapshot(destination, payload.get("category"))
    if command == "storage.snapshot_verify":
        source = _first(payload, "source", "source_path", "snapshot_path", "path")
        return RecordStore.verify_snapshot(source)
    if command == "storage.snapshot_import":
        source = _first(payload, "source", "source_path", "snapshot_path")
        destination = _first(payload, "destination", "destination_path", "restore_root", "target", "target_path")
        overwrite = payload.get("overwrite", False)
        activate = payload.get("activate", True)
        if destination is None:
            destination = _root(payload)
        store = RecordStore.import_snapshot(
            source, destination, overwrite=overwrite, activate=activate,
        )
        return {
            "imported": True,
            "restored": True,
            "root": str(store.root),
            "source": str(source),
            "overwrite": overwrite,
            "activate": activate,
        }
    if command == "memory.append":
        envelope_value = payload.get("envelope", payload.get("result", payload))
        if "envelope" not in payload and "result" not in payload and "payload" not in payload:
            raise StableError("MEMORY_ENVELOPE_INVALID", "direct memory envelope needs a payload field, or use envelope/result", "/payload")
        return _store(payload).append_memory(envelope_value, source=payload.get("source", "api"))
    if command == "memory.get":
        return _store(payload).get_memory(seq=payload.get("seq", payload.get("received_seq")), memory_id=payload.get("memory_id", payload.get("id")))
    if command in {"segment", "segmentation"}:
        return segment(payload)
    if command == "segment.stream":
        return segment_stream(payload)
    if command == "preparation.plan":
        capability = _first(payload, "capability", "operation")
        command_value = payload.get("command")
        if command_value is not None:
            command_value = require_object(command_value, "/payload/command")
            if capability is None:
                capability = _first(command_value, "capability", "operation")
        return preparation.build_collection_plan(
            capability, command=command_value if command_value is not None else payload,
            **_preparation_options(payload),
        )
    if command == "preparation.prepare":
        capability = _first(payload, "capability", "operation")
        command_value = payload.get("command")
        if command_value is not None:
            command_value = require_object(command_value, "/payload/command")
            if capability is None:
                capability = _first(command_value, "capability", "operation")
        store = _store(payload) if any(key in payload for key in ("state_root", "storage_root", "root", "storage")) else None
        input_value = payload.get("input")
        if input_value is None and command_value is not None:
            input_value = command_value.get("payload", command_value)
        return preparation.prepare_execution(
            capability,
            command=command_value if command_value is not None else payload,
            input=input_value,
            records=payload.get("records"),
            store=store,
            **_preparation_options(payload, prepare=True),
        )
    if command == "preparation.context":
        default_action = "create"
        if payload.get("prepared", payload.get("preparation")) is None:
            if payload.get("old_context") is not None and _first(payload, "new_prepared", "prepared", "preparation") is not None:
                default_action = "refresh"
            elif payload.get("context") is not None:
                default_action = "verify"
        action = str(_first(payload, "action", "mode", "operation", default=default_action))
        if action in {"create", "freeze"}:
            prepared = payload.get("prepared", payload.get("preparation"))
            return preparation.create_run_context(
                require_object(prepared, "/payload/prepared"),
                run_id=payload.get("run_id"), task_id=payload.get("task_id"),
                step_id=payload.get("step_id"), checkpoint=payload.get("checkpoint"),
                completed_steps=payload.get("completed_steps"),
                completed_results=payload.get("completed_results"),
                input_ref=payload.get("input_ref"),
            )
        if action in {"verify", "validate"}:
            context = payload.get("context", payload.get("old_context", payload))
            return preparation.verify_run_context(context)
        if action in {"progress", "record_progress"}:
            return preparation.record_run_progress(
                require_object(payload.get("old_context", payload.get("context")), "/payload/old_context"),
                require_string(payload.get("step_id"), "/payload/step_id", allow_empty=False),
                payload.get("result_ref"),
                checkpoint=payload.get("checkpoint"),
            )
        old_context = require_object(
            payload.get("old_context", payload.get("context")), "/payload/old_context",
        )
        new_prepared = require_object(
            payload.get("new_prepared", payload.get("prepared", payload.get("preparation"))),
            "/payload/new_prepared",
        )
        changes = payload.get("changes")
        if action in {"refresh", "supplement"}:
            if action == "supplement":
                return preparation.supplement_context(
                    old_context, new_prepared, changes=changes,
                    checkpoint=payload.get("checkpoint"),
                )
            return preparation.refresh_run_context(
                old_context, new_prepared, changes=changes,
                checkpoint=payload.get("checkpoint"),
            )
        if action in {"recomputation_plan", "recompute"}:
            return preparation.recomputation_plan(old_context, new_prepared, changes=changes)
        raise StableError(
            "OPERATION_UNKNOWN",
            "preparation.context action must be create, verify, progress, refresh, supplement or recomputation_plan",
            "/payload/action", details={"action": action},
        )
    if command == "prompt.registry":
        return prompts.registry()
    if command == "prompt.render":
        return prompts.render(payload)
    if command == "prompt.validate_candidate":
        return prompts.validate_candidate(payload.get("candidate", payload), payload.get("prompt_id"))
    if command == "openai.request":
        return prompts.openai_request(payload)
    if command == "openai.enqueue":
        request_value = payload.get("request")
        if request_value is None:
            controls = {"state_root", "storage_root", "root", "auto_execute", "source", "priority", "task_id", "step_id", "budget"}
            request_value = {key: value for key, value in payload.items() if key not in controls}
        elif isinstance(request_value, dict) and payload.get("api_config_ref") and not request_value.get("api_config_ref"):
            # Preserve the outer logic reference when chaining
            # openai.request's result into openai.enqueue.
            request_value = {**request_value, "api_config_ref": payload["api_config_ref"]}
        task_payload = openai_to_task(request_value)
        task_payload["auto_execute"] = False
        return _engine(payload).submit_task(task_payload, request_id=request_id or None)
    if command == "spacetime.operate":
        return spacetime.execute_operation(str(payload.get("operation", "guard")), payload.get("input", payload.get("operation_payload", {})), record=False)
    if command == "spacetime.guard":
        return spacetime.guard(payload)
    if command == "six.validate":
        return spacetime.six_validate(payload)
    if command in {"spacetime.add", "spacetime.subtract", "spacetime.sub"}:
        return spacetime.add_subtract(payload, "add" if command == "spacetime.add" else "subtract")
    if command == "spacetime.move":
        return spacetime.move(payload)
    if command == "spacetime.cross_dimension":
        return spacetime.guard(payload, apply_mapping=True)
    if command == "spacetime.intersect":
        return spacetime.intersect(payload)
    if command == "spacetime.penetrate":
        return spacetime.penetrate(payload)
    if command == "spacetime.merge":
        return spacetime.merge(payload)
    if command == "spacetime.trajectory.save":
        root = _root(payload)
        result = spacetime.execute_operation(payload.get("operation", "guard"), payload.get("operation_payload", payload.get("input", {})), record=False)
        ref = spacetime.TrajectoryStore(root).record(str(payload.get("trajectory_id")), str(payload.get("operation")), payload.get("operation_payload", {}), result)
        return {"result": result, "event": ref}
    if command in {"spacetime.trajectory.replay", "spacetime.replay"}:
        return spacetime.TrajectoryStore(_root(payload)).replay(str(payload.get("trajectory_id")), from_sequence=payload.get("from_sequence", 0), verify=payload.get("verify", True))
    if command == "spacetime.checkpoint.save":
        return spacetime.TrajectoryStore(_root(payload)).save_checkpoint(str(payload.get("checkpoint_id")), str(payload.get("trajectory_id", "")), payload.get("sequence"), payload.get("state"))
    if command == "spacetime.checkpoint.restore":
        return spacetime.TrajectoryStore(_root(payload)).restore_checkpoint(str(payload.get("checkpoint_id")))
    if command == "queue.submit":
        return _engine(payload).queue_submit(payload.get("queue", "message_queue"), payload.get("message", payload))
    if command == "queue.claim":
        return _engine(payload).queue_claim(payload.get("queue", "message_queue"), worker=payload.get("worker", "local"), limit=payload.get("limit", 1), lease_seconds=payload.get("lease_seconds", 60), now=payload.get("now", 0))
    if command == "queue.ack":
        return _engine(payload).queue_ack(payload.get("queue", "message_queue"), str(payload.get("message_id")), payload.get("lease_token"), payload.get("receipt"))
    if command == "queue.recover":
        return _engine(payload).queue_recover(payload.get("queue", "message_queue"), now=payload.get("now", 0), message_ids=payload.get("message_ids"), reason=payload.get("reason", "manual"))
    if command == "queue.view":
        return _engine(payload).queue_view(payload.get("queue", "message_queue"))
    if command == "context.describe":
        return _engine(payload)._context_descriptor()
    if command == "task.events":
        return _engine(payload).task_events(
            str(payload.get("task_id")),
            after_sequence=payload.get("after_sequence", payload.get("event_position", 0)),
            include_states=payload.get("include_states", False) is True,
        )
    if command == "task.replay":
        return _engine(payload).replay_task_events(payload)
    if command == "task.submit":
        return _engine(payload).submit_task(payload.get("task", payload), request_id=request_id or payload.get("request_id"))
    if command == "task.get":
        return _engine(payload).get_task(str(payload.get("task_id")))
    if command == "task.execute":
        return _engine(payload).execute_task(
            str(payload.get("task_id")), now=_first(payload, "now", "logical_time"),
        )
    if command == "task.retry":
        return _engine(payload).retry_task(payload)
    if command == "task.retry_due":
        return _engine(payload).retry_due(
            _first(payload, "now", "logical_time"),
            limit=payload.get("limit", 100),
            task_id=payload.get("task_id"),
        )
    if command == "task.cancel":
        return _engine(payload).cancel_task(payload)
    if command == "task.terminate":
        return _engine(payload).terminate_task(payload)
    if command == "task.receipt":
        return _engine(payload).receipt(payload.get("receipt", payload))
    if command == "task.snapshot":
        return _engine(payload).save_snapshot(payload.get("snapshot", payload))
    if command == "task.restore":
        return _engine(payload).restore_snapshot(payload.get("snapshot", payload))
    if command == "task.correct":
        return _engine(payload).correct(payload.get("correction", payload))
    if command == "task.view":
        if "task" in payload:
            supplied = require_object(payload["task"], "/payload/task")
            # Accept both the compact task object and the historical
            # {"task": {...}} wrapper; the adapter projects the task itself.
            task = require_object(supplied.get("task", supplied), "/payload/task")
            return adapters.task_view(task)
        return _engine(payload).task_view(str(payload.get("task_id")))
    if command == "resource.report":
        options = {
            key: clone(value) for key, value in payload.items()
            if key not in {"state_root", "storage_root", "root", "task_id"}
        }
        if payload.get("task_id") is not None:
            options["task_result"] = _engine(payload).get_task(str(payload["task_id"]))
        return resource_report.build_resource_report(**options)
    if command == "logic.register":
        request = payload.get("logic", payload.get("registration", payload.get("request")))
        if request is not None:
            request = require_object(request, "/payload/logic")
            merged = {**payload, **request}
        else:
            merged = payload
        registry = _logic_registry(merged)
        options = {
            key: clone(value) for key, value in merged.items()
            if key not in {
                "logic", "registration", "logic_id", "version", "logic_version", "source_path",
                "state_root", "storage_root", "root", "registry_root", "logic_root",
                "trusted_roots", "source_roots", "source_root", "policy_path",
                "context", "input", "entrypoint_input", "payload", "request",
            }
        }
        if "logic_version" in options:
            del options["logic_version"]
        return registry.register(
            merged.get("logic_id"), merged.get("version", merged.get("logic_version")),
            merged.get("source_path"), **options,
        )
    if command == "logic.verify":
        registry = _logic_registry(payload)
        logic_id = _first(payload, "logic_id", "id")
        version = _first(payload, "version", "logic_version")
        if version is None and logic_id is not None:
            version = registry.registry()["active"].get(str(logic_id))
        return registry.verify(logic_id, version)
    if command == "logic.invoke":
        request = payload.get("logic", payload.get("request"))
        merged = {**payload, **require_object(request, "/payload/request")} if request is not None else dict(payload)
        registry = _logic_registry(merged)
        explicit_roots = merged.get("trusted_roots")
        if explicit_roots is None:
            explicit = _first(
                merged, "explicit_trusted_root", "trusted_root", "trusted_source_root",
            )
            explicit_roots = [] if explicit is None else [explicit]
        if not isinstance(explicit_roots, list) or not explicit_roots:
            raise StableError(
                "PATH_POLICY_INVALID",
                "logic.invoke is disabled unless payload.trusted_roots explicitly lists trusted source roots",
                "/payload/trusted_roots",
                details={"default_execute": False},
            )
        context = _first(merged, "context", "input", "entrypoint_input")
        if context is None and "payload" in merged:
            context = merged["payload"]
        return registry.invoke(
            merged.get("logic_id"), merged.get("version", merged.get("logic_version")),
            context,
            trusted_roots=explicit_roots,
            call_id=merged.get("call_id"), task_id=merged.get("task_id"),
            run_id=merged.get("run_id"), step_id=merged.get("step_id"),
            checkpoint_id=merged.get("checkpoint_id"),
        )
    if command == "worker":
        engine = _engine(payload)
        mode = payload.get("mode", "drain")
        options = {
            "worker": payload.get("worker"),
            "now": payload.get("now", payload.get("logical_time")),
            "lease_seconds": payload.get("lease_seconds", 60),
        }
        if mode == "run_once":
            return engine.worker_run_once(
                payload.get("queue", "execution_queue"), limit=payload.get("limit", 1), **options,
            )
        if mode == "drain":
            return engine.worker_drain(max_messages=payload.get("max_messages", 1000), **options)
        raise StableError("INPUT_INVALID", "worker mode must be run_once or drain", "/payload/mode")
    if command == "multimodal.map":
        return adapters.multimodal_map(payload)
    if command == "reference.resolve":
        return adapters.resolve_references(payload)
    if command == "view.task":
        if "task" in payload:
            supplied = require_object(payload["task"], "/payload/task")
            task = require_object(supplied.get("task", supplied), "/payload/task")
            return adapters.task_view(task)
        task = _engine(payload).get_task(str(payload.get("task_id")))
        return adapters.task_view(task)
    if command == "shift.organize":
        return adapters.organize_shift(payload)
    if command == "shift.restore":
        return adapters.restore_shift(payload)
    if command == "test.vectors":
        return run_vectors(payload, request_id)
    if command in {"direction.transform", "spacetime.direction"}:
        return spacetime.move(payload)
    if command in {"test.run", "test.vector"}:
        return run_vectors(payload, request_id)
    if command in {"path_score", "spacetime.collision", "spacetime.hyperoperation"}:
        raise StableError("SPEC_REQUIRED", "requested formula is not defined; no placeholder result produced", "/command", details={"command": command})
    raise StableError("COMMAND_UNKNOWN", "unknown command; use ping for supported commands", "/command", details={"supported_commands": ALL_COMMANDS})


def _expected_match(expected: Any, actual: Any) -> bool:
    """Compare expected JSON subsets while allowing extra actual fields."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(key in actual and _expected_match(value, actual[key]) for key, value in expected.items())
    if isinstance(expected, list):
        return isinstance(actual, list) and len(expected) == len(actual) and all(_expected_match(e, a) for e, a in zip(expected, actual))
    return expected == actual


def run_vectors(payload: dict[str, Any], request_id: str) -> dict[str, Any]:
    """Run supplied or built-in deterministic command vectors in-process."""
    cases = payload.get("cases", BUILTIN_VECTORS)
    if not isinstance(cases, list) or len(cases) > 1000:
        raise StableError("TEST_SUITE_INVALID", "cases must be an array of at most 1000 entries", "/payload/cases")
    results = []
    passed = 0
    for index, case in enumerate(cases):
        case = require_object(case, f"/payload/cases/{index}")
        name = str(case.get("name", f"case-{index}"))
        command = str(case.get("command"))
        if command in {"test.vectors", "test.run", "test.vector"}:
            raise StableError("TEST_CASE_INVALID", "vector cases cannot nest test.vectors", f"/cases/{index}/command")
        case_payload = require_object(case.get("payload", {}), f"/cases/{index}/payload")
        if "state_root" not in case_payload and "storage_root" not in case_payload and "root" not in case_payload:
            if payload.get("state_root") is not None:
                case_payload = {**case_payload, "state_root": payload["state_root"]}
        error_code = None
        actual = None
        try:
            actual = dispatch(command, case_payload, request_id)
        except StableError as exc:
            error_code = exc.code
        if "expect_error" in case:
            ok = error_code == case["expect_error"]
        elif "expect" in case:
            ok = error_code is None and _expected_match(case["expect"], actual)
        else:
            ok = error_code is None
        passed += int(ok)
        item = {"name": name, "command": command, "passed": ok}
        if error_code:
            item["error_code"] = error_code
        if not ok and actual is not None:
            item["actual"] = actual
        results.append(item)
    failed = len(results) - passed
    return {"runner": "python_in_process_deterministic_v1", "total": len(results), "passed": passed, "failed": failed, "ok": failed == 0, "cases": results, "scope": "only executed vectors; not the 154 parent tasks"}


def _target_error(request: dict[str, Any]) -> None:
    """Reject a request explicitly addressed to another runtime."""
    if "target" not in request or request.get("target") is None:
        return
    target = request.get("target")
    if not isinstance(target, str) or not target:
        raise StableError("TARGET_NOT_FOUND", "target must be a nonempty runtime name", "/target")
    # "local"/"python" are transport aliases for this in-process runtime; any
    # other explicit target must name this runtime or its declared entrypoint.
    if target in {"local", "python", "superintelligence-python", "EP-PY-CLI"}:
        return
    raise StableError(
        "TARGET_NOT_FOUND", "request target is not served by this Python runtime", "/target",
        details={"requested_target": target, "accepted_targets": ["local", "python", "superintelligence-python", "EP-PY-CLI"]},
    )


def _validation_extension(report: dict[str, Any], mode: str) -> dict[str, Any]:
    """Build warning-only response metadata without changing result payload."""
    issues = report.get("warnings", [])
    if mode == "off":
        return {"mode": mode, "checked": False, "warning_count": 0}
    return {
        "mode": mode,
        "checked": True,
        "valid": report.get("contract_valid", report.get("valid", True)),
        "accepted": report.get("accepted", True),
        "warning_count": len(issues),
        "warnings": issues,
        "schema_version": report.get("schema_version"),
        "kind": report.get("kind"),
        "command": report.get("command"),
        "migrator_available": False,
    }


def handle_request(request: Any, *, schema_validation: str | None = None) -> dict[str, Any]:
    """Validate a request and convert all business failures to one envelope.

    The default ``warn`` mode preserves legacy handler behavior while exposing
    catalog issues under ``extensions.schema_validation``.  ``strict`` rejects
    unknown kind/command and envelope/payload issues before dispatch; ``off``
    only bypasses those Schema assertions.  Version negotiation and explicit
    wrong-target rejection remain active in every mode.
    """
    request_id = ""
    report: dict[str, Any] | None = None
    mode = validation.DEFAULT_SCHEMA_VALIDATION
    try:
        request = require_object(request, "")
        request_id = str(request.get("id", ""))
        validation.negotiate_schema_version(request)
        mode, mode_path = validation.request_validation_mode(request, override=schema_validation)
        if schema_validation is not None and request.get("schema_validation") not in (None, schema_validation):
            raise StableError(
                "CONFIG_ALIAS_CONFLICT", "argument and request schema_validation disagree", mode_path,
                details={"argument": schema_validation, "request": request.get("schema_validation")},
            )
        _target_error(request)
        report = validation.validate_command_request(request, mode=mode)
        if mode == "strict" and report["errors"]:
            first = report["errors"][0]
            raise StableError(
                first["code"], first["message"], first["path"],
                details={"schema_path": first.get("schema_path"), **first.get("details", {})},
            )
        command = request["command"]
        payload = request.get("payload", {})
        result = dispatch(command, payload, request_id)
        # Do not echo arbitrary request extensions into the response; only
        # validation diagnostics are added, preserving core result fields.
        extensions = {"schema_validation": _validation_extension(report, mode)}
        response = envelope(command, request_id, result, extensions=extensions)
        return response
    except StableError as exc:
        error_response = error_result(request_id, exc)
        if report is not None:
            error_response["extensions"]["schema_validation"] = _validation_extension(report, mode)
        return error_response
    except FileNotFoundError as exc:
        error_response = error_result(request_id, StableError("FILE_NOT_FOUND", "requested file or record path does not exist", "/"))
    except OSError as exc:
        error_response = error_result(request_id, StableError("STORAGE_IO_ERROR", "local storage I/O failed", "/", retryable=True))
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        error_response = error_result(request_id, StableError("INPUT_INVALID", "command input caused a deterministic validation failure", "/", details={"reason": type(exc).__name__}))
    if report is not None:
        error_response["extensions"]["schema_validation"] = _validation_extension(report, mode)
    return error_response


def _persist_runtime(request: Any, response: dict[str, Any]) -> None:
    """Append every input to 日志.json and every result to 记忆.json.

    日志.json stores submission facts only (超级智能.md §8：日志范围仅限
    任务提交/入队，不写任务正文)。记忆.json stores the result object in its
    original shape with ``extensions.memory`` tracking fields (§7.6.2).
    Persistence failures never alter the CLI response.

    测试隔离：环境变量 ``SUPERINTELLIGENCE_PERSIST=off``（或 ``0``/``false``）
    时不落盘——测试进程不得写仓库 data/（独立性要求）。
    """
    if os.environ.get("SUPERINTELLIGENCE_PERSIST", "").strip().lower() in {"0", "off", "false"}:
        return
    data_root = paths.state_root()
    if not data_root.is_dir():
        try:
            data_root.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
    try:
        request_id = request.get("id") if isinstance(request, dict) else None
        command = request.get("command") if isinstance(request, dict) else None
        accepted = isinstance(response, dict) and response.get("kind") != "error"
        log_path = data_root / "日志.json"
        seq = sum(1 for _ in log_path.open("r", encoding="utf-8")) + 1 if log_path.exists() else 1
        fact = {
            "schema_version": "1.0.0",
            "kind": "task.submission_fact",
            "submission_seq": seq,
            "submission_id": f"sub-{seq:012d}",
            "accepted": accepted,
            "reason": "accepted" if accepted else "rejected",
            "request_id": request_id,
            "command": command,
            "extensions": {},
        }
        with log_path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(fact, ensure_ascii=False, separators=(",", ":")) + "\n")

        if isinstance(response, dict) and response.get("kind") not in {None, "error"}:
            memory_path = data_root / "记忆.json"
            memory_seq = sum(1 for _ in memory_path.open("r", encoding="utf-8")) + 1 if memory_path.exists() else 1
            record = dict(response)
            extensions = dict(record.get("extensions") or {})
            extensions["memory"] = {
                "run_id": None,
                "sequence": memory_seq,
                "recorded_seq": memory_seq,
                "source": "execution_engine",
                "command": command,
                "request_id": request_id,
            }
            record["extensions"] = extensions
            if not record.get("id"):
                record["id"] = f"mem-{memory_seq:012d}"
            with memory_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    except Exception:
        return


def main(argv: list[str] | None = None) -> int:
    """Read one request from stdin or ``--file`` and print one JSON envelope."""
    argv = list(sys.argv[1:] if argv is None else argv)
    request = None
    try:
        if argv and argv[0] in {"--file", "-f"}:
            if len(argv) != 2:
                raise StableError("CLI_ARGS_INVALID", "usage: python -m superintelligence [--file request.json | JSON]", "/argv")
            raw = Path(argv[1]).read_text(encoding="utf-8")
        elif argv:
            if len(argv) != 1 or not argv[0].lstrip().startswith("{"):
                raise StableError("CLI_ARGS_INVALID", "usage: python -m superintelligence [--file request.json | JSON]", "/argv")
            raw = argv[0]
        else:
            raw = sys.stdin.read()
        if not raw.strip():
            raise StableError("REQUEST_EMPTY", "stdin/file contains no JSON request", "/")
        request = parse_json(raw)
    except StableError as exc:
        response = error_result("", exc)
    except OSError:
        response = error_result("", StableError("REQUEST_READ_FAILED", "cannot read request file", "/"))
    except UnicodeDecodeError:
        response = error_result("", StableError("REQUEST_UTF8_INVALID", "request file is not UTF-8", "/"))
    else:
        response = handle_request(request)
    _persist_runtime(request, response)
    sys.stdout.write(json.dumps(response, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n")
    return 0 if response["kind"] != "error" else 1


if __name__ == "__main__":
    raise SystemExit(main())
