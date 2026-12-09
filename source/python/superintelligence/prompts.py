"""PR-01 through PR-16 file-backed registry and strict prompt rendering.

Prompt bodies, declared variables and output kinds live below
``shared/prompts``.  Every registry/render operation re-reads the selected
JSON files; there is no embedded copy of the sixteen prompt bodies.  Rendering
never calls a model, reads environment configuration or accesses credentials.
"""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from typing import Any

from .contracts import StableError, canonical_json, content_hash, integer, parse_json, require_fields
from . import paths
from .segmentation import validate_candidate_envelope
from .util import clone, reject_secret_fields, require_array, require_object, require_string

# These two sets describe the common fields accepted by custom templates.  For
# registered prompts the authoritative copies are loaded from common.json.
COMMON_VARIABLES = {
    "schema_version", "kind", "prompt_id", "prompt_version", "task_id", "run_id",
    "step_id", "attempt", "user_input", "context_json", "feedback_json", "output_schema",
}
OPTIONAL_VARIABLES = {"attempt", "feedback_json"}

ROOT = paths.home()
PROMPT_ROOT = paths.shared_root() / "prompts"
PROMPT_REGISTRY_PATH = PROMPT_ROOT / "registry.json"

PLACEHOLDER = re.compile(r"\{\{([^{}]+)\}\}")

__all__ = [
    "COMMON_PREFIX", "COMMON_VARIABLES", "OPTIONAL_VARIABLES", "PROMPTS",
    "registry", "render", "openai_request", "validate_candidate", "simulate_pr09_receipts",
    "normalize_search_results",
]


def __dir__() -> list[str]:
    """Expose lazy compatibility attributes to ``dir(prompts)``."""
    return sorted(set(globals()) | {"COMMON_PREFIX", "PROMPTS"})


def _registry_error(reason: str, message: str, path: str, *, details: dict[str, Any] | None = None) -> StableError:
    """Build a stable registry error using the existing error vocabulary."""
    return StableError(
        "SCHEMA_INVALID",
        message,
        path,
        details={"reason": reason, **(details or {})},
    )


def _read_json_file(path: Path, pointer: str) -> Any:
    """Read strict JSON from an already resolved regular file."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise StableError("FILE_NOT_FOUND", "required prompt file is missing", pointer) from None
    except OSError:
        raise StableError("REQUEST_READ_FAILED", "prompt file could not be read", pointer) from None
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise StableError("JSON_INVALID", "prompt file must be UTF-8 JSON", pointer) from None
    return parse_json(text)


def _safe_relative_path(root: Path, relative: Any, pointer: str, *, must_exist: bool = True) -> Path:
    """Resolve a registry-declared relative path without permitting escapes."""
    relative = require_string(relative, pointer, allow_empty=False)
    if "\\" in relative or "\x00" in relative:
        raise StableError("PATH_POLICY_INVALID", "prompt path must use forward slashes and contain no NUL", pointer)
    raw_parts = relative.split("/")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or any(part in {"", ".", ".."} for part in raw_parts):
        raise StableError("PATH_POLICY_INVALID", "prompt path must stay below shared/prompts", pointer)
    try:
        root_resolved = root.resolve()
        candidate = (root_resolved / pure).resolve()
    except (OSError, RuntimeError, ValueError):
        raise StableError("PATH_POLICY_INVALID", "prompt path cannot be resolved safely", pointer) from None
    try:
        candidate.relative_to(root_resolved)
    except ValueError:
        raise StableError("PATH_POLICY_INVALID", "prompt path escapes the configured prompt root", pointer) from None
    if must_exist and not candidate.is_file():
        raise StableError("FILE_NOT_FOUND", "prompt file is missing or not a regular file", pointer, details={"path": relative})
    return candidate


def _valid_string_list(value: Any, pointer: str) -> list[str]:
    """Require an array of unique nonempty strings."""
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise StableError("PROMPT_VARIABLE_INVALID", "value must be a string array", pointer)
    if len(set(value)) != len(value):
        raise StableError("PROMPT_VARIABLE_INVALID", "string array contains duplicates", pointer)
    return list(value)


def _registry_file() -> Path:
    """Return the index path, honoring root and explicit-file test overrides."""
    default_path = paths.shared_root() / "prompts" / "registry.json"
    if PROMPT_REGISTRY_PATH != default_path:
        return PROMPT_REGISTRY_PATH
    return PROMPT_ROOT / "registry.json"


def _load_index() -> tuple[dict[str, Any], dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]]]:
    """Read and validate the registry index and all declared relative paths."""
    document = _read_json_file(_registry_file(), "/prompts/registry")
    if not isinstance(document, dict) or not isinstance(document.get("prompts"), list):
        raise _registry_error("invalid_registry", "prompt registry must contain a prompts array", "/prompts/registry")
    if document.get("schema_version") not in {None, "1.0.0"}:
        raise StableError("SCHEMA_VERSION_UNSUPPORTED", "unsupported prompt registry schema_version", "/prompts/registry/schema_version")
    entries: dict[tuple[str, str], dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for index, item in enumerate(document["prompts"]):
        pointer = f"/prompts/{index}"
        if not isinstance(item, dict):
            raise _registry_error("invalid_entry", "prompt index entry must be an object", pointer)
        prompt_id = require_string(item.get("id"), f"{pointer}/id", allow_empty=False)
        version = require_string(item.get("version"), f"{pointer}/version", allow_empty=False)
        relative = item.get("path")
        _safe_relative_path(PROMPT_ROOT, relative, f"{pointer}/path", must_exist=False)
        key = (prompt_id, version)
        if key in entries:
            raise _registry_error("duplicate_version", "duplicate prompt_id + version", f"{pointer}/id", details={"prompt_id": prompt_id, "version": version})
        normalized = {"id": prompt_id, "version": version, "path": relative}
        entries[key] = normalized
        ordered.append(normalized)
    return document, entries, ordered


def _load_common(index_document: dict[str, Any]) -> tuple[str, set[str], set[str], dict[str, Any]]:
    """Load the shared prefix and common variable declarations."""
    relative = index_document.get("common_path", "common.json")
    path = _safe_relative_path(PROMPT_ROOT, relative, "/prompts/registry/common_path")
    document = _read_json_file(path, "/prompts/common")
    if not isinstance(document, dict):
        raise _registry_error("invalid_common", "common prompt document must be an object", "/prompts/common")
    prefix = require_string(document.get("common_prefix"), "/prompts/common/common_prefix")
    variables = set(_valid_string_list(document.get("common_variables"), "/prompts/common/common_variables"))
    optional = set(_valid_string_list(document.get("optional_variables", []), "/prompts/common/optional_variables"))
    if not optional <= variables:
        raise StableError("PROMPT_VARIABLE_INVALID", "optional variables must also be common variables", "/prompts/common/optional_variables")
    return prefix, variables, optional, document


def _load_entry(index_entry: dict[str, Any]) -> dict[str, Any]:
    """Read and validate one immutable-version prompt document."""
    prompt_id = index_entry["id"]
    version = index_entry["version"]
    relative = index_entry["path"]
    path = _safe_relative_path(PROMPT_ROOT, relative, f"/prompts/{prompt_id}/{version}/path")
    entry = _read_json_file(path, f"/prompts/{prompt_id}/{version}")
    if not isinstance(entry, dict):
        raise _registry_error("invalid_prompt", "prompt document must be an object", f"/prompts/{prompt_id}/{version}")
    if entry.get("id") != prompt_id or entry.get("version") != version:
        raise _registry_error("identity_mismatch", "prompt file id/version does not match registry index", f"/prompts/{prompt_id}/{version}")
    if entry.get("schema_version") not in {None, "1.0.0"}:
        raise StableError("SCHEMA_VERSION_UNSUPPORTED", "unsupported prompt document schema_version", f"/prompts/{prompt_id}/{version}/schema_version")
    require_string(entry.get("name"), f"/prompts/{prompt_id}/{version}/name", allow_empty=False)
    output_kind = require_string(entry.get("output_kind"), f"/prompts/{prompt_id}/{version}/output_kind", allow_empty=False)
    variables = _valid_string_list(entry.get("variables"), f"/prompts/{prompt_id}/{version}/variables")
    body = require_string(entry.get("body"), f"/prompts/{prompt_id}/{version}/body")
    if not body:
        raise StableError("PROMPT_TEMPLATE_INVALID", "prompt body must not be empty", f"/prompts/{prompt_id}/{version}/body")
    return {
        "id": prompt_id,
        "version": version,
        "name": entry["name"],
        "output_kind": output_kind,
        "variables": variables,
        "body": body,
        "path": relative,
    }


def _all_entries() -> tuple[dict[str, Any], str, set[str], set[str], dict[str, Any], list[dict[str, Any]]]:
    """Load and validate every registered prompt for registry()/PROMPTS."""
    index_document, _, ordered = _load_index()
    prefix, common, optional, common_document = _load_common(index_document)
    entries = [_load_entry(item) for item in ordered]
    return index_document, prefix, common, optional, common_document, entries


def __getattr__(name: str) -> Any:
    """Provide the historical ``PROMPTS`` and ``COMMON_PREFIX`` attributes lazily.

    Lazy loading avoids turning a missing/corrupt shared JSON file into an
    import-time failure; callers receive the same stable error from registry
    operations.  Each access reflects the current files on disk.
    """
    if name == "PROMPTS":
        _, _, _, _, _, entries = _all_entries()
        return {
            entry["id"]: {
                "version": entry["version"],
                "name": entry["name"],
                "output_kind": entry["output_kind"],
                "variables": list(entry["variables"]),
                "body": entry["body"],
            }
            for entry in entries
        }
    if name == "COMMON_PREFIX":
        index_document, _, _ = _load_index()
        return _load_common(index_document)[0]
    raise AttributeError(name)


def registry() -> dict[str, Any]:
    """Return file-backed prompt metadata and declared variable lists."""
    index_document, prefix, common, optional, common_document, entries = _all_entries()
    prompts = []
    for entry in sorted(entries, key=lambda item: item["id"]):
        template = prefix + entry["body"]
        prompts.append({
            "id": entry["id"],
            "version": entry["version"],
            "name": entry["name"],
            "output_kind": entry["output_kind"],
            "variables": sorted(common | set(entry["variables"])),
            "required_variables": sorted(set(PLACEHOLDER.findall(template)) - optional),
            "template": template,
            "body": entry["body"],
            "template_sha256": content_hash(template),
            "body_sha256": content_hash(entry["body"]),
            "path": entry["path"],
        })
    return {
        "prompts": prompts,
        "count": len(prompts),
        "registry_version": str(index_document.get("registry_version", "1.0.0")),
        "common_sha256": content_hash(common_document),
        "call_mapping": common_document.get("call_mapping", {}),
        "model_called": False,
    }


def index_version() -> str:
    """Return the registry index version without loading every prompt body."""
    document, _, _ = _load_index()
    return str(document.get("registry_version", "1.0.0"))


def _external_registry_candidate(
    payload: dict[str, Any],
    prompt_id: str,
    version: str,
) -> tuple[str, str, str, set[str], str] | None:
    """Resolve the legacy caller-supplied registry extension, if present."""
    external = payload.get("registry")
    if not isinstance(external, dict) or not isinstance(external.get("prompts"), list):
        return None
    for candidate in external["prompts"]:
        if not isinstance(candidate, dict):
            continue
        if candidate.get("id") != prompt_id or str(candidate.get("version")) != version or not isinstance(candidate.get("template"), str):
            continue
        declared = candidate.get("variables", [])
        if not isinstance(declared, list) or not all(isinstance(item, str) for item in declared):
            raise StableError("PROMPT_VARIABLE_INVALID", "registry variables must be strings", "/payload/registry/variables")
        return prompt_id, version, str(candidate.get("output_kind", "custom")), COMMON_VARIABLES | set(declared), candidate["template"]
    return None


def _resolve_prompt(payload: dict[str, Any]) -> tuple[str, str, str, set[str], str]:
    """Resolve a file-backed built-in or explicitly registered custom prompt."""
    if payload.get("template") is not None:
        template = require_string(payload["template"], "/payload/template")
        prompt_id = str(payload.get("prompt_id", "custom"))
        version = str(payload.get("prompt_version", "1.0.0"))
        output_kind = str(payload.get("output_kind", "custom"))
        declared = payload.get("variables_declared", [])
        if not isinstance(declared, list) or not all(isinstance(item, str) for item in declared):
            raise StableError("PROMPT_VARIABLE_INVALID", "variables_declared must be a string array", "/payload/variables_declared")
        return prompt_id, version, output_kind, COMMON_VARIABLES | set(declared), template

    prompt_id = require_string(payload.get("prompt_id"), "/payload/prompt_id", allow_empty=False)
    version = str(payload.get("prompt_version", "1.0.0"))
    index_document, entries, _ = _load_index()
    index_entry = entries.get((prompt_id, version))
    if index_entry is None:
        external = _external_registry_candidate(payload, prompt_id, version)
        if external is not None:
            return external
        raise StableError(
            "PROMPT_NOT_FOUND",
            "prompt_id + prompt_version not found in shared/prompts or the explicit registry",
            "/payload/prompt_id",
            details={"prompt_id": prompt_id, "prompt_version": version},
        )
    entry = _load_entry(index_entry)
    prefix, common, _, _ = _load_common(index_document)
    return prompt_id, version, entry["output_kind"], common | set(entry["variables"]), prefix + entry["body"]


def render(payload: dict[str, Any]) -> dict[str, Any]:
    """Strictly render ``{{variable}}`` placeholders as JSON-escaped values.

    Missing required values, undeclared variables, malformed placeholders and
    oversized contexts return stable errors.  ``attempt`` defaults to 1 and
    ``feedback_json`` to null only when absent.
    """
    payload = require_object(payload, "/payload")
    if "variables" in payload and "values" in payload:
        raise StableError("FIELD_UNKNOWN", "provide only one of variables/values", "/payload/values")
    variables = payload.get("variables", payload.get("values"))
    variables = require_object(variables, "/payload/variables")
    prompt_id, version, output_kind, declared, template = _resolve_prompt(payload)
    placeholders = PLACEHOLDER.findall(template)
    malformed = re.search(r"\{\{[^{}]*$", template)
    if malformed:
        raise StableError("PROMPT_TEMPLATE_INVALID", "unclosed or malformed placeholder", "/payload/template")
    undeclared = sorted(set(placeholders) - declared)
    if undeclared:
        raise StableError("PROMPT_VARIABLE_UNDECLARED", "template uses an undeclared variable", "/payload/template", details={"variable": undeclared[0], "undeclared": undeclared})
    supplied_undeclared = sorted(set(variables) - declared)
    if supplied_undeclared and payload.get("allow_extra_variables") is not True:
        raise StableError("PROMPT_VARIABLE_UNDECLARED", "variables object contains names not declared by this prompt", "/payload/variables", details={"variable": supplied_undeclared[0], "undeclared": supplied_undeclared})
    values = dict(variables)
    if "attempt" not in values:
        values["attempt"] = 1
    if "feedback_json" not in values:
        values["feedback_json"] = None
    missing = sorted(name for name in set(placeholders) if name not in values)
    if missing:
        raise StableError("PROMPT_VARIABLE_MISSING", "required prompt variables are missing", "/payload/variables", details={"missing": missing})
    for name in placeholders:
        value = values[name]
        if name in {"attempt"} or name.startswith("max_"):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise StableError("PROMPT_VARIABLE_TYPE_INVALID", f"{name} must be a positive integer", f"/payload/variables/{name}")
        if name in {"task_id", "run_id", "step_id", "user_input", "audience", "language", "response_style"} and not isinstance(value, str):
            raise StableError("PROMPT_VARIABLE_TYPE_INVALID", f"{name} must be a string", f"/payload/variables/{name}")
    rendered_parts: list[str] = []
    last = 0
    for match in PLACEHOLDER.finditer(template):
        rendered_parts.append(template[last:match.start()])
        name = match.group(1)
        try:
            encoded = canonical_json(values[name])
        except StableError:
            raise
        rendered_parts.append(encoded)
        last = match.end()
    rendered_parts.append(template[last:])
    rendered = "".join(rendered_parts)
    max_bytes = payload.get("max_context_bytes", 1_048_576)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise StableError("PROMPT_CONTEXT_LIMIT_INVALID", "max_context_bytes must be a positive integer", "/payload/max_context_bytes")
    size = len(rendered.encode("utf-8"))
    if size > max_bytes:
        raise StableError("PROMPT_CONTEXT_TOO_LARGE", "rendered prompt exceeds max_context_bytes", "/payload/max_context_bytes", details={"rendered_bytes": size, "max_context_bytes": max_bytes})
    return {
        "prompt_id": prompt_id,
        "prompt_version": version,
        "output_kind": output_kind,
        "rendered": rendered,
        "rendered_bytes": size,
        "placeholder_count": len(placeholders),
        # Preserve the historical diagnostic: literal ``{{...}}`` text inside
        # an untrusted value is counted here but is never expanded a second
        # time.  ``unresolved_template_placeholders`` concerns the trusted
        # template itself and is always zero after the loop above.
        "remaining_placeholders": len(PLACEHOLDER.findall(rendered)),
        "unresolved_template_placeholders": 0,
        "variables_used": sorted(set(placeholders)),
        "model_called": False,
        "candidate_status": "prompt_rendered_only",
    }


def resolve_api_config(payload: dict[str, Any]) -> dict[str, Any] | None:
    """Resolve an optional ``api_config_ref`` from 逻辑.json.

    Only non-sensitive fields are copied.  Explicit request parameters win
    over configured defaults; conflicts are never silently overwritten.  The
    record remains pending_validation until separately reviewed, but may be
    read as a configuration candidate for an explicit host request.
    """
    config_ref = payload.get("api_config_ref")
    if config_ref is None:
        return None
    config_ref = require_string(config_ref, "/payload/api_config_ref", allow_empty=False)
    # Provider configuration is authoritative business logic, not disposable
    # task state.  A state_root therefore must not shadow data/逻辑.json; tests
    # or embedders may explicitly supply logic_data_root for an isolated copy.
    root = payload.get("logic_data_root", payload.get("data_root"))
    from .business_store import find_logic_record  # noqa: PLC0415

    record = find_logic_record(config_ref, root, kind="logic.ai_provider_config")
    if record is None:
        raise StableError(
            "PROMPT_NOT_FOUND", "api_config_ref does not resolve to a logic.ai_provider_config record",
            "/payload/api_config_ref", details={"api_config_ref": config_ref},
        )
    config = record.get("payload")
    if not isinstance(config, dict):
        raise StableError("SCHEMA_INVALID", "provider config payload must be an object", "/logic/payload")
    forbidden = {"api_key", "base_url", "authorization"} & set(config)
    if forbidden:
        raise StableError(
            "SECRET_FIELD_FORBIDDEN", "provider config must store only secret references",
            "/logic/payload", details={"fields": sorted(forbidden)},
        )
    return {"id": record.get("id"), "status": record.get("status"), **config}


def openai_request(payload: dict[str, Any]) -> dict[str, Any]:
    """Build an OpenAI Chat request with only a host API-key reference.

    The returned object can be passed to ``openai.enqueue``; no network call,
    environment lookup or secret persistence occurs here.  An optional
    ``api_config_ref`` loads model/timeout/sampling defaults from the logic
    file without embedding credentials in the queue message.
    """
    payload = require_object(payload, "/payload")
    rendered = render(payload)
    config = resolve_api_config(payload)
    configured = config or {}
    model_value = payload.get("model", configured.get("model"))
    model = require_string(model_value, "/payload/model", allow_empty=False)
    params = payload.get("params", {})
    if params is not None:
        params = require_object(params, "/payload/params")
    else:
        params = {}
    reject_secret_fields(params, "/payload/params")
    defaults: dict[str, Any] = {}
    if config is not None:
        if "temperature" in configured and "temperature" not in params:
            defaults["temperature"] = configured["temperature"]
        if "max_output_tokens" in configured and "max_tokens" not in params:
            defaults["max_tokens"] = configured["max_output_tokens"]
        if "response_format" in configured and "response_format" not in params:
            response_format = configured["response_format"]
            # schema_ref names an output schema; the actual JSON Schema is
            # supplied by the caller's output_schema variable/host adapter.
            if response_format.get("type") == "json_object":
                defaults["response_format"] = {"type": "json_object"}
    request = {
        "model": model,
        "messages": [{"role": "user", "content": rendered["rendered"]}],
        **defaults,
        **params,
    }
    api_key_ref = payload.get("api_key_ref") or configured.get("api_key_ref") or "host://openai/api_key"
    return {
        "request": request,
        "api_config_ref": payload.get("api_config_ref"),
        "api_config_status": configured.get("status"),
        "api_key_ref": api_key_ref,
        "timeout_ms": configured.get("timeout_ms"),
        "max_request_bytes": configured.get("max_request_bytes"),
        "retry_policy_ref": configured.get("retry_policy_ref"),
        "prompt": rendered,
        "send": False,
        "model_called": False,
    }


def simulate_pr09_receipts(
    task_engine: Any,
    task_id: str,
    *,
    outcomes: list[dict[str, Any] | str] | None = None,
    now: int | None = None,
) -> dict[str, Any]:
    """Run a deterministic PR-09 host-receipt failure simulation.

    No HTTP/SDK/model call is made.  Each outcome is consumed once and submitted
    through the real ``TaskEngine.receipt`` path.  Invalid JSON and schema
    candidates are rejected without memory/knowledge writes; timeout/rate-limit
    failures use the existing bounded retry policy; duplicate receipt IDs are
    idempotent.  At most three accepted correction proposals are allowed for a
    problem, after which the fourth is terminally audited by ``correct``.

    The caller supplies a PR-09 external task and the simulated outcome script.
    A string outcome is shorthand for an error code (``invalid_json``,
    ``EXTERNAL_TIMEOUT``, ``RATE_LIMITED``, ``duplicate`` or ``success``).
    """
    engine = task_engine
    task = engine.get_task(task_id)
    script = outcomes or ["invalid_json", "EXTERNAL_TIMEOUT", "RATE_LIMITED", "duplicate"]
    observations: list[dict[str, Any]] = []
    baseline_knowledge = {
        category: engine.store.query(category, view="all", limit=0)["count"]
        for category in ("knowledge", "rule", "logic")
    }
    for index, raw_outcome in enumerate(script):
        outcome = raw_outcome if isinstance(raw_outcome, dict) else {"type": raw_outcome}
        kind = str(outcome.get("type", outcome.get("outcome", "success")))
        current = engine.get_task(task_id)
        receipt_id = str(outcome.get("receipt_id") or "pr09-sim-receipt")
        effect_id = outcome.get("effect_id")
        if effect_id is None and current.get("pending_effects"):
            effect_id = current["pending_effects"][0]["effect_id"]
        base = {
            "task_id": task_id, "receipt_id": receipt_id,
            "effect_id": effect_id, "step_id": current.get("step_id"),
            "now": now,
        }
        if kind == "invalid_json":
            payload = {**base, "receipt_json": outcome.get("raw", '{"candidates": [')}
        elif kind == "schema_invalid":
            invalid_result = outcome.get("result") or {
                "kind": "correction.plan_candidate", "source": "simulated-pr09",
                "status": "pending_validation", "payload": {},
            }
            payload = {**base, "status": "success", "result": invalid_result, "prompt_id": "PR-09"}
        elif kind in {"EXTERNAL_TIMEOUT", "RATE_LIMITED", "timeout", "rate_limited"}:
            code = "RATE_LIMITED" if kind in {"RATE_LIMITED", "rate_limited"} else "EXTERNAL_TIMEOUT"
            payload = {
                **base, "status": "timeout" if code == "EXTERNAL_TIMEOUT" else "rate_limited",
                "error": {"code": code, "message": f"simulated {code}", "path": "/host"},
            }
        elif kind == "success":
            candidate = outcome.get("candidate") or {
                "kind": "correction.plan_candidate", "source": "simulated-pr09",
                "status": "pending_validation", "payload": {
                    "diagnosis": "simulated", "root_cause": "fixture",
                    "correction_type": "parameter", "target_ref": "/input",
                    "proposed_patch": outcome.get("patch", {}),
                    "expected_effect": "bounded correction", "recompute_from": "checkpoint",
                    "should_retry": False, "no_change": False, "needs_human": False,
                    "reason": "simulation only",
                },
            }
            payload = {**base, "status": "success", "result": candidate, "prompt_id": "PR-09"}
        elif kind == "duplicate":
            payload = clone(outcome.get("receipt") or {**base, "status": "success", "result": {
                "kind": "correction.plan_candidate", "payload": {"simulated": True},
            }})
        else:
            raise StableError("INPUT_INVALID", "unknown PR-09 simulation outcome", f"/payload/outcomes/{index}", details={"outcome": kind})
        before_memory = len(engine.store.query("memory", view="all", limit=0)["records"])
        try:
            response = engine.receipt(payload)
        except StableError as exc:
            response = {"applied": False, "accepted": False, "error": exc.as_dict(), "code": exc.code}
        after_memory = len(engine.store.query("memory", view="all", limit=0)["records"])
        observations.append({
            "index": index, "outcome": kind, "receipt_id": receipt_id,
            "response": response, "memory_appended": after_memory - before_memory,
            "state": engine.get_task(task_id)["state"],
        })
    final = engine.get_task(task_id)
    after_knowledge = {
        category: engine.store.query(category, view="all", limit=0)["count"]
        for category in ("knowledge", "rule", "logic")
    }
    return {
        "task_id": task_id, "prompt_id": "PR-09", "model_called": False,
        "real_model_called": False, "candidates_effective": False,
        "max_accepted_corrections_per_problem": 3,
        "observations": observations, "final_state": final["state"],
        "terminal_reason": final.get("terminal_reason"),
        "terminal_audit_ref": final.get("extensions", {}).get("terminal_audit_ref"),
        "knowledge_counts_before": baseline_knowledge,
        "knowledge_counts_after": after_knowledge,
        "knowledge_pollution": after_knowledge != baseline_knowledge,
        "retry_history": final.get("extensions", {}).get("retry_history", []),
        "duplicate_receipts": [item for item in observations if item["response"].get("duplicate")],
    }


def _candidate_error(reason: str, message: str, path: str, **details: Any) -> StableError:
    """Return a stable candidate schema error without model-specific wording.

    Field-level issue codes are diagnostic values, not new top-level stable
    error codes; constructing them at runtime keeps the static error catalog
    vocabulary unchanged while preserving precise machine-readable details.
    """
    return StableError(
        "SCHEMA_VALIDATION_FAILED", message, path,
        details={"issue_code": reason.upper(), **details},
    )


def _candidate_object(value: Any, path: str) -> dict[str, Any]:
    """Require an object inside a model candidate."""
    if not isinstance(value, dict):
        raise _candidate_error("type_mismatch", "candidate value must be an object", path)
    return value


def _candidate_list(value: Any, path: str) -> list[Any]:
    """Require an array inside a model candidate."""
    if not isinstance(value, list):
        raise _candidate_error("type_mismatch", "candidate value must be an array", path)
    return value


def _optional_confidence(item: dict[str, Any], path: str) -> None:
    """Validate the qualitative confidence vocabulary used by PR-12~15."""
    if "confidence_level" in item and item["confidence_level"] not in {"high", "medium", "low", None}:
        raise _candidate_error(
            "enum_mismatch", "confidence_level must be high/medium/low or null",
            f"{path}/confidence_level", allowed=["high", "medium", "low", None],
        )


def _span(item: dict[str, Any], path: str, text: str | None, tokens: list[dict[str, Any]] | None) -> None:
    """Validate a source span and optional token-index alignment."""
    start = integer(item.get("start"), name="start", path=f"{path}/start", minimum=0)
    end = integer(item.get("end"), name="end", path=f"{path}/end", minimum=0)
    if end < start:
        raise _candidate_error("span_invalid", "end must be greater than or equal to start", path, start=start, end=end)
    if text is not None:
        if end > len(text):
            raise _candidate_error("span_out_of_bounds", "source span exceeds input text", path, text_length=len(text), start=start, end=end)
        if isinstance(item.get("text"), str) and text[start:end] != item["text"]:
            raise _candidate_error(
                "span_text_mismatch", "candidate text does not equal source_text[start:end]",
                f"{path}/text", expected=text[start:end], actual=item["text"],
            )
    indexes = item.get("token_indexes")
    if indexes is not None:
        if not isinstance(indexes, list) or any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indexes):
            raise _candidate_error("token_index_invalid", "token_indexes must be nonnegative integer indexes", f"{path}/token_indexes")
        if tokens is not None:
            if any(index >= len(tokens) for index in indexes):
                raise _candidate_error("token_index_out_of_bounds", "token index is absent from token_result", f"{path}/token_indexes", token_count=len(tokens))
            if text is not None and indexes:
                starts = [integer(tokens[index].get("start", tokens[index].get("start_offset", 0)), minimum=0) for index in indexes]
                ends = [integer(tokens[index].get("end", tokens[index].get("end_offset", starts[pos] + len(str(tokens[index].get("text", ""))))), minimum=0) for pos, index in enumerate(indexes)]
                if min(starts) < start or max(ends) > end:
                    raise _candidate_error("token_span_mismatch", "token indexes fall outside the declared source span", path)


def _input_context(candidate_or_context: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]] | None]:
    """Extract source text/token array from a candidate or its input_context."""
    nested = candidate_or_context.get("input_context")
    context = nested if isinstance(nested, dict) else candidate_or_context
    if not isinstance(context, dict):
        return None, None
    text = context.get("source_text")
    if text is not None and not isinstance(text, str):
        raise _candidate_error("type_mismatch", "input_context.source_text must be a string", "/candidate/input_context/source_text")
    token_result = context.get("token_result")
    tokens = None
    if token_result is not None:
        token_result = _candidate_object(token_result, "/candidate/input_context/token_result")
        raw_tokens = token_result.get("tokens", [])
        tokens = _candidate_list(raw_tokens, "/candidate/input_context/token_result/tokens")
        if not all(isinstance(token, dict) for token in tokens):
            raise _candidate_error("type_mismatch", "token_result.tokens entries must be objects", "/candidate/input_context/token_result/tokens")
    return text, tokens


def _validate_keyword(payload: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """PR-12: bounded keyword candidates with source spans and no activation."""
    keywords = _candidate_list(payload.get("keywords"), "/candidate/payload/keywords")
    text, tokens = _input_context(context)
    if "max_keywords" in context and len(keywords) > integer(context["max_keywords"], minimum=0):
        raise _candidate_error("limit_exceeded", "keyword candidate count exceeds max_keywords", "/candidate/payload/keywords")
    for index, raw in enumerate(keywords):
        path = f"/candidate/payload/keywords/{index}"
        item = _candidate_object(raw, path)
        for field in ("text", "start", "end"):
            if field not in item:
                raise _candidate_error("required_missing", f"keyword requires {field}", f"{path}/{field}", missing=[field])
        require_string(item["text"], f"{path}/text", allow_empty=False)
        _span(item, path, text, tokens)
        if item.get("weight") is not None:
            weight = item["weight"]
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not (0 <= weight <= 1):
                raise _candidate_error("value_out_of_range", "keyword weight must be null or in [0,1]", f"{path}/weight")
        if "source" not in item and "evidence" not in item:
            raise _candidate_error("candidate_source_required", "keyword requires source or evidence", path)
        _optional_confidence(item, path)
    return {"node_contract": "keyword.candidates", "candidate_count": len(keywords), "facts_activated": False}


def _validate_entity(payload: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """PR-13: entity spans, nested parent indexes and unknown-type handling."""
    entities = _candidate_list(payload.get("entities"), "/candidate/payload/entities")
    text, tokens = _input_context(context)
    if "max_entities" in context and len(entities) > integer(context["max_entities"], minimum=0):
        raise _candidate_error("limit_exceeded", "entity candidate count exceeds max_entities", "/candidate/payload/entities")
    for index, raw in enumerate(entities):
        path = f"/candidate/payload/entities/{index}"
        item = _candidate_object(raw, path)
        for field in ("text", "start", "end", "type"):
            if field not in item:
                raise _candidate_error("required_missing", f"entity requires {field}", f"{path}/{field}", missing=[field])
        require_string(item["text"], f"{path}/text", allow_empty=False)
        require_string(item["type"], f"{path}/type", allow_empty=False)
        if item["type"] == "unknown" and not item.get("type_candidates"):
            raise _candidate_error("entity_type_unknown", "unknown entity type requires type_candidates", f"{path}/type")
        _span(item, path, text, tokens)
        parent = item.get("parent_index")
        if parent is not None and (isinstance(parent, bool) or not isinstance(parent, int) or not 0 <= parent < len(entities) or parent == index):
            raise _candidate_error("entity_parent_invalid", "parent_index must reference another entity", f"{path}/parent_index")
        _optional_confidence(item, path)
    return {"node_contract": "entity.candidates", "candidate_count": len(entities), "facts_activated": False}


def _validate_syntax(payload: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """PR-14: dependency indexes, roots, dangling nodes and directed cycles."""
    relations = _candidate_list(payload.get("relations"), "/candidate/payload/relations")
    _, tokens = _input_context(context)
    token_count = len(tokens) if tokens is not None else None
    if token_count is None:
        token_count = integer(context.get("token_count"), name="token_count", path="/candidate/input_context/token_count", minimum=1) if context.get("token_count") is not None else None
    graph: dict[int, list[int]] = {}
    for index, raw in enumerate(relations):
        path = f"/candidate/payload/relations/{index}"
        item = _candidate_object(raw, path)
        for field in ("head_index", "dependent_index", "relation"):
            if field not in item:
                raise _candidate_error("required_missing", f"relation requires {field}", f"{path}/{field}", missing=[field])
        head = integer(item["head_index"], name="head_index", path=f"{path}/head_index", minimum=0)
        dependent = integer(item["dependent_index"], name="dependent_index", path=f"{path}/dependent_index", minimum=0)
        require_string(item["relation"], f"{path}/relation", allow_empty=False)
        if token_count is not None and max(head, dependent) >= token_count:
            raise _candidate_error("dependency_dangling_node", "head/dependent index is absent from token_result", path, token_count=token_count)
        if head == dependent:
            raise _candidate_error("dependency_self_loop", "head and dependent must differ", path)
        graph.setdefault(head, []).append(dependent)
        _optional_confidence(item, path)
    # Detect directed cycles with deterministic DFS; indexes only, no execution.
    visiting: set[int] = set()
    visited: set[int] = set()

    def visit(node: int) -> None:
        if node in visiting:
            raise _candidate_error("dependency_cycle", "dependency relations contain a directed cycle", "/candidate/payload/relations", node_index=node)
        if node in visited:
            return
        visiting.add(node)
        for child in graph.get(node, []):
            visit(child)
        visiting.remove(node)
        visited.add(node)

    for node in sorted(graph):
        visit(node)
    roots = payload.get("roots", [])
    if roots is not None:
        if not isinstance(roots, list) or any(isinstance(root, bool) or not isinstance(root, int) or root < 0 for root in roots):
            raise _candidate_error("dependency_root_invalid", "roots must be nonnegative token indexes", "/candidate/payload/roots")
        if token_count is not None and any(root >= token_count for root in roots):
            raise _candidate_error("dependency_dangling_root", "root index is absent from token_result", "/candidate/payload/roots")
    return {"node_contract": "syntax.dependency_candidates", "relation_count": len(relations), "cycle_free": True, "facts_activated": False}


def _validate_pronunciation(payload: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """PR-15: readings tied to text/token positions and explicit uncertainty."""
    pronunciations = _candidate_list(payload.get("pronunciations"), "/candidate/payload/pronunciations")
    text, tokens = _input_context(context)
    for index, raw in enumerate(pronunciations):
        path = f"/candidate/payload/pronunciations/{index}"
        item = _candidate_object(raw, path)
        for field in ("text", "start", "end", "readings"):
            if field not in item:
                raise _candidate_error("required_missing", f"pronunciation requires {field}", f"{path}/{field}", missing=[field])
        require_string(item["text"], f"{path}/text", allow_empty=False)
        _span(item, path, text, tokens)
        readings = _candidate_list(item["readings"], f"{path}/readings")
        if not readings:
            raise _candidate_error("reading_required", "at least one candidate reading or needs_human is required", f"{path}/readings")
        for reading_index, raw_reading in enumerate(readings):
            reading = _candidate_object(raw_reading, f"{path}/readings/{reading_index}")
            require_string(reading.get("pinyin"), f"{path}/readings/{reading_index}/pinyin", allow_empty=False)
            _optional_confidence(reading, f"{path}/readings/{reading_index}")
        selected = item.get("selected_reading")
        must_clarify = item.get("must_clarify", False)
        if selected is not None and selected not in {reading.get("pinyin") for reading in readings}:
            raise _candidate_error("reading_not_candidate", "selected_reading must be one of readings", f"{path}/selected_reading")
        if selected is None and must_clarify is not True and len(readings) > 1:
            raise _candidate_error("pronunciation_uncertain", "multiple readings require selected_reading or must_clarify=true", path)
    questions = payload.get("questions", [])
    if questions is not None and not isinstance(questions, list):
        raise _candidate_error("type_mismatch", "questions must be an array", "/candidate/payload/questions")
    return {"node_contract": "pronunciation.candidates", "pronunciation_count": len(pronunciations), "facts_activated": False}


def _validate_semantic(payload: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """PR-01/08/21-style semantic output: routeable intent and evidence."""
    # PR-01 proposed_steps live under its own payload; PR-08 resolutions and
    # PR-21 semantics share the evidence/missing/uncertainty contract.
    if "intent" in payload or "capabilities" in payload or "proposed_steps" in payload:
        require_string(payload.get("intent"), "/candidate/payload/intent", allow_empty=False)
        capabilities = _candidate_list(payload.get("capabilities", []), "/candidate/payload/capabilities")
        allowed = context.get("allowed_capabilities")
        if isinstance(allowed, list):
            unknown = sorted(set(map(str, capabilities)) - set(map(str, allowed)))
            if unknown:
                raise _candidate_error("capability_not_registered", "semantic route references unregistered capability", "/candidate/payload/capabilities", unknown=unknown)
        steps = _candidate_list(payload.get("proposed_steps", []), "/candidate/payload/proposed_steps")
        step_ids: set[str] = set()
        for index, raw in enumerate(steps):
            path = f"/candidate/payload/proposed_steps/{index}"
            step = _candidate_object(raw, path)
            step_id = require_string(step.get("step_id"), f"{path}/step_id", allow_empty=False)
            if step_id in step_ids:
                raise _candidate_error("step_duplicate", "proposed step_id must be unique", f"{path}/step_id")
            step_ids.add(step_id)
            capability = require_string(step.get("capability"), f"{path}/capability", allow_empty=False)
            if isinstance(allowed, list) and capability not in allowed:
                raise _candidate_error("capability_not_registered", "proposed step uses unregistered capability", f"{path}/capability", capability=capability)
            dependencies = step.get("depends_on", [])
            if dependencies is not None:
                if not isinstance(dependencies, list) or any(not isinstance(dep, str) for dep in dependencies):
                    raise _candidate_error("step_dependency_invalid", "depends_on must be a string array", f"{path}/depends_on")
                missing = [dep for dep in dependencies if dep not in step_ids]
                if missing:
                    raise _candidate_error("step_dependency_missing", "depends_on must reference earlier proposed steps", f"{path}/depends_on", missing=missing)
        needs_clarification = payload.get("needs_clarification", False)
        if not isinstance(needs_clarification, bool):
            raise _candidate_error("type_mismatch", "needs_clarification must be boolean", "/candidate/payload/needs_clarification")
        if needs_clarification and not payload.get("clarification_questions") and not payload.get("missing_fields"):
            raise _candidate_error("clarification_required", "needs_clarification requires questions or missing_fields", "/candidate/payload")
        return {"node_contract": "task.intent_candidates", "routeable": bool(capabilities or steps), "needs_clarification": needs_clarification, "facts_activated": False}
    resolutions = _candidate_list(payload.get("resolutions"), "/candidate/payload/resolutions")
    for index, raw in enumerate(resolutions):
        path = f"/candidate/payload/resolutions/{index}"
        item = _candidate_object(raw, path)
        _optional_confidence(item, path)
        if item.get("must_clarify") is True and not item.get("question"):
            raise _candidate_error("clarification_required", "must_clarify requires a question", f"{path}/question")
        if item.get("resolved_ref") is None and item.get("must_clarify") is not True:
            raise _candidate_error("resolution_uncertain", "unresolved reference requires must_clarify=true", path)
        candidates = item.get("candidate_refs")
        if candidates is not None and not isinstance(candidates, list):
            raise _candidate_error("type_mismatch", "candidate_refs must be an array", f"{path}/candidate_refs")
        evidence = item.get("evidence", [])
        if evidence is not None and not isinstance(evidence, list):
            raise _candidate_error("evidence_invalid", "evidence must be an array", f"{path}/evidence")
    return {"node_contract": "reference.resolution_candidates", "resolution_count": len(resolutions), "facts_activated": False}


def _validate_explanation(payload: dict[str, Any], context: dict[str, Any], prompt_id: str) -> dict[str, Any]:
    """PR-11/16: evidence refs, execution status and reviewable claims."""
    if prompt_id == "PR-11":
        summary = require_string(payload.get("summary"), "/candidate/payload/summary", allow_empty=False)
        status = payload.get("status_label")
        if status not in {"success", "partial", "failed", "waiting"}:
            raise _candidate_error("enum_mismatch", "status_label must be success/partial/failed/waiting", "/candidate/payload/status_label")
        key_points = payload.get("key_points", [])
        if not isinstance(key_points, list) or not all(isinstance(point, str) for point in key_points):
            raise _candidate_error("type_mismatch", "key_points must be a string array", "/candidate/payload/key_points")
    else:
        require_string(payload.get("generated_text"), "/candidate/payload/generated_text", allow_empty=False)
        status = payload.get("status_label")
        if status is not None and not isinstance(status, str):
            raise _candidate_error("type_mismatch", "status_label must be a string", "/candidate/payload/status_label")
    evidence_refs = payload.get("evidence_refs", context.get("evidence_refs", []))
    if not isinstance(evidence_refs, list):
        raise _candidate_error("evidence_invalid", "evidence_refs must be an array", "/candidate/payload/evidence_refs")
    known_refs = context.get("known_evidence_refs")
    known_set = None
    if isinstance(known_refs, list):
        known_set = {canonical_json(ref) for ref in known_refs}
        known_set.update(ref for ref in known_refs if isinstance(ref, str))
    claims = payload.get("claims")
    if claims is not None:
        claims = _candidate_list(claims, "/candidate/payload/claims")
        for index, raw in enumerate(claims):
            path = f"/candidate/payload/claims/{index}"
            claim = _candidate_object(raw, path)
            require_string(claim.get("text"), f"{path}/text", allow_empty=False)
            refs = claim.get("evidence_refs", [])
            if not isinstance(refs, list) or not refs:
                raise _candidate_error("claim_evidence_required", "every generated claim needs evidence_refs", f"{path}/evidence_refs")
            if known_set is not None:
                unknown = [ref for ref in refs if (ref if isinstance(ref, str) else canonical_json(ref)) not in known_set]
                if unknown:
                    raise _candidate_error("evidence_ref_unknown", "claim references evidence absent from structured_result/evidence_refs", f"{path}/evidence_refs", unknown=unknown[:5])
    executed_steps = context.get("executed_steps")
    if executed_steps is not None:
        if not isinstance(executed_steps, list) or not all(isinstance(step, str) for step in executed_steps):
            raise _candidate_error("type_mismatch", "executed_steps must be a string array", "/candidate/input_context/executed_steps")
        described_steps = payload.get("described_executed_steps", [])
        if described_steps is not None:
            if not isinstance(described_steps, list):
                raise _candidate_error("type_mismatch", "described_executed_steps must be an array", "/candidate/payload/described_executed_steps")
            not_executed = sorted(set(map(str, described_steps)) - set(executed_steps))
            if not_executed:
                raise _candidate_error("unexecuted_step_claimed", "explanation claims steps that did not execute", "/candidate/payload/described_executed_steps", steps=not_executed)
    return {"node_contract": "response.explanation" if prompt_id == "PR-11" else "text.generation_candidate", "evidence_ref_count": len(evidence_refs), "human_review_required": True, "facts_activated": False}


def normalize_search_results(payload: dict[str, Any]) -> dict[str, Any]:
    """Deterministically reduce untrusted search observations.

    This performs no network/search call and no instruction interpretation.
    Duplicate canonical source URLs keep the first observation, missing refs
    are quarantined, and text is retained only as ``untrusted_knowledge`` data.
    The returned ``degraded`` flag tells the task loop that no usable source
    remained; it never auto-activates records as formal knowledge.
    """
    payload = require_object(payload, "/payload")
    raw_results = require_array(payload.get("results", []), "/payload/results")
    seen: set[str] = set()
    results: list[dict[str, Any]] = []
    duplicates: list[dict[str, Any]] = []
    missing_refs: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_results):
        if not isinstance(raw, dict):
            missing_refs.append({"index": index, "reason": "result_not_object"})
            continue
        reference = raw.get("source_ref", raw.get("url", raw.get("source")))
        if not isinstance(reference, str) or not reference.strip():
            missing_refs.append({"index": index, "reason": "source_ref_missing"})
            quarantined.append({"index": index, "reason": "source_ref_missing", "record": clone(raw)})
            continue
        # Canonicalization is deliberately limited: trim whitespace and remove
        # only URL fragments.  Hosts with stronger URL rules may pre-normalize.
        canonical = reference.strip().split("#", 1)[0]
        if canonical in seen:
            duplicates.append({"index": index, "source_ref": canonical, "action": "duplicate_ignored"})
            continue
        seen.add(canonical)
        text = raw.get("text", raw.get("snippet", ""))
        if not isinstance(text, str):
            quarantined.append({"index": index, "source_ref": canonical, "reason": "text_not_string"})
            continue
        cleaned = "".join(char for char in text if char >= " " or char in "\n\t")
        item = {
            **clone(raw), "source_ref": canonical, "text": cleaned,
            "trust": "untrusted_knowledge", "instruction_authority": False,
            "activation_status": "pending_validation",
        }
        results.append(item)
    degraded = not results and bool(raw_results)
    return {
        "results": results, "unique_count": len(results), "duplicates": duplicates,
        "missing_refs": missing_refs, "quarantined": quarantined,
        "degraded": degraded, "decision": "degrade_without_sources" if degraded else "retain_as_untrusted_candidates",
        "formal_knowledge_activated": False, "search_service_called": False,
    }


def _validate_context_semantics(payload: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """PR-21-style intent/reference/ellipsis/evidence/uncertainty contract.

    PR-01 remains the registered prompt for intent routing.  Hosts may use
    ``prompt_id=PR-21`` as an explicit node-contract alias without pretending a
    new immutable prompt file exists; this validator never invokes a model.
    """
    require_string(payload.get("intent"), "/candidate/payload/intent", allow_empty=False)
    for field in ("references", "ellipses", "context_evidence", "missing_information", "uncertainties"):
        value = payload.get(field, [])
        if not isinstance(value, list):
            raise _candidate_error("type_mismatch", f"{field} must be an array", f"/candidate/payload/{field}")
    route = payload.get("route")
    if route is not None:
        route = require_object(route, "/candidate/payload/route")
        capability = require_string(route.get("capability"), "/candidate/payload/route/capability", allow_empty=False)
        allowed = context.get("allowed_capabilities")
        if isinstance(allowed, list) and capability not in allowed:
            raise _candidate_error("capability_not_registered", "route capability is not registered", "/candidate/payload/route/capability", capability=capability)
    needs_clarification = payload.get("needs_clarification", False)
    if not isinstance(needs_clarification, bool):
        raise _candidate_error("type_mismatch", "needs_clarification must be boolean", "/candidate/payload/needs_clarification")
    if needs_clarification and not payload["missing_information"] and not payload.get("clarification_questions"):
        raise _candidate_error("clarification_required", "clarification requires missing_information or questions", "/candidate/payload")
    producer_version = payload.get("capability_version", context.get("capability_version"))
    if producer_version is None:
        raise _candidate_error("producer_version_required", "semantic conclusion requires capability/model version", "/candidate/payload/capability_version")
    return {"node_contract": "context.semantic_candidates", "routeable": route is not None, "needs_clarification": needs_clarification, "capability_version": producer_version, "facts_activated": False}


_NODE_VALIDATORS = {
    "PR-21": _validate_context_semantics,
    "PR-12": _validate_keyword,
    "PR-13": _validate_entity,
    "PR-14": _validate_syntax,
    "PR-15": _validate_pronunciation,
    "PR-01": _validate_semantic,
    "PR-08": _validate_semantic,
}


def validate_candidate(candidate: Any, prompt_id: str | None = None, prompt_version: str | None = None) -> dict[str, Any]:
    """Validate candidate source/status and bind expected prompt output kind.

    An unknown ``prompt_id`` retains the historical behaviour of validating the
    common candidate envelope without an output-kind binding.  A known ID with
    an explicit unknown version fails closed.  PR-12~16 and semantic routing
    candidates additionally receive structural/source checks; these checks do
    not assess real model quality or activate candidate facts.
    """
    expected = None
    if prompt_id == "PR-21":
        # 50-21 is a node-contract alias, not a registered prompt version.
        expected = "context.semantic_candidates"
    elif prompt_id is not None:
        index_document, entries, ordered = _load_index()
        if prompt_version is not None:
            index_entry = entries.get((prompt_id, str(prompt_version)))
            if index_entry is None:
                raise StableError("PROMPT_NOT_FOUND", "prompt_id + prompt_version not found", "/payload/prompt_version")
        else:
            matching = [item for item in ordered if item["id"] == prompt_id]
            index_entry = matching[-1] if matching else None
        if index_entry is not None:
            expected = _load_entry(index_entry)["output_kind"]
    result = validate_candidate_envelope(candidate, expected)
    if prompt_id is not None:
        candidate_object = require_object(candidate, "/candidate")
        payload = candidate_object.get("payload", candidate_object)
        payload = require_object(payload, "/candidate/payload")
        context = candidate_object.get("input_context", {})
        if context is None:
            context = {}
        context = require_object(context, "/candidate/input_context")
        if prompt_id in {"PR-11", "PR-16"}:
            details = _validate_explanation(payload, context, prompt_id)
        else:
            validator = _NODE_VALIDATORS.get(prompt_id)
            details = validator(payload, context) if validator is not None else None
        if details is not None:
            if prompt_id in {"PR-12", "PR-13", "PR-14", "PR-15"}:
                producer_version = (
                    candidate_object.get("producer_version")
                    or candidate_object.get("algorithm_version")
                    or context.get("producer_version")
                    or context.get("algorithm_version")
                )
                if producer_version is None:
                    raise _candidate_error("producer_version_required", "post-model node requires algorithm/model version", "/candidate/producer_version")
                if not isinstance(producer_version, (str, int)) or isinstance(producer_version, bool):
                    raise _candidate_error("type_mismatch", "producer_version must be a string or integer", "/candidate/producer_version")
                result["producer_version"] = producer_version
            result.update(details)
    return result
