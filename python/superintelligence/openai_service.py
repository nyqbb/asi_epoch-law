"""epoch-law (EL) OpenAI-compatible host service (超级智能.md 第一部分 §6).

The specification assigns the OpenAI-compatible transport to the host layer:
HTTP endpoints, the full Chat Completions parameter surface, SSE streaming and
OpenAI error envelopes live here.  The core stays deterministic, offline and
disk-backed — ``model_called`` remains false; the service is itself the host
that folds the receipt for epoch-law's own deterministic answer.

Message-queue integration (§6.1/§6.3): every chat request is converted with
``openai_to_task`` into a standard ``task.submit``/``external.ai.request``
message, the task engine drains its queues, and the host completes the task
through an idempotent ``receipt``.  Correlation ``request_id ↔ task_id ↔
message_id ↔ effect_id`` is preserved end to end.

Disk mode (省内存空间方式): the service never bulk-loads knowledge files.
Task state is accessed through RecordStore coordinate reads with a bounded
page cache, request bodies are size-capped, and streaming responses are
written incrementally chunk by chunk.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .contracts import StableError, canonical_json, content_hash
from . import file_model, paths
from .segmentation import segment
from .task_engine import TaskEngine, openai_protocol_contract, openai_to_task

SERVICE_NAME = "epoch-law"
SERVICE_ABBREVIATION = "EL"
SERVICE_VERSION = "1.0.0"
PROTOCOL = "openai-compatible-chat"
MODEL_ID = "epoch-law"
MODEL_ALIASES = ("epoch-law", "EL")
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11433  # 本项目固定为 Ollama 默认端口 11434 减 1；协议仍兼容 Ollama
DEFAULT_STATE_ROOT = "state"
DEFAULT_RUNTIME = "python"
LANGUAGE_VARIANTS = ("python", "zig")
OLLAMA_MODEL_NAME = "epoch-law(python):latest"
MAX_BODY_BYTES = 8 * 1024 * 1024
MAX_STREAM_CHUNK_CHARS = 256
ENDPOINTS = (
    {"method": "GET", "path": "/health", "description": "service health and identity"},
    {"method": "GET", "path": "/v1/models", "description": "list served models (OpenAI)"},
    {"method": "GET", "path": "/v1/models/{model}", "description": "model detail; EL resolves to epoch-law"},
    {"method": "POST", "path": "/v1/chat/completions", "description": "OpenAI Chat Completions surface"},
    {"method": "GET", "path": "/api/version", "description": "Ollama version"},
    {"method": "GET", "path": "/api/tags", "description": "Ollama local models"},
    {"method": "POST", "path": "/api/show", "description": "Ollama model information"},
    {"method": "POST", "path": "/api/chat", "description": "Ollama chat surface"},
    {"method": "POST", "path": "/api/generate", "description": "Ollama generate surface"},
)

# Full OpenAI Chat Completions parameter surface.  Values follow the OpenAI
# reference; unknown parameters pass through to task params unchanged.
PARAMETER_TABLE: dict[str, dict[str, Any]] = {
    "model": {"type": "string", "required": True, "accepted": list(MODEL_ALIASES), "canonical": MODEL_ID},
    "messages": {"type": "array", "required": True, "item": {"role": "system|user|assistant|tool", "content": "string"}},
    "temperature": {"type": "number", "default": 1, "minimum": 0, "maximum": 2},
    "top_p": {"type": "number", "default": 1, "minimum": 0, "maximum": 1},
    "n": {"type": "integer", "default": 1, "minimum": 1, "maximum": 128},
    "stream": {"type": "boolean", "default": False},
    "stream_options": {"type": "object", "fields": {"include_usage": "boolean"}},
    "stop": {"type": "string|array", "max_items": 4},
    "max_tokens": {"type": "integer", "minimum": 1},
    "max_completion_tokens": {"type": "integer", "minimum": 1},
    "presence_penalty": {"type": "number", "default": 0, "minimum": -2, "maximum": 2},
    "frequency_penalty": {"type": "number", "default": 0, "minimum": -2, "maximum": 2},
    "logit_bias": {"type": "object", "item": "token_id -> -100..100"},
    "logprobs": {"type": "boolean", "default": False},
    "top_logprobs": {"type": "integer", "minimum": 0, "maximum": 20},
    "response_format": {"type": "object", "fields": {"type": "text|json_object"}},
    "seed": {"type": "integer"},
    "tools": {"type": "array"},
    "tool_choice": {"type": "string|object", "values": ["none", "auto", "required"]},
    "parallel_tool_calls": {"type": "boolean", "default": True},
    "user": {"type": "string"},
    "service_tier": {"type": "string", "values": ["auto", "default"]},
    "metadata": {"type": "object"},
    "store": {"type": "boolean", "default": False},
    "request_id": {"type": "string", "note": "OpenAI-compatible extension: idempotency key (§4.3)"},
}

HIDDEN_PARAMS = frozenset({"model", "messages", "request_id", "id", "api_key", "authorization", "Authorization"})
# Deterministic logical base for OpenAI ``created`` fields: the service never
# reads the wall clock (AUDIT-NO-HIDDEN-CLOCK); hosts that need wall time map
# it outside the core.
LOGICAL_TIME_BASE = 0


def resolve_model(value: Any) -> str:
    """Map ``epoch-law``/``EL`` to the canonical display id with language variant.

    Accepted forms: ``epoch-law``/``EL`` (default runtime python), with optional
    ``:latest`` tag, and bracketed language variants ``epoch-law(python)``/
    ``epoch-law(zig)``/``EL(python)``/``EL(zig)``.
    """
    if isinstance(value, str) and value:
        name, _, tag = value.partition(":")
        if tag and tag != "latest":
            raise StableError("MODEL_NOT_SUPPORTED", f"model tag '{tag}' is not served; use ':latest' only", "/payload/model")
        base, sep, lang = name.partition("(")
        base = base.strip()
        if sep:
            lang = lang.rstrip(")")
            if lang not in LANGUAGE_VARIANTS:
                raise StableError(
                    "MODEL_NOT_SUPPORTED",
                    f"model language '{lang}' is not served; use python or zig",
                    "/payload/model",
                )
        else:
            lang = DEFAULT_RUNTIME
        if base in MODEL_ALIASES:
            return f"epoch-law({lang})"
    raise StableError(
        "MODEL_NOT_SUPPORTED",
        "model must be 'epoch-law' or 'EL' (optionally ':latest' or language variant 'epoch-law(python)'/'epoch-law(zig)')",
        "/payload/model",
    )


def resolve_runtime(display_model: str) -> str:
    """Return the runtime language of a resolved display model id."""
    return "zig" if display_model.endswith("(zig)") else "python"


def iso_created(logical_now: int) -> str:
    """Deterministic ISO-8601 created_at: epoch base + logical seconds (no wall clock)."""
    moment = datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=max(0, logical_now))
    return moment.strftime("%Y-%m-%dT%H:%M:%S.") + f"{moment.microsecond:06d}Z"


def _number(name: str, value: Any, minimum: float, maximum: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StableError("INPUT_INVALID", f"{name} must be a number", f"/payload/{name}")
    if not minimum <= value <= maximum:
        raise StableError(
            "OUT_OF_RANGE", f"{name} must be within [{minimum}, {maximum}]", f"/payload/{name}",
        )


def validate_parameters(request: dict[str, Any]) -> dict[str, Any]:
    """Validate the documented OpenAI parameter ranges; return pass-through params."""
    spec = PARAMETER_TABLE
    temperature = request.get("temperature", 1)
    if temperature != 1 or "temperature" in request:
        _number("temperature", temperature, spec["temperature"]["minimum"], spec["temperature"]["maximum"])
    if "top_p" in request:
        _number("top_p", request["top_p"], spec["top_p"]["minimum"], spec["top_p"]["maximum"])
    if "n" in request:
        value = request["n"]
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 128:
            raise StableError("OUT_OF_RANGE", "n must be an integer within [1, 128]", "/payload/n")
    for name in ("presence_penalty", "frequency_penalty"):
        if name in request:
            _number(name, request[name], -2, 2)
    if "top_logprobs" in request:
        value = request["top_logprobs"]
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 20:
            raise StableError("OUT_OF_RANGE", "top_logprobs must be within [0, 20]", "/payload/top_logprobs")
    for name in ("max_tokens", "max_completion_tokens"):
        if name in request:
            value = request[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise StableError("INPUT_INVALID", f"{name} must be a positive integer", f"/payload/{name}")
    if "stop" in request:
        stop = request["stop"]
        if isinstance(stop, str):
            stop = [stop]
        if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(item, str) for item in stop):
            raise StableError("INPUT_INVALID", "stop must be a string or up to 4 strings", "/payload/stop")
    if "stream_options" in request:
        options = request["stream_options"]
        if not isinstance(options, dict):
            raise StableError("INPUT_INVALID", "stream_options must be an object", "/payload/stream_options")
    return {key: value for key, value in request.items() if key not in HIDDEN_PARAMS}


def deterministic_reply(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """epoch-law's local deterministic answer for the latest user message.

    No external model is called (model_called stays false).  The core's
    language-to-spacetime capability runs on the message text; its dictionary
    integration from ``data/数据.json`` is a documented pending task, so the
    reply degrades gracefully to a structured deterministic answer.
    """
    user_messages = [str(m.get("content") or "") for m in messages if m.get("role") == "user"]
    text = user_messages[-1] if user_messages else ""
    try:
        analysis = segment({"text": text})
        reply_body = canonical_json(analysis.get("result", analysis))
    except StableError:
        reply_body = json.dumps({"text": text, "analysis": "dictionary not attached"}, ensure_ascii=False, sort_keys=True)
    reply = (
        f"[{SERVICE_NAME} ({SERVICE_ABBREVIATION})] 确定性本地应答（外部模型回执未配置，model_called=false）。\n"
        f"收到消息：{text}\n"
        f"核心分析：{reply_body}"
    )
    return {"role": "assistant", "content": reply, "analysis": reply_body}


def upstream_timeout_seconds(file_model_config: Any = None) -> float:
    """Allow the Web proxy to wait for the core's bounded file deadline.

    Normal loopback requests retain the 120s default.  File mode adds 30s for
    task folding and response delivery above the configured polling timeout.
    """
    if file_model_config is None:
        return 120.0
    try:
        if isinstance(file_model_config, file_model.FileModelConfig):
            wait = file_model_config.timeout_seconds
        elif isinstance(file_model_config, dict) and file_model_config.get("enabled"):
            wait = float(file_model_config.get("timeout_seconds", file_model.DEFAULT_TIMEOUT_SECONDS))
        else:
            return 120.0
    except (TypeError, ValueError):
        return 120.0
    return max(120.0, wait + 30.0)


def _file_model_config(state_root: str, overrides: dict[str, Any] | None = None) -> file_model.FileModelConfig | None:
    """Resolve optional host file-channel settings without changing the default."""
    if overrides is not None:
        if not overrides.get("enabled", False):
            return None
        return file_model.FileModelConfig(
            overrides.get("root", str(Path(state_root) / "file-model")),
            timeout_seconds=overrides.get("timeout_seconds", file_model.DEFAULT_TIMEOUT_SECONDS),
            poll_interval_seconds=overrides.get("poll_interval_seconds", file_model.DEFAULT_POLL_INTERVAL_SECONDS),
            max_file_bytes=overrides.get("max_file_bytes", file_model.DEFAULT_MAX_FILE_BYTES),
            max_total_bytes=overrides.get("max_total_bytes", file_model.DEFAULT_MAX_TOTAL_BYTES),
        )
    return None


def _answer_waiting_external(
    engine: TaskEngine,
    task: dict[str, Any],
    request: dict[str, Any],
    state_root: str,
    model_config: dict[str, Any] | file_model.FileModelConfig | None,
) -> tuple[dict[str, Any], str]:
    """Fold either the deterministic fallback or a real file-model reply."""
    pending = task.get("pending_effects") or []
    if not pending:
        raise StableError("EFFECT_UNKNOWN", "external effect missing for openai task", f"/epoch/task/{task['task_id']}")
    effect_id = str(pending[0]["effect_id"])
    receipt_id = f"epoch-law-{content_hash({'request_id': request.get('request_id'), 'task_id': task['task_id'], 'effect_id': effect_id})[:16]}"
    config = model_config if isinstance(model_config, file_model.FileModelConfig) else _file_model_config(state_root, model_config)
    provider = "deterministic"
    if config is None:
        answer = deterministic_reply(request["messages"])
        receipt = {
            "task_id": task["task_id"], "receipt_id": receipt_id, "effect_id": effect_id,
            "status": "success", "result": answer,
        }
    else:
        request_id = file_model.identity_for(task["task_id"], effect_id)
        protocol_request = {
            "schema_version": file_model.SCHEMA_VERSION,
            "protocol": file_model.PROTOCOL,
            "request_id": request_id,
            "task_id": task["task_id"],
            "effect_id": effect_id,
            "receipt_id": receipt_id,
            "model": request.get("model"),
            "messages": request["messages"],
            "params": {key: value for key, value in request.items() if key not in {"messages", "api_key", "authorization"}},
            "created_logical_time": task.get("created_sequence", 0),
        }
        # Reject credentials recursively before they can reach a request file.
        from .util import reject_secret_fields  # noqa: PLC0415
        reject_secret_fields(protocol_request, "/file_model/request")
        reserved = {**protocol_request, "reply_to": f"replies/{request_id}.json"}
        request_path, reply_to, _ = file_model.write_request(config, reserved)
        protocol_request["reply_to"] = reply_to
        if not reserved.get("reply_to") == reply_to:
            raise StableError("FILE_MODEL_REQUEST_EXISTS", "existing request uses a different reply path", "/file_model/reply_to")
        reply, _ = file_model.wait_for_reply(config, protocol_request)
        receipt = file_model.receipt_from_reply(protocol_request, reply)
        provider = "file"
    engine.receipt(receipt)
    if config is not None:
        file_model.archive_pair(config, protocol_request)
    return engine.task_view(task["task_id"]), provider


def _task_used_file_model(task: dict[str, Any]) -> bool:
    """Detect file-provider provenance from durable result/effect evidence."""
    result = task.get("result")
    if isinstance(result, dict) and result.get("producer") == "file-model":
        return True
    history = task.get("extensions", {}).get("result_history", []) if isinstance(task.get("extensions"), dict) else []
    if any(isinstance(item, dict) and isinstance(item.get("result"), dict) and item["result"].get("producer") == "file-model" for item in history):
        return True
    effects = [*(task.get("pending_effects") or []), *(task.get("completed_effects") or [])]
    for effect in effects:
        if not isinstance(effect, dict):
            continue
        semantics = effect.get("semantics") if isinstance(effect.get("semantics"), dict) else {}
        result = semantics.get("result") if isinstance(semantics.get("result"), dict) else {}
        if result.get("producer") == "file-model":
            return True
        if effect.get("producer") == "file-model" or semantics.get("producer") == "file-model":
            return True
    receipts = task.get("receipts") if isinstance(task.get("receipts"), list) else []
    return any(isinstance(item, dict) and item.get("producer") == "file-model" for item in receipts)


def run_chat_completion(
    request: dict[str, Any],
    state_root: str,
    worker: str = "epoch-law-service",
    file_model_config: dict[str, Any] | file_model.FileModelConfig | None = None,
) -> dict[str, Any]:
    """Serve one chat completion through the message queue and receipt folding.

    ``file_model_config=None`` selects deterministic fallback.  An enabled
    dict or FileModelConfig selects the explicit request/reply file channel.
    """
    model = resolve_model(request.get("model"))
    if resolve_runtime(model) == "zig":
        # epoch-law(zig) 已登记，但 Zig 运行时基线尚未实现 HTTP 服务形态；
        # 这是稳定错误（可重试），不产生占位结果。
        raise StableError(
            "MODEL_RUNTIME_UNAVAILABLE",
            "epoch-law(zig) is catalogued but the zig runtime does not serve HTTP yet; use epoch-law(python)",
            "/payload/model",
        )
    params = validate_parameters(request)
    task_payload = openai_to_task({**request, "model": model})
    task_payload["auto_execute"] = False
    engine = TaskEngine(state_root)
    submitted = engine.submit_task(task_payload, request_id=request.get("request_id"))
    task_id = str(submitted["task_id"])
    drain = engine.worker_drain(worker=worker)
    logical_now = int(drain["now"])
    task = engine.task_view(task_id)
    provider = "deterministic"
    if task["state"] == "waiting_external":
        task, provider = _answer_waiting_external(engine, task, request, state_root, file_model_config)
    elif _task_used_file_model(task):
        provider = "file"
    if task["state"] != "succeeded":
        terminal_error = task.get("terminal_error") if isinstance(task.get("terminal_error"), dict) else {}
        error_code = str(terminal_error.get("code") or "")
        if error_code == "TASK_TIMEOUT":
            raise StableError("FILE_MODEL_TIMEOUT", "task timed out before a successful model receipt", "/epoch/task", retryable=True)
        if provider == "file":
            raise StableError(
                "FILE_MODEL_UPSTREAM_FAILED",
                f"file model reply did not complete the task: state={task['state']}, error={error_code or 'none'}",
                "/file_model/reply",
                retryable=True,
            )
        raise StableError(
            "TASK_NOT_COMPLETED",
            f"task did not complete: state={task['state']}",
            "/epoch/task",
        )
    return {"task": task, "model": model, "params": params, "request": request, "now": logical_now, "model_provider": provider}


def build_completion(run: dict[str, Any], created: int) -> dict[str, Any]:
    """Shape the OpenAI ``chat.completion`` response for one completed run."""
    request = run["request"]
    task = run["task"]
    result = task.get("result") or {}
    message = result.get("role") and result or deterministic_reply(request["messages"])
    content = str(message.get("content", ""))
    prompt_text = "".join(str(m.get("content") or "") for m in request["messages"])
    prompt_tokens = len(prompt_text)
    completion_tokens = len(content)
    return {
        "id": f"chatcmpl-{task['task_id']}",
        "object": "chat.completion",
        "created": created,
        "model": run["model"],
        "service": SERVICE_NAME,
        "abbreviation": SERVICE_ABBREVIATION,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "epoch": {
            "task_id": task["task_id"],
            "request_id": request.get("request_id"),
            "protocol": PROTOCOL,
            "model_called": run.get("model_provider") == "file",
            "model_provider": run.get("model_provider", "deterministic"),
        },
    }


def build_completion_chunks(run: dict[str, Any], created: int, include_usage: bool = False):
    """Yield OpenAI SSE ``chat.completion.chunk`` frames, ending with ``[DONE]``."""
    completion = build_completion(run, created)
    task = run["task"]
    base = {
        "id": completion["id"],
        "object": "chat.completion.chunk",
        "created": created,
        "model": completion["model"],
        "service": completion["service"],
        "abbreviation": completion["abbreviation"],
    }
    content = completion["choices"][0]["message"]["content"]
    yield {**base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
    for start in range(0, len(content), MAX_STREAM_CHUNK_CHARS):
        piece = content[start:start + MAX_STREAM_CHUNK_CHARS]
        yield {**base, "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
    yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    if include_usage:
        yield {**base, "choices": [], "usage": completion["usage"]}
    yield {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": None}], "epoch": {
        "task_id": task["task_id"], "request_id": run["request"].get("request_id"),
    }}


def service_identity(state_root: str, logical_base: int) -> dict[str, Any]:
    """GET /health payload: identity, naming, protocol and disk-mode statement."""
    return {
        "service": SERVICE_NAME,
        "abbreviation": SERVICE_ABBREVIATION,
        "version": SERVICE_VERSION,
        "protocol": PROTOCOL,
        "model": MODEL_ID,
        "default_model_provider": "deterministic",
        "supported_model_providers": ["deterministic", "file"],
        "model_aliases": list(MODEL_ALIASES),
        "language_variants": ["epoch-law(python)", "epoch-law(zig)"],
        "status": "ok",
        "state_root": state_root,
        "logical_time_base": logical_base,
        "disk_mode": "coordinate reads with bounded page cache; no bulk loading of data files",
        "model_called": False,
        "model_called_scope": "default deterministic provider only; chat completion reports its own file provider status",
    }


def models_document(created: int) -> dict[str, Any]:
    """GET /v1/models payload: two language variants of epoch-law."""
    return {
        "object": "list",
        "data": [
            {
                "id": "epoch-law(python)",
                "object": "model",
                "created": created,
                "owned_by": SERVICE_NAME,
                "aliases": ["epoch-law", "EL", "EL(python)", "epoch-law:latest", "EL:latest"],
            },
            {
                "id": "epoch-law(zig)",
                "object": "model",
                "created": created,
                "owned_by": SERVICE_NAME,
                "aliases": ["EL(zig)", "epoch-law(zig):latest"],
            },
        ],
    }


def model_document(model: str, created: int) -> dict[str, Any]:
    """GET /v1/models/{model} payload; EL resolves to its language variant."""
    canonical = resolve_model(model)
    aliases = (
        ["epoch-law", "EL", "EL(python)", "epoch-law:latest", "EL:latest"]
        if canonical == "epoch-law(python)"
        else ["EL(zig)", "epoch-law(zig):latest"]
    )
    return {
        "id": canonical,
        "object": "model",
        "created": created,
        "owned_by": SERVICE_NAME,
        "aliases": aliases,
        "abbreviation": SERVICE_ABBREVIATION,
    }


def _ollama_details() -> dict[str, Any]:
    return {
        "family": SERVICE_NAME,
        "families": [SERVICE_NAME],
        "parameter_size": "deterministic-core",
        "quantization_level": "none",
    }


def ollama_version() -> dict[str, Any]:
    """GET /api/version payload."""
    return {"version": f"{SERVICE_VERSION}+epoch-law"}


def ollama_tags(created_iso: str) -> dict[str, Any]:
    """GET /api/tags payload: the two epoch-law language variants."""
    identity = service_identity(DEFAULT_STATE_ROOT, LOGICAL_TIME_BASE)
    size = len(json.dumps(identity, ensure_ascii=False))
    digest = content_hash({"model": MODEL_ID, "protocol": PROTOCOL})
    return {
        "models": [
            {
                "name": "epoch-law(python):latest",
                "model": "epoch-law(python):latest",
                "size": size,
                "digest": digest,
                "modified_at": created_iso,
                "details": {**_ollama_details(), "parameter_size": "python-full-implementation"},
            },
            {
                "name": "epoch-law(zig):latest",
                "model": "epoch-law(zig):latest",
                "size": size,
                "digest": digest,
                "modified_at": created_iso,
                "details": {**_ollama_details(), "parameter_size": "zig-baseline-subset"},
            },
        ],
    }


def ollama_show(request: dict[str, Any], created_iso: str) -> dict[str, Any]:
    """POST /api/show payload for epoch-law (EL)."""
    resolve_model(request.get("name") or request.get("model"))
    contract = openai_protocol_contract(None)
    return {
        "modelfile": (
            f"# epoch-law (EL) deterministic core\n"
            f"FROM epoch-law(python):latest\n"
            f"PARAMETER model_called false\n"
            f"PROTOCOL {PROTOCOL}\n"
            f"VARIANT python\n"
            f"VARIANT zig\n"
        ),
        "parameters": json.dumps(contract["parameters"], ensure_ascii=False, sort_keys=True),
        "template": "{{ .Prompt }}",
        "details": _ollama_details(),
        "model_info": {
            "general.architecture": SERVICE_NAME,
            "general.name": MODEL_ID,
            "general.abbreviation": SERVICE_ABBREVIATION,
            "general.parameter_count": 0,
            "epoch.protocol": PROTOCOL,
            "epoch.model_called": False,
            "epoch.disk_mode": contract["service"]["disk_mode"],
        },
        "created_at": created_iso,
    }


def ollama_chat_frame(run: dict[str, Any], created_iso: str) -> dict[str, Any]:
    """POST /api/chat response frame for one completed run."""
    completion = build_completion(run, int(run["now"]))
    content = completion["choices"][0]["message"]["content"]
    usage = completion["usage"]
    return {
        "model": completion["model"],
        "created_at": created_iso,
        "message": {"role": "assistant", "content": content},
        "done": True,
        "total_duration": 0,
        "load_duration": 0,
        "prompt_eval_count": usage["prompt_tokens"],
        "eval_count": usage["completion_tokens"],
        "epoch": {
            "task_id": completion["epoch"]["task_id"],
            "request_id": run["request"].get("request_id"),
            "model_called": run.get("model_provider") == "file",
            "model_provider": run.get("model_provider", "deterministic"),
        },
    }


def ollama_generate_frame(run: dict[str, Any], created_iso: str) -> dict[str, Any]:
    """POST /api/generate response frame (prompt = latest user message)."""
    frame = ollama_chat_frame(run, created_iso)
    return {
        "model": frame["model"],
        "created_at": frame["created_at"],
        "response": frame["message"]["content"],
        "done": True,
        "total_duration": frame["total_duration"],
        "prompt_eval_count": frame["prompt_eval_count"],
        "eval_count": frame["eval_count"],
        "epoch": frame["epoch"],
    }


class EpochLawServiceHandler(BaseHTTPRequestHandler):
    """Host-owned HTTP transport for the epoch-law core."""

    server_version = f"epoch-law/{SERVICE_VERSION}"
    protocol_version = "HTTP/1.1"
    state_root = DEFAULT_STATE_ROOT
    file_model_config: dict[str, Any] | file_model.FileModelConfig | None = None
    logical_time_base = LOGICAL_TIME_BASE

    # -- plumbing ----------------------------------------------------------
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: D102 - host log
        sys_marker = "epoch-law"
        print(f"{sys_marker}: {self.address_string()} {fmt % args}", flush=True)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_error_openai(self, status: int, message: str, code: str, param: str | None = None) -> None:
        envelope = {"error": {"message": message, "type": "invalid_request_error", "param": param, "code": code}}
        self._send_json(status, envelope)

    def _read_json_body(self) -> dict[str, Any]:
        length_header = self.headers.get("Content-Length")
        if length_header is None:
            raise StableError("INPUT_INVALID", "Content-Length header is required", "/request")
        try:
            length = int(length_header)
        except ValueError:
            raise StableError("INPUT_INVALID", "Content-Length must be an integer", "/request") from None
        if length < 0 or length > MAX_BODY_BYTES:
            raise StableError("OUT_OF_RANGE", f"request body exceeds {MAX_BODY_BYTES} bytes", "/request")
        raw = self.rfile.read(length)
        try:
            request = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise StableError("REQUEST_UTF8_INVALID", "request body must be valid UTF-8 JSON", "/request") from None
        if not isinstance(request, dict):
            raise StableError("INPUT_INVALID", "request body must be a JSON object", "/request")
        return request

    def _status_for(self, exc: StableError) -> int:
        if exc.code in {"IDEMPOTENCY_CONFLICT", "RECEIPT_ID_CONFLICT", "FILE_MODEL_REPLY_MISMATCH", "FILE_MODEL_REQUEST_EXISTS"}:
            return 409
        if exc.code == "MODEL_NOT_SUPPORTED":
            return 404
        if exc.code == "MODEL_RUNTIME_UNAVAILABLE":
            return 503
        if exc.code == "FILE_MODEL_TIMEOUT":
            return 504
        if exc.code.startswith("FILE_MODEL_"):
            return 502 if exc.code not in {"FILE_MODEL_CONFIG_INVALID", "FILE_MODEL_ROOT_INVALID", "FILE_MODEL_PATH_UNSAFE"} else 400
        if exc.code in {"OUT_OF_RANGE", "INPUT_INVALID", "FIELD_REQUIRED", "REQUEST_UTF8_INVALID", "SECRET_FIELD_FORBIDDEN", "OPENAI_MESSAGE_INVALID"}:
            return 400
        return 500

    # -- GET -----------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        path = self.path.split("?", 1)[0].rstrip("/") or "/"
        if path == "/health":
            self._send_json(200, service_identity(self.state_root, LOGICAL_TIME_BASE))
            return
        if path == "/api/version":
            self._send_json(200, ollama_version())
            return
        if path == "/api/tags":
            self._send_json(200, ollama_tags(iso_created(LOGICAL_TIME_BASE)))
            return
        if path == "/v1/models":
            self._send_json(200, models_document(LOGICAL_TIME_BASE))
            return
        if path.startswith("/v1/models/"):
            model = path.rsplit("/", 1)[1]
            try:
                self._send_json(200, model_document(model, LOGICAL_TIME_BASE))
            except StableError as exc:
                self._send_error_openai(self._status_for(exc), exc.message, exc.code, exc.path)
            return
        self._send_error_openai(404, f"unknown path {path}", "not_found")

    # -- POST ----------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802 - http.server API
        path = self.path.split("?", 1)[0].rstrip("/")
        try:
            if path == "/v1/chat/completions":
                self._handle_chat_completions()
            elif path in {"/api/show", "/api/chat", "/api/generate"}:
                self._handle_ollama(path)
            else:
                self._send_error_openai(404, f"unknown path {path}", "not_found")
        except StableError as exc:
            self._send_error_openai(self._status_for(exc), exc.message, exc.code, exc.path)
        except Exception as exc:  # host boundary: never leak a traceback
            self._send_error_openai(500, f"internal host error: {type(exc).__name__}", "internal_error")

    def _handle_chat_completions(self) -> None:
        request = self._read_json_body()
        model = resolve_model(request.get("model"))
        request["model"] = model
        validate_parameters(request)
        run = run_chat_completion(request, self.state_root, file_model_config=self.file_model_config)
        created = int(run["now"])
        streaming = request.get("stream") is True
        include_usage = isinstance(request.get("stream_options"), dict) and bool(
            request["stream_options"].get("include_usage"),
        )
        if not streaming:
            self._send_json(200, build_completion(run, created))
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        for chunk in build_completion_chunks(run, created, include_usage):
            frame = json.dumps(chunk, ensure_ascii=False).encode("utf-8")
            self.wfile.write(b"data: " + frame + b"\n\n")
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()
        self.close_connection = True

    def _handle_ollama(self, path: str) -> None:
        request = self._read_json_body()
        if path == "/api/show":
            self._send_json(200, ollama_show(request, iso_created(LOGICAL_TIME_BASE)))
            return
        model = resolve_model(request.get("model"))
        if path == "/api/chat":
            messages = request.get("messages")
        else:  # /api/generate: single prompt behaves as one user message
            messages = [{"role": "user", "content": str(request.get("prompt") or "")}]
        if not isinstance(messages, list) or not messages:
            raise StableError("OPENAI_MESSAGE_INVALID", "messages must be a non-empty array", "/payload/messages")
        run = run_chat_completion(
            {"model": model, "messages": messages, "request_id": request.get("request_id")},
            self.state_root,
            file_model_config=self.file_model_config,
        )
        created_iso = iso_created(int(run["now"]))
        if request.get("stream") is False:
            frame = ollama_chat_frame(run, created_iso) if path == "/api/chat" else ollama_generate_frame(run, created_iso)
            self._send_json(200, frame)
            return
        # Ollama 默认流式：NDJSON 增量帧，最后一帧 done=true（内容确定性分片）。
        full = ollama_chat_frame(run, created_iso) if path == "/api/chat" else ollama_generate_frame(run, created_iso)
        content = full["message"]["content"] if path == "/api/chat" else full["response"]
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.send_header("Connection", "close")
        self.end_headers()
        for start in range(0, len(content), MAX_STREAM_CHUNK_CHARS):
            piece = content[start:start + MAX_STREAM_CHUNK_CHARS]
            if path == "/api/chat":
                part = {**full, "message": {"role": "assistant", "content": piece}, "done": False}
            else:
                part = {**full, "response": piece, "done": False}
            self.wfile.write(json.dumps(part, ensure_ascii=False).encode("utf-8") + b"\n")
        self.wfile.write(json.dumps({**full, "done": True}, ensure_ascii=False).encode("utf-8") + b"\n")
        self.wfile.flush()
        self.close_connection = True


def serve(
    host: str,
    port: int,
    state_root: str,
    file_model_config: dict[str, Any] | file_model.FileModelConfig | None = None,
) -> ThreadingHTTPServer:
    """Bind the host adapter and serve until interrupted."""
    handler = type("BoundEpochLawServiceHandler", (EpochLawServiceHandler,), {
        "state_root": state_root,
        "file_model_config": file_model_config,
        "logical_time_base": LOGICAL_TIME_BASE,
    })
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    return server


def main(argv: list[str] | None = None) -> int:
    """One-click entry: start the epoch-law OpenAI-compatible service."""
    parser = argparse.ArgumentParser(prog="superintelligence.openai_service", description="epoch-law (EL) OpenAI-compatible service")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--state-root", default=str(paths.state_root()))
    parser.add_argument("--file-model", action="store_true", help="enable request/reply files for external model responses")
    parser.add_argument("--file-model-root", default=None, help="file channel root (default: STATE_ROOT/file-model)")
    parser.add_argument("--file-model-timeout", type=float, default=file_model.DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args(argv)
    file_config = None
    if args.file_model:
        file_config = file_model.FileModelConfig(
            args.file_model_root or str(Path(args.state_root) / "file-model"),
            timeout_seconds=args.file_model_timeout,
        )
    contract = openai_protocol_contract(None)
    identity = service_identity(args.state_root, LOGICAL_TIME_BASE)
    print(json.dumps({"serving": identity, "contract_protocol": contract["protocol"]}, ensure_ascii=False), flush=True)
    server = serve(args.host, args.port, args.state_root, file_model_config=file_config)
    print(f"epoch-law: serving OpenAI-compatible protocol at http://{args.host}:{args.port}/v1", flush=True)
    if file_config is not None:
        print(f"epoch-law: file model enabled at {file_config.root}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
