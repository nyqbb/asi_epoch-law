#!/usr/bin/env python3
"""External file-model responder using only the Python standard library.

Run in a separate process while the OpenAI/Ollama host has file mode enabled::

    python web/file_model_reply.py --root state/file-model --once

By default it writes deterministic simulator text.  Pass --http-config
config/model.json to call an OpenAI-compatible chat-completions endpoint; the
API key is read only from the environment variable named by api_key_env.

The responder never imports TaskEngine and never submits a receipt.  It reads
requests/<id>.json and atomically writes the exact reply_to path.  Use --once
for one request, --limit N for a bounded batch, or --watch for repeated polling.
"""
from __future__ import annotations

import argparse
import http.client
import ipaddress
import json
import os
import socket
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from superintelligence import file_model  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402


def answer_for(request: dict) -> str:
    """Return deterministic text proving the external file round-trip."""
    messages = request.get("messages") if isinstance(request.get("messages"), list) else []
    text = ""
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            text = str(message.get("content") or "")
            break
    return f"[FILE-MODEL-SIMULATOR] request={request.get('request_id')}\n收到：{text}\n这是由独立文件回复器写入的模拟大模型结果。"


def reply_for(request: dict, content: str | None = None) -> dict:
    return {
        "schema_version": file_model.SCHEMA_VERSION,
        "request_id": request["request_id"],
        "task_id": request["task_id"],
        "effect_id": request["effect_id"],
        "receipt_id": request["receipt_id"],
        "status": "success",
        "result": {
            "role": "assistant",
            "content": content if content is not None else answer_for(request),
            "producer": "file-model-simulator",
        },
    }


def _is_loopback_host(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def normalize_http_config(value: dict) -> dict:
    """Validate non-secret upstream settings; the key stays in an environment variable."""
    if not isinstance(value, dict) or value.get("protocol") != "openai_compatible_chat":
        raise ValueError("model config must use protocol=openai_compatible_chat")
    if value.get("enabled") is not True:
        raise ValueError("model config enabled must be true")
    base_url = str(value.get("base_url") or "").rstrip("/")
    parsed = urlsplit(base_url)
    loopback = _is_loopback_host(parsed.hostname or "")
    if parsed.scheme not in {"https", "http"} or not parsed.hostname:
        raise ValueError("base_url must be an absolute http(s) URL")
    if parsed.scheme != "https" and not loopback:
        raise ValueError("non-loopback base_url must use https")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain credentials, query or fragment")
    api_key_env = str(value.get("api_key_env") or "EL_MODEL_API_KEY")
    if not api_key_env.replace("_", "A").isalnum():
        raise ValueError("api_key_env must be an environment variable name")
    api_key = os.environ.get(api_key_env, "")
    if not api_key:
        raise ValueError(f"environment variable {api_key_env} is required")
    timeout = float(value.get("timeout_seconds", 25))
    if not 0.1 <= timeout <= 300:
        raise ValueError("timeout_seconds must be between 0.1 and 300")
    max_bytes = int(value.get("max_response_bytes", 1048576))
    if not 1024 <= max_bytes <= 16 * 1024 * 1024:
        raise ValueError("max_response_bytes must be between 1KiB and 16MiB")
    return {**value, "base_url": base_url, "_api_key": api_key, "_loopback": loopback}


def load_http_config(path: Path) -> dict:
    # PowerShell 5 and Windows editors may save JSON as UTF-8 with BOM.
    return normalize_http_config(json.loads(path.read_text(encoding="utf-8-sig")))


def http_reply_for(request: dict, config: dict) -> dict:
    """Call one OpenAI-compatible upstream and map it to a file-model reply."""
    parsed = urlsplit(config["base_url"])
    path = parsed.path or "/v1"
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    if config.get("enabled") is not True:
        raise ValueError("model config enabled must be true")
    model = str(config.get("model") or "")
    if not model or model == "your-model-name":
        raise ValueError("model must be set to the upstream model name")
    body = {
        "model": model,
        "messages": request.get("messages") or [],
        "stream": False,
        "temperature": config.get("temperature", 0),
    }
    if config.get("max_output_tokens") is not None:
        body["max_tokens"] = config["max_output_tokens"]
    raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    connection_class = http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    connection = connection_class(parsed.hostname, parsed.port, timeout=float(config["timeout_seconds"]))
    try:
        connection.request("POST", path, body=raw_body, headers={
            "Content-Type": "application/json; charset=utf-8",
            "Authorization": f"Bearer {config['_api_key']}",
            "Accept": "application/json",
        })
        response = connection.getresponse()
        raw = response.read(int(config["max_response_bytes"]) + 1)
        if len(raw) > int(config["max_response_bytes"]):
            raise ValueError("upstream response exceeds max_response_bytes")
        if response.status < 200 or response.status >= 300:
            raise ValueError(f"upstream HTTP {response.status}")
        payload = json.loads(raw.decode("utf-8"))
        content = payload["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content:
            raise ValueError("upstream response has empty choices[0].message.content")
        return {
            "schema_version": file_model.SCHEMA_VERSION,
            "request_id": request["request_id"],
            "task_id": request["task_id"],
            "effect_id": request["effect_id"],
            "receipt_id": request["receipt_id"],
            "status": "success",
            "result": {"role": "assistant", "content": content, "producer": "openai-compatible-http"},
        }
    finally:
        connection.close()


def failure_reply_for(request: dict, message: str) -> dict:
    safe = " ".join(str(message)[:500].split())
    return {
        "schema_version": file_model.SCHEMA_VERSION,
        "request_id": request["request_id"],
        "task_id": request["task_id"],
        "effect_id": request["effect_id"],
        "receipt_id": request["receipt_id"],
        "status": "failed",
        "error": {"code": "MODEL_HTTP_UPSTREAM_FAILED", "message": safe, "retryable": True},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="epoch-law file model responder")
    parser.add_argument("--root", type=Path, help="file-model root; not required with --check-config")
    parser.add_argument("--once", action="store_true", help="handle at most one request then exit")
    parser.add_argument("--limit", type=int, default=1, help="maximum requests in this run (0 means unlimited with --watch)")
    parser.add_argument("--watch", action="store_true", help="keep polling until Ctrl+C")
    parser.add_argument("--poll-interval", type=float, default=0.1)
    parser.add_argument("--timeout", type=float, default=120.0, help="overall wait for --once/--limit; 0 means no deadline with --watch")
    parser.add_argument("--content", default=None, help="fixed assistant text instead of deterministic echo")
    parser.add_argument("--http-config", type=Path, default=None, help="OpenAI-compatible upstream JSON; default remains simulator mode")
    parser.add_argument("--check-config", action="store_true", help="validate --http-config and its environment key, then exit")
    args = parser.parse_args(argv)
    http_config = load_http_config(args.http_config) if args.http_config else None
    if args.check_config:
        print(json.dumps({"ok": True, "base_url": http_config["base_url"], "model": http_config["model"]}, ensure_ascii=False))
        return 0
    if args.root is None:
        parser.error("--root is required unless --check-config is used")
    config = file_model.FileModelConfig(args.root, timeout_seconds=max(0.05, args.timeout or 120.0), poll_interval_seconds=args.poll_interval)
    config.ensure_directories()
    handled = 0
    started = time.monotonic()
    try:
        while True:
            candidates = sorted((config.root / "requests").glob("fm-*.json"))
            for path in candidates:
                try:
                    request, _ = file_model.read_bounded_json(config, f"requests/{path.name}")
                    relative = request.get("reply_to")
                    if not isinstance(relative, str):
                        continue
                    reply_path = config.safe_path(relative)
                    if reply_path.exists():
                        continue
                    try:
                        reply = http_reply_for(request, http_config) if http_config else reply_for(request, args.content)
                    except (OSError, ValueError, KeyError, IndexError, json.JSONDecodeError, http.client.HTTPException) as exc:
                        reply = failure_reply_for(request, f"{type(exc).__name__}: {exc}")
                    file_model.write_reply(config, request, reply)
                    handled += 1
                    print(json.dumps({"handled": handled, "request_id": request["request_id"], "task_id": request["task_id"], "status": reply["status"]}, ensure_ascii=False), flush=True)
                    if args.once or (args.limit > 0 and handled >= args.limit and not args.watch):
                        return 0
                except (StableError, KeyError, OSError, ValueError) as exc:
                    print(json.dumps({"skipped": path.name, "error": type(exc).__name__, "code": getattr(exc, "code", None)}, ensure_ascii=False), flush=True)
            if args.once or (args.limit > 0 and handled >= args.limit and not args.watch):
                if args.timeout > 0 and time.monotonic() - started > args.timeout:
                    print(json.dumps({"error": "TIMEOUT", "handled": handled}), flush=True)
                    return 2
            if not args.watch and args.limit == 0:
                return 0
            if not args.watch and args.timeout > 0 and time.monotonic() - started > args.timeout:
                print(json.dumps({"error": "TIMEOUT", "handled": handled}), flush=True)
                return 2
            time.sleep(max(0.01, args.poll_interval))
    except KeyboardInterrupt:
        print(json.dumps({"stopped": True, "handled": handled}), flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
