#!/usr/bin/env python3
"""Optional Sanic HTML host and streaming reverse-proxy bridge.

The core remains standard-library-only.  This adapter imports Sanic lazily and
forwards to the same real openai_service used by web/server.py.  Browser
requests always use relative URLs under the current origin.

Usage:
  python web/sanic_bridge.py --port 11433 --no-browser
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

CLIENT_DIR = Path(__file__).resolve().parent
ROOT = CLIENT_DIR.parent
os.environ["EL_ALLOW_SITE_PACKAGES"] = "1"
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from superintelligence import cli, openai_service, paths  # noqa: E402
from superintelligence.prompts import registry as prompt_registry  # noqa: E402
from server import RUNTIME_COMMANDS, _json_bytes, read_index_html  # noqa: E402

MAX_BODY = 8 * 1024 * 1024


def create_app(state_root: Path, file_model_config=None):
    try:
        from sanic import Sanic, response
        from sanic.request import Request
        from sanic.exceptions import SanicException
    except ImportError as exc:  # pragma: no cover - depends on optional host
        raise SystemExit(f"Sanic host import failed ({exc}); install Sanic or use: python web/server.py") from exc

    core = openai_service.serve("127.0.0.1", 0, str(state_root), file_model_config=file_model_config)
    core_port = core.server_address[1]
    proxy_timeout = openai_service.upstream_timeout_seconds(file_model_config)
    core_thread = threading.Thread(target=core.serve_forever, daemon=True)
    core_thread.start()
    app = Sanic("epoch-law-client")
    # Let the framework finish receiving an 8MiB+1 probe, then enforce the
    # public limit in each route.  Replying from Sanic's early body-size error
    # can reset Windows clients before they read the response.
    app.config.REQUEST_MAX_SIZE = MAX_BODY + 1024 * 1024
    app.ctx.core = core
    app.ctx.core_thread = core_thread
    app.ctx.state_root = state_root

    @app.before_server_stop
    async def stop_core(_app, _loop):
        core.shutdown()
        core.server_close()
        core_thread.join(timeout=5)

    def cors(request: Request, response_object):
        if request.headers.get("origin") == "null":
            response_object.headers["Access-Control-Allow-Origin"] = "null"
            response_object.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
            response_object.headers["Access-Control-Allow-Headers"] = "Content-Type, Authorization"
            response_object.headers["Vary"] = "Origin"
        response_object.headers["X-Content-Type-Options"] = "nosniff"
        response_object.headers["Referrer-Policy"] = "no-referrer"
        response_object.headers["Cache-Control"] = "no-store"

    @app.middleware("response")
    async def add_headers(request, response_object):
        cors(request, response_object)

    @app.get("/", name="index_root")
    @app.get("/index.html", name="index_file")
    async def index(_request):
        try:
            return response.html(read_index_html().decode("utf-8"))
        except OSError:
            return response.json({"error": {"code": "CLIENT_HTML_MISSING"}}, status=500)

    @app.options("/<path:path>")
    async def options(request, path):
        if request.headers.get("origin") != "null":
            return response.json({"error": {"code": "CORS_ORIGIN_DENIED"}}, status=403)
        return response.empty(status=204)

    @app.get("/api/catalog")
    async def catalog(_request):
        data = paths.data_root()  # already centralized; keep parity with stdlib host
        files = {}
        for name in ("规则.json", "逻辑.json", "记忆.json", "日志.json", "数据.json"):
            path = data / name
            files[name] = {"exists": path.exists(), "bytes": path.stat().st_size if path.exists() else 0}
        return response.json({
            "runtime": "python", "backend": "sanic", "el_home": str(paths.home()),
            "python_version": sys.version.split()[0], "core_external_packages": False,
            "host_external_packages": ["sanic"],
            "commands": cli.ALL_COMMANDS, "prompt_count": prompt_registry()["count"],
            "data_files": files, "state_root": str(state_root),
        }, dumps=lambda value: json.dumps(value, ensure_ascii=False))

    @app.post("/api/dispatch")
    async def dispatch(request):
        if len(request.body or b"") > MAX_BODY:
            return response.json({"kind": "error", "error": {"code": "REQUEST_TOO_LARGE", "message": "request body exceeds 8 MiB"}}, status=413)
        try:
            body = request.json or {}
        except Exception:
            return response.json({"kind": "error", "error": {"code": "INPUT_INVALID"}}, status=400)
        request_value = body.get("request", body)
        if not isinstance(request_value, dict):
            return response.json({"kind": "error", "error": {"code": "INPUT_INVALID"}}, status=400)
        request_value = dict(request_value)
        request_value.setdefault("schema_version", "1.0.0")
        request_value.setdefault("id", "sanic-dispatch")
        request_value.setdefault("payload", {})
        payload = request_value.get("payload")
        if not isinstance(payload, dict):
            return response.json({"kind": "error", "error": {"code": "INPUT_INVALID"}}, status=400)
        command = str(request_value.get("command", ""))
        if command.startswith(RUNTIME_COMMANDS):
            payload.setdefault("state_root", str(state_root))
        request_value["payload"] = payload
        result = cli.handle_request(request_value, schema_validation="warn")
        return response.raw(_json_bytes(result), content_type="application/json; charset=utf-8")

    async def proxy(request: Request, path: str):
        length = len(request.body or b"")
        if length > MAX_BODY:
            return response.json({"error": {"code": "REQUEST_TOO_LARGE"}}, status=413)
        headers = {"Content-Type": request.headers.get("content-type", "application/json")}
        connection = http.client.HTTPConnection("127.0.0.1", core_port, timeout=proxy_timeout)
        try:
            target = "/" + path + (("?" + request.query_string) if request.query_string else "")
            connection.request(request.method, target, body=request.body or None, headers=headers)
            upstream = connection.getresponse()
            content_type = upstream.getheader("Content-Type", "application/json")
            upstream_length = upstream.getheader("Content-Length")
            if upstream_length:
                body = upstream.read()
                return response.raw(body, status=upstream.status, content_type=content_type, headers={
                    "Content-Length": upstream_length,
                })

            async def stream(writer):
                try:
                    while True:
                        chunk = upstream.read1(16384) if hasattr(upstream, "read1") else upstream.read(16384)
                        if not chunk:
                            break
                        await writer.write(chunk)
                finally:
                    connection.close()

            return response.ResponseStream(stream, status=upstream.status, content_type=content_type)
        except (OSError, http.client.HTTPException):
            connection.close()
            return response.json({"error": {"code": "CORE_UNAVAILABLE"}}, status=502)

    @app.exception(SanicException)
    async def stable_http_errors(request, exception):
        # Unknown paths and method mismatches must use the same JSON envelope
        # as the standard-library host instead of Sanic's HTML error page.
        status = getattr(exception, "status_code", 500)
        known_prefix = request.path in {"/", "/index.html", "/health", "/api/catalog", "/api/dispatch"} or request.path.startswith(("/v1/", "/api/"))
        if status == 404 or (status == 405 and not known_prefix):
            status = 404
            error_type, code, message = "not_found", "NOT_FOUND", "unknown path"
        elif status == 405:
            error_type, code, message = "invalid_request_error", "METHOD_NOT_ALLOWED", "method not allowed"
        elif status == 413:
            error_type, code, message = "invalid_request_error", "REQUEST_TOO_LARGE", "request body exceeds 8 MiB"
        else:
            error_type = "invalid_request_error" if 400 <= status < 500 else "server_error"
            code = getattr(exception, "name", "HTTP_ERROR").upper().replace(" ", "_")
            message = str(getattr(exception, "message", exception))
        return response.json({"error": {"message": message, "type": error_type, "code": code}}, status=status)

    @app.get("/health")
    async def health(request):
        return await proxy(request, "health")

    @app.get("/v1/<path:path>", name="v1_get")
    @app.post("/v1/<path:path>", name="v1_post")
    async def v1(request, path):
        return await proxy(request, "v1/" + path)

    @app.get("/api/<path:path>", name="api_get")
    @app.post("/api/<path:path>", name="api_post")
    async def api_proxy(request, path):
        # /api/catalog and /api/dispatch have more specific routes above.
        return await proxy(request, "api/" + path)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="epoch-law Sanic HTML bridge")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11433)
    parser.add_argument("--state-root", type=Path, default=paths.state_root() / "client")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--file-model", action="store_true", help="enable external request/reply files for chat")
    parser.add_argument("--file-model-root", default=None)
    parser.add_argument("--file-model-timeout", type=float, default=30.0)
    args = parser.parse_args(argv)
    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("WARNING: no authentication/TLS; trusted network only.", flush=True)
    state_root = args.state_root.resolve()
    state_root.mkdir(parents=True, exist_ok=True)
    file_config = None
    if args.file_model:
        file_config = {
            "enabled": True,
            "root": args.file_model_root or str(state_root / "file-model"),
            "timeout_seconds": args.file_model_timeout,
        }
    app = create_app(state_root, file_model_config=file_config)
    url = f"http://{args.host}:{args.port}/"
    print(f"SANIC_READY {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    app.run(host=args.host, port=args.port, access_log=False, motd=False, single_process=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
