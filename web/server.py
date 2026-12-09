#!/usr/bin/env python3
"""epoch-law 本地客户端宿主（仅标准库 + 本仓库 python/superintelligence）。

启动后：
  * 在 127.0.0.1 提供 web/index.html；
  * 把 /v1/* 与 /api/* 反向代理到本进程启动的真实 OpenAI/Ollama HTTP 服务；
  * /api/dispatch 调用本仓库真实命令分发器；
  * /api/catalog 返回命令、提示词与运行时信息。

用法：
  python web/server.py                    # 默认 127.0.0.1:11433 并打开浏览器
  python web/server.py --port 0 --no-browser
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import threading
import webbrowser
import pkgutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

CLIENT_DIR = Path(__file__).resolve().parent
ROOT = CLIENT_DIR.parent
PYTHON_DIR = ROOT / "python"

# 标准库模式移除 site-packages，避免核心误用外部依赖；Sanic 是显式选择的
# 可选宿主适配器，由 sanic_bridge 在导入本模块前设置 EL_ALLOW_SITE_PACKAGES=1。
if os.environ.get("EL_ALLOW_SITE_PACKAGES") != "1":
    sys.path[:] = [entry for entry in sys.path if "site-packages" not in entry]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from superintelligence import cli  # noqa: E402
from superintelligence import openai_service  # noqa: E402
from superintelligence import paths  # noqa: E402
from superintelligence.prompts import registry as prompt_registry  # noqa: E402

INDEX_HTML = CLIENT_DIR / "index.html"
MAX_PROXY_BODY = 8 * 1024 * 1024


class BodyTooLarge(ValueError):
    """Raised before reading an oversized request body."""


RUNTIME_COMMANDS = (
    "task.", "queue.", "memory.", "worker", "resource.", "context.",
)
PROXY_PREFIXES = ("/v1/", "/api/")


def read_index_html() -> bytes:
    """Read index.html from source tree, release folder or zipapp archive."""
    candidates = (INDEX_HTML, paths.home() / "index.html")
    for candidate in candidates:
        try:
            return candidate.read_bytes()
        except OSError:
            pass
    data = pkgutil.get_data("__main__", "index.html") or pkgutil.get_data("server", "index.html")
    if data is None:
        raise OSError("index.html not found beside client or inside zipapp")
    return data


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


class ClientState:
    def __init__(self, state_root: Path, file_model_config=None) -> None:
        self.state_root = state_root
        self.state_root.mkdir(parents=True, exist_ok=True)
        self.core = openai_service.serve("127.0.0.1", 0, str(state_root), file_model_config=file_model_config)
        self.core_port = self.core.server_address[1]
        self.proxy_timeout = openai_service.upstream_timeout_seconds(file_model_config)
        self.core_thread = threading.Thread(target=self.core.serve_forever, daemon=True)
        self.core_thread.start()

    def close(self) -> None:
        self.core.shutdown()
        self.core.server_close()
        self.core_thread.join(timeout=5)


class ClientHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "epoch-law-client/1.0"
    state: ClientState

    def log_message(self, fmt: str, *args: Any) -> None:
        print(f"client: {fmt % args}", flush=True)

    def _cors_headers(self) -> dict[str, str]:
        # file:// pages send Origin: null.  Only that local-direct-open case is
        # allowed; arbitrary websites cannot read the loopback API.
        origin = self.headers.get("Origin", "")
        if origin == "null":
            return {
                "Access-Control-Allow-Origin": "null",
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Content-Type, Authorization",
                "Vary": "Origin",
            }
        return {}

    def _send(self, status: int, body: bytes, content_type: str, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        if self.close_connection:
            self.send_header("Connection", "close")
        for key, value in {**self._cors_headers(), **(extra_headers or {})}.items():
            self.send_header(key, value)
        self.end_headers()
        try:
            # HEAD has the same headers as GET but no response body.
            if self.command != "HEAD":
                self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _method_not_allowed(self) -> None:
        # Consume request framing before keep-alive reuse; never leave chunk
        # bytes to be parsed as the next request line.
        try:
            self._consume_body(buffer=False)
        except (ValueError, OSError, ConnectionError):
            self.close_connection = True
        self._json(405, {"error": {"message": "method not allowed", "type": "invalid_request_error", "code": "METHOD_NOT_ALLOWED"}})

    do_PUT = _method_not_allowed
    do_DELETE = _method_not_allowed
    do_PATCH = _method_not_allowed
    do_HEAD = _method_not_allowed
    do_TRACE = _method_not_allowed

    def __getattr__(self, name: str):
        # BaseHTTPRequestHandler otherwise emits an HTML 501 for arbitrary
        # methods (for example FOO).  Resolve any do_* dynamically to JSON 405.
        if name.startswith("do_"):
            return self._method_not_allowed
        raise AttributeError(name)

    def _not_found(self, path: str) -> None:
        try:
            self._consume_body(buffer=False)
        except (ValueError, OSError, ConnectionError):
            self.close_connection = True
        self._json(404, {"error": {"message": f"unknown path {path}", "type": "not_found", "code": "NOT_FOUND"}})

    def do_OPTIONS(self) -> None:  # noqa: N802
        if self.headers.get("Origin") != "null":
            self._json(403, {"error": {"code": "CORS_ORIGIN_DENIED", "message": "only local file clients may use CORS"}})
            return
        self._send(204, b"", "text/plain; charset=utf-8")

    def _json(self, status: int, value: Any) -> None:
        self._send(status, _json_bytes(value), "application/json; charset=utf-8")

    def _drain_body(self, length: int) -> None:
        remaining = length
        while remaining > 0:
            chunk = self.rfile.read(min(64 * 1024, remaining))
            if not chunk:
                raise ConnectionError("request body ended before Content-Length")
            remaining -= len(chunk)

    def _consume_body(self, *, buffer: bool) -> bytes:
        """Read Content-Length or chunked framing with a hard byte budget."""
        transfer_encoding = (self.headers.get("Transfer-Encoding", "") or "").lower()
        if "chunked" in transfer_encoding:
            if self.headers.get("Content-Length"):
                raise ValueError("both Content-Length and chunked encoding")
            chunks: list[bytes] = []
            total = 0
            while True:
                size_line = self.rfile.readline(65537)
                if not size_line or len(size_line) > 65536:
                    raise ValueError("invalid chunk size line")
                size = int(size_line.split(b";", 1)[0].strip(), 16)
                if size < 0:
                    raise ValueError("negative chunk size")
                if size == 0:
                    # Consume trailer headers through the blank line.
                    while True:
                        trailer = self.rfile.readline(65537)
                        if trailer in (b"\r\n", b"\n", b""):
                            break
                    break
                total += size
                if total > MAX_PROXY_BODY:
                    # Remaining chunks have framing we do not need to parse;
                    # close after the response instead of risking reuse.
                    self.close_connection = True
                    raise BodyTooLarge(total)
                if buffer:
                    remaining = size
                    while remaining:
                        block = self.rfile.read(min(64 * 1024, remaining))
                        if not block:
                            raise ConnectionError("short chunk")
                        chunks.append(block)
                        remaining -= len(block)
                else:
                    self._drain_body(size)
                ending = self.rfile.read(2)
                if ending != b"\r\n":
                    raise ValueError("invalid chunk terminator")
            return b"".join(chunks)

        if transfer_encoding and transfer_encoding != "identity":
            raise ValueError("unsupported Transfer-Encoding")
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            length = -1
        if length > MAX_PROXY_BODY:
            try:
                self._drain_body(length)
            except (OSError, ConnectionError):
                self.close_connection = True
            raise BodyTooLarge(length)
        if length < 0:
            raise ValueError("invalid Content-Length")
        if not buffer:
            self._drain_body(length)
            return b""
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ConnectionError("short request body")
        return raw

    def _read_body(self) -> bytes:
        return self._consume_body(buffer=True)

    def do_GET(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path in {"/", "/index.html"}:
            try:
                self._send(200, read_index_html(), "text/html; charset=utf-8")
            except OSError:
                self._json(500, {"error": "index.html missing"})
            return
        if path == "/api/catalog":
            self._catalog()
            return
        if path == "/health" or path.startswith(PROXY_PREFIXES):
            self._proxy()
            return
        self._not_found(path)

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        if path == "/api/dispatch":
            self._dispatch()
            return
        if path.startswith(PROXY_PREFIXES):
            self._proxy()
            return
        self._not_found(path)

    def _catalog(self) -> None:
        data = paths.data_root()
        files = {}
        for name in ("规则.json", "逻辑.json", "记忆.json", "日志.json", "数据.json"):
            path = data / name
            files[name] = {"exists": path.exists(), "bytes": path.stat().st_size if path.exists() else 0}
        self._json(200, {
            "runtime": "python",
            "backend": "stdlib",
            "el_home": str(paths.home()),
            "python_executable": sys.executable,
            "python_version": sys.version.split()[0],
            "external_packages": False,
            "core_external_packages": False,
            "host_external_packages": [],
            "project_root": str(ROOT),
            "core_port": self.state.core_port,
            "commands": cli.ALL_COMMANDS,
            "prompt_count": prompt_registry()["count"],
            "data_files": files,
            "state_root": str(self.state.state_root),
        })

    def _dispatch(self) -> None:
        try:
            raw = self._read_body()
            body = json.loads(raw.decode("utf-8") or "{}")
        except BodyTooLarge:
            self.close_connection = True
            self._json(413, {"kind": "error", "error": {"code": "REQUEST_TOO_LARGE", "message": "request body exceeds 8 MiB"}})
            return
        except (ValueError, UnicodeDecodeError) as exc:
            self._json(400, {"kind": "error", "error": {"code": "INPUT_INVALID", "message": str(exc)}})
            return
        request = body.get("request", body)
        if not isinstance(request, dict):
            self._json(400, {"kind": "error", "error": {"code": "INPUT_INVALID", "message": "request must be an object"}})
            return
        request = dict(request)
        request.setdefault("schema_version", "1.0.0")
        request.setdefault("id", "client-dispatch")
        request.setdefault("payload", {})
        payload = request.get("payload")
        if not isinstance(payload, dict):
            self._json(400, {"kind": "error", "error": {"code": "INPUT_INVALID", "message": "payload must be an object"}})
            return
        command = str(request.get("command", ""))
        if command.startswith(RUNTIME_COMMANDS):
            payload.setdefault("state_root", str(self.state.state_root))
        request["payload"] = payload
        response = cli.handle_request(request, schema_validation="warn")
        self._json(200, response)

    def _proxy(self) -> None:
        try:
            body = self._consume_body(buffer=True) or None
        except BodyTooLarge:
            self._json(413, {"error": {"code": "REQUEST_TOO_LARGE", "message": "request body exceeds 8 MiB"}})
            return
        except (ValueError, OSError, ConnectionError):
            self.close_connection = True
            self._json(400, {"error": {"code": "INPUT_INVALID", "message": "invalid request framing"}})
            return
        connection = http.client.HTTPConnection("127.0.0.1", self.state.core_port, timeout=self.state.proxy_timeout)
        headers = {"Content-Type": self.headers.get("Content-Type", "application/json")}
        if body is not None:
            headers["Content-Length"] = str(len(body))
        try:
            connection.request(self.command, self.path, body=body, headers=headers)
            upstream = connection.getresponse()
            self.send_response(upstream.status)
            content_type = upstream.getheader("Content-Type", "application/json")
            self.send_header("Content-Type", content_type)
            for key, value in self._cors_headers().items():
                self.send_header(key, value)
            self.send_header("X-Content-Type-Options", "nosniff")
            if upstream.getheader("Content-Length"):
                self.send_header("Content-Length", upstream.getheader("Content-Length"))
            else:
                self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = upstream.read1(16384) if hasattr(upstream, "read1") else upstream.read(16384)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except (OSError, http.client.HTTPException) as exc:
            self._json(502, {"error": {"code": "CORE_UNAVAILABLE", "message": type(exc).__name__}})
        finally:
            connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="epoch-law local HTML client")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11433)
    parser.add_argument("--state-root", default=str(paths.state_root() / "client"))
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--file-model", action="store_true", help="enable external request/reply files for chat")
    parser.add_argument("--file-model-root", default=None)
    parser.add_argument("--file-model-timeout", type=float, default=30.0)
    args = parser.parse_args(argv)

    if args.host not in {"127.0.0.1", "localhost", "::1"}:
        print("WARNING: no authentication/TLS; expose this service only on a trusted network.", flush=True)
    file_config = None
    if args.file_model:
        file_config = {
            "enabled": True,
            "root": args.file_model_root or str(Path(args.state_root).resolve() / "file-model"),
            "timeout_seconds": args.file_model_timeout,
        }
    state = ClientState(Path(args.state_root).resolve(), file_model_config=file_config)
    handler = type("BoundClientHandler", (ClientHandler,), {"state": state})
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    url = f"http://{args.host}:{server.server_address[1]}/"
    print(f"CLIENT_READY {url}", flush=True)
    print(f"core_http=127.0.0.1:{state.core_port} state={state.state_root}", flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        state.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
