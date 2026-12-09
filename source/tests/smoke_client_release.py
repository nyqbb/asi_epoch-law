#!/usr/bin/env python3
"""Real HTTP/CLI smoke with per-step read-back and a JSON evidence report.

No mock servers and no writes to the authoritative data/ directory.  The caller
starts standard-library/Sanic/bin client processes; this script targets their
URLs and uses a temporary state root supplied by the caller.
"""
from __future__ import annotations

import argparse
import http.client
import json
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit


class Smoke:
    def __init__(self, base_url: str, label: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.label = label
        parts = urlsplit(base_url)
        self.host = parts.hostname or "127.0.0.1"
        self.port = parts.port or 80
        self.steps: list[dict[str, Any]] = []

    def request(self, method: str, path: str, body: Any = None, *, raw: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
        if raw is None and body is not None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json; charset=utf-8"} if raw is not None else {}
        connection = http.client.HTTPConnection(self.host, self.port, timeout=120)
        try:
            connection.request(method, path, body=raw, headers=headers)
            response = connection.getresponse()
            return response.status, {k.lower(): v for k, v in response.getheaders()}, response.read()
        finally:
            connection.close()

    def json_request(self, method: str, path: str, body: Any = None, expected: int = 200):
        status, headers, raw = self.request(method, path, body)
        try:
            value = json.loads(raw.decode("utf-8"))
        except Exception:
            value = {"_raw": raw[:300].decode("utf-8", "replace")}
        if status != expected:
            raise AssertionError(f"{method} {path}: expected {expected}, got {status}: {value}")
        return status, headers, value

    def record(self, name: str, **evidence: Any) -> None:
        self.steps.append({"step": name, "status": "PASS", **evidence})
        print(f"PASS {self.label} {name} {json.dumps(evidence, ensure_ascii=False)[:500]}", flush=True)

    def dispatch(self, command: str, payload: dict[str, Any], request_id: str):
        _, _, response = self.json_request("POST", "/api/dispatch", {
            "request": {"schema_version": "1.0.0", "id": request_id, "command": command, "payload": payload}
        })
        if response.get("kind") == "error":
            raise AssertionError(f"{command}: {response.get('payload', {}).get('error')}")
        return response

    def run(self) -> dict[str, Any]:
        stamp = str(int(time.time() * 1000))
        _, _, health = self.json_request("GET", "/health")
        assert health["service"] == "epoch-law"
        self.record("health", service=health["service"])

        _, _, models = self.json_request("GET", "/v1/models")
        model_ids = {item["id"] for item in models["data"]}
        assert {"epoch-law(python)", "epoch-law(zig)"} <= model_ids
        self.record("openai_models", count=len(models["data"]), ids=sorted(model_ids))

        _, _, model = self.json_request("GET", "/v1/models/EL")
        assert model["id"] == "epoch-law(python)"
        self.record("openai_model_detail", alias="EL", canonical=model["id"])

        _, _, version = self.json_request("GET", "/api/version")
        assert version["version"].endswith("+epoch-law")
        _, _, tags = self.json_request("GET", "/api/tags")
        assert len(tags["models"]) == 2
        _, _, show = self.json_request("POST", "/api/show", {"name": "EL"})
        assert show["model_info"]["epoch.model_called"] is False
        self.record("ollama_metadata", version=version["version"], tags=len(tags["models"]), show=True)

        _, _, catalog = self.json_request("GET", "/api/catalog")
        assert catalog["prompt_count"] == 16 and len(catalog["commands"]) >= 90
        self.record("catalog", backend=catalog.get("backend"), prompts=catalog["prompt_count"], commands=len(catalog["commands"]))

        segment = self.dispatch("segment", {"text": "查询天气。苹果"}, f"smoke-{stamp}-seg")
        assert segment["payload"]["text_length"] == 7
        self.record("segment", request_id=segment["id"], text_length=segment["payload"]["text_length"])

        logic = self.dispatch("storage.query", {"category": "logic", "view": "all", "limit": 20}, f"smoke-{stamp}-logic")
        assert logic["payload"]["count"] == 6 and logic["payload"]["read_only"] is True
        # Read-back a second bounded view and compare stable record IDs.
        again = self.dispatch("storage.query", {"category": "logic", "view": "all", "limit": 20}, f"smoke-{stamp}-logic-readback")
        ids1 = [row["record_id"] for row in logic["payload"]["records"]]
        ids2 = [row["record_id"] for row in again["payload"]["records"]]
        assert ids1 == ids2
        self.record("storage_readback", category="logic", count=logic["payload"]["count"], same_record_ids=True, read_only=True)

        prompts = self.dispatch("prompt.registry", {}, f"smoke-{stamp}-prompts")
        assert prompts["payload"]["count"] == 16
        self.record("prompt_readback", count=prompts["payload"]["count"])

        request_id = f"smoke-{stamp}-chat"
        chat_body = {"model": "EL", "messages": [{"role": "user", "content": "查询天气。苹果"}], "request_id": request_id}
        _, _, chat = self.json_request("POST", "/v1/chat/completions", chat_body)
        task_id = chat["epoch"]["task_id"]
        assert chat["epoch"]["model_called"] is False and task_id
        replay = self.json_request("POST", "/v1/chat/completions", chat_body)[2]
        assert replay["epoch"]["task_id"] == task_id
        view = self.dispatch("task.view", {"task_id": task_id}, f"smoke-{stamp}-view")
        self.record("chat_task_readback", request_id=request_id, task_id=task_id, replay_same_task=True,
                    view_kind=view["kind"], view_state=view.get("payload", {}).get("state"),
                    view_payload_keys=sorted(view.get("payload", {}))[:12])

        ollama_chat_id = f"smoke-{stamp}-ollama-chat"
        _, _, ollama_chat = self.json_request("POST", "/api/chat", {
            "model": "EL", "messages": [{"role": "user", "content": "查询天气。苹果"}],
            "stream": False, "request_id": ollama_chat_id,
        })
        ollama_chat_task = ollama_chat["epoch"]["task_id"]
        ollama_view = self.dispatch("task.view", {"task_id": ollama_chat_task}, f"smoke-{stamp}-ollama-view")
        assert ollama_chat["done"] is True and ollama_chat["message"]["content"]
        assert ollama_view["kind"] == "task.view"
        generate_id = f"smoke-{stamp}-generate"
        _, _, generated = self.json_request("POST", "/api/generate", {
            "model": "EL", "prompt": "苹果", "stream": False, "request_id": generate_id,
        })
        generate_task = generated["epoch"]["task_id"]
        generate_view = self.dispatch("task.view", {"task_id": generate_task}, f"smoke-{stamp}-generate-view")
        assert generated["done"] is True and generated["response"] and generate_view["kind"] == "task.view"
        self.record("ollama_chat_generate_readback", chat_task_id=ollama_chat_task,
                    generate_task_id=generate_task, chat_view=ollama_view["kind"], generate_view=generate_view["kind"])

        conflict_body = {**chat_body, "messages": [{"role": "user", "content": "different"}]}
        status, _, conflict = self.json_request("POST", "/v1/chat/completions", conflict_body, expected=409)
        assert conflict["error"]["code"] == "IDEMPOTENCY_CONFLICT"
        self.record("expected_conflict", status=status, code=conflict["error"]["code"], request_id=request_id)

        stream_body = {**chat_body, "request_id": request_id + "-sse", "stream": True, "stream_options": {"include_usage": True}}
        status, headers, raw = self.request("POST", "/v1/chat/completions", stream_body)
        text = raw.decode("utf-8", "replace")
        assert status == 200 and headers.get("content-type", "").startswith("text/event-stream")
        assert "data: [DONE]" in text and "chat.completion.chunk" in text
        self.record("sse", status=status, frames=text.count("chat.completion.chunk"), done=True, request_id=request_id + "-sse")

        status, _, error = self.json_request("POST", "/v1/chat/completions", {
            "model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], "request_id": request_id + "-model"
        }, expected=404)
        assert error["error"]["code"] == "MODEL_NOT_SUPPORTED"
        self.record("expected_model_error", status=status, code=error["error"]["code"])

        status, _, zig_error = self.json_request("POST", "/v1/chat/completions", {
            "model": "epoch-law(zig)", "messages": [{"role": "user", "content": "hi"}],
            "request_id": request_id + "-zig",
        }, expected=503)
        assert zig_error["error"]["code"] == "MODEL_RUNTIME_UNAVAILABLE"
        self.record("expected_zig_unavailable", status=status, code=zig_error["error"]["code"])

        status, _, secret_error = self.json_request("POST", "/v1/chat/completions", {
            "model": "EL", "messages": [{"role": "user", "content": "hi"}],
            "request_id": request_id + "-secret", "api_key": "must-not-be-accepted",
        }, expected=400)
        assert secret_error["error"]["code"] == "SECRET_FIELD_FORBIDDEN"
        self.record("expected_secret_rejected", status=status, code=secret_error["error"]["code"])

        status, _, missing_model = self.json_request("GET", "/v1/models/not-a-model", expected=404)
        assert missing_model["error"]["code"] == "MODEL_NOT_SUPPORTED"
        status, _, missing_route = self.json_request("GET", "/no-such-route", expected=404)
        assert missing_route["error"]["type"] == "not_found"
        self.record("expected_route_errors", model_status=404, route_status=404)
        status, _, method_error = self.json_request("PUT", "/health", {}, expected=405)
        assert method_error["error"]["code"] == "METHOD_NOT_ALLOWED"
        self.record("expected_method_error", status=405, code=method_error["error"]["code"])

        # Unknown POST body must be drained before keep-alive reuse.  HEAD and
        # arbitrary methods must not leak bodies or fall back to HTML 501.
        status, _, unknown_post = self.json_request("POST", "/no-such-route", {"pad": "x" * 4096}, expected=404)
        assert unknown_post["error"]["code"] == "NOT_FOUND"
        _, _, health_after_post = self.json_request("GET", "/health")
        assert health_after_post["service"] == "epoch-law"
        status, headers, head_raw = self.request("HEAD", "/health")
        assert status == 405 and head_raw == b""
        status, _, custom_error = self.json_request("FOO", "/health", {}, expected=405)
        assert custom_error["error"]["code"] == "METHOD_NOT_ALLOWED"
        self.record("keepalive_head_and_custom_method", unknown_post=404, health_reused=True, head_body_bytes=len(head_raw), custom_method=405)

        # Chunked framing must not bypass the body limit or poison the next
        # keep-alive request.  http.client supports chunked only with a body
        # iterator, so use a real socket for this protocol-level check.
        import socket

        def receive_http_response(sock) -> bytes:
            # One recv may stop after the headers while the JSON body arrives
            # in a later TCP segment.  Consume the complete response before
            # testing keep-alive reuse so stale bytes cannot become the next
            # response in this test harness.
            data = b""
            while b"\r\n\r\n" not in data:
                block = sock.recv(65536)
                if not block:
                    return data
                data += block
            headers, _, payload = data.partition(b"\r\n\r\n")
            length = 0
            for line in headers.split(b"\r\n")[1:]:
                if line.lower().startswith(b"content-length:"):
                    length = int(line.split(b":", 1)[1].strip())
            while len(payload) < length:
                block = sock.recv(65536)
                if not block:
                    break
                payload += block
            return headers + b"\r\n\r\n" + payload

        with socket.create_connection(("127.0.0.1", self.port), timeout=20) as chunk_sock:
            body = b'{"pad":"chunked"}' * 128
            head = (f"POST /no-such-route HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
                    "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n").encode("ascii")
            chunk_sock.sendall(head + f"{len(body):x}\r\n".encode("ascii") + body + b"\r\n0\r\n\r\n")
            raw = receive_http_response(chunk_sock)
            assert b" 404 " in raw.split(b"\r\n", 1)[0], raw[:200]
            chunk_sock.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            follow = receive_http_response(chunk_sock)
            assert b" 200 " in follow.split(b"\r\n", 1)[0], follow[:200]
        self.record("chunked_unknown_post_keepalive", status=404, followup_health=200)

        # Send real oversized bodies to both the proxy and direct dispatch so
        # no host can return INPUT_INVALID or hang after rejecting the length.
        oversized = b" " * (8 * 1024 * 1024 + 1)
        for path in ("/v1/chat/completions", "/api/dispatch"):
            status, _, raw = self.request("POST", path, raw=oversized)
            assert status == 413, f"{path}: expected 413, got {status}: {raw[:200]!r}"
            error = json.loads(raw.decode("utf-8"))["error"]
            assert error["code"] == "REQUEST_TOO_LARGE"
        self.record("body_limit_all_entrypoints", status=413, paths=["/v1/chat/completions", "/api/dispatch"], max_bytes=8 * 1024 * 1024, sent_bytes=len(oversized))
        return {"label": self.label, "base_url": self.base_url, "passed": len(self.steps), "failed": 0, "steps": self.steps}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        report = Smoke(args.url, args.label).run()
    except Exception as exc:
        report = {"label": args.label, "base_url": args.url, "passed": 0, "failed": 1, "error": type(exc).__name__ + ": " + str(exc)}
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        if args.report:
            args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1
    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "steps"}, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
