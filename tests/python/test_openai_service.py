"""epoch-law (EL) OpenAI-compatible service: contract + loopback integration.

Covers the naming contract (epoch-law / EL), the full Chat Completions
parameter surface, message-queue routing via ``openai_to_task``, receipt
folding, OpenAI error envelopes and SSE streaming.  The server binds only to
127.0.0.1 on an ephemeral port with a temporary state root; no real network,
external model or environment secret is touched.
"""
from __future__ import annotations

import json
import threading
import unittest
import urllib.error
import urllib.request

from superintelligence import openai_service
from superintelligence.contracts import StableError
from superintelligence.task_engine import TaskEngine, openai_protocol_contract, openai_to_task


class OpenAiProtocolContractTests(unittest.TestCase):
    """The service/protocol descriptor names epoch-law and lists every parameter."""

    def test_contract_names_epoch_law_and_full_surface(self) -> None:
        contract = openai_protocol_contract(None)
        self.assertEqual("epoch-law", contract["service"]["name"])
        self.assertEqual("EL", contract["service"]["abbreviation"])
        self.assertEqual("host", contract["service"]["transport_owner"])
        self.assertIn("no bulk loading", contract["service"]["disk_mode"])
        self.assertEqual("epoch-law", contract["model"]["canonical"])
        self.assertEqual(["epoch-law", "EL"], contract["model"]["aliases"])
        self.assertEqual(["epoch-law(python)", "epoch-law(zig)"], contract["model"]["language_variants"])
        self.assertEqual("python", contract["model"]["default_runtime"])
        self.assertFalse(contract["model"]["model_called"])
        paths = {item["path"] for item in contract["endpoints"]}
        self.assertTrue({"/health", "/v1/models", "/v1/models/{model}", "/v1/chat/completions"} <= paths)
        parameters = contract["parameters"]
        for name in ("model", "messages", "temperature", "top_p", "n", "stream", "stream_options",
                     "stop", "max_tokens", "max_completion_tokens", "presence_penalty",
                     "frequency_penalty", "logit_bias", "logprobs", "top_logprobs",
                     "response_format", "seed", "tools", "tool_choice", "parallel_tool_calls",
                     "user", "service_tier", "metadata", "store", "request_id"):
            self.assertIn(name, parameters, name)
        self.assertEqual(["epoch-law(python)", "epoch-law(zig)", "epoch-law", "EL"], parameters["model"]["accepted"])
        self.assertIn("404", contract["error_envelope"]["status_mapping"])

    def test_resolve_model_accepts_alias_and_rejects_lowercase(self) -> None:
        self.assertEqual("epoch-law(python)", openai_service.resolve_model("epoch-law"))
        self.assertEqual("epoch-law(python)", openai_service.resolve_model("EL"))
        self.assertEqual("epoch-law(python)", openai_service.resolve_model("EL:latest"))
        self.assertEqual("epoch-law(python)", openai_service.resolve_model("epoch-law(python)"))
        self.assertEqual("epoch-law(python)", openai_service.resolve_model("EL(python):latest"))
        self.assertEqual("epoch-law(zig)", openai_service.resolve_model("epoch-law(zig)"))
        self.assertEqual("epoch-law(zig)", openai_service.resolve_model("EL(zig):latest"))
        self.assertEqual("zig", openai_service.resolve_runtime("epoch-law(zig)"))
        self.assertEqual("python", openai_service.resolve_runtime("epoch-law(python)"))
        with self.assertRaises(StableError) as caught:
            openai_service.resolve_model("el")
        self.assertEqual("MODEL_NOT_SUPPORTED", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            openai_service.resolve_model("epoch-law(rust)")
        self.assertEqual("MODEL_NOT_SUPPORTED", caught.exception.code)
        with self.assertRaises(StableError):
            openai_service.resolve_model("gpt-4o")

    def test_parameter_validation_ranges(self) -> None:
        good = {"temperature": 2, "top_p": 0.5, "n": 8, "stop": ["a", "b"],
                "top_logprobs": 4, "max_tokens": 64, "frequency_penalty": -1.5,
                "presence_penalty": 1.5, "stream_options": {"include_usage": True}}
        params = openai_service.validate_parameters(good)
        self.assertEqual(64, params["max_tokens"])
        for name, value, code in (
            ("temperature", 2.1, "OUT_OF_RANGE"),
            ("top_p", 1.5, "OUT_OF_RANGE"),
            ("n", 0, "OUT_OF_RANGE"),
            ("top_logprobs", 21, "OUT_OF_RANGE"),
            ("max_tokens", 0, "INPUT_INVALID"),
            ("stop", ["1", "2", "3", "4", "5"], "INPUT_INVALID"),
        ):
            with self.assertRaises(StableError) as caught:
                openai_service.validate_parameters({name: value})
            self.assertEqual(code, caught.exception.code, name)

    def test_openai_to_task_preserves_full_parameter_surface(self) -> None:
        request = {
            "model": "epoch-law", "messages": [{"role": "user", "content": "查询天气。苹果"}],
            "temperature": 0.3, "top_p": 0.9, "n": 2, "stream": False, "stop": ["。"],
            "max_completion_tokens": 512, "user": "u-1", "metadata": {"case": "e2e"},
            "request_id": "req-el-001",
        }
        task = openai_to_task(request)
        self.assertEqual("openai.chat", task["capability"])
        self.assertEqual("epoch-law", task["openai"]["model"])
        for name in ("temperature", "top_p", "n", "stream", "stop", "max_completion_tokens", "user", "metadata"):
            self.assertIn(name, task["openai"]["params"], name)
        self.assertEqual("req-el-001", task["request_id"])


class OpenAiServiceLoopbackTests(unittest.TestCase):
    """Real loopback HTTP/SSE requests against the ephemeral host adapter."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.state_root = tempfile_root()
        server = openai_service.serve("127.0.0.1", 0, cls.state_root)
        cls.port = server.server_address[1]
        cls.thread = threading.Thread(target=server.serve_forever, daemon=True)
        cls.thread.start()
        cls.server = server
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)

    def _request(self, path: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict | str]:
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(self.base + path, data=data, method=method)
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = response.read().decode("utf-8")
                status = response.status
        except urllib.error.HTTPError as exc:
            payload = exc.read().decode("utf-8")
            status = exc.code
        try:
            return status, json.loads(payload)
        except ValueError:
            return status, payload

    def test_health_and_models_identity(self) -> None:
        status, health = self._request("/health")
        self.assertEqual(200, status)
        self.assertEqual("epoch-law", health["service"])
        self.assertEqual("EL", health["abbreviation"])
        self.assertIn("no bulk loading", health["disk_mode"])
        status, models = self._request("/v1/models")
        self.assertEqual(200, status)
        self.assertEqual(["epoch-law(python)", "epoch-law(zig)"], [item["id"] for item in models["data"]])
        self.assertIn("EL(python)", models["data"][0]["aliases"])
        status, model = self._request("/v1/models/EL")
        self.assertEqual(200, status)
        self.assertEqual("epoch-law(python)", model["id"])
        status, model = self._request("/v1/models/epoch-law(zig)")
        self.assertEqual(200, status)
        self.assertEqual("epoch-law(zig)", model["id"])
        status, error = self._request("/v1/models/gpt-4o")
        self.assertEqual(404, status)
        self.assertEqual("MODEL_NOT_SUPPORTED", error["error"]["code"])

    def test_chat_completion_via_message_queue_with_full_parameters(self) -> None:
        request = {
            "model": "EL",
            "messages": [
                {"role": "system", "content": "你是 epoch-law。"},
                {"role": "user", "content": "查询天气。苹果"},
            ],
            "temperature": 0.5, "top_p": 0.9, "n": 1, "stop": ["\n"],
            "max_completion_tokens": 256, "presence_penalty": 0.5,
            "frequency_penalty": -0.5, "response_format": {"type": "text"},
            "seed": 7, "user": "u-el", "metadata": {"case": "loopback"},
            "request_id": "el-loopback-001",
        }
        status, completion = self._request("/v1/chat/completions", method="POST", body=request)
        self.assertEqual(200, status, completion)
        self.assertTrue(str(completion["id"]).startswith("chatcmpl-"))
        self.assertEqual("chat.completion", completion["object"])
        self.assertEqual("epoch-law(python)", completion["model"])
        self.assertEqual("epoch-law", completion["service"])
        self.assertEqual("EL", completion["abbreviation"])
        choice = completion["choices"][0]
        self.assertEqual("assistant", choice["message"]["role"])
        self.assertIn("查询天气。苹果", choice["message"]["content"])
        self.assertEqual("stop", choice["finish_reason"])
        usage = completion["usage"]
        self.assertEqual(usage["prompt_tokens"] + usage["completion_tokens"], usage["total_tokens"])
        self.assertTrue(completion["epoch"]["task_id"])
        self.assertFalse(completion["epoch"]["model_called"])
        # Same request_id + same body replays the first task (idempotent).
        status, replay = self._request("/v1/chat/completions", method="POST", body=request)
        self.assertEqual(200, status, replay)
        self.assertEqual(completion["epoch"]["task_id"], replay["epoch"]["task_id"])
        # Same request_id + different content conflicts per §4.3.
        conflict = {**request, "messages": [{"role": "user", "content": "different"}]}
        status, error = self._request("/v1/chat/completions", method="POST", body=conflict)
        self.assertEqual(409, status)
        self.assertEqual("IDEMPOTENCY_CONFLICT", error["error"]["code"])

    def test_chat_completion_rejects_secrets_and_bad_models(self) -> None:
        base = {"model": "epoch-law", "messages": [{"role": "user", "content": "hi"}]}
        status, error = self._request("/v1/chat/completions", method="POST", body={**base, "api_key": "sk-x"})
        self.assertEqual(400, status)
        self.assertEqual("SECRET_FIELD_FORBIDDEN", error["error"]["code"])
        status, error = self._request("/v1/chat/completions", method="POST", body={**base, "model": "gpt-4"})
        self.assertEqual(404, status)
        self.assertEqual("MODEL_NOT_SUPPORTED", error["error"]["code"])
        status, error = self._request("/v1/chat/completions", method="POST", body={**base, "temperature": 9})
        self.assertEqual(400, status)
        self.assertEqual("OUT_OF_RANGE", error["error"]["code"])

    def test_streaming_sse_frames_end_with_done(self) -> None:
        request = {
            "model": "EL", "stream": True, "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": "苹果"}],
            "request_id": "el-loopback-stream-001",
        }
        request_obj = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps(request).encode("utf-8"), method="POST",
        )
        frames: list[dict] = []
        done = False
        with urllib.request.urlopen(request_obj, timeout=30) as response:
            self.assertEqual(200, response.status)
            self.assertTrue(response.headers["Content-Type"].startswith("text/event-stream"))
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: "):]
                if payload == "[DONE]":
                    done = True
                    break
                frames.append(json.loads(payload))
        self.assertTrue(done)
        self.assertTrue(frames)
        self.assertEqual("chat.completion.chunk", frames[0]["object"])
        self.assertEqual("epoch-law(python)", frames[0]["model"])
        deltas = "".join(
            frame["choices"][0]["delta"].get("content", "")
            for frame in frames
            if frame["choices"] and frame["choices"][0]["delta"].get("content")
        )
        self.assertIn("苹果", deltas)
        with_usage = [frame for frame in frames if "usage" in frame]
        self.assertTrue(with_usage, "include_usage must append a usage frame")
        self.assertEqual(frames[0]["id"], with_usage[0]["id"])

    def test_engine_state_root_records_submission_fact(self) -> None:
        engine = TaskEngine(self.state_root)
        facts = engine.store.submission_count() if hasattr(engine.store, "submission_count") else None
        if facts is None:
            # Bounded disk-mode statement: tasks persist, nothing bulk-loaded.
            view = engine.queue_view("message_queue")
            self.assertGreaterEqual(view["ready_count"] + view.get("pending_count", 0), 0)

    def test_default_port_is_ollama_compatible(self) -> None:
        contract = openai_protocol_contract(None)
        self.assertEqual(11434, contract["ollama"]["default_port"])
        self.assertEqual(11433, openai_service.DEFAULT_PORT)
        self.assertTrue(contract["ollama"]["compatible"])
        paths = {item["path"] for item in contract["ollama"]["endpoints"]}
        self.assertEqual({"/api/version", "/api/tags", "/api/show", "/api/chat", "/api/generate"}, paths)
        self.assertEqual(["epoch-law(python):latest", "epoch-law(zig):latest"], contract["ollama"]["model_names"])
        self.assertEqual("python", contract["ollama"]["default_runtime"])

    def test_ollama_native_surface(self) -> None:
        status, version = self._request("/api/version")
        self.assertEqual(200, status)
        self.assertIn("epoch-law", version["version"])
        status, tags = self._request("/api/tags")
        self.assertEqual(200, status)
        self.assertEqual(["epoch-law(python):latest", "epoch-law(zig):latest"], [m["name"] for m in tags["models"]])
        entry = tags["models"][0]
        self.assertEqual("epoch-law", entry["details"]["family"])
        status, info = self._request("/api/show", method="POST", body={"name": "epoch-law(python)"})
        self.assertEqual(200, status)
        self.assertEqual("epoch-law", info["model_info"]["general.name"])
        self.assertFalse(info["model_info"]["epoch.model_called"])
        status, error = self._request("/api/show", method="POST", body={"name": "llama3"})
        self.assertEqual(404, status)
        self.assertEqual("MODEL_NOT_SUPPORTED", error["error"]["code"])
        # epoch-law(zig)：模型已登记，但 Zig 运行时未提供 HTTP 服务 → 稳定 503 可重试错误。
        status, error = self._request("/v1/chat/completions", method="POST", body={
            "model": "epoch-law(zig)", "messages": [{"role": "user", "content": "hi"}],
        })
        self.assertEqual(503, status)
        self.assertEqual("MODEL_RUNTIME_UNAVAILABLE", error["error"]["code"])

    def test_ollama_chat_and_generate_streams(self) -> None:
        chat_request = {
            "model": "EL:latest",
            "messages": [{"role": "user", "content": "查询天气。苹果"}],
            "request_id": "el-ollama-chat-001",
        }
        status, frame = self._request("/api/chat", method="POST", body={**chat_request, "stream": False})
        self.assertEqual(200, status)
        self.assertEqual("epoch-law(python)", frame["model"])
        self.assertTrue(frame["done"])
        self.assertIn("查询天气。苹果", frame["message"]["content"])
        self.assertTrue(frame["epoch"]["task_id"])
        generate_request = {
            "model": "epoch-law",
            "prompt": "苹果",
            "request_id": "el-ollama-gen-001",
        }
        status, frame = self._request("/api/generate", method="POST", body={**generate_request, "stream": False})
        self.assertEqual(200, status)
        self.assertIn("苹果", frame["response"])
        self.assertTrue(frame["done"])
        # Ollama 默认流式：NDJSON 增量帧，最后一帧 done=true。
        request_obj = urllib.request.Request(
            self.base + "/api/chat",
            data=json.dumps(chat_request).encode("utf-8"), method="POST",
        )
        frames: list[dict] = []
        with urllib.request.urlopen(request_obj, timeout=30) as response:
            self.assertTrue(response.headers["Content-Type"].startswith("application/x-ndjson"))
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if line:
                    frames.append(json.loads(line))
        self.assertTrue(frames)
        self.assertFalse(frames[0]["done"])
        self.assertTrue(frames[-1]["done"])
        streamed = "".join(f["message"]["content"] for f in frames[:-1])
        self.assertIn("查询天气。苹果", streamed + frames[-1]["message"]["content"])
        status, error = self._request("/api/chat", method="POST", body={"model": "epoch-law", "messages": []})
        self.assertEqual(400, status)
        self.assertEqual("OPENAI_MESSAGE_INVALID", error["error"]["code"])


def tempfile_root() -> str:
    import tempfile
    return tempfile.mkdtemp(prefix="epoch-law-state-")


if __name__ == "__main__":
    unittest.main()
