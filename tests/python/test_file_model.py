"""Real file-model request/reply protocol and loopback integration tests.

No mock receipt is used for the success path: a separate Python process runs
web/file_model_reply.py and writes JSON files; the host folds the reply through
TaskEngine.receipt.  Negative cases use bounded temporary roots and short polls.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock
import http.server
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence import file_model, openai_service  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402


class FileModelUnitTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="asi-file-model-unit-")
        self.root = Path(self.temp.name)
        self.config = file_model.FileModelConfig(
            self.root / "model", timeout_seconds=0.4, poll_interval_seconds=0.02,
            max_file_bytes=4096, max_total_bytes=16384,
        )
        self.config.ensure_directories()

    def tearDown(self) -> None:
        self.temp.cleanup()

    def request(self, **changes) -> dict:
        request = {
            "schema_version": file_model.SCHEMA_VERSION,
            "protocol": file_model.PROTOCOL,
            "request_id": "fm-test",
            "task_id": "task-test",
            "effect_id": "effect-test",
            "receipt_id": "receipt-test",
            "messages": [{"role": "user", "content": "你好"}],
            "reply_to": "replies/fm-test.json",
        }
        request.update(changes)
        return request

    def test_atomic_request_reply_and_receipt_shape(self) -> None:
        request = self.request()
        path, reply_to, _ = file_model.write_request(self.config, request)
        self.assertTrue(path.is_file())
        self.assertEqual("replies/fm-test.json", reply_to)
        loaded, _ = file_model.read_bounded_json(self.config, "requests/fm-test.json")
        self.assertEqual(request["task_id"], loaded["task_id"])
        reply = {
            "schema_version": file_model.SCHEMA_VERSION,
            "request_id": request["request_id"], "task_id": request["task_id"],
            "effect_id": request["effect_id"], "receipt_id": request["receipt_id"],
            "status": "success", "result": {"role": "assistant", "content": "文件回复"},
        }
        file_model.write_reply(self.config, request, reply)
        waited, size = file_model.wait_for_reply(self.config, request)
        self.assertEqual("文件回复", waited["result"]["content"])
        self.assertGreater(size, 0)
        receipt = file_model.receipt_from_reply(request, waited)
        self.assertEqual("receipt-test", receipt["receipt_id"])
        self.assertEqual("file-model", receipt["producer"])
        file_model.archive_pair(self.config, request)
        self.assertFalse(path.exists())

    def test_identity_mismatch_and_traversal_are_rejected(self) -> None:
        request = self.request()
        reply = {
            "request_id": request["request_id"], "task_id": "wrong-task",
            "effect_id": request["effect_id"], "receipt_id": request["receipt_id"],
            "status": "success", "result": {"content": "x"},
        }
        with self.assertRaises(StableError) as caught:
            file_model.validate_reply(reply, request)
        self.assertEqual("FILE_MODEL_REPLY_MISMATCH", caught.exception.code)
        with self.assertRaises(StableError) as caught:
            self.config.safe_path("../outside.json")
        self.assertEqual("FILE_MODEL_PATH_UNSAFE", caught.exception.code)
        with self.assertRaises(StableError):
            self.config.safe_path(str(self.root / "absolute.json"))

    def test_wrong_live_identity_and_failed_status_are_not_success(self) -> None:
        request = self.request(request_id="fm-wrong", reply_to="replies/fm-wrong.json")
        wrong = {
            "request_id": request["request_id"], "task_id": request["task_id"],
            "effect_id": "another-effect", "receipt_id": request["receipt_id"],
            "status": "success", "result": {"content": "不该接受"},
        }
        (self.root / "model/replies/fm-wrong.json").write_text(json.dumps(wrong), encoding="utf-8")
        with self.assertRaises(StableError) as caught:
            file_model.wait_for_reply(self.config, request)
        self.assertEqual("FILE_MODEL_REPLY_MISMATCH", caught.exception.code)

        failed = {
            "request_id": request["request_id"], "task_id": request["task_id"],
            "effect_id": request["effect_id"], "receipt_id": request["receipt_id"],
            "status": "rate_limited", "error": {"code": "RATE_LIMITED", "message": "simulated"},
        }
        receipt = file_model.receipt_from_reply(request, failed)
        self.assertEqual("rate_limited", receipt["status"])
        self.assertNotIn("result", receipt)

    def test_duplicate_reply_content_conflict(self) -> None:
        request = self.request(request_id="fm-duplicate", reply_to="replies/fm-duplicate.json")
        reply = {
            "request_id": request["request_id"], "task_id": request["task_id"],
            "effect_id": request["effect_id"], "receipt_id": request["receipt_id"],
            "status": "success", "result": {"content": "first"},
        }
        first = file_model.write_reply(self.config, request, reply)
        self.assertEqual(first, file_model.write_reply(self.config, request, reply))
        changed = {**reply, "result": {"content": "different"}}
        with self.assertRaises(StableError) as caught:
            file_model.write_reply(self.config, request, changed)
        self.assertEqual("RECEIPT_ID_CONFLICT", caught.exception.code)

    def test_concurrent_identities_have_distinct_files(self) -> None:
        one = self.request(request_id=file_model.identity_for("task-a", "effect-a"), task_id="task-a", effect_id="effect-a", reply_to="replies/a.json")
        two = self.request(request_id=file_model.identity_for("task-b", "effect-b"), task_id="task-b", effect_id="effect-b", reply_to="replies/b.json")
        self.assertNotEqual(one["request_id"], two["request_id"])
        first_path, _, _ = file_model.write_request(self.config, one)
        second_path, _, _ = file_model.write_request(self.config, two)
        self.assertNotEqual(first_path, second_path)
        self.assertTrue(first_path.is_file() and second_path.is_file())

    def test_timeout_bad_json_and_oversize_reply(self) -> None:
        request = self.request(reply_to="replies/fm-timeout.json", request_id="fm-timeout")
        started = time.monotonic()
        with self.assertRaises(StableError) as caught:
            file_model.wait_for_reply(self.config, request)
        self.assertEqual("FILE_MODEL_TIMEOUT", caught.exception.code)
        self.assertLess(time.monotonic() - started, 3)

        bad = self.request(reply_to="replies/fm-bad.json", request_id="fm-bad")
        (self.root / "model/replies/fm-bad.json").write_bytes(b"{not-json")
        with self.assertRaises(StableError) as caught:
            file_model.wait_for_reply(self.config, bad)
        self.assertEqual("FILE_MODEL_REPLY_INVALID", caught.exception.code)

        huge = self.request(reply_to="replies/fm-huge.json", request_id="fm-huge")
        (self.root / "model/replies/fm-huge.json").write_bytes(b" " * 5000)
        with self.assertRaises(StableError) as caught:
            file_model.wait_for_reply(self.config, huge)
        self.assertEqual("FILE_MODEL_REPLY_TOO_LARGE", caught.exception.code)

    def test_tmp_and_archive_symlinks_cannot_escape_root(self) -> None:
        outside = self.root / "outside-target.json"
        outside.write_text("ORIGINAL", encoding="utf-8")
        request = self.request(request_id="fm-escape", reply_to="replies/fm-escape.json")
        original_open = os.open
        links = []
        def open_prelinked(path, flags, mode=0o666):
            if str(path).endswith(".tmp") and not links:
                link = Path(path)
                try:
                    link.symlink_to(outside)
                except (OSError, NotImplementedError) as exc:
                    raise unittest.SkipTest("symlink creation not permitted") from exc
                links.append(link)
            return original_open(path, flags, mode)
        with unittest.mock.patch("os.open", open_prelinked):
            with self.assertRaises(StableError) as caught:
                file_model.write_request(self.config, request)
        self.assertEqual("FILE_MODEL_IO_ERROR", caught.exception.code)
        self.assertEqual("ORIGINAL", outside.read_text(encoding="utf-8"))
        if links and links[0].is_symlink():
            links[0].unlink()
        path, _, _ = file_model.write_request(self.config, request)
        self.assertTrue(path.is_file())

        archive = self.root / "model/archive/replies"
        archive_link = self.root / "archive-out"
        archive_link.mkdir()
        try:
            archive.rmdir()
            archive.symlink_to(archive_link, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("archive symlink creation not permitted")
        reply = {
            "request_id": request["request_id"], "task_id": request["task_id"],
            "effect_id": request["effect_id"], "receipt_id": request["receipt_id"],
            "status": "success", "result": {"content": "x"},
        }
        file_model.write_reply(self.config, request, reply)
        file_model.archive_pair(self.config, request)
        self.assertEqual([], list(archive_link.glob("*.json")))

    def test_preexisting_archive_ancestor_link_is_rejected(self) -> None:
        linked_root = self.root / "linked-file-root"
        outside = self.root / "outside-archive"
        linked_root.mkdir()
        outside.mkdir()
        try:
            (linked_root / "archive").symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation not permitted")
        config = file_model.FileModelConfig(linked_root, timeout_seconds=0.2)
        with self.assertRaises(StableError) as caught:
            config.ensure_directories()
        self.assertEqual("FILE_MODEL_PATH_UNSAFE", caught.exception.code)
        self.assertFalse((outside / "requests").exists())
        self.assertFalse((outside / "replies").exists())

    def test_missing_status_is_rejected(self) -> None:
        request = self.request()
        reply = {
            "request_id": request["request_id"], "task_id": request["task_id"],
            "effect_id": request["effect_id"], "receipt_id": request["receipt_id"],
            "result": {"content": "no status"},
        }
        with self.assertRaises(StableError) as caught:
            file_model.validate_reply(reply, request)
        self.assertEqual("FILE_MODEL_REPLY_INVALID", caught.exception.code)

    def test_proxy_timeout_covers_file_deadline(self) -> None:
        config = {"enabled": True, "timeout_seconds": 180}
        self.assertEqual(210.0, openai_service.upstream_timeout_seconds(config))
        self.assertEqual(120.0, openai_service.upstream_timeout_seconds(None))
        self.assertGreaterEqual(
            openai_service.upstream_timeout_seconds(config),
            float(config["timeout_seconds"]) + 30,
        )

    def test_preexisting_archive_junction_is_rejected_before_directory_creation(self) -> None:
        try:
            import _winapi
        except ImportError:
            self.skipTest("Windows junction creation requires _winapi")
        linked_root = self.root / "junction-file-root"
        outside = self.root / "outside-junction"
        linked_root.mkdir()
        outside.mkdir()
        junction = linked_root / "archive"
        try:
            _winapi.CreateJunction(str(outside), str(junction))
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"junction creation not permitted: {type(exc).__name__}")
        self.assertFalse(junction.is_symlink())
        self.assertTrue(file_model._is_link_or_reparse_point(junction))

        config = file_model.FileModelConfig(linked_root, timeout_seconds=0.2)
        with self.assertRaises(StableError) as caught:
            config.ensure_directories()
        self.assertEqual("FILE_MODEL_PATH_UNSAFE", caught.exception.code)
        self.assertFalse((outside / "requests").exists())
        self.assertFalse((outside / "replies").exists())

    def test_write_request_rejects_preexisting_archive_junction(self) -> None:
        try:
            import _winapi
        except ImportError:
            self.skipTest("Windows junction creation requires _winapi")
        linked_root = self.root / "junction-write-root"
        outside = self.root / "outside-junction-write"
        linked_root.mkdir()
        outside.mkdir()
        junction = linked_root / "archive"
        try:
            _winapi.CreateJunction(str(outside), str(junction))
        except (OSError, NotImplementedError) as exc:
            self.skipTest(f"junction creation not permitted: {type(exc).__name__}")

        config = file_model.FileModelConfig(linked_root, timeout_seconds=0.2)
        request = self.request(request_id="fm-junction-write", reply_to="replies/fm-junction-write.json")
        with self.assertRaises(StableError) as caught:
            file_model.write_request(config, request)
        self.assertEqual("FILE_MODEL_PATH_UNSAFE", caught.exception.code)
        self.assertFalse((outside / "requests").exists())
        self.assertFalse((outside / "replies").exists())
        self.assertFalse((linked_root / "requests/fm-junction-write.json").exists())

    def test_unreadable_reply_is_blocked_not_ignored(self) -> None:
        request = self.request(request_id="fm-unreadable", reply_to="replies/fm-unreadable.json")
        path = self.root / "model/replies/fm-unreadable.json"
        path.write_text("{}", encoding="utf-8")
        original_open = Path.open

        def fail_open(self, *args, **kwargs):
            if self == path:
                raise PermissionError("simulated unreadable")
            return original_open(self, *args, **kwargs)

        with unittest.mock.patch.object(Path, "open", fail_open):
            with self.assertRaises(StableError) as caught:
                file_model.read_bounded_json(self.config, "replies/fm-unreadable.json")
        self.assertEqual("FILE_MODEL_IO_ERROR", caught.exception.code)

    def test_symlink_reply_escape_is_rejected(self) -> None:
        outside = self.root / "outside.json"
        outside.write_text("{}", encoding="utf-8")
        link = self.root / "model/replies/fm-link.json"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError):
            self.skipTest("symlink creation not permitted")
        request = self.request(reply_to="replies/fm-link.json", request_id="fm-link")
        with self.assertRaises(StableError) as caught:
            file_model.wait_for_reply(self.config, request)
        self.assertEqual("FILE_MODEL_PATH_UNSAFE", caught.exception.code)


class HttpResponderConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        sys.path.insert(0, str(REPO_ROOT / "web"))
        import file_model_reply
        self.responder = file_model_reply

    def test_local_http_upstream_success_and_bearer_without_leaking_key(self) -> None:
        received = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                received["path"] = self.path
                received["authorization"] = self.headers.get("Authorization")
                received["body"] = json.loads(self.rfile.read(length).decode("utf-8"))
                raw = json.dumps({"choices": [{"message": {"role": "assistant", "content": "真实 HTTP 回复"}}]}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            config = {
                "enabled": True, "protocol": "openai_compatible_chat",
                "base_url": f"http://127.0.0.1:{server.server_address[1]}/v1",
                "model": "local-test-model", "api_key_env": "EL_TEST_MODEL_KEY",
                "timeout_seconds": 3, "max_response_bytes": 65536,
            }
            with unittest.mock.patch.dict(os.environ, {"EL_TEST_MODEL_KEY": "test-secret-not-for-release"}):
                loaded = self.responder.normalize_http_config(config)
                upstream_request = {
                    "request_id": "http-test", "task_id": "task-http-test",
                    "effect_id": "effect-http-test", "receipt_id": "receipt-http-test",
                    "messages": [{"role": "user", "content": "你好"}],
                }
                reply = self.responder.http_reply_for(upstream_request, loaded)
            self.assertEqual("success", reply["status"])
            self.assertEqual("真实 HTTP 回复", reply["result"]["content"])
            self.assertEqual("/v1/chat/completions", received["path"])
            self.assertEqual("Bearer test-secret-not-for-release", received["authorization"])
            self.assertEqual("local-test-model", received["body"]["model"])
            self.assertNotIn("test-secret-not-for-release", json.dumps(reply, ensure_ascii=False))
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_utf8_bom_config_is_accepted(self) -> None:
        with tempfile.TemporaryDirectory(prefix="asi-model-bom-") as td:
            path = Path(td) / "model.json"
            value = {
                "enabled": True, "protocol": "openai_compatible_chat",
                "base_url": "http://127.0.0.1:11434/v1", "model": "local-model",
                "api_key_env": "EL_BOM_TEST_KEY",
            }
            path.write_bytes(b"\xef\xbb\xbf" + json.dumps(value).encode("utf-8"))
            with unittest.mock.patch.dict(os.environ, {"EL_BOM_TEST_KEY": "placeholder"}):
                loaded = self.responder.load_http_config(path)
            self.assertEqual("local-model", loaded["model"])

    def test_missing_key_and_non_loopback_http_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="asi-model-config-") as td:
            path = Path(td) / "model.json"
            path.write_text(json.dumps({"protocol": "openai_compatible_chat", "base_url": "https://example.com/v1", "api_key_env": "EL_MISSING_TEST_KEY"}), encoding="utf-8")
            with unittest.mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("EL_MISSING_TEST_KEY", None)
                with self.assertRaises(ValueError):
                    self.responder.load_http_config(path)
            path.write_text(json.dumps({"protocol": "openai_compatible_chat", "base_url": "http://example.com/v1", "api_key_env": "EL_TEST_KEY"}), encoding="utf-8")
            with unittest.mock.patch.dict(os.environ, {"EL_TEST_KEY": "placeholder"}):
                with self.assertRaises(ValueError):
                    self.responder.load_http_config(path)


class FileModelLoopbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = tempfile.TemporaryDirectory(prefix="asi-file-model-http-")
        cls.work = Path(cls.temp.name)
        cls.state = cls.work / "state"
        cls.model_root = cls.work / "files"
        cls.config = file_model.FileModelConfig(cls.model_root, timeout_seconds=8, poll_interval_seconds=0.03)
        cls.server = openai_service.serve("127.0.0.1", 0, str(cls.state), file_model_config=cls.config)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.port}"

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join(timeout=5)
        cls.temp.cleanup()

    def request(self, path: str, body: dict, expected: int = 200):
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.base + path, data=raw, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                status = response.status
                payload = response.read()
        except urllib.error.HTTPError as exc:
            status = exc.code
            payload = exc.read()
        self.assertEqual(expected, status, payload[:1000])
        return json.loads(payload.decode("utf-8"))

    def start_responder(self, limit: int = 1) -> subprocess.Popen:
        env = os.environ.copy()
        env["PYTHONPATH"] = str(REPO_ROOT / "python")
        return subprocess.Popen(
            [sys.executable, str(REPO_ROOT / "web/file_model_reply.py"), "--root", str(self.model_root),
             "--limit", str(limit), "--timeout", "20", "--poll-interval", "0.03"],
            cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )

    def test_01_openai_external_file_reply_and_idempotency(self) -> None:
        responder = self.start_responder()
        body = {"model": "EL", "messages": [{"role": "user", "content": "文件幂等测试"}], "request_id": "fm-http-openai-1"}
        try:
            completion = self.request("/v1/chat/completions", body)
            task_id = completion["epoch"]["task_id"]
            self.assertEqual("file", completion["epoch"]["model_provider"])
            self.assertTrue(completion["epoch"]["model_called"])
            self.assertIn("FILE-MODEL-SIMULATOR", completion["choices"][0]["message"]["content"])
            request_files = list((self.model_root / "archive/requests").glob("*.json"))
            self.assertTrue(request_files)
            raw = request_files[-1].read_text(encoding="utf-8")
            self.assertNotIn("api_key", raw)
            replay = self.request("/v1/chat/completions", body)
            self.assertEqual(task_id, replay["epoch"]["task_id"])
            self.assertEqual("file", replay["epoch"]["model_provider"])
            self.assertTrue(replay["epoch"]["model_called"])
            conflict = {**body, "messages": [{"role": "user", "content": "different"}]}
            error = self.request("/v1/chat/completions", conflict, expected=409)
            self.assertEqual("IDEMPOTENCY_CONFLICT", error["error"]["code"])
        finally:
            output, _ = responder.communicate(timeout=10)
            self.assertEqual(0, responder.returncode, output)

    def test_02_openai_sse_and_ollama_chat_generate(self) -> None:
        responder = self.start_responder(limit=3)
        try:
            stream_body = {"model": "EL", "stream": True, "messages": [{"role": "user", "content": "流式文件"}], "request_id": "fm-http-sse-1"}
            req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(stream_body).encode(), headers={"Content-Type": "application/json"})
            frames = []
            with urllib.request.urlopen(req, timeout=30) as response:
                self.assertTrue(response.headers["Content-Type"].startswith("text/event-stream"))
                for line in response:
                    text = line.decode("utf-8").strip()
                    if text.startswith("data: ") and text != "data: [DONE]":
                        frames.append(json.loads(text[6:]))
            content = "".join(frame["choices"][0]["delta"].get("content", "") for frame in frames if frame["choices"])
            self.assertIn("FILE-MODEL-SIMULATOR", content)

            chat = self.request("/api/chat", {"model": "EL", "stream": False, "messages": [{"role": "user", "content": "Ollama 文件"}], "request_id": "fm-http-chat-1"})
            self.assertIn("FILE-MODEL-SIMULATOR", chat["message"]["content"])
            self.assertEqual("file", chat["epoch"]["model_provider"])
            generated = self.request("/api/generate", {"model": "EL", "stream": False, "prompt": "生成文件", "request_id": "fm-http-generate-1"})
            self.assertIn("FILE-MODEL-SIMULATOR", generated["response"])
            self.assertEqual("file", generated["epoch"]["model_provider"])
        finally:
            output, _ = responder.communicate(timeout=20)
            self.assertEqual(0, responder.returncode, output)

    def test_04_failed_receipt_never_marks_task_succeeded(self) -> None:
        config = file_model.FileModelConfig(self.work / "failed-files", timeout_seconds=2, poll_interval_seconds=0.02)
        state = self.work / "failed-state"

        def failed_reply(reply_config, request):
            reply = {
                "request_id": request["request_id"], "task_id": request["task_id"],
                "effect_id": request["effect_id"], "receipt_id": request["receipt_id"],
                "status": "rate_limited", "error": {"code": "RATE_LIMITED", "message": "simulated"},
            }
            file_model.write_reply(reply_config, request, reply)
            return reply, 1

        with unittest.mock.patch.object(file_model, "wait_for_reply", failed_reply):
            with self.assertRaises(StableError) as caught:
                openai_service.run_chat_completion(
                    {"model": "EL", "messages": [{"role": "user", "content": "失败回执"}], "request_id": "fm-failed-real"},
                    str(state), file_model_config=config,
                )
        self.assertEqual("FILE_MODEL_UPSTREAM_FAILED", caught.exception.code)
        view = openai_service.TaskEngine(str(state)).task_view("task-fm-failed-real")
        self.assertNotEqual("succeeded", view["state"])

    def test_03_timeout_is_stable_504(self) -> None:
        config = file_model.FileModelConfig(self.work / "timeout-files", timeout_seconds=0.15, poll_interval_seconds=0.02)
        server = openai_service.serve("127.0.0.1", 0, str(self.work / "timeout-state"), file_model_config=config)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            body = json.dumps({"model": "EL", "messages": [{"role": "user", "content": "无人回复"}], "request_id": "fm-timeout-http"}).encode()
            req = urllib.request.Request(base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(req, timeout=10)
            self.assertEqual(504, caught.exception.code)
            payload = json.loads(caught.exception.read().decode("utf-8"))
            self.assertEqual("FILE_MODEL_TIMEOUT", payload["error"]["code"])
        finally:
            server.shutdown(); server.server_close(); thread.join(5)


if __name__ == "__main__":
    unittest.main()
