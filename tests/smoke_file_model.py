#!/usr/bin/env python3
"""Real file-model smoke against an already running Web/OpenAI host.

The host must be started with --file-model and the same --file-model-root used
here.  A separate responder process is started by this script.  It performs no
mock receipt and no writes to authoritative data/.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen


def post(base: str, path: str, body: dict) -> tuple[int, dict]:
    raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = Request(base.rstrip("/") + path, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    with urlopen(request, timeout=40) as response:
        return response.status, json.load(response)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--root", required=True, type=Path, help="repository root or extracted release root")
    parser.add_argument("--file-root", required=True, type=Path)
    parser.add_argument("--state-root", required=True, type=Path)
    parser.add_argument("--label", default="file-model")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(root / "python") if (root / "python").is_dir() else ""
    responder_cmd = [sys.executable, str(root / "web/file_model_reply.py"), "--root", str(args.file_root),
                     "--limit", "1", "--timeout", "25", "--poll-interval", "0.03"]
    if not (root / "web/file_model_reply.py").is_file():
        # Zipapp release: python client.pyz reply --root ...
        responder_cmd = [sys.executable, str(root / "bin/client.pyz"), "reply", "--root", str(args.file_root),
                         "--limit", "1", "--timeout", "25", "--poll-interval", "0.03"]
    responder = subprocess.Popen(responder_cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
    request_id = f"file-smoke-{int(time.time() * 1000)}"
    report = {"label": args.label, "steps": []}
    try:
        body = {"model": "EL", "messages": [{"role": "user", "content": "真实文件模型冒烟"}], "request_id": request_id}
        status, completion = post(args.url, "/v1/chat/completions", body)
        assert status == 200 and completion["epoch"]["model_provider"] == "file"
        assert "FILE-MODEL-SIMULATOR" in completion["choices"][0]["message"]["content"]
        task_id = completion["epoch"]["task_id"]
        report["steps"].append({"step": "file_chat", "status": "PASS", "task_id": task_id})
        _, view = post(args.url, "/api/dispatch", {"request": {
            "schema_version": "1.0.0", "id": request_id + "-view", "command": "task.view",
            "payload": {"task_id": task_id, "state_root": str(args.state_root)},
        }})
        assert view["kind"] == "task.view" and view["payload"]["state"] == "succeeded"
        report["steps"].append({"step": "task_view", "status": "PASS", "state": view["payload"]["state"]})
        _, replay = post(args.url, "/v1/chat/completions", body)
        assert replay["epoch"]["task_id"] == task_id
        report["steps"].append({"step": "idempotent_replay", "status": "PASS", "same_task": True})
        output, _ = responder.communicate(timeout=10)
        assert responder.returncode == 0, output
        report["steps"].append({"step": "external_responder", "status": "PASS", "output": output.strip()[-500:]})
        report.update({"passed": len(report["steps"]), "failed": 0})
    except Exception as exc:
        report.update({"failed": 1, "error": type(exc).__name__ + ": " + str(exc)})
        try:
            responder.terminate()
        except OSError:
            pass
        output, _ = responder.communicate(timeout=5)
        report["responder_output"] = output[-1500:]
    if args.report:
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "steps"}, ensure_ascii=False), flush=True)
    return 0 if not report["failed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
