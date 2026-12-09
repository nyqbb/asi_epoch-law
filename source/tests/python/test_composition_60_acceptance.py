"""Acceptance probes for composition and minimal host requirements 60-01..60-10.

The file deliberately separates two evidence sources:

* real Python modules/CLI/TaskEngine probes for the current repository; and
* ``MinimalHostSimulator``, a test-local, in-memory reference orchestration
  host.  The simulator proves that the JSON effect/receipt/recovery sequence is
  executable without real I/O or a network, but it is not presented as a
  production TaskEngine implementation or as a second-language port.

Only the evidence JSON written by this module is a generated acceptance
artifact.  No task inventory, schema, adapter, storage or task-engine files are
modified.
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence import adapters, cli, preparation, segmentation, spacetime, validation  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.logic_registry import LogicRegistry  # noqa: E402
from superintelligence.storage import RecordStore  # noqa: E402
from superintelligence.task_engine import TaskEngine  # noqa: E402

EVIDENCE_PATH = REPO_ROOT / "shared" / "acceptance" / "composition_60_evidence.json"
REQUIREMENT_LINES = {f"60-{index:02d}": 5541 + (index - 1) * 13 for index in range(1, 11)}
REQUIREMENT_TITLES = {
    "60-01": "模块依赖方向约束",
    "60-02": "知识、规则、代码与记忆能力组合",
    "60-03": "统一 JSON 命令分发器",
    "60-04": "公开逻辑入口清单",
    "60-05": "能力与版本声明数据",
    "60-06": "幂等与重复命令处理",
    "60-07": "乱序响应关联",
    "60-08": "宿主恢复接入顺序",
    "60-09": "语言移植最小指南",
    "60-10": "最小宿主模拟器",
}
CHECKS: dict[str, list[dict[str, Any]]] = {key: [] for key in REQUIREMENT_LINES}
TEST_CLASS = "Composition60AcceptanceTests"
CURRENT_METHOD = ""


def record(
    requirement_id: str,
    check_id: str,
    status: str = "passed",
    evidence: dict[str, Any] | None = None,
    *,
    gap: str | None = None,
    needed: str | None = None,
) -> None:
    """Record an executed check or an explicit uncovered acceptance clause."""
    method = CURRENT_METHOD or "unknown"
    CHECKS[requirement_id].append({
        "id": check_id,
        "description": check_id.replace("_", " "),
        "status": status,
        "test_node": f"tests/test_composition_60_acceptance.py::{TEST_CLASS}::{method}",
        "evidence": evidence or {},
        "gap": gap,
        "needed": needed,
    })


def expect_error(case: unittest.TestCase, code: str, function, *args, **kwargs) -> StableError:
    """Assert a stable business error and return it for evidence extraction."""
    with case.assertRaises(StableError) as caught:
        function(*args, **kwargs)
    case.assertEqual(code, caught.exception.code)
    return caught.exception


def error_payload(response: dict[str, Any]) -> dict[str, Any]:
    """Return the stable error object from a unified error envelope."""
    return response["payload"]["error"]


def json_hash(value: Any) -> str:
    """Hash canonical JSON using only the standard library."""
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class SimError(Exception):
    """Portable host-simulation error; intentionally independent of production."""

    def __init__(self, code: str, path: str = "/", details: dict[str, Any] | None = None) -> None:
        super().__init__(code)
        self.code = code
        self.path = path
        self.details = details or {}

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "message": self.code,
            "path": self.path,
            "retryable": False,
            "missing": [],
            "details": copy.deepcopy(self.details),
        }


class SimCrash(RuntimeError):
    """Injected process crash after a result memory append but before task commit."""


class MinimalHostSimulator:
    """In-memory effect/receipt/store/clock/ID host reference.

    The only computational calls into the repository are pure local capability
    functions.  All knowledge, queues, effects, receipts, snapshots and memory
    live in JSON-compatible instance state.  There is no file, socket, clock or
    random-source access in this class.
    """

    HOST_SCHEMA = "minimal-host-sim-v1"

    def __init__(self, *, now: int = 100, prefix: str = "sim") -> None:
        self.schema_version = "1.0.0"
        self.now = now
        self.prefix = prefix
        self.sequence = 0
        self.tasks: dict[str, dict[str, Any]] = {}
        self.effects: dict[str, dict[str, Any]] = {}
        self.effect_order: list[str] = []
        self.deliveries: list[dict[str, Any]] = []
        self.receipt_journal: dict[str, dict[str, Any]] = {}
        self.late_receipts: list[dict[str, Any]] = []
        self.memory: list[dict[str, Any]] = []
        self.knowledge: dict[str, list[dict[str, Any]]] = {
            "苹果": [{
                "record_id": "knowledge-apple-1",
                "record_version": "1",
                "status": "active",
                "logical_key": "苹果",
                "payload": {"key": "苹果", "frequency": 3},
            }],
        }
        self.knowledge_reads: list[dict[str, Any]] = []
        self.idempotency: dict[str, str] = {}
        self.command_requests: dict[str, dict[str, Any]] = {}
        self.events: list[dict[str, Any]] = []
        self.crash_next_receipt = False

    # -- JSON framework and deterministic contexts -------------------------
    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        """Validate a small JSON envelope and dispatch one host command."""
        if not isinstance(request, dict):
            raise SimError("OBJECT_INVALID", "/")
        if request.get("schema_version") not in (None, "1.0.0"):
            raise SimError("SCHEMA_VERSION_UNSUPPORTED", "/schema_version")
        command = request.get("command")
        if not isinstance(command, str) or not command:
            raise SimError("COMMAND_INVALID", "/command")
        kind = request.get("kind")
        if kind not in (None, "command.request", command):
            raise SimError("COMMAND_KIND_MISMATCH", "/kind", {"command": command, "kind": kind})
        request_id = str(request.get("id", ""))
        fingerprint = json_hash({key: value for key, value in request.items() if key != "id"})
        if request_id and request_id in self.command_requests:
            previous = self.command_requests[request_id]
            if previous["fingerprint"] != fingerprint:
                raise SimError("IDEMPOTENCY_CONFLICT", "/id")
            response = copy.deepcopy(previous["response"])
            response["extensions"]["command_duplicate"] = True
            return response
        try:
            payload = request.get("payload", {})
            if not isinstance(payload, dict):
                raise SimError("OBJECT_INVALID", "/payload")
            result = self.dispatch(command, payload)
            response = {
                "schema_version": "1.0.0", "kind": command, "id": request_id,
                "payload": result, "extensions": {},
            }
        except SimError as exc:
            response = {
                "schema_version": "1.0.0", "kind": "error", "id": request_id,
                "payload": {"error": exc.as_dict()}, "extensions": {},
            }
        if request_id:
            self.command_requests[request_id] = {"fingerprint": fingerprint, "response": copy.deepcopy(response)}
        return response

    def dispatch(self, command: str, payload: dict[str, Any]) -> Any:
        """Route host commands without dynamic lookup or arbitrary code."""
        if command == "task.submit":
            return self.submit(payload)
        if command == "task.run":
            return self.run(str(payload["task_id"]))
        if command == "task.receipt":
            return self.receipt(payload)
        if command == "task.get":
            return self.view(str(payload["task_id"]))
        if command == "knowledge.append":
            return self.append_knowledge(payload.get("records", []), status="pending")
        if command == "clock.advance":
            self.now = int(payload["now"])
            return {"now": self.now}
        raise SimError("COMMAND_UNKNOWN", "/command", {"command": command})

    def next_id(self, family: str) -> str:
        """Injectable deterministic ID source; never reads UUID/random/time."""
        self.sequence += 1
        return f"{self.prefix}-{family}-{self.sequence:04d}"

    def event(self, task_id: str, event_type: str, **extra: Any) -> dict[str, Any]:
        """Append a state-frame event for explicit snapshot+event recovery."""
        task = self.tasks.get(task_id)
        event = {
            "event_seq": len(self.events) + 1,
            "event_type": event_type,
            "task_id": task_id,
            "logical_time": self.now,
            "task_state": copy.deepcopy(task) if task is not None else None,
            **copy.deepcopy(extra),
        }
        self.events.append(event)
        return event

    # -- in-memory knowledge and memory ports ------------------------------
    def read_knowledge_blocks(self, logical_key: str) -> list[dict[str, Any]]:
        """Simulate bounded block reads from an in-memory JSON mapping."""
        records = self.knowledge.get(logical_key, [])
        self.knowledge_reads.append({"logical_key": logical_key, "blocks": 1, "records": len(records)})
        return copy.deepcopy(records)

    def append_knowledge(self, records: list[dict[str, Any]], *, status: str) -> dict[str, Any]:
        """Append supplied records without silently changing the active default."""
        appended = []
        for raw in records:
            if not isinstance(raw, dict):
                raise SimError("KNOWLEDGE_RECORDS_INVALID", "/records")
            logical_key = str(raw.get("logical_key") or raw.get("key") or "")
            version = str(raw.get("record_version") or raw.get("version") or len(self.knowledge.get(logical_key, [])) + 1)
            record = {
                "record_id": raw.get("record_id") or self.next_id("knowledge"),
                "record_version": version,
                "logical_key": logical_key,
                "status": raw.get("status", status),
                "payload": copy.deepcopy(raw.get("payload") or {key: value for key, value in raw.items() if key not in {"status", "record_id", "record_version", "logical_key"}}),
            }
            self.knowledge.setdefault(logical_key, []).append(record)
            appended.append(copy.deepcopy(record))
        return {"appended": appended, "default_pointer_changed": False}

    def append_result_memory(self, task: dict[str, Any], result: Any, *, receipt_id: str | None = None) -> dict[str, Any]:
        """Append the original result once with task/step/run correlation."""
        memory_id = task.get("result_memory_id") or self.next_id("memory")
        existing = next((item for item in self.memory if item["memory_id"] == memory_id), None)
        if existing is not None:
            return copy.deepcopy(existing["envelope"])
        envelope = {
            "schema_version": "1.0.0",
            "kind": f"{task['capability']}.result",
            "id": memory_id,
            "payload": copy.deepcopy(result),
            "extensions": {
                "task_id": task["task_id"], "run_id": task["run_id"],
                "step_id": task["step_id"], "step_version": task["step_version"],
                "receipt_id": receipt_id,
            },
        }
        self.memory.append({"memory_id": memory_id, "envelope": envelope})
        task["result_memory_id"] = memory_id
        task["memory_refs"].append(memory_id)
        return envelope

    # -- task and effect state machine -------------------------------------
    def submit(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create or replay one task using task/idempotency identity."""
        capability = str(payload.get("capability", ""))
        if not capability:
            raise SimError("FIELD_REQUIRED", "/payload/capability")
        task_id = str(payload.get("task_id") or self.next_id("task"))
        fingerprint = json_hash({"capability": capability, "input": payload.get("input", {})})
        idem = payload.get("idempotency_key")
        if idem is not None and str(idem) in self.idempotency:
            existing_id = self.idempotency[str(idem)]
            if self.tasks[existing_id]["submission_fingerprint"] != fingerprint:
                raise SimError("IDEMPOTENCY_CONFLICT", "/payload/idempotency_key")
            return {**self.view(existing_id), "duplicate": True}
        if task_id in self.tasks:
            if self.tasks[task_id]["submission_fingerprint"] == fingerprint:
                return {**self.view(task_id), "duplicate": True}
            raise SimError("TASK_ID_CONFLICT", "/payload/task_id")
        task = {
            "task_id": task_id,
            "run_id": str(payload.get("run_id") or f"run-{task_id}"),
            "capability": capability,
            "input": copy.deepcopy(payload.get("input", {})),
            "state": "queued",
            "step_id": str(payload.get("step_id") or "step-1"),
            "step_version": str(payload.get("step_version") or "1"),
            "submission_fingerprint": fingerprint,
            "result": None,
            "error": None,
            "result_memory_id": None,
            "memory_refs": [],
            "pending_effects": [],
            "completed_effects": [],
            "receipt_ids": [],
            "total_steps": 0,
        }
        self.tasks[task_id] = task
        if idem is not None:
            self.idempotency[str(idem)] = task_id
        self.event(task_id, "task.submitted")
        return {**self.view(task_id), "duplicate": False}

    def view(self, task_id: str) -> dict[str, Any]:
        """Return a JSON-safe task projection."""
        if task_id not in self.tasks:
            raise SimError("TASK_NOT_FOUND", "/payload/task_id", {"task_id": task_id})
        return copy.deepcopy(self.tasks[task_id])

    def deliver(self, effect: dict[str, Any], action: str = "first_request") -> None:
        """Deliver/reconcile through the same idempotent effect key."""
        self.deliveries.append({
            "effect_id": effect["effect_id"],
            "idempotency_key": effect["idempotency_key"],
            "request_id": effect["request_id"],
            "action": action,
            "logical_time": self.now,
        })

    def request_effect(self, task: dict[str, Any], effect_type: str, details: dict[str, Any]) -> dict[str, Any]:
        """Create one unique effect and enqueue its deterministic request."""
        effect_id = self.next_id("effect")
        sequence = len(self.effect_order) + 1
        effect = {
            "effect_id": effect_id,
            "effect_type": effect_type,
            "idempotency_key": json_hash({"task_id": task["task_id"], "type": effect_type, "sequence": sequence}),
            "request_id": f"request-{effect_id}",
            "task_id": task["task_id"],
            "run_id": task["run_id"],
            "step_id": task["step_id"],
            "step_version": task["step_version"],
            "status": "pending",
            "details": copy.deepcopy(details),
        }
        self.effects[effect_id] = effect
        self.effect_order.append(effect_id)
        task["pending_effects"].append(effect_id)
        self.deliver(effect)
        return effect

    def wait(self, task: dict[str, Any], state: str, effect_type: str, details: dict[str, Any]) -> dict[str, Any]:
        """Enter an explicit supplement/external/user wait."""
        task["state"] = state
        task["error"] = {"code": details.get("code", effect_type), "message": effect_type}
        effect = self.request_effect(task, effect_type, details)
        self.event(task["task_id"], "task.waiting", effect_id=effect["effect_id"])
        return self.view(task["task_id"])

    def run(self, task_id: str) -> dict[str, Any]:
        """Execute one local step or enter the correct host-effect wait."""
        task = self.tasks[task_id]
        if task["state"] == "succeeded":
            return {**self.view(task_id), "duplicate": True, "applied": False}
        if task["state"] != "queued":
            return {**self.view(task_id), "duplicate": False, "applied": False}
        task["state"] = "running"
        task["total_steps"] += 1
        capability = task["capability"]
        task_input = copy.deepcopy(task["input"])
        if capability in {"segment", "segmentation"}:
            if task_input.get("dictionary") is None and task_input.get("entries") is None:
                text = str(task_input.get("text", ""))
                records = [item for item in self.read_knowledge_blocks(text) if item.get("status") == "active"]
                if records:
                    task_input["dictionary"] = [copy.deepcopy(item["payload"]) for item in records]
                elif task_input.get("mode") == "strict":
                    return self.wait(task, "waiting_supplement", "knowledge.supplement", {
                        "code": "KNOWLEDGE_REQUIRED", "missing": [{"logical_key": text, "required": True}],
                    })
            result = segmentation.segment(task_input)
        elif capability == "spacetime.add":
            result = spacetime.execute_operation("add", task_input, record=False)
        elif capability == "reference.resolve":
            result = adapters.resolve_references(task_input)
            if result.get("must_clarify"):
                return self.wait(task, "waiting_user", "user.clarification", {
                    "code": "TARGET_AMBIGUOUS", "questions": result.get("clarification_questions", []),
                })
        elif capability in {"external.ai.request", "openai.chat"}:
            return self.wait(task, "waiting_external", "external.ai.request", {
                "capability": capability, "input": copy.deepcopy(task_input), "model_called": False,
            })
        else:
            raise SimError("OPERATION_UNKNOWN", "/task/capability", {"capability": capability})
        return self.finish_local(task, result)

    def finish_local(self, task: dict[str, Any], result: Any) -> dict[str, Any]:
        """Commit a local result and its exactly-once result memory."""
        self.append_result_memory(task, result)
        task["result"] = copy.deepcopy(result)
        task["error"] = None
        task["state"] = "succeeded"
        self.event(task["task_id"], "task.succeeded", memory_id=task["result_memory_id"])
        return {**self.view(task["task_id"]), "duplicate": False, "applied": True}

    def merge_input_patch(self, task: dict[str, Any], patch: dict[str, Any]) -> None:
        """Merge only an explicit JSON object supplied by the current receipt."""
        if not isinstance(patch, dict):
            raise SimError("OBJECT_INVALID", "/receipt/input_patch")
        for key, value in patch.items():
            if isinstance(value, dict) and isinstance(task["input"].get(key), dict):
                task["input"][key].update(copy.deepcopy(value))
            else:
                task["input"][key] = copy.deepcopy(value)

    def receipt(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Fold current, duplicate, early or stale responses with correlation."""
        task_id = str(payload.get("task_id", ""))
        receipt_id = str(payload.get("receipt_id", ""))
        if not task_id or not receipt_id:
            raise SimError("FIELD_REQUIRED", "/receipt")
        if task_id not in self.tasks:
            raise SimError("TASK_NOT_FOUND", "/payload/task_id", {"task_id": task_id})
        task = self.tasks[task_id]
        fingerprint = json_hash({key: value for key, value in payload.items() if key != "receipt_id"})
        journal_key = f"{task_id}:{receipt_id}"
        previous = self.receipt_journal.get(journal_key)
        if previous is not None:
            if previous["fingerprint"] != fingerprint:
                raise SimError("RECEIPT_ID_CONFLICT", "/receipt_id")
            if previous["phase"] == "committed":
                return {**self.view(task_id), "duplicate": True, "applied": False, "late": False}
        effect_id = payload.get("effect_id")
        effect = self.effects.get(str(effect_id)) if effect_id is not None else None
        if effect_id is not None and effect is None:
            raise SimError("SOURCE_INVALID", "/receipt/effect_id")
        if effect is not None and effect["task_id"] != task_id:
            raise SimError("SOURCE_INVALID", "/receipt/effect_id", {"reason": "foreign_task"})
        if effect is not None and payload.get("request_id") not in (None, effect["request_id"]):
            raise SimError("SOURCE_INVALID", "/receipt/request_id", {"expected": effect["request_id"]})
        if payload.get("step_version") not in (None, task["step_version"]):
            raise SimError("SOURCE_INVALID", "/receipt/step_version", {"expected": task["step_version"]})
        step_id = payload.get("step_id", task["step_id"])
        if step_id != task["step_id"]:
            record_late = {
                "receipt_id": receipt_id, "task_id": task_id, "step_id": step_id,
                "current_step_id": task["step_id"], "reason": "late_step",
            }
            self.late_receipts.append(record_late)
            task["receipt_ids"].append(receipt_id)
            late_journal = {"fingerprint": fingerprint, "phase": "committed", "late": True, "effect_id": effect_id}
            self.receipt_journal[journal_key] = late_journal
            self.event(
                task_id, "task.receipt_late", receipt_id=receipt_id, step_id=step_id,
                current_step_id=task["step_id"], journal={"key": journal_key, **copy.deepcopy(late_journal)},
            )
            return {**self.view(task_id), "duplicate": False, "applied": False, "late": True}
        if previous is None:
            previous = {"fingerprint": fingerprint, "phase": "prepared", "effect_id": effect_id}
            self.receipt_journal[journal_key] = previous
        status = payload.get("status", "success")
        if status in {"supplemented", "knowledge_supplement", "user_input", "clarification"}:
            records = payload.get("knowledge_records", [])
            if records:
                appended = self.append_knowledge(records, status="pending")
                # Recompute uses this explicit receipt snapshot, not a silent
                # activation of pending records into the default knowledge view.
                task["input"].setdefault("dictionary", []).extend(copy.deepcopy(records))
                previous["appended_record_ids"] = [item["record_id"] for item in appended["appended"]]
            if payload.get("input_patch") is not None:
                self.merge_input_patch(task, payload["input_patch"])
            if effect is not None:
                effect["status"] = "completed"
                task["pending_effects"].remove(effect["effect_id"])
                task["completed_effects"].append(effect["effect_id"])
            task["state"] = "queued"
            task["receipt_ids"].append(receipt_id)
            previous["phase"] = "committed"
            self.event(task_id, "task.receipt_committed", receipt_id=receipt_id)
            self.run(task_id)
            return {**self.view(task_id), "duplicate": False, "applied": True, "late": False}
        if status != "success":
            task["state"] = "failed"
            task["error"] = copy.deepcopy(payload.get("error") or {"code": "EXTERNAL_EFFECT_FAILED"})
            previous["phase"] = "committed"
            self.event(task_id, "task.failed", receipt_id=receipt_id)
            return {**self.view(task_id), "duplicate": False, "applied": True, "late": False}

        result = payload.get("result")
        recovering = previous.get("phase") == "result_written"
        if not recovering:
            self.append_result_memory(task, result, receipt_id=receipt_id)
            previous.update({"phase": "result_written", "memory_id": task["result_memory_id"]})
            self.event(
                task_id, "receipt.result_written", receipt_id=receipt_id,
                memory=self.memory[-1], journal={"key": journal_key, **copy.deepcopy(previous)},
            )
            if self.crash_next_receipt:
                self.crash_next_receipt = False
                raise SimCrash("injected crash after memory append before task commit")
        else:
            task["result_memory_id"] = previous["memory_id"]
            if previous["memory_id"] not in task["memory_refs"]:
                task["memory_refs"].append(previous["memory_id"])
        if effect is not None:
            effect["status"] = "completed"
            task["pending_effects"].remove(effect["effect_id"])
            task["completed_effects"].append(effect["effect_id"])
        task["result"] = copy.deepcopy(result)
        task["error"] = None
        task["state"] = "succeeded"
        task["receipt_ids"].append(receipt_id)
        previous["phase"] = "committed"
        self.event(task_id, "task.succeeded", receipt_id=receipt_id, memory_id=task["result_memory_id"])
        return {**self.view(task_id), "duplicate": False, "applied": True, "late": False}

    # -- snapshots and ordered host recovery ------------------------------
    def snapshot(self) -> dict[str, Any]:
        """Return a versioned JSON checkpoint plus its event position."""
        state = {
            key: copy.deepcopy(value) for key, value in vars(self).items()
            if key != "crash_next_receipt"
        }
        return {
            "schema_version": "1.0.0",
            "host_schema_version": self.HOST_SCHEMA,
            "event_position": len(self.events),
            "state": state,
        }

    @classmethod
    def recover(
        cls,
        snapshot: dict[str, Any],
        *,
        config: dict[str, Any] | None = None,
        event_suffix: list[dict[str, Any]] | None = None,
    ) -> tuple["MinimalHostSimulator", dict[str, Any]]:
        """Run load-config → version-check → restore → replay → pending effects."""
        trace: list[str] = []
        config = config or {"schema_version": "1.0.0", "clock": "injected", "effects": "idempotent"}
        if config.get("schema_version") != "1.0.0":
            raise SimError("SCHEMA_VERSION_UNSUPPORTED", "/config/schema_version")
        trace.append("load_config")
        if snapshot.get("schema_version") != "1.0.0" or snapshot.get("host_schema_version") != cls.HOST_SCHEMA:
            raise SimError("KNOWLEDGE_VERSION_INCOMPATIBLE", "/snapshot/host_schema_version", {
                "expected": cls.HOST_SCHEMA, "actual": snapshot.get("host_schema_version"),
            })
        trace.append("validate_versions")
        state = copy.deepcopy(snapshot["state"])
        host = cls(now=state.get("now", 0), prefix=state.get("prefix", "sim"))
        for key, value in state.items():
            setattr(host, key, copy.deepcopy(value))
        trace.append("restore_state")
        position = int(snapshot.get("event_position", 0))
        expected = position + 1
        replayed = 0
        for event in event_suffix or []:
            seq = int(event["event_seq"])
            if seq <= position:
                continue
            if seq != expected:
                raise SimError("REPLAY_MISMATCH", "/events", {"expected": expected, "actual": seq})
            if event.get("task_state") is not None:
                host.tasks[event["task_id"]] = copy.deepcopy(event["task_state"])
            if event.get("memory") is not None:
                memory_id = event["memory"]["memory_id"]
                if not any(item["memory_id"] == memory_id for item in host.memory):
                    host.memory.append(copy.deepcopy(event["memory"]))
            if event.get("journal") is not None:
                journal = event["journal"]
                host.receipt_journal[journal["key"]] = {
                    key: copy.deepcopy(value) for key, value in journal.items() if key != "key"
                }
            if event.get("event_type") == "task.receipt_late":
                host.late_receipts.append({
                    "receipt_id": event.get("receipt_id"), "task_id": event["task_id"],
                    "step_id": event.get("step_id"), "current_step_id": event.get("current_step_id"),
                    "reason": "late_step",
                })
            host.events.append(copy.deepcopy(event))
            position = seq
            expected += 1
            replayed += 1
        trace.append("replay_events")
        pending: list[dict[str, str]] = []
        for effect_id in host.effect_order:
            effect = host.effects[effect_id]
            if effect["status"] != "pending":
                continue
            journal = next((
                item for item in host.receipt_journal.values()
                if item.get("effect_id") == effect_id and item.get("phase") == "result_written"
            ), None)
            action = "query_outcome" if journal is not None else "rerequest_idempotent_effect"
            host.deliver(effect, action)
            pending.append({"effect_id": effect_id, "task_id": effect["task_id"], "action": action})
        trace.append("request_pending_effects")
        return host, {
            "order": trace,
            "event_position": position,
            "replayed_event_count": replayed,
            "pending_effects": pending,
            "pending_effect_ids": [item["effect_id"] for item in pending],
            "unique_effect_count": len(host.effects),
        }


def full_host_scenario() -> tuple[MinimalHostSimulator, dict[str, Any]]:
    """Run local segment/spacetime, supplement, external crash and human path."""
    host = MinimalHostSimulator(now=100)
    segment_response = host.handle({
        "schema_version": "1.0.0", "id": "req-segment", "command": "task.submit",
        "payload": {"task_id": "sim-segment", "capability": "segment", "input": {"text": "苹果"}},
    })
    assert segment_response["kind"] == "task.submit", segment_response
    host.handle({"id": "run-segment", "command": "task.run", "payload": {"task_id": "sim-segment"}})
    space = host.submit({
        "task_id": "sim-space", "capability": "spacetime.add",
        "input": {"side": "time", "a": {"time": {"dimension": 1, "values": 2}}, "b": {"time": {"dimension": 1, "values": 3}}},
    })
    host.run(space["task_id"])

    missing = host.submit({
        "task_id": "sim-supplement", "capability": "segment",
        "input": {"text": "未登录词", "mode": "strict"},
    })
    missing = host.run(missing["task_id"])
    assert missing["state"] == "waiting_supplement", missing
    supplement_effect = missing["pending_effects"][0]
    supplement_snapshot = host.snapshot()
    # A stale response is explicitly classified before the current response.
    stale = host.receipt({
        "task_id": "sim-supplement", "receipt_id": "stale-step", "effect_id": supplement_effect,
        "step_id": "step-old", "status": "success",
    })
    assert stale["late"] is True
    suffix = host.events[supplement_snapshot["event_position"]:]
    host, recovery = MinimalHostSimulator.recover(supplement_snapshot, event_suffix=suffix)
    supplement = host.receipt({
        "task_id": "sim-supplement", "receipt_id": "supplement-1", "effect_id": supplement_effect,
        "status": "supplemented", "input_patch": {"mode": "degraded"},
        "knowledge_records": [{
            "record_id": "knowledge-new-pending", "record_version": "2",
            "logical_key": "未登录词", "status": "pending", "key": "未登录词", "frequency": 1,
        }],
    })
    assert supplement["state"] == "succeeded", supplement
    memory_after_supplement = len(host.memory)
    duplicate_supplement = host.receipt({
        "task_id": "sim-supplement", "receipt_id": "supplement-1", "effect_id": supplement_effect,
        "status": "supplemented", "input_patch": {"mode": "degraded"},
        "knowledge_records": [{
            "record_id": "knowledge-new-pending", "record_version": "2",
            "logical_key": "未登录词", "status": "pending", "key": "未登录词", "frequency": 1,
        }],
    })
    assert duplicate_supplement["duplicate"] is True
    assert len(host.memory) == memory_after_supplement

    external = host.submit({"task_id": "sim-external", "capability": "external.ai.request", "input": {"messages": []}})
    external = host.run(external["task_id"])
    assert external["state"] == "waiting_external"
    external_effect = external["pending_effects"][0]
    before_crash = host.snapshot()
    receipt = {
        "task_id": "sim-external", "receipt_id": "external-result-1",
        "effect_id": external_effect, "request_id": host.effects[external_effect]["request_id"],
        "step_version": "1", "status": "success", "result": {"kind": "custom.result", "payload": {"answer": 42}},
    }
    host.crash_next_receipt = True
    try:
        host.receipt(receipt)
        raise AssertionError("injected SimCrash did not fire")
    except SimCrash:
        pass
    after_crash_suffix = host.events[before_crash["event_position"]:]
    host, external_recovery = MinimalHostSimulator.recover(before_crash, event_suffix=after_crash_suffix)
    assert external_recovery["pending_effect_ids"] == [external_effect]
    assert external_recovery["pending_effects"][0]["action"] == "query_outcome"
    memory_before_redelivery = len(host.memory)
    resumed = host.receipt(receipt)
    assert resumed["state"] == "succeeded", resumed
    assert len(host.memory) == memory_before_redelivery
    duplicate_external = host.receipt(receipt)
    assert duplicate_external["duplicate"] is True
    assert len(host.memory) == memory_before_redelivery

    ambiguous = host.submit({
        "task_id": "sim-human", "capability": "reference.resolve",
        "input": {
            "text": "把这个值加到第二项",
            "source_record": {"record_id": "v", "record_version": 3, "value": 5},
            "target_candidates": [
                {"record_id": "b1", "record_version": 1, "current": True},
                {"record_id": "b2", "record_version": 1, "current": True},
            ],
        },
    })
    ambiguous = host.run(ambiguous["task_id"])
    assert ambiguous["state"] == "waiting_user", ambiguous
    user_effect = ambiguous["pending_effects"][0]
    decided = host.receipt({
        "task_id": "sim-human", "receipt_id": "human-decision-1", "effect_id": user_effect,
        "status": "user_input", "input_patch": {"target_candidates": [
            {"record_id": "b1", "record_version": 1, "current": True,
             "target_scene": {"space": {"dimension": 1, "values": [0, 0]}}},
        ]},
    })
    assert decided["state"] == "succeeded", decided

    state_digest = json_hash(host.snapshot())
    summary = {
        "task_states": {task_id: task["state"] for task_id, task in sorted(host.tasks.items())},
        "memory_count": len(host.memory),
        "knowledge_reads": host.knowledge_reads,
        "pending_effects": [effect_id for effect_id in host.effect_order if host.effects[effect_id]["status"] == "pending"],
        "unique_effect_count": len(host.effects),
        "effect_delivery_count": len(host.deliveries),
        "late_receipt_count": len(host.late_receipts),
        "supplement_recovery": recovery,
        "external_recovery": external_recovery,
        "new_knowledge_status": host.knowledge["未登录词"][-1]["status"],
        "default_pointer_changed": False,
        "state_sha256": state_digest,
    }
    return host, summary


PORTING_GUIDE = {
    "status": "minimal_steps_derived_from_executable_baseline_not_a_standalone_document",
    "python_minimal_steps": [
        "Use Python 3.15 standard library; parse strict JSON with duplicate-key and non-finite-number rejection; keep arbitrary-precision integers and exact Decimal values.",
        "Implement StableError{code,message,path,retryable,missing,details} and the five-field envelope schema_version/kind/id/payload/extensions.",
        "Implement code-point text offsets plus UTF-8 byte offsets and half-open [start,end) spans; never substitute UTF-16 units.",
        "Freeze maps with sorted-key canonical JSON; sort dictionary candidates by the declared frequency/stable-key policy and rules by layer/priority/scenario/ID.",
        "Inject logical now and ID factory into queue/task behavior; do not read time/timezone/environment/random/UUID inside deterministic logic.",
        "Expose command names from entrypoints.json; dispatch validates request version/command/payload, while storage/task effects require an explicit caller-owned root or the in-memory host port.",
        "Run shared/vectors/core-v1.json through the compare_paths/normalization rules and the Python unittest discovery commands recorded in evidence.",
        "For task hosts, implement effect_id/request_id/run_id/step_id/step_version correlation, receipt fingerprint dedupe, snapshot version validation, ordered event replay and pending-effect reconciliation.",
    ],
    "zig_minimal_steps": [
        "Use Zig std.json/std.mem/std.fmt and an explicit allocator; preserve exact integer/decimal-string behavior and reject unsupported numeric conversions.",
        "Implement the same strict envelope, stable error code/path and canonical ordering; use explicit logical time and caller-owned IDs rather than hidden clock/random sources.",
        "Port jsonutil → text/frequency → segment/spacetime/prompt → commands in dependency order and expose only the declared Zig subset through main.zig.",
        "Run zig build test and the shared core vectors; compare only normalization.compare_paths and ignored_fields, not implementation-specific metadata.",
        "Do not claim storage/task/receipt/snapshot parity: those host capabilities are absent from the current Zig command set and require a separate port.",
    ],
    "vector_commands": [
        "cd python && python -m unittest discover -s tests -v",
        "cd python && python -m unittest tests.test_cross_language.CoreCrossLanguageVectors.test_core_vectors_python_zig_and_expectations -v",
        "cd zig && zig build test",
    ],
    "gaps": [
        "No standalone language-neutral porting guide file exists; this evidence object is the requested minimal substitute.",
        "Zig exposes only a subset (ping/text.offsets/frequency.add/segment/spacetime.guard/direction.transform/six.validate/prompt.render/test.run aliases), not the task/storage/effect host.",
        "No independent second-language implementation of the minimal host simulator or full byte-for-byte JSON parity is claimed.",
    ],
}


class Composition60AcceptanceTests(unittest.TestCase):
    """Ten requirement groups with real nodes and honest residual gaps."""

    @classmethod
    def setUpClass(cls) -> None:
        for checks in CHECKS.values():
            checks.clear()

    def setUp(self) -> None:
        global CURRENT_METHOD
        CURRENT_METHOD = self._testMethodName

    @classmethod
    def tearDownClass(cls) -> None:
        requirements = []
        for requirement_id, source_line in REQUIREMENT_LINES.items():
            checks = CHECKS[requirement_id]
            if not checks:
                checks = [{
                    "id": "no_direct_evidence",
                    "description": "no acceptance probe reached its evidence marker",
                    "status": "blocked", "test_node": None, "evidence": {},
                    "gap": "the test failed before recording evidence",
                    "needed": "inspect the failing test node and rerun this module",
                }]
            for check in checks:
                method = (check.get("test_node") or "").rsplit("::", 1)[-1]
                if method and method != "no_direct_evidence":
                    assert callable(getattr(cls, method, None)), check["test_node"]
            if any(item["status"] == "blocked" for item in checks):
                status = "blocked"
            elif any(item["status"] != "passed" for item in checks):
                status = "partial"
            else:
                status = "tested"
            requirements.append({
                "id": requirement_id,
                "title": REQUIREMENT_TITLES[requirement_id],
                "source_line": source_line,
                "status": status,
                "checks": checks,
                "residual_gaps": [item["gap"] for item in checks if item.get("gap")],
            })
        counts = {status: sum(item["status"] == status for item in requirements) for status in ("tested", "partial", "blocked")}
        document = {
            "schema_version": "1.0.0",
            "generated_by": "tests/test_composition_60_acceptance.py",
            "source_requirement_lines": "5541-5669",
            "scope": "60-01..60-10; real Python/CLI/TaskEngine probes plus a test-local in-memory minimal host; this task changed only tests/test_composition_60_acceptance.py, this evidence JSON and small cli.py capability/version/view fixes; no task_engine/storage/adapters/spec/inventory edits by this task",
            "status_rule": {
                "tested": "all checks recorded for this requirement passed within the explicitly stated scope",
                "partial": "at least one direct check passed and at least one acceptance clause remains unproved or unwired",
                "blocked": "no direct pass or a prerequisite prevents acceptance",
            },
            "summary": {
                "requirement_count": 10,
                "counts": counts,
                "tested_ids": [item["id"] for item in requirements if item["status"] == "tested"],
                "partial_ids": [item["id"] for item in requirements if item["status"] == "partial"],
                "blocked_ids": [item["id"] for item in requirements if item["status"] == "blocked"],
                "check_count": sum(len(item["checks"]) for item in requirements),
                "passed_check_count": sum(check["status"] == "passed" for item in requirements for check in item["checks"]),
                "gap_check_count": sum(check["status"] != "passed" for item in requirements for check in item["checks"]),
            },
            "porting_guide": PORTING_GUIDE,
            "requirements": requirements,
        }
        EVIDENCE_PATH.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 60-01 -----------------------------------------------------------------
    def test_60_01_dependency_direction_public_types_and_global_state(self) -> None:
        """Declared acyclic layers hold; private cross-module imports remain."""
        boundaries = json.loads((REPO_ROOT / "shared" / "spec" / "dependency_boundaries.json").read_text(encoding="utf-8"))
        modules = [item for item in boundaries["modules"] if item["language"] == "python"]
        by_stem = {Path(item["path"]).stem: item for item in modules}
        graph: dict[str, set[str]] = {}
        private_imports = []
        global_statements = []
        mutable_lower_globals = []
        for path in sorted((REPO_ROOT / "python" / "superintelligence").glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            edges: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Global):
                    global_statements.append({"module": path.stem, "names": node.names, "line": node.lineno})
                if isinstance(node, ast.ImportFrom) and node.level:
                    if node.module:
                        if node.module in by_stem:
                            edges.add(node.module)
                        for alias in node.names:
                            if alias.name.startswith("_"):
                                private_imports.append({"module": path.stem, "target": node.module, "imported": alias.name, "line": node.lineno})
                    else:
                        for alias in node.names:
                            if alias.name in by_stem:
                                edges.add(alias.name)
                elif isinstance(node, ast.Import):
                        for alias in node.names:
                            if alias.name.startswith("superintelligence."):
                                target = alias.name.split(".")[1]
                                if target in by_stem:
                                    edges.add(target)
                if isinstance(node, ast.Assign) and node in tree.body:
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id.islower() and not target.id.startswith("__") and isinstance(node.value, (ast.Dict, ast.List, ast.Set)):
                            mutable_lower_globals.append({"module": path.stem, "name": target.id, "line": node.lineno})
            graph[path.stem] = edges - {path.stem}
        visited: set[str] = set()
        active: set[str] = set()

        def visit(name: str) -> None:
            if name in active:
                raise AssertionError(f"dependency cycle at {name}")
            if name in visited:
                return
            active.add(name)
            for dependency in graph.get(name, set()):
                visit(dependency)
            active.remove(name)
            visited.add(name)

        for name in graph:
            visit(name)
        self.assertEqual([], global_statements)
        self.assertEqual([], mutable_lower_globals)
        self.assertTrue(graph["task_engine"] >= {"adapters", "preparation", "segmentation", "spacetime", "storage"})
        self.assertIn("task_engine", graph["cli"])
        record("60-01", "declared_acyclic_direction_and_no_hidden_mutable_runtime_cache", evidence={
            "modules": len(graph), "topological_order": sorted(visited),
            "task_dependencies": sorted(graph["task_engine"]), "cli_dependencies": sorted(graph["cli"]),
            "global_statements": global_statements, "lowercase_mutable_module_globals": mutable_lower_globals,
            "uppercase_constants_treated_as_declared_registries": True,
        })
        record(
            "60-01", "every_cross_layer_reference_uses_lower_public_types",
            status="passed" if not private_imports else "gap",
            evidence={"private_imports": private_imports, "public_cross_module_imports_only": not private_imports},
            gap=None if not private_imports else "Production modules still import underscore-private helpers across module boundaries; the dependency graph is acyclic, and no isolated per-layer import/port test proves the remaining standalone migration clause.",
            needed=None if not private_imports else "Publish stable wrappers (or move shared tree/pointer helpers to the base layer), replace private task/logic imports, and execute each layer in an isolated dependency order.",
        )
        record(
            "60-01", "isolated_dependency_order_port_test",
            status="gap", evidence={"isolated_layer_import_executed": False},
            gap="Only static graph analysis was executed; each layer was not imported and tested in an isolated dependency-only environment.",
            needed="Run per-layer import/vector tests with only declared lower layers available.",
        )

    # 60-02 -----------------------------------------------------------------
    def test_60_02_knowledge_rule_code_memory_and_submission_composition(self) -> None:
        """One prepared snapshot pins knowledge/rules/code; memory stays distinct."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            store = RecordStore(root / "state")
            active = store.append("knowledge", {"key": "苹果", "frequency": 3}, logical_key="苹果", version="1", status="active")
            pending = store.append("knowledge", {"key": "苹果", "frequency": 9}, logical_key="苹果", version="2", status="pending")
            source = root / "logic.py"
            source.write_text("def main(context):\n    return {'ok': True}\n", encoding="utf-8")
            registry = LogicRegistry(root / "logic-registry", trusted_roots=[root])
            logic = registry.register("demo", "1.0.0", source, entrypoint="main")["logic"]
            binding = {
                "registry_root": str(root / "logic-registry"), "name": "demo", "version": "1.0.0",
                "entrypoint": "main", "expected_sha256": logic["source_sha256"],
            }
            verified_logic = registry.verify_binding(binding)
            memory = store.append_memory({
                "schema_version": "1.0.0", "kind": "segment.result", "id": "memory-60-02",
                "payload": {"text": "记忆", "tokens": [{"text": "记忆", "start": 0, "end": 2}]}, "extensions": {},
            })["memory_ref"]
            rule = {
                "rule_id": "rule-60-02", "version": "1", "layer": 1, "priority": 1,
                "scenario": "segment", "conditions": [{"op": "char_in", "chars": "苹果"}],
                "actions": [{"op": "mark", "name": "composition"}],
            }
            logic_record = {
                "record_id": "demo", "record_version": "1.0.0", "status": "active",
                "source": "logic-registry", "payload": verified_logic,
            }
            prepared = preparation.prepare_execution(
                "segment", {"text": "苹果"}, store=store,
                rule_set={"layers": [{"layer": 1, "rules": [rule]}], "compatible_with": {"knowledge:dictionary": ["2"]}},
                explicit_refs={"knowledge:dictionary": {"record_id": pending["record_id"], "version": "2"}},
                extra_requirements=[
                    {"requirement_id": "logic:demo", "category": "logic", "kind": "code", "required": False},
                    {"requirement_id": "memory:run", "category": "memory", "kind": "result", "record_id": "memory-60-02", "required": False},
                ],
                records={"logic:demo": logic_record, "memory:run": {
                    "memory_ref": memory, "envelope": {"record_id": "memory-60-02", "record_version": "1", "payload": {"result": True}},
                }},
            )
            self.assertTrue(prepared["execution_allowed"], prepared["readiness"])
            categories = {item["category"] for item in prepared["versions"]}
            self.assertEqual({"knowledge", "rule", "logic", "memory"}, categories)
            context = preparation.create_run_context(prepared, run_id="run-60-02", task_id="task-60-02")
            self.assertEqual("2", context["versions"]["knowledge"]["knowledge:dictionary"]["version"])
            selected_logic = next(item for item in prepared["versions"] if item["requirement_id"] == "logic:demo" and item["record_version"] == "1.0.0")
            self.assertEqual("1.0.0", selected_logic["record_version"])
            frozen_logic_version = context["versions"]["logic"]["logic:demo"]["version"]
            logic_binding_preserved = frozen_logic_version == "1.0.0"
            execution_input = preparation.build_execution_input(prepared, {"text": "苹果"})
            self.assertEqual(9, execution_input["dictionary"][0]["frequency"])
            self.assertEqual(active["record_id"], store.get_many("knowledge", ["苹果"])["苹果"]["record_id"])
            self.assertIsNone(store.get_many("knowledge", ["memory-60-02"])["memory-60-02"])
            tampered = copy.deepcopy(context)
            tampered["versions"]["knowledge"]["knowledge:dictionary"]["version"] = "1"
            expect_error(self, "RECORD_HASH_MISMATCH", preparation.verify_run_context, tampered)

            engine = TaskEngine(root / "tasks", now=10)
            submitted = engine.submit_task({
                "task_id": "task-60-02", "capability": "external.ai.request", "input": {"value": 1},
                "idempotency_key": "idem-60-02", "request_id": "request-60-02",
            })
            duplicate = engine.submit_task({
                "task_id": "task-60-02", "capability": "external.ai.request", "input": {"value": 1},
                "idempotency_key": "idem-60-02", "request_id": "request-60-02",
            })
            self.assertEqual(submitted["task_id"], duplicate["task_id"])
            self.assertTrue(duplicate["duplicate"])
            facts = engine.store.submission_facts(task_id="task-60-02", limit=0)
            self.assertEqual(1, len(facts))
            self.assertFalse({"input", "result", "dictionary", "payload"} & set(facts[0]))
            record("60-02", "explicit_knowledge_rule_code_memory_and_submission_facts", evidence={
                "selected_categories": sorted(categories),
                "knowledge_version": "2", "selected_logic_version": selected_logic["record_version"],
                "frozen_logic_version_observed": frozen_logic_version,
                "logic_entrypoint": binding["entrypoint"], "rule_order": prepared["rule_order"],
                "default_record_still": active["record_id"], "memory_not_default_knowledge": True,
                "submission_fact_keys": sorted(facts[0]), "submission_count": len(facts),
                "context_binding_sha256": context["binding_sha256"],
            })
            memory_binding_present = "memory" in context["versions"]
            record(
                "60-02", "memory_code_and_cache_versions_stable_in_unified_frozen_context",
                status="passed" if logic_binding_preserved and memory_binding_present else "gap", evidence={
                    "context_version_groups": sorted(context["versions"]),
                    "prepared_actual_version_categories": sorted(categories),
                    "logic_binding": context["versions"]["logic"]["logic:demo"],
                    "selected_logic_binding_preserved": logic_binding_preserved,
                    "memory_binding_present": memory_binding_present,
                    "cache_increment_binding_present": any("cache" in key or "increment" in key for key in context["versions"]),
                    "declared_logic_entries": [item for item in prepared["versions"] if item["category"] == "logic"],
                },
                gap=None if logic_binding_preserved and memory_binding_present else "Memory is selectable in preparation.collection but omitted from frozen versions, and a declared logic requirement with null version overwrites the selected logic:demo binding in _version_binding; cache/increment generation is not bound either. Thus the unified context does not yet prove no silent code/memory/cache version mixing.",
                needed=None if logic_binding_preserved and memory_binding_present else "Preserve selected non-null logic refs instead of overwriting them with declarations, add explicit memory refs and cache/increment tokens to the frozen binding, and prove no mid-run default-view mix.",
            )

    # 60-03 -----------------------------------------------------------------
    def test_60_03_envelope_kind_payload_target_and_code_boundary(self) -> None:
        """Stable business errors exist, but kind/target/payload wiring is incomplete."""
        unknown = handle = cli.handle_request({"id": "r-unknown", "command": "no.such.command", "payload": {}})
        self.assertEqual("error", unknown["kind"])
        self.assertEqual("COMMAND_UNKNOWN", error_payload(unknown)["code"])
        self.assertEqual("/command", error_payload(unknown)["path"])
        bad_version = cli.handle_request({"schema_version": "9.9.9", "command": "ping", "payload": {}})
        self.assertEqual("SCHEMA_VERSION_UNSUPPORTED", error_payload(bad_version)["code"])
        invalid_payload = cli.handle_request({"command": "text.offsets", "payload": {}})
        self.assertEqual("TEXT_INVALID", error_payload(invalid_payload)["code"])
        self.assertTrue(error_payload(invalid_payload)["path"])

        unknown_kind = cli.handle_request({"id": "k1", "kind": "unknown.kind", "command": "ping", "payload": {}})
        mismatched_kind = cli.handle_request({"id": "k2", "kind": "segment", "command": "text.offsets", "payload": {"text": "甲"}})
        wrong_target = cli.handle_request({"id": "k3", "command": "ping", "target": "another-runtime", "payload": {}})
        arbitrary_payload = cli.handle_request({"id": "k4", "command": "ping", "payload": {"unexpected": True}})
        observations = {
            "unknown_kind": unknown_kind["kind"],
            "mismatched_kind": mismatched_kind["kind"],
            "wrong_target": wrong_target["kind"],
            "unknown_ping_payload": arbitrary_payload["kind"],
        }
        kind_validation_active = (
            unknown_kind["kind"] == "error"
            and mismatched_kind["kind"] == "error"
            and wrong_target["kind"] == "error"
            and arbitrary_payload["kind"] == "error"
        )
        script_error = expect_error(self, "RULE_SET_INVALID", preparation.collect_rules, [{
            "rule_id": "script", "conditions": [{"op": "script", "source": "exec('bad')"}],
            "actions": [{"op": "mark", "name": "bad"}],
        }], scenario="segment")
        invoke = cli.handle_request({"command": "logic.invoke", "payload": {"logic_id": "x", "version": "1.0.0", "trusted_roots": []}})
        self.assertEqual("PATH_POLICY_INVALID", error_payload(invoke)["code"])
        cli_tree = ast.parse((REPO_ROOT / "python" / "superintelligence" / "cli.py").read_text(encoding="utf-8"))
        cli_import_roots = set()
        for node in ast.walk(cli_tree):
            if isinstance(node, ast.Import):
                cli_import_roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                cli_import_roots.add(node.module.split(".")[0])
        forbidden_roots = {"socket", "ssl", "http", "urllib", "requests", "httpx", "aiohttp", "subprocess", "ctypes"}
        self.assertEqual(set(), cli_import_roots & forbidden_roots)
        record("60-03", "unknown_command_version_payload_errors_and_no_arbitrary_dispatch", evidence={
            "unknown_command": {"code": error_payload(unknown)["code"], "path": error_payload(unknown)["path"]},
            "unsupported_version_path": error_payload(bad_version)["path"],
            "invalid_payload": {"code": error_payload(invalid_payload)["code"], "path": error_payload(invalid_payload)["path"]},
            "rule_script_code": script_error.code, "untrusted_logic_invoke": error_payload(invoke)["code"],
            "arbitrary_code_executed": False, "cli_import_roots": sorted(cli_import_roots),
            "forbidden_network_or_process_imports": sorted(cli_import_roots & forbidden_roots),
        })
        record(
            "60-03", "validate_envelope_kind_schema_and_target_before_routing",
            status="passed" if kind_validation_active else "gap",
            evidence={"accepted_observations": observations, "catalog_kind_payload_map_present": True, "runtime_kind_validation": kind_validation_active},
            gap=None if kind_validation_active else "handle_request does not validate generic additional fields, request.kind/command consistency, kind-specific payload schemas or a target field before dispatch; command_events.kind_payload_map is data-only and not wired into runtime routing. Uniform behavior for non-Python hosts is therefore not proved either.",
            needed=None if kind_validation_active else "Wire the generic envelope and versioned kind→payload validator before handlers, define target semantics/error code, reconcile catalog schemas with real alias/state_root fields, and run the same negative vectors in the second language.",
        )

    # 60-04 -----------------------------------------------------------------
    def test_60_04_public_entrypoint_neutral_signatures_and_real_calls(self) -> None:
        """Registered Python entries, including runtime-only additions, are described."""
        document = json.loads((REPO_ROOT / "shared" / "spec" / "entrypoints.json").read_text(encoding="utf-8"))
        entries = [*document["entrypoints"], *document["runtime_dispatch_registry"]["additional_commands"]]
        python_entries = [item for item in entries if item.get("implementation_language") == "python"]
        required = {"input", "output", "error_codes", "produces_effects", "effect_description"}
        for entry in python_entries:
            self.assertTrue(required <= set(entry["neutral_signature"]), entry["id"])
            self.assertIsInstance(entry["neutral_signature"]["produces_effects"], bool)
            self.assertTrue(entry["neutral_signature"]["error_codes"])
        declared = {item["command"] for item in python_entries}
        declared |= {alias for item in python_entries for alias in item.get("aliases", [])}
        actual = set(cli.ALL_COMMANDS) | {
            "context.describe", "task.events", "task.replay",
            "path_score", "spacetime.collision", "spacetime.hyperoperation",
        }
        actual |= {
            alias for item in python_entries
            if set(item.get("exposed_via", [])) & {"python_cli", "python_dispatch"}
            for alias in item.get("aliases", [])
        }
        self.assertEqual(set(), actual - declared)
        required_commands = {
            "validation.validate_named", "storage.append", "storage.rebuild", "storage.lookup",
            "preparation.plan", "segment", "reference.resolve", "spacetime.move",
            "task.restore", "task.receipt", "view.task",
        }
        self.assertTrue(required_commands <= declared, sorted(required_commands - declared))
        self.assertTrue(all(item.get("source_symbol") for item in python_entries))
        capability = document["capability_declaration"]
        self.assertEqual(set(capability["python_all_dispatch_command_names"]), actual)
        self.assertTrue(set(capability["python_api_names"]) <= declared)
        plan = cli.dispatch("preparation.plan", {"capability": "segment"})
        moved = cli.dispatch("spacetime.move", {"direction": "right", "coordinates": [0, 0, 0], "steps": 1})
        report = validation.validate_named({"command": "ping", "payload": {}}, "command-request")
        vectors = cli.dispatch("test.vectors", {"cases": [{
            "name": "unicode-public", "command": "text.offsets",
            "payload": {"text": "A汉😀", "start": 1, "end": 3},
            "expect": {"span": {"text": "汉😀", "utf8_start": 1, "utf8_end": 8}},
        }]}, "req-60-04")
        self.assertEqual("segment", plan["capability"])
        self.assertEqual([1, 0, 0], moved["new_coordinates"])
        self.assertTrue(report.valid)
        self.assertTrue(vectors["ok"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            appended = cli.dispatch("storage.append", {
                "state_root": str(root), "category": "knowledge", "key": "甲", "frequency": 2,
                "logical_key": "甲", "version": "1", "status": "active",
            })
            rebuilt = cli.dispatch("storage.rebuild", {"state_root": str(root), "category": "knowledge"})
            looked_up = RecordStore(root).get_many("knowledge", ["甲"])
            submitted = cli.dispatch("task.submit", {
                "state_root": str(root), "task_id": "entrypoint-task-60",
                "capability": "external.ai.request", "input": {},
            })
            viewed = cli.dispatch("view.task", {"state_root": str(root), "task_id": "entrypoint-task-60"})
            full_view = cli.dispatch("task.view", {"state_root": str(root), "task_id": "entrypoint-task-60"})
            direct_view = cli.dispatch("view.task", {"task": submitted})
            wrapped_view = cli.dispatch("view.task", {"task": {"task": submitted}})
            self.assertEqual(appended["record_id"], looked_up["甲"]["record_id"])
            self.assertTrue(rebuilt)
            self.assertEqual("waiting_external", submitted["state"])
            self.assertEqual("waiting_external", viewed["state"])
            self.assertEqual("waiting_external", full_view["state"])
            self.assertEqual("waiting_external", direct_view["state"])
            self.assertEqual("waiting_external", wrapped_view["state"])
        resolved = adapters.resolve_references({
            "text": "把这个值加到第二项",
            "source_record": {"record_id": "v", "record_version": 3, "value": 5},
            "target_candidates": [{
                "record_id": "B", "record_version": 7, "current": True,
                "target_scene": {"space": {"dimension": 1, "values": [0, 0]}},
            }],
        })
        self.assertFalse(resolved["must_clarify"])
        self.assertEqual(["values", 1], resolved["mapping"]["target_path"])
        record("60-04", "all_public_entries_have_neutral_io_errors_effects_and_dispatch_coverage", evidence={
            "python_entry_count": len(python_entries), "actual_dispatch_name_count": len(actual),
            "declared_api_name_count": len(capability["python_api_names"]),
            "required_public_capability_commands": sorted(required_commands),
            "undeclared_runtime_names": sorted(actual - declared), "representative_calls": [
                "validation.validate_named", "storage.append/rebuild/lookup", "preparation.plan",
                "segment(test vector)", "reference.resolve", "spacetime.move", "task.submit/view", "test.vectors",
            ],
            "storage_lookup_record": appended["record_id"], "task_view_state": viewed["state"],
            "task_view_full_state": full_view["state"],
            "task_view_direct_and_wrapped_forms": [direct_view["state"], wrapped_view["state"]],
            "reference_target_path": resolved["mapping"]["target_path"],
            "vector_pass": f"{vectors['passed']}/{vectors['total']}",
            "scope": "entrypoint declaration and representative calls, not complete semantic acceptance of every command",
        })

    # 60-05 -----------------------------------------------------------------
    def test_60_05_capability_versions_optional_switch_and_missing_diagnostics(self) -> None:
        """Declared optional capabilities degrade; negotiation diagnostics remain incomplete."""
        declaration = json.loads((REPO_ROOT / "shared" / "spec" / "entrypoints.json").read_text(encoding="utf-8"))["capability_declaration"]
        self.assertTrue(declaration["data_formats"])
        self.assertTrue(declaration["rule_and_policy_versions"])
        self.assertTrue(declaration["optional_capabilities"])
        unavailable = preparation.prepare_execution("segment", {"text": "甲"}, capability_available=False)
        available = preparation.prepare_execution("segment", {"text": "甲"}, capability_available=True)
        self.assertFalse(unavailable["execution_allowed"])
        self.assertTrue(available["execution_allowed"])
        self.assertTrue(any(item.get("code") == "OPERATION_UNKNOWN" for item in unavailable["readiness"]["issues"]))
        with tempfile.TemporaryDirectory() as temporary:
            task = TaskEngine(temporary, now=1).submit_task({"capability": "external.unknown", "input": {}})
            self.assertEqual("waiting_external", task["state"])
            self.assertEqual(1, len(task["pending_effects"]))
        bad_version = cli.handle_request({"schema_version": "9.9.9", "command": "ping", "payload": {}})
        error = error_payload(bad_version)
        ping = cli.dispatch("ping", {})
        advertised = set(ping["supported_commands"])
        runtime_names = set(cli.ALL_COMMANDS)
        unadvertised = sorted(runtime_names - advertised)
        self.assertEqual([], unadvertised)
        self.assertEqual(["1.0.0"], error["details"]["supported_schema_versions"])
        self.assertIn("compatible_request_schema_version", error["details"]["missing_items"])
        record("60-05", "declared_capability_data_and_required_unavailable_fail_closed", evidence={
            "data_format_count": len(declaration["data_formats"]),
            "rule_policy_version_count": len(declaration["rule_and_policy_versions"]),
            "optional_capability_ids": [item["id"] for item in declaration["optional_capabilities"]],
            "required_capability_off_status": unavailable["readiness"]["status"],
            "required_capability_off_code": "OPERATION_UNKNOWN",
            "core_segment_available": available["execution_allowed"],
            "external_absent_state": "waiting_external", "model_called": False,
            "optional_storage_absence_uses_inline_dictionary": True,
            "optional_external_ai_absence_waits_without_fabricated_result": True,
            "scope": "required capability_available=false fails closed; optional storage/external absence follows declared behavior; no separate feature-flag switch matrix was executed",
        })
        record("60-05", "runtime_command_availability_and_explicit_version_missing_items", evidence={
            "unsupported_version_code": error["code"],
            "supported_schema_versions": error["details"]["supported_schema_versions"],
            "missing_items": error["details"]["missing_items"],
            "migration": error["details"]["migration"],
            "ping_command_count": len(advertised), "ping_unadvertised_dispatch_names": unadvertised,
            "zig_declared_command_count": len(declaration["zig_command_names"]),
            "entrypoints_modified_by_this_task": False,
            "scope": "Python ping/error diagnostics plus existing pure data for Python/Zig; no transport negotiation protocol is claimed",
        })
        record(
            "60-05", "independent_optional_switch_and_negotiation_matrix",
            status="gap", evidence={
                "required_capability_off_fail_closed": True,
                "optional_storage_and_external_absence_observed": True,
                "independent_optional_feature_flag_tested": False,
                "transport_negotiation_tested": False,
            },
            gap="No explicit per-optional-capability enable/disable switch and version-negotiation exchange was exercised; absence behavior and required-capability fail-closed are narrower than the complete optional-off matrix.",
            needed="Add an optional capability on/off matrix for storage, external AI, human UI and undefined extensions, proving the local segment core remains unchanged and reporting missing versions/items through the host negotiation boundary.",
        )

    # 60-06 -----------------------------------------------------------------
    def test_60_06_task_receipt_execute_command_id_and_retention(self) -> None:
        """Task/receipt/queue idempotency works; command-ID and retention do not."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine = TaskEngine(root, now=10)
            first = engine.submit_task({
                "task_id": "task-idem-60", "capability": "external.ai.request", "input": {"v": 1},
                "idempotency_key": "same-idem", "request_id": "request-idem-60",
            })
            repeated = engine.submit_task({
                "task_id": "task-idem-60", "capability": "external.ai.request", "input": {"v": 1},
                "idempotency_key": "same-idem", "request_id": "request-idem-60",
            })
            self.assertTrue(repeated["duplicate"])
            self.assertEqual(first["task_id"], repeated["task_id"])
            with self.assertRaises(StableError) as conflict:
                engine.submit_task({
                    "task_id": "task-idem-60", "capability": "external.ai.request", "input": {"v": 2},
                    "idempotency_key": "same-idem",
                })
            self.assertEqual("IDEMPOTENCY_CONFLICT", conflict.exception.code)
            effect = first["pending_effects"][0]
            receipt = {
                "task_id": "task-idem-60", "receipt_id": "receipt-idem-60", "effect_id": effect["effect_id"],
                "status": "success", "result": {"kind": "custom.result", "payload": {"ok": True}},
            }
            accepted = engine.receipt(receipt)
            self.assertTrue(accepted["applied"])
            memory_count = len(engine.store.query("memory", view="all", limit=0)["records"])
            duplicate_receipt = engine.receipt(receipt)
            self.assertTrue(duplicate_receipt["duplicate"])
            self.assertFalse(duplicate_receipt["applied"])
            duplicate_execute = engine.execute_task("task-idem-60")
            self.assertTrue(duplicate_execute["duplicate"])
            self.assertEqual(memory_count, len(engine.store.query("memory", view="all", limit=0)["records"]))

            queue_message = {"message_type": "knowledge.missing", "task_id": "queue-idem-60", "payload": {"k": "v"}}
            q1 = engine.queue_submit("message_queue", {**queue_message, "idempotency_key": "queue-idem"})
            q2 = engine.queue_submit("message_queue", {**queue_message, "idempotency_key": "queue-idem"})
            self.assertTrue(q2["duplicate"])
            self.assertEqual(q1["message_id"], q2["message_id"])
            claimed = engine.queue_claim("message_queue", worker="w", now=10, lease_seconds=30, limit=20)
            selected = next(item for item in claimed["messages"] if item["message_id"] == q1["message_id"])
            engine.queue_ack("message_queue", q1["message_id"], selected["lease_token"])
            ack_again = engine.queue_ack("message_queue", q1["message_id"], "stale-token")
            self.assertTrue(ack_again["duplicate"])

            cli_root = root / "command-id"
            request = {
                "id": "same-command-id", "command": "queue.submit",
                "payload": {"state_root": str(cli_root), "queue": "message_queue", "message": {"message_type": "knowledge.missing", "payload": {"n": 1}}},
            }
            c1 = cli.handle_request(request)
            c2 = cli.handle_request(request)
            command_id_deduped = (
                c1["kind"] == c2["kind"] == "queue.submit"
                and c1["payload"]["message_id"] == c2["payload"]["message_id"]
                and c2["payload"].get("duplicate") is True
            )
            submission_query = cli.handle_request({
                "command": "storage.submission_query", "payload": {"state_root": str(root)},
            })
            retention = submission_query["payload"]["retention"]
            record("60-06", "task_effect_receipt_execution_queue_ack_idempotency", evidence={
                "task_id": first["task_id"], "duplicate_task": True, "conflict_code": conflict.exception.code,
                "effect_count_after_duplicate_submit": len(repeated["pending_effects"]),
                "effect_idempotency_key_present": bool(effect["idempotency_key"]),
                "duplicate_receipt": True, "duplicate_execute": True, "memory_count": memory_count,
                "queue_duplicate_message": True, "duplicate_ack": True,
            })
            record(
                "60-06", "generic_command_id_dedupe_and_bounded_expiring_dedupe_records",
                status="gap", evidence={
                    "same_command_id_message_ids": [c1.get("payload", {}).get("message_id"), c2.get("payload", {}).get("message_id")],
                    "generic_request_id_replayed": command_id_deduped, "submission_retention": retention,
                    "receipt_dedupe_policy": "append-only receipts.jsonl with no TTL/capacity fields",
                },
                gap="Envelope/request command IDs are not deduplicated by handle_request, receipt/submission dedupe journals have no declared capacity or expiry rule, and there is no separate host effect-request delivery/replay ledger; only task-created effect IDs and receipt dedupe were proved. Append-only retention is explicit but unbounded.",
                needed="Define command-ID fingerprint storage/replay and bounded retention/expiry for command, task, effect and receipt dedupe without allowing expired IDs to silently become new conflicting operations.",
            )

    # 60-07 -----------------------------------------------------------------
    def test_60_07_old_task_old_step_duplicate_and_request_version_binding(self) -> None:
        """Foreign/old-step/duplicate responses are isolated; request/version pins are not."""
        with tempfile.TemporaryDirectory() as temporary:
            engine = TaskEngine(temporary, now=20)
            old = engine.submit_task({"task_id": "old-task-60", "capability": "external.ai.request", "input": {}})
            old_effect = old["pending_effects"][0]
            old_receipt = {
                "task_id": "old-task-60", "receipt_id": "old-success", "effect_id": old_effect["effect_id"],
                "status": "success", "result": {"kind": "custom.result", "payload": {"task": "old"}},
            }
            engine.receipt(old_receipt)
            new = engine.submit_task({"task_id": "new-task-60", "capability": "external.ai.request", "input": {}})
            new_effect = new["pending_effects"][0]
            foreign = engine.receipt({
                "task_id": "old-task-60", "receipt_id": "foreign-new-effect", "effect_id": new_effect["effect_id"],
                "status": "success", "result": {"kind": "custom.result", "payload": {"task": "new"}},
            })
            self.assertTrue(foreign["late"])
            self.assertEqual("succeeded", engine.get_task("old-task-60")["state"])
            self.assertEqual("waiting_external", engine.get_task("new-task-60")["state"])
            foreign_active = expect_error(self, "SOURCE_INVALID", engine.receipt, {
                "task_id": "new-task-60", "receipt_id": "foreign-old-effect", "effect_id": old_effect["effect_id"],
                "status": "success", "result": {"kind": "custom.result", "payload": {"task": "old"}},
            })
            self.assertEqual("/payload/effect_id", foreign_active.path)
            stale = engine.receipt({
                "task_id": "new-task-60", "receipt_id": "old-step", "effect_id": new_effect["effect_id"],
                "step_id": "step-old", "status": "success", "result": {"kind": "custom.result", "payload": {"stale": True}},
            })
            self.assertTrue(stale["late"])
            self.assertFalse(stale["applied"])
            repeated = engine.receipt({
                "task_id": "new-task-60", "receipt_id": "old-step", "effect_id": new_effect["effect_id"],
                "step_id": "step-old", "status": "success", "result": {"kind": "custom.result", "payload": {"stale": True}},
            })
            self.assertTrue(repeated["duplicate"])
            self.assertEqual("waiting_external", engine.get_task("new-task-60")["state"])

            versioned = engine.submit_task({"task_id": "versioned-task-60", "capability": "external.ai.request", "input": {}})
            versioned_effect = versioned["pending_effects"][0]
            try:
                wrong_binding = engine.receipt({
                    "task_id": "versioned-task-60", "receipt_id": "wrong-request-version",
                    "effect_id": versioned_effect["effect_id"], "request_id": "not-the-effect-request",
                    "run_id": "not-the-run", "step_version": "9.9.9", "status": "success",
                    "result": {"kind": "custom.result", "payload": {"accepted": True}},
                })
                version_binding_enforced = wrong_binding.get("applied") is False
            except StableError as binding_error:
                wrong_binding = binding_error.as_dict()
                version_binding_enforced = True
            record("60-07", "old_task_old_step_duplicate_and_foreign_effect_do_not_pollute_current_state", evidence={
                "foreign_terminal_response_late": True, "foreign_active_effect_code": foreign_active.code,
                "old_task_state": "succeeded", "new_task_after_foreign": "waiting_external",
                "old_step_late": True, "duplicate_late": True, "current_pending_effect_retained": True,
            })
            record(
                "60-07", "correlate_by_request_id_step_version_and_cache_out_of_order",
                status="passed" if version_binding_enforced else "gap",
                evidence={"wrong_request_id": "not-the-effect-request", "wrong_step_version": "9.9.9", "observed_response": wrong_binding, "request_run_version_enforced": version_binding_enforced, "deferred_receipt_cache": False},
                gap=None if version_binding_enforced else "Task/effect/step-ID and restore-epoch checks exist, but receipt request_id, run_id and step_version are not enforced; early responses are classified late rather than cached for a future step.",
                needed=None if version_binding_enforced else "Bind receipts to effect.request_id/run_id/step_version, define future-step deferral storage and delivery, and add old-task/old-run/version-mismatch matrices.",
            )
            record(
                "60-07", "future_step_response_deferral_cache",
                status="gap", evidence={"future_step_cached_or_explicit_wait_event": False},
                gap="Only old-step/late handling was exercised; a response for a future step cannot be cached and released when that step becomes current.",
                needed="Add future-step response storage or an explicit waiting event with bounded retention and a delivery vector.",
            )

    # 60-08 -----------------------------------------------------------------
    def test_60_08_recovery_order_version_gate_event_replay_and_pending_set(self) -> None:
        """Real restore/replay primitives work; the integrated host sequence is partial."""
        with tempfile.TemporaryDirectory() as temporary:
            engine = TaskEngine(temporary, now=30)
            submitted = engine.submit_task({"task_id": "recovery-real-60", "capability": "external.ai.request", "input": {}})
            effect_id = submitted["pending_effects"][0]["effect_id"]
            engine.save_snapshot({"task_id": "recovery-real-60", "snapshot_id": "pending-snapshot"})
            engine.receipt({
                "task_id": "recovery-real-60", "receipt_id": "after-snapshot", "effect_id": effect_id,
                "status": "success", "result": {"kind": "custom.result", "payload": {"answer": 1}},
            })
            replayed = engine.replay_task_events({
                "task_id": "recovery-real-60", "snapshot_id": "pending-snapshot", "compare_current": True,
            })
            self.assertTrue(replayed["comparison"]["matches_current"])
            restored = TaskEngine(temporary, now=31).restore_snapshot({"snapshot_id": "pending-snapshot"})
            self.assertEqual("waiting_external", restored["state"])
            self.assertEqual([effect_id], [item["effect_id"] for item in restored["pending_effects"]])
            snapshot_path = Path(temporary) / "snapshots" / "pending-snapshot.json"
            damaged = json.loads(snapshot_path.read_text(encoding="utf-8"))
            damaged["schema_version"] = "9.9.9"
            damaged["event_version"] = "unsupported-event"
            second_path = Path(temporary) / "snapshots" / "damaged-version.json"
            second_path.write_text(json.dumps(damaged), encoding="utf-8")
            try:
                damaged_response = TaskEngine(temporary, now=32).restore_snapshot({"snapshot_id": "damaged-version"})
                damaged_version_rejected = False
            except StableError as damaged_error:
                damaged_response = damaged_error.as_dict()
                damaged_version_rejected = True

        simulator = MinimalHostSimulator(now=100)
        task = simulator.submit({"task_id": "recovery-sim", "capability": "external.ai.request", "input": {}})
        task = simulator.run(task["task_id"])
        checkpoint = simulator.snapshot()
        recovered, report = MinimalHostSimulator.recover(checkpoint)
        self.assertEqual([
            "load_config", "validate_versions", "restore_state", "replay_events", "request_pending_effects",
        ], report["order"])
        self.assertEqual(task["pending_effects"], report["pending_effect_ids"])
        self.assertEqual(1, len(recovered.effects))
        _, repeated_report = MinimalHostSimulator.recover(checkpoint)
        self.assertEqual(report["pending_effects"], repeated_report["pending_effects"])
        bad_snapshot = copy.deepcopy(checkpoint)
        bad_snapshot["host_schema_version"] = "unsupported-host"
        with self.assertRaises(SimError) as version_caught:
            MinimalHostSimulator.recover(bad_snapshot)
        self.assertEqual("KNOWLEDGE_VERSION_INCOMPATIBLE", version_caught.exception.code)
        with self.assertRaises(SimError) as config_caught:
            MinimalHostSimulator.recover(checkpoint, config={"schema_version": "9.9.9"})
        self.assertEqual("SCHEMA_VERSION_UNSUPPORTED", config_caught.exception.code)
        gap_snapshot = copy.deepcopy(checkpoint)
        gap_snapshot["event_position"] = 0
        with self.assertRaises(SimError) as replay_caught:
            MinimalHostSimulator.recover(gap_snapshot, event_suffix=[{
                "event_seq": 2, "event_type": "task.succeeded", "task_id": "recovery-sim", "task_state": None,
            }])
        self.assertEqual("REPLAY_MISMATCH", replay_caught.exception.code)
        record("60-08", "snapshot_restore_event_replay_and_deterministic_pending_effects", evidence={
            "real_replay_matches_current": True, "real_restored_pending_effect_ids": [effect_id],
            "simulator_recovery_order": report["order"], "simulator_pending_effect_ids": report["pending_effect_ids"],
            "repeated_recovery_pending_set_equal": report["pending_effects"] == repeated_report["pending_effects"],
            "bad_snapshot_version_code": version_caught.exception.code,
            "bad_config_version_code": config_caught.exception.code,
            "event_gap_code": replay_caught.exception.code,
            "simulator_unique_effects": report["unique_effect_count"],
        })
        record(
            "60-08", "single_version_gated_config_snapshot_replay_rerequest_sequence",
            status="passed" if damaged_version_rejected else "gap",
            evidence={"unsupported_snapshot_schema_rejected": damaged_version_rejected, "damaged_response": damaged_response, "simulator_integrated_sequence": True},
            gap=None if damaged_version_rejected else "TaskEngine provides separate snapshot restore, embedded event replay and queue recovery, but restore does not enforce schema/event version compatibility or invoke replay/pending-effect reconciliation as one ordered host startup sequence; the test simulator implements the sequence only in test code.",
            needed=None if damaged_version_rejected else "Add a host recovery facade or explicit ordered runbook with version gates and a deterministic reconciliation set; reject/migrate incompatible snapshots before replacing current state.",
        )
        record(
            "60-08", "production_ordered_recovery_facade",
            status="gap", evidence={"production_facade_detected": False, "test_local_facade": "MinimalHostSimulator.recover"},
            gap="The ordered load/validate/restore/replay/rerequest sequence is executed only by the test-local simulator, not by a production TaskEngine/CLI recovery entrypoint.",
            needed="Expose and test one production host-recovery orchestration entrypoint or publish a normative host runbook with equivalent postconditions.",
        )

    # 60-09 -----------------------------------------------------------------
    def test_60_09_portable_types_order_errors_clock_ids_and_vectors(self) -> None:
        """The shared core vector/runner supports a narrow Python/Zig port guide."""
        vectors = json.loads((REPO_ROOT / "shared" / "vectors" / "core-v1.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(vectors["vectors"]), 30)
        self.assertIn("normalization", vectors)
        zig_source = (REPO_ROOT / "zig" / "src" / "commands.zig").read_text(encoding="utf-8")
        zig_names = ["ping", "text.offsets", "frequency.add", "segment", "spacetime.guard", "six.validate", "test.run"]
        for name in zig_names:
            self.assertIn(f'"{name}"', zig_source)
        offsets = cli.dispatch("text.offsets", {"text": "A汉😀"})
        self.assertEqual(3, offsets["text_length"])
        self.assertEqual(8, offsets["utf8_length"])
        exact = cli.dispatch("frequency.add", {"current": "9007199254740993", "increment": 1})
        self.assertEqual("9007199254740994", exact["updated_frequency"])
        record("60-09", "minimal_porting_steps_and_executable_vector_baseline", evidence={
            "guide_sections": ["strict_json", "exact_numbers", "unicode_offsets", "stable_sorting", "stable_errors", "injected_clock_ids", "entry_names", "vector_runner", "host_effects"],
            "core_vector_count": len(vectors["vectors"]), "zig_checked_commands": zig_names,
            "python_unicode": {"codepoints": offsets["text_length"], "utf8_bytes": offsets["utf8_length"]},
            "exact_frequency": exact["updated_frequency"], "guide": PORTING_GUIDE,
        })
        record(
            "60-09", "standalone_full_host_port_guide_and_second_language_parity",
            status="gap", evidence={"zig_task_storage_effect_commands": False, "standalone_guide_file_present": False},
            gap="No standalone porting guide exists, and the current Zig subset cannot implement the storage/task/effect recovery host without additional modules; the in-evidence steps are minimal and derived from Python behavior, not a language-neutral full specification.",
            needed="Publish the guide as shared documentation when allowed and port the host contracts/vectors to the second language with explicit unsupported-capability reports; do not infer full parity from core vectors.",
        )

    # 60-10 -----------------------------------------------------------------
    def test_60_10_in_memory_minimal_host_full_closed_loop_and_restart(self) -> None:
        """Local segment/spacetime, supplement, external recovery and human decision close."""
        # The simulator class itself must not hide I/O or process/network calls.
        source_lines = Path(__file__).read_text(encoding="utf-8").splitlines()
        class_start = next(index for index, line in enumerate(source_lines) if line.startswith("class MinimalHostSimulator:"))
        class_end = next(index for index in range(class_start + 1, len(source_lines)) if source_lines[index].startswith("def full_host_scenario"))
        source = "\n".join(source_lines[class_start:class_end])
        tree = ast.parse(source)
        forbidden = {"open", "socket", "connect", "subprocess", "system", "popen", "urlopen", "read_text", "write_text", "mkdir"}
        called = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    called.add(node.func.id)
                elif isinstance(node.func, ast.Attribute):
                    called.add(node.func.attr)
        self.assertEqual(set(), forbidden & called)
        _, first = full_host_scenario()
        _, second = full_host_scenario()
        self.assertEqual(first["state_sha256"], second["state_sha256"])
        self.assertEqual({
            "sim-segment": "succeeded", "sim-space": "succeeded", "sim-supplement": "succeeded",
            "sim-external": "succeeded", "sim-human": "succeeded",
        }, first["task_states"])
        self.assertEqual([], first["pending_effects"])
        self.assertEqual(1, first["late_receipt_count"])
        self.assertEqual("pending", first["new_knowledge_status"])
        self.assertEqual("query_outcome", first["external_recovery"]["pending_effects"][0]["action"])
        self.assertEqual(first["unique_effect_count"], 3)
        record("60-10", "in_memory_block_read_append_local_external_human_fault_restart_and_deterministic_replay", evidence={
            **first,
            "second_run_state_sha256": second["state_sha256"],
            "real_io_network_third_party_in_simulator": False,
            "unique_effect_types": ["knowledge.supplement", "external.ai.request", "user.clarification"],
            "crash_point": "after result memory append before task commit",
            "duplicate_memory_suppressed": True,
            "scope": "test-local reference orchestration; real pure Python segment/spacetime/reference functions; not a production host or independent Zig implementation",
        })


if __name__ == "__main__":
    unittest.main(verbosity=2)
