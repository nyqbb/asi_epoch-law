"""Persistent two-queue task engine with leases, budgets and receipt folding.

Queue JSONL events and task snapshots are the source of truth.  Each operation
rebuilds only the required queue view from disk under an inter-process lock;
there is no hidden in-memory queue used as an authority.  Logical time is
injected through ``now`` for lease expiry, making tests deterministic.
"""
from __future__ import annotations

import os
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from .contracts import SCHEMA_VERSION, StableError, canonical_compare, canonical_json, content_hash, integer, merge_objects, parse_json
from .file_lock import exclusive_file_lock
from .identifiers import ID_VERSION, CanonicalIdGenerator, SeededRandom, canonical_id, missing_context_error, migration_uid, parse_canonical_id
from .logic_registry import LogicRegistry
from . import preparation
from .validation import classify_error
from .segmentation import segment
from .spacetime import execute_operation
from .business_store import ensure_writable_runtime_root
from .storage import RecordStore
from .util import clone, reject_secret_fields, require_object, require_string

QUEUES = {"message_queue", "execution_queue"}
QUEUE_ALIASES = {"message": "message_queue", "messages": "message_queue", "execution": "execution_queue", "exec": "execution_queue"}
TERMINAL_STATES = {"completed", "terminated", "cancelled"}
TRANSITIONS: dict[str, set[str]] = {
    "received": {"queued", "cancelled", "failed"},
    "queued": {"decomposing", "ready", "running", "succeeded", "waiting_supplement", "waiting_external", "waiting_user", "correcting", "cancelled", "failed"},
    "decomposing": {"ready", "running", "queued", "succeeded", "waiting_supplement", "waiting_external", "waiting_user", "failed", "cancelled"},
    "ready": {"running", "queued", "succeeded", "correcting", "waiting_supplement", "waiting_external", "waiting_user", "failed", "cancelled"},
    "running": {"succeeded", "failed", "correcting", "queued", "waiting_supplement", "waiting_external", "waiting_user", "cancelled"},
    "correcting": {"ready", "queued", "running", "waiting_supplement", "waiting_external", "waiting_user", "failed", "cancelled"},
    "waiting_supplement": {"queued", "ready", "running", "correcting", "succeeded", "failed", "cancelled"},
    "waiting_external": {"queued", "ready", "running", "correcting", "succeeded", "failed", "cancelled"},
    "waiting_user": {"queued", "ready", "running", "correcting", "succeeded", "failed", "cancelled"},
    "succeeded": {"completed", "correcting"},
    "failed": {"correcting", "terminated", "running", "queued"},
    "completed": set(),
    "terminated": set(),
    "cancelled": set(),
}
DEFAULT_BUDGETS = {
    "max_corrections_per_problem": 3,
    "max_supplements": 3,
    "max_external_effects": 3,
    "max_total_corrections": 9,
    "max_recomputed_steps": 30,
    "max_steps": 100,
    "max_effects": 20,
}
# Queue/resource controls are additive.  ``max_queue_depth=0`` means unlimited
# for backward compatibility; callers opting into a bound get fail-closed
# backpressure before a new submission event is appended.  Aging is a pure
# priority projection: every waited logical period promotes a message once,
# bounded by ``starvation_priority_boost``.
DEFAULT_RESOURCE_POLICY = {
    "max_queue_depth": 0,
    "max_ready_per_queue": 0,
    "starvation_after": 0,
    "starvation_priority_boost": 100,
    "max_knowledge_records": 0,
    "max_knowledge_bytes": 0,
    "max_logical_time": 0,
    "max_logical_work": 0,
}
RESOURCE_POLICY_ALIASES = {
    "queue_capacity": "max_queue_depth",
    "max_queue_messages": "max_queue_depth",
    "queue_depth_limit": "max_queue_depth",
    "max_ready_messages": "max_ready_per_queue",
    "knowledge_record_limit": "max_knowledge_records",
    "max_knowledge_entries": "max_knowledge_records",
    "knowledge_byte_limit": "max_knowledge_bytes",
    "max_knowledge_size_bytes": "max_knowledge_bytes",
    "logical_work_limit": "max_logical_work",
    "max_logical_steps": "max_logical_work",
    "logical_time_budget": "max_logical_time",
    "max_logical_clock": "max_logical_time",
}
DEFAULT_RETRY_POLICY = {
    "base_backoff": 1,
    "max_backoff": 60,
    "max_attempts": 3,
    "timeout_steps": None,
}
RETRY_POLICY_ALIASES = {
    "backoff_base": "base_backoff",
    "retry_base": "base_backoff",
    "retry_backoff": "base_backoff",
    "base_backoff_seconds": "base_backoff",
    "base_backoff_logical_steps": "base_backoff",
    "backoff_max": "max_backoff",
    "retry_max_backoff": "max_backoff",
    "max_backoff_seconds": "max_backoff",
    "max_backoff_logical_steps": "max_backoff",
    "retry_max_attempts": "max_attempts",
    "attempt_limit": "max_attempts",
    "timeout": "timeout_steps",
    "logical_timeout": "timeout_steps",
    "task_timeout_steps": "timeout_steps",
    "timeout_logical_steps": "timeout_steps",
}
VIEW_SECRET_FIELDS = {
    "api_key", "apikey", "authorization", "proxy-authorization",
    "access_token", "refresh_token", "client_secret", "password",
    "secret", "token", "credentials", "credential",
}
VIEW_SECRET_EXACT = {"token", "secret", "credentials", "credential"}
ROUTE_MAJORS = {"task", "execution"}
ROUTE_OBJECT_TYPES = {"knowledge", "rule", "logic", "memory"}
ROUTE_CATEGORIES = tuple({"major": major, "object_type": object_type} for major in ("task", "execution") for object_type in ("knowledge", "rule", "logic", "memory"))
RECEIPT_SUCCESS_STATUSES = {"success", "succeeded", "completed"}
RECEIPT_SUPPLEMENT_STATUSES = {"supplemented", "knowledge_supplement", "clarification", "user_input"}
RECEIPT_PENDING_STATUSES = {"waiting", "pending", "running"}
RECEIPT_CANCEL_STATUSES = {
    "cancelled", "canceled", "cancel_request", "cancel_requested",
    "cancellation_requested", "cancel_confirm", "cancel_confirmed",
    "cancellation_confirm", "cancellation_confirmed",
}
RECEIPT_UNKNOWN_STATUSES = {"unknown", "outcome_unknown", "result_unknown"}
RECEIPT_RECONCILIATION_STATUSES = {"query_pending", "reconciling", "reconciliation_pending"}
RECEIPT_FAILURE_STATUSES = {"failed", "failure", "error", "timeout", "timed_out", "rate_limited", "rejected", *RECEIPT_CANCEL_STATUSES, *RECEIPT_UNKNOWN_STATUSES, *RECEIPT_RECONCILIATION_STATUSES}
# Effect records keep the wire receipt status and a small uniform outcome
# projection.  ``reconciling`` is deliberately distinct from failure: it must
# not enter ordinary retry/backoff or be rewritten as ``failed``.
EFFECT_SUCCESS_STATUSES = RECEIPT_SUCCESS_STATUSES | RECEIPT_SUPPLEMENT_STATUSES
EFFECT_FAILURE_STATUSES = {"failed", "failure", "error", "timeout", "timed_out", "rate_limited", "rejected", "missing", "knowledge_missing"}
EFFECT_UNKNOWN_STATUSES = RECEIPT_UNKNOWN_STATUSES
EFFECT_RECONCILING_STATUSES = RECEIPT_RECONCILIATION_STATUSES
EFFECT_CANCELLED_STATUSES = RECEIPT_CANCEL_STATUSES
EFFECT_PENDING_STATUSES = {"pending", "waiting", "running", "cancel_requested"}
EFFECT_TERMINAL_OUTCOMES = {"success", "failure", "cancelled"}
# Catalog types plus aliases are accepted for registration, but accepting a
# type only records host work.  It never claims the core performed storage,
# search, model or event I/O.
EXTERNAL_EFFECT_CATALOG: dict[str, tuple[str, str]] = {
    "read_block": ("EFF-READ-BLOCK", "1.0.0"),
    "storage.read_block": ("EFF-READ-BLOCK", "1.0.0"),
    "storage.read": ("EFF-READ-BLOCK", "1.0.0"),
    "append": ("EFF-APPEND", "1.0.0"),
    "storage.append": ("EFF-APPEND", "1.0.0"),
    "memory.append": ("EFF-APPEND", "1.0.0"),
    "event.append": ("EFF-APPEND", "1.0.0"),
    "commit": ("EFF-COMMIT", "1.0.0"),
    "storage.commit": ("EFF-COMMIT", "1.0.0"),
    "storage.compact": ("EFF-COMMIT", "1.0.0"),
    "snapshot.activate": ("EFF-COMMIT", "1.0.0"),
    "external_understand": ("EFF-EXTERNAL-UNDERSTAND", "1.0.0"),
    "external.understand": ("EFF-EXTERNAL-UNDERSTAND", "1.0.0"),
    "external.ai.request": ("EFF-EXTERNAL-UNDERSTAND", "1.0.0"),
    "model.understand": ("EFF-EXTERNAL-UNDERSTAND", "1.0.0"),
    "search": ("EFF-SEARCH", "1.0.0"),
    "external.search": ("EFF-SEARCH", "1.0.0"),
    "web.search": ("EFF-SEARCH", "1.0.0"),
    "knowledge.search": ("EFF-SEARCH", "1.0.0"),
    "request_decision": ("EFF-REQUEST-DECISION", "1.0.0"),
    "human.request_decision": ("EFF-REQUEST-DECISION", "1.0.0"),
    "user.clarification": ("EFF-REQUEST-DECISION", "1.0.0"),
    "human.decision": ("EFF-REQUEST-DECISION", "1.0.0"),
    "record_event": ("EFF-RECORD-EVENT", "1.0.0"),
    "event.record": ("EFF-RECORD-EVENT", "1.0.0"),
    "task.event.append": ("EFF-RECORD-EVENT", "1.0.0"),
    "knowledge_supplement": ("EFF-KNOWLEDGE-SUPPLEMENT", "1.0.0"),
    "knowledge.supplement": ("EFF-KNOWLEDGE-SUPPLEMENT", "1.0.0"),
    "memory.supplement": ("EFF-KNOWLEDGE-SUPPLEMENT", "1.0.0"),
}
NO_IMPROVEMENT_REASON = "NO_" + "IMPROVEMENT"
TERMINAL_CORRECTION_REASONS = {
    "TASK_CORRECTION_BUDGET_EXCEEDED", "RECOMPUTE_BUDGET_EXCEEDED",
    NO_IMPROVEMENT_REASON, "CORRECTION_UNCORRECTABLE", "CORRECTION_LIMIT",
}


def _without_event_log(task: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a task state without its recursive event log."""
    state = clone(require_object(task, "/snapshot/task"))
    extensions = state.get("extensions")
    if isinstance(extensions, dict):
        extensions.pop("event_log", None)
    return state


def task_event_position(task: dict[str, Any]) -> int:
    """Read the durable task event position from extensions or legacy aliases."""
    extensions = task.get("extensions") if isinstance(task.get("extensions"), dict) else {}
    value = extensions.get("event_position", task.get("event_position", 0))
    return integer(value, name="event_position", path="/task/extensions/event_position", minimum=0)


DEFAULT_EVENT_RETENTION = {
    "max_state_frames": 64,
    "enabled": False,
}


def event_retention_policy(task: dict[str, Any]) -> dict[str, Any]:
    """Return the bounded state-frame retention policy for one task.

    Only recursive full-state frames are compacted.  The task's transition
    history, operation events, receipts, memory references and result refs are
    separate audit facts and are never removed by this policy.
    """
    extensions = task.get("extensions") if isinstance(task.get("extensions"), dict) else {}
    raw = extensions.get("event_retention")
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise StableError("CHECKPOINT_CORRUPT", "event_retention must be an object", "/task/extensions/event_retention")
    enabled = raw.get("enabled", DEFAULT_EVENT_RETENTION["enabled"])
    if not isinstance(enabled, bool):
        raise StableError("POLICY_INVALID", "event_retention.enabled must be boolean", "/task/extensions/event_retention/enabled")
    maximum = integer(
        raw.get("max_state_frames", DEFAULT_EVENT_RETENTION["max_state_frames"]),
        name="max_state_frames", path="/task/extensions/event_retention/max_state_frames",
        minimum=1, maximum=10_000,
    )
    return {"enabled": enabled, "max_state_frames": maximum}


def _same_event_delivery(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Compare event identity/body while allowing state-free public projections."""
    if canonical_json(left) == canonical_json(right):
        return True
    if "state" not in left or "state" not in right:
        left_without_state = clone(left)
        right_without_state = clone(right)
        left_without_state.pop("state", None)
        right_without_state.pop("state", None)
        return canonical_json(left_without_state) == canonical_json(right_without_state)
    return False


def fold_task_event_suffix(
    snapshot: dict[str, Any],
    events: Iterable[dict[str, Any]] | None = None,
    *,
    after_sequence: int | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Fold task state frames after a snapshot position.

    ``snapshot`` may be a task document or a ``task.snapshot`` document.  When
    ``events`` is omitted, the snapshot's embedded existing task event log is
    used and only the suffix is selected.  Event sequence numbers must be
    contiguous and increasing; exact duplicate deliveries are reported and
    skipped, while gaps, out-of-order new events and conflicting duplicates
    fail closed without advancing the returned state.

    The returned ``next_state`` is a full task object (including the folded
    event log), ``position`` is the last applied sequence, and ``next_position``
    is the conventional alias used by callers.  No persistence is performed.
    """
    snapshot = require_object(snapshot, "/snapshot")
    if isinstance(snapshot.get("task"), dict):
        task = snapshot["task"]
        snapshot_position = integer(
            snapshot.get("event_position", task_event_position(task)),
            name="event_position", path="/snapshot/event_position", minimum=0,
        )
    elif isinstance(snapshot.get("state"), dict) and snapshot.get("task_id"):
        task = snapshot["state"]
        snapshot_position = integer(
            snapshot.get("event_position", task_event_position(task)),
            name="event_position", path="/snapshot/event_position", minimum=0,
        )
    else:
        task = snapshot
        snapshot_position = task_event_position(task)
    base_position = snapshot_position if after_sequence is None else integer(
        after_sequence, name="after_sequence", path="/payload/after_sequence", minimum=0,
    )
    extensions = task.get("extensions") if isinstance(task.get("extensions"), dict) else {}
    source_log = extensions.get("event_log", [])
    if source_log is None:
        source_log = []
    if not isinstance(source_log, list):
        raise StableError("CHECKPOINT_CORRUPT", "event_log must be an array", "/task/extensions/event_log")
    frames = {
        integer(event.get("event_seq"), name="event_seq", path="/task/extensions/event_log/event_seq", minimum=1): event
        for event in source_log if isinstance(event, dict) and event.get("event_seq") is not None
    }
    base_state = _without_event_log(task)
    if base_position < snapshot_position:
        frame = frames.get(base_position)
        if base_position == 0:
            # A later task document is not an initial position-zero frame.
            # Replaying from zero requires an explicitly preserved initial
            # state; otherwise use the snapshot's actual event_position.
            raise StableError(
                "SNAPSHOT_NOT_FOUND",
                "no initial state frame exists at event position zero",
                "/snapshot/event_position",
                details={"snapshot_position": snapshot_position, "requested": base_position},
            )
        if frame is None or not isinstance(frame.get("state"), dict):
            raise StableError(
                "SNAPSHOT_NOT_FOUND",
                "snapshot state for requested event position is unavailable",
                "/snapshot/event_position",
                details={"snapshot_position": snapshot_position, "requested": base_position},
            )
        else:
            base_state = _without_event_log(frame["state"])
    elif base_position > snapshot_position:
        raise StableError(
            "CHECKPOINT_CORRUPT",
            "requested suffix position is later than the supplied snapshot",
            "/payload/after_sequence",
            details={"snapshot_position": snapshot_position, "requested": base_position},
        )
    if events is None:
        selected = [event for seq, event in sorted(frames.items()) if seq > base_position]
    else:
        selected = list(events)

    duplicates: list[int] = []
    out_of_order: list[int] = []
    gaps: list[dict[str, int]] = []
    conflicts: list[int] = []
    observed: dict[int, dict[str, Any]] = {}
    expected = base_position + 1
    highest = base_position
    for index, raw in enumerate(selected):
        if not isinstance(raw, dict):
            raise StableError("OBJECT_INVALID", "event must be an object", f"/payload/events/{index}")
        seq = integer(raw.get("event_seq"), name="event_seq", path=f"/payload/events/{index}/event_seq", minimum=1)
        if seq <= base_position:
            prior = frames.get(seq)
            if prior is not None and not _same_event_delivery(prior, raw):
                conflicts.append(seq)
            else:
                duplicates.append(seq)
            continue
        if seq in observed:
            if not _same_event_delivery(observed[seq], raw):
                conflicts.append(seq)
            else:
                duplicates.append(seq)
            continue
        observed[seq] = raw
        if seq < highest:
            out_of_order.append(seq)
        highest = max(highest, seq)

    for seq in sorted(observed):
        if seq > expected:
            gaps.append({"after": expected - 1, "next": seq, "missing_count": seq - expected})
            expected = seq
        if seq == expected:
            expected += 1

    if conflicts:
        fatal_reason = "event_sequence_conflict"
    elif gaps:
        fatal_reason = "event_sequence_gap"
    elif out_of_order:
        fatal_reason = "event_sequence_out_of_order"
    else:
        fatal_reason = None
    if fatal_reason and strict:
        raise StableError(
            "CHECKPOINT_CORRUPT", "task event suffix failed sequence validation", "/payload/events",
            details={
                "position": base_position, "duplicates": sorted(set(duplicates)),
                "out_of_order": sorted(set(out_of_order)), "gaps": gaps,
                "conflicts": sorted(set(conflicts)), "reason": fatal_reason,
            },
        )
    if fatal_reason:
        return {
            "ok": False, "valid": False, "status": fatal_reason.lower(),
            "code": "CHECKPOINT_CORRUPT", "reason": fatal_reason,
            "task_id": task.get("task_id"),
            "position": base_position, "next_position": base_position,
            "next_state": base_state, "state": base_state,
            "applied_event_seqs": [], "applied_count": 0,
            "duplicate_sequences": sorted(set(duplicates)),
            "out_of_order_sequences": sorted(set(out_of_order)),
            "gaps": gaps, "conflicts": sorted(set(conflicts)),
        }

    accepted = [observed[seq] for seq in sorted(observed)]
    next_state = clone(base_state)
    position = base_position
    for event in accepted:
        if not isinstance(event.get("state"), dict):
            raise StableError(
                "CHECKPOINT_CORRUPT", "task state frame requires a state object",
                "/payload/events/state", details={"event_seq": event.get("event_seq"), "reason": "event_state_missing"},
            )
        next_state = _without_event_log(event["state"])
        position = integer(event["event_seq"], minimum=1)
    folded_log = [clone(event) for seq, event in sorted(frames.items()) if seq <= base_position]
    folded_log.extend(clone(event) for event in accepted)
    next_extensions = next_state.setdefault("extensions", {})
    if isinstance(next_extensions, dict):
        next_extensions["event_log"] = folded_log
        next_extensions["event_position"] = position
    return {
        "ok": True, "valid": True,
        "status": "folded_with_duplicates" if duplicates else "folded",
        "task_id": task.get("task_id"),
        "position": position, "next_position": position,
        "snapshot_position": snapshot_position,
        "next_state": next_state, "state": next_state,
        "applied_event_seqs": [integer(event["event_seq"], minimum=1) for event in accepted],
        "applied_count": len(accepted),
        "duplicate_sequences": sorted(set(duplicates)),
        "out_of_order_sequences": sorted(set(out_of_order)),
        "gaps": [], "conflicts": [],
    }


class _EffectCommands:
    """Namespaced ``engine.effect.status/query_reconcile`` compatibility surface."""

    def __init__(self, engine: "TaskEngine") -> None:
        self.engine = engine

    def submit(self, payload: dict[str, Any] | str | None = None, effect_type: str | None = None, details: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
        return self.engine.effect_submit(payload, effect_type, details, **fields)

    def register_external(self, payload: dict[str, Any] | str | None = None, effect_type: str | None = None, details: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
        return self.engine.register_external_effect(payload, effect_type, details, **fields)

    def status(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.engine.effect_status(*args, **kwargs)

    def query(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.engine.effect_status(*args, **kwargs)

    def query_reconcile(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.engine.query_reconcile(*args, **kwargs)

    def receipt(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.engine.receipt(payload)

    def cancel_request(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.engine.cancel_request(*args, **kwargs)

    def cancel_confirm(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self.engine.cancel_confirm(*args, **kwargs)


class TaskEngine:
    """Disk-backed queues, task snapshots and deterministic local execution."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        now: int | Callable[[], int] | None = 0,
        id_factory: Callable[[dict[str, Any]], str] | None = None,
        id_sequence: Iterable[str] | None = None,
        host: str = "local",
        id_time_base: str = "logical",
        microsecond: int | Callable[[], int] = 0,
        id_sequence_start: int = 0,
        strict_context: bool = False,
        random_source: SeededRandom | int | str | bytes | None = None,
        retry_policy: dict[str, Any] | None = None,
        retry: dict[str, Any] | None = None,
        resource_policy: dict[str, Any] | None = None,
        resources: dict[str, Any] | None = None,
        queue_capacity: int | None = None,
        step_handlers: dict[str, Callable[[dict[str, Any]], Any]] | None = None,
        logic_registry: LogicRegistry | None = None,
        logic_trusted_roots: list[str | os.PathLike[str]] | tuple[str | os.PathLike[str], ...] | None = None,
    ) -> None:
        """Initialize or open an engine below the caller-owned ``root``.

        ``now`` and ``id_factory`` are explicit deterministic contexts used by
        queue workers.  They never seed durable sequence numbers; those come
        from the append-only queue logs.  A callable clock is allowed for tests
        that advance logical time between claims, but no clock is read by
        default.
        """
        ensure_writable_runtime_root(root)
        self.root = Path(root)
        self.tasks_path = self.root / "tasks.json"
        self.receipts_path = self.root / "receipts.jsonl"
        self.snapshots_dir = self.root / "snapshots"
        self.event_archive_dir = self.root / "event_archive"
        self.store = RecordStore(self.root)
        self.effect = _EffectCommands(self)
        self.logic_registry = logic_registry
        # Explicit per-process extension registry for additive step types.  A
        # handler receives the durable step input and returns a JSON candidate;
        # it is never imported from model output or task data.
        self.step_handlers: dict[str, Callable[[dict[str, Any]], Any]] = {}
        if step_handlers is not None:
            require_object(step_handlers, "/payload/step_handlers")
            for name, handler in step_handlers.items():
                require_string(name, "/payload/step_handlers", allow_empty=False)
                if not callable(handler):
                    raise StableError("INPUT_INVALID", "step handler must be callable", f"/payload/step_handlers/{name}", details={"reason": "handler_not_callable"})
                self.step_handlers[name] = handler
        self.logic_trusted_roots = list(logic_trusted_roots) if logic_trusted_roots is not None else None
        self._logic_registries: dict[str, LogicRegistry] = {}
        self._now_context = now
        self._strict_context = strict_context
        self._id_factory = id_factory
        self._id_sequence = iter(id_sequence) if id_sequence is not None else None
        self._host = require_string(host, "/payload/host", allow_empty=False)
        self._identity = CanonicalIdGenerator(
            host=self._host, now=now if now is not None else 0,
            microsecond=microsecond, time_base=id_time_base,
            sequence=id_sequence_start, strict_context=strict_context,
        )
        self._id_time_base = id_time_base
        self._microsecond_context = microsecond
        if random_source is None:
            self.random = None
        elif isinstance(random_source, SeededRandom):
            self.random = random_source
        else:
            self.random = SeededRandom(random_source)
        if resource_policy is not None and resources is not None:
            raise StableError("CONFIG_ALIAS_CONFLICT", "specify only resource_policy or resources", "/payload/resource_policy")
        resource_values = resource_policy if resource_policy is not None else resources
        self._resource_policy = self._normalize_resource_policy(resource_values)
        if queue_capacity is not None:
            if resource_values is not None and ("max_queue_depth" in resource_values or "queue_capacity" in resource_values):
                raise StableError("CONFIG_ALIAS_CONFLICT", "queue_capacity conflicts with resource_policy.max_queue_depth", "/payload/queue_capacity")
            self._resource_policy["max_queue_depth"] = integer(
                queue_capacity, name="queue_capacity", path="/payload/queue_capacity", minimum=0, maximum=1_000_000,
            )
        self._default_retry_policy = (
            self._normalize_retry_policy(retry_policy if retry_policy is not None else retry)
            if retry_policy is not None or retry is not None else None
        )
        self._worker_now: int | None = None

    @staticmethod
    def _normalize_resource_policy(raw: Any = None) -> dict[str, int]:
        """Validate optional queue/knowledge/logical-work ceilings.

        Zero disables a limit.  Unknown fields fail closed so a typo cannot
        silently remove backpressure.  These are host policy values, not
        environment reads or process-wide mutable globals.
        """
        policy = dict(DEFAULT_RESOURCE_POLICY)
        if raw is None:
            return policy
        values = require_object(raw, "/payload/resource_policy")
        for key, value in values.items():
            canonical = RESOURCE_POLICY_ALIASES.get(key, key)
            if canonical not in policy:
                raise StableError(
                    "BUDGET_FIELD_UNKNOWN", "unknown resource policy field",
                    f"/payload/resource_policy/{key}", details={"allowed": sorted(policy)},
                )
            maximum = 10_000_000_000 if canonical in {"max_knowledge_bytes", "max_logical_work", "max_logical_time"} else 1_000_000
            policy[canonical] = integer(
                value, name=canonical, path=f"/payload/resource_policy/{key}",
                minimum=0, maximum=maximum,
            )
        return policy

    def _logical_now(self, now: int | None = None, *, required: bool = True) -> int:
        """Resolve injected logical time without consulting the system clock.

        Compatibility mode uses logical zero when omitted.  ``strict_context``
        raises ``MISSING_CONTEXT`` for mutating calls that need time; pure
        projections pass ``required=False`` and retain logical-zero display
        semantics.
        """
        value = self._now_context if now is None else now
        if callable(value):
            value = value()
        if value is None:
            if self._strict_context and required:
                error = missing_context_error("now", "/payload/now", reason="not_injected")
                error.details["default_policy"] = "logical_zero_if_not_strict"
                raise error
            value = 0
        return integer(value, name="now", path="/payload/now", minimum=0)

    def _new_id(
        self,
        family: str,
        *,
        sequence: int,
        logical_now: int | None = None,
        task_id: str | None = None,
        extra: dict[str, Any] | None = None,
        context_sequence: int | None = None,
    ) -> str:
        """Generate one canonical UID, honoring explicit test ID sources."""
        tick = self._logical_now(logical_now)
        if self._id_sequence is not None and family == "message":
            try:
                return require_string(next(self._id_sequence), f"/payload/{family}_id", allow_empty=False)
            except StopIteration:
                if self._strict_context:
                    raise missing_context_error(
                        "id_sequence", "/payload/id_sequence", reason=f"exhausted:{family}",
                    ) from None
                raise StableError("INPUT_INVALID", "injected id_sequence exhausted", "/payload/id_sequence") from None
        context = {
            "id_version": ID_VERSION,
            "family": family,
            "now": tick,
            "sequence": sequence if context_sequence is None else context_sequence,
            "canonical_sequence": sequence,
            "host": self._host,
            "time_base": self._id_time_base,
            "task_id": task_id,
            **(extra or {}),
        }
        if self._id_factory is not None and family == "message":
            # Preserve the exact historical factory context and return value
            # for queue messages; canonical UID is added separately below.
            return require_string(self._id_factory(clone(context)), "/payload/message_id", allow_empty=False)
        return self._identity.next(family, now=tick, sequence=sequence)

    def _durable_id_sequence(self, family: str, candidate: int = 1) -> int:
        """Return a root-wide monotonic sequence for one ID family.

        Queue submission and task mutation run under the same root lock.  The
        scan includes other queues/tasks, preventing independently reset local
        sequences from producing identical UIDs in different queues/tasks.
        Cross-host atomicity still depends on the shared filesystem's lock
        semantics and is not claimed beyond that boundary.
        """
        maximum = max(0, integer(candidate, name="sequence", minimum=0))
        existing_count = 0
        values: list[Any] = []
        if family == "message":
            for queue_name in QUEUES:
                messages, _ = self._load_queue(queue_name)
                existing_count += len(messages)
                for message in messages.values():
                    values.extend((message.get("message_uid"), message.get("message_id")))
        else:
            tasks = self._load_tasks()
            for task in tasks.values():
                extensions = self._extensions(task)
                if family == "task":
                    existing_count += 1
                    values.append(task.get("task_id"))
                    values.append(extensions.get("task_uid"))
                elif family == "run":
                    existing_count += 1
                    values.extend((extensions.get("run_uid"), extensions.get("run_id")))
                elif family == "trajectory":
                    existing_count += 1
                    values.extend((extensions.get("trajectory_uid"), extensions.get("trajectory_id")))
                elif family == "step":
                    existing_count += 1
                    values.append(extensions.get("step_uid"))
                    plan = extensions.get("worker_plan")
                    if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
                        existing_count += len(plan["steps"])
                        values.extend(step.get("step_uid") for step in plan["steps"] if isinstance(step, dict))
                elif family == "effect":
                    effects = [*(task.get("pending_effects") or []), *(task.get("completed_effects") or [])]
                    existing_count += len(effects)
                    for effect in effects:
                        if isinstance(effect, dict):
                            values.append(effect.get("effect_id"))
                elif family == "event":
                    existing_count += len(extensions.get("event_log", []) or [])
                    values.append(extensions.get("event_position"))
        maximum = max(maximum, existing_count)
        for value in values:
            parsed = parse_canonical_id(value) if isinstance(value, str) else None
            if parsed is not None and parsed["family"] == family:
                maximum = max(maximum, parsed["sequence"])
            elif family == "event" and isinstance(value, int):
                maximum = max(maximum, value)
        return maximum + 1

    def _new_message_id(
        self, queue: str, sequence: int, message_type: str, task_id: str | None,
        logical_now: int | None = None, *, canonical_sequence: int | None = None,
    ) -> str:
        """Build a caller-injectable queue message identifier.

        ``message_id`` remains a compatibility/business ID.  New messages also
        receive ``message_uid`` using the versioned canonical rule.
        """
        return self._new_id(
            "message", sequence=sequence if canonical_sequence is None else canonical_sequence,
            logical_now=logical_now, task_id=task_id, context_sequence=sequence,
            extra={"queue": queue, "message_type": message_type, "queue_sequence": sequence},
        )

    def _new_task_id(self, sequence: int, logical_now: int | None = None) -> str:
        """Generate a canonical task UID for submissions without explicit ID."""
        return self._new_id("task", sequence=sequence, logical_now=logical_now)

    def _new_effect_id(self, task: dict[str, Any], effect_sequence: int) -> str:
        """Generate a canonical effect ID linked to its task/step/run."""
        return self._new_id(
            "effect", sequence=self._durable_id_sequence("effect", effect_sequence), task_id=task["task_id"],
            logical_now=self._meta(task, "current_logical_time", self._meta(task, "created_at", 0)),
            extra={"step_id": task.get("step_id"), "run_id": self._task_run_id(task), "effect_sequence": effect_sequence},
        )

    @staticmethod
    def _task_run_id(task: dict[str, Any]) -> str:
        """Return the stable compatibility run ID for one task."""
        return TaskEngine._meta(task, "worker_run_id") or f"run-{task['task_id']}"

    def _context_descriptor(self) -> dict[str, Any]:
        """Describe deterministic context policies without exposing secrets."""
        return {
            "id_version": ID_VERSION,
            "time_source": "injected_now",
            "time_base": self._id_time_base,
            "default_now": None if self._strict_context else 0,
            "strict_context": self._strict_context,
            "host": self._host,
            "id_sequence": "injected" if self._id_sequence is not None else "monotonic_generator",
            "random_source": "seeded_adapter" if self.random is not None else "prohibited_not_consumed",
            "system_clock_reads": False,
            "global_random_reads": False,
            "cross_host_coordination": "same_root_fcntl_only; shared-filesystem/object-store atomicity is not proven",
        }

    @staticmethod
    def _route_category(message_type: str, capability: str | None = None, action: str | None = None) -> dict[str, str]:
        """Return one of the eight task/execution × object-type route groups."""
        capability = str(capability or ("task" if message_type == "task.submit" else "execution"))
        if message_type == "task.submit":
            major, object_type, default_action = "task", "logic", "submit"
        elif message_type == "execution.decompose":
            major, object_type, default_action = "task", "logic", "decompose"
        elif message_type == "execution.step":
            major, object_type, default_action = "execution", "logic", "execute"
            if capability in {"segment", "segmentation", "text.segment", "frequency"}:
                object_type = "rule"
                default_action = "match"
            elif capability.startswith("spacetime.") or capability in {"guard", "add", "subtract", "move", "cross_dimension", "penetrate", "merge", "intersect"}:
                object_type = "knowledge"
                default_action = "compute"
        else:
            major, object_type, default_action = "task", "logic", message_type.split(".")[-1]
        return {"major": major, "object_type": object_type, "capability": capability, "action": str(action or default_action)}

    @staticmethod
    def _validate_category(category: Any) -> dict[str, str] | None:
        """Validate caller-supplied routing metadata without changing payloads."""
        if category is None:
            return None
        category = require_object(category, "/payload/category")
        for key, allowed in (("major", ROUTE_MAJORS), ("object_type", ROUTE_OBJECT_TYPES)):
            value = require_string(category.get(key), f"/payload/category/{key}", allow_empty=False)
            if value not in allowed:
                raise StableError("INPUT_INVALID", "invalid queue routing category", f"/payload/category/{key}", details={"allowed": sorted(allowed), "reason": "bad_route"})
        capability = require_string(category.get("capability"), "/payload/category/capability", allow_empty=False)
        action = require_string(category.get("action"), "/payload/category/action", allow_empty=False)
        return {"major": category["major"], "object_type": category["object_type"], "capability": capability, "action": action}

    @contextmanager
    def _lock(self) -> Iterator[None]:
        """Serialize queue sequence assignment and task transitions."""
        with exclusive_file_lock(self.root / ".engine.lock"):
            yield

    @staticmethod
    def _queue_name(queue: str) -> str:
        """Normalize and validate a logical queue name."""
        name = QUEUE_ALIASES.get(queue, queue)
        if name not in QUEUES:
            raise StableError("QUEUE_UNKNOWN", "queue must be message_queue or execution_queue", "/queue")
        return name

    def _queue_path(self, queue: str) -> Path:
        """Return one queue's append-only event path."""
        return self.root / f"{queue}.jsonl"

    def _load_queue(self, queue: str) -> tuple[dict[str, dict[str, Any]], int]:
        """Fold queue events into messages and return last event sequence."""
        queue = self._queue_name(queue)
        path = self._queue_path(queue)
        messages: dict[str, dict[str, Any]] = {}
        last_event = 0
        if not path.exists():
            return messages, last_event
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    event = parse_json(line)
                except StableError as exc:
                    raise StableError("QUEUE_CORRUPT", "queue event log is damaged", f"/{queue}/{line_number}", retryable=True) from exc
                if not isinstance(event, dict) or event.get("queue") != queue:
                    raise StableError("QUEUE_CORRUPT", "queue event has wrong queue", f"/{queue}/{line_number}")
                last_event = max(last_event, integer(event.get("event_seq", 0), minimum=0))
                kind = event.get("event_type")
                message = event.get("message")
                if kind == "submit" and isinstance(message, dict):
                    messages[message["message_id"]] = clone(message)
                elif kind == "restore" and isinstance(message, dict) and isinstance(message.get("messages"), list):
                    for restored in message["messages"]:
                        if isinstance(restored, dict) and restored.get("message_id") in messages:
                            messages[restored["message_id"]] = clone(restored)
                elif kind in {"claim", "ack", "recover", "cancel"} and isinstance(message, dict):
                    if message["message_id"] in messages:
                        current = messages[message["message_id"]]
                        current.update(clone(message))
        return messages, last_event

    def _append_event(self, queue: str, event_type: str, message: dict[str, Any]) -> None:
        """Append one queue state transition with a monotonic event sequence."""
        _, last_event = self._load_queue(queue)
        event = {"schema_version": SCHEMA_VERSION, "queue": queue, "event_seq": last_event + 1, "event_type": event_type, "message": clone(message)}
        path = self._queue_path(queue)
        self.store._append_line(path, canonical_json(event))

    def queue_submit(self, queue: str, message: dict[str, Any]) -> dict[str, Any]:
        """Submit a standard queue message with idempotency conflict detection."""
        queue = self._queue_name(queue)
        message = require_object(message, "/payload")
        reject_secret_fields(message, "/payload")
        with self._lock():
            result = self._queue_submit_locked(queue, message, check_capacity=True)
        return result

    def _queue_priority(self, message: dict[str, Any], now: int) -> tuple[int, int, int]:
        """Return deterministic aged priority, original priority and wait.

        A queued message gains at most ``starvation_priority_boost`` points;
        same-effective-priority messages still use submission sequence.  Leased
        messages are not aged because they are no longer waiting for selection.
        """
        original = integer(message.get("priority", 0), minimum=-1_000_000, maximum=1_000_000)
        created = integer(message.get("logical_time", 0), minimum=0)
        waited = max(0, now - created) if message.get("status") == "queued" else 0
        after = self._resource_policy["starvation_after"]
        maximum_boost = self._resource_policy["starvation_priority_boost"]
        boost = min(maximum_boost, waited // after) if after > 0 else 0
        return original + boost, original, waited

    def _check_queue_capacity_locked(self, queue: str) -> None:
        """Reject a new active message before appending when a bound is full."""
        messages, _ = self._load_queue(queue)
        active = [item for item in messages.values() if item.get("status") in {"queued", "leased"}]
        ready = [item for item in active if item.get("status") == "queued"]
        depth_limit = self._resource_policy["max_queue_depth"]
        ready_limit = self._resource_policy["max_ready_per_queue"]
        if depth_limit and len(active) >= depth_limit:
            raise StableError(
                "LIMIT_EXCEEDED", "queue active-message capacity exhausted",
                f"/payload/resource_policy/max_queue_depth",
                details={"resource": "queue_depth", "queue": queue, "active": len(active), "limit": depth_limit, "policy": "reject_new_submission"},
            )
        if ready_limit and len(ready) >= ready_limit:
            raise StableError(
                "LIMIT_EXCEEDED", "queue ready-message capacity exhausted; apply backpressure",
                "/payload/resource_policy/max_ready_per_queue",
                details={"resource": "ready_queue", "queue": queue, "ready": len(ready), "limit": ready_limit, "policy": "busy_reject_before_append"},
            )

    def _queue_submit_locked(self, queue: str, message: dict[str, Any], *, check_capacity: bool = False) -> dict[str, Any]:
        """Submit while the engine lock is already held.

        Public submissions opt into admission control.  Internal retry/step
        creation defaults to no new queue-depth rejection after a task has
        already been accepted; task step/effect budgets remain authoritative.
        """
        messages, _ = self._load_queue(queue)
        idem = message.get("idempotency_key")
        fingerprint_source = {key: value for key, value in message.items() if key not in {
            "id", "message_id", "message_uid", "canonical_sequence", "sequence",
            "submitted_at", "logical_time", "now", "created_at", "host",
            "lease_expires_at", "lease_token", "task_uid", "root_task_uid",
            "parent_task_uid", "step_uid", "parent_step_id", "parent_step_uid",
            "run_uid", "trajectory_id", "trajectory_uid",
        }}
        fingerprint = content_hash(fingerprint_source)
        if idem is not None:
            for existing in messages.values():
                if existing.get("idempotency_key") == idem:
                    if existing.get("content_fingerprint") != fingerprint:
                        raise StableError("IDEMPOTENCY_CONFLICT", "same idempotency key has different content", "/payload/idempotency_key", details={"message_id": existing["message_id"]})
                    return {**clone(existing), "duplicate": True}
        sequence = max((item["sequence"] for item in messages.values()), default=0) + 1
        message_type = str(message.get("message_type", "task.submit"))
        task_id = message.get("task_id")
        logical_now = self._logical_now(message.get("logical_time", message.get("now")))
        explicit_id = message.get("message_id") or message.get("id")
        canonical_sequence = self._durable_id_sequence("message", sequence)
        if explicit_id:
            message_id = require_string(explicit_id, "/payload/message_id", allow_empty=False)
        else:
            message_id = self._new_message_id(
                queue, sequence, message_type, str(task_id) if task_id is not None else None,
                logical_now, canonical_sequence=canonical_sequence,
            )
        if message_id in messages:
            existing = messages[message_id]
            if existing.get("content_fingerprint") == fingerprint:
                return {**clone(existing), "duplicate": True}
            raise StableError("MESSAGE_ID_CONFLICT", "message_id already exists with different content", "/payload/message_id")
        # Duplicate redelivery must remain idempotent even when the queue is
        # full; only a genuinely new public submission is subject to
        # backpressure.  Internal continuation messages use task budgets.
        if check_capacity:
            self._check_queue_capacity_locked(queue)
        priority = integer(message.get("priority", 0), name="priority", path="/payload/priority", minimum=-1_000_000, maximum=1_000_000)
        normalized = clone(message)
        capability = normalized.get("capability")
        if capability is None and isinstance(normalized.get("payload"), dict):
            capability = normalized["payload"].get("capability")
        category = self._validate_category(normalized.get("category")) or self._route_category(message_type, str(capability) if capability is not None else None)
        message_host = require_string(normalized.get("host", self._host), "/payload/host", allow_empty=False)
        run_id = normalized.get("run_id") or (f"run-{task_id}" if task_id is not None else None)
        message_uid = normalized.get("message_uid")
        if message_uid is None:
            # An injected legacy id_sequence/id_factory controls message_id;
            # it must not force all such messages to share one canonical UID.
            message_uid = self._identity.next(
                "message", now=logical_now,
                sequence=(
                    self._durable_id_sequence("message", sequence)
                    if self._id_sequence is not None or self._id_factory is not None
                    else integer(normalized.get("canonical_sequence", sequence), minimum=1)
                ),
            )
        elif not isinstance(message_uid, str) or not message_uid:
            raise StableError("FIELD_TYPE_INVALID", "message_uid must be a nonempty string", "/payload/message_uid")
        for existing in messages.values():
            if existing.get("message_uid") == message_uid and existing.get("message_id") != message_id:
                raise StableError(
                    "MESSAGE_ID_CONFLICT", "message_uid already exists for another message",
                    "/payload/message_uid", details={"message_id": existing.get("message_id")},
                )
        normalized.update({
            "schema_version": normalized.get("schema_version", SCHEMA_VERSION),
            "id_version": normalized.get("id_version", ID_VERSION),
            "kind": normalized.get("kind", "queue.message"),
            "message_id": message_id,
            "message_uid": message_uid,
            "canonical_sequence": canonical_sequence,
            "id": normalized.get("id", message_id),
            "queue": queue,
            "sequence": sequence,
            "priority": priority,
            "status": "queued",
            "attempt": 0,
            "content_fingerprint": fingerprint,
            "message_type": message_type,
            "category": category,
            "sender": normalized.get("sender", "task_engine" if queue == "execution_queue" else "api"),
            "target_engine": normalized.get("target_engine", "execution_engine" if queue == "execution_queue" else "task_engine"),
            "run_id": run_id,
            "run_uid": normalized.get("run_uid") or (run_id if parse_canonical_id(str(run_id)) else None),
            "step_uid": normalized.get("step_uid"),
            "trajectory_id": normalized.get("trajectory_id"),
            "logical_time": logical_now,
            "created_at": normalized.get("created_at", f"logical:{logical_now}"),
            "host": message_host,
        })
        normalized.setdefault("task_id", None)
        normalized.setdefault("root_task_id", normalized.get("task_id"))
        normalized.setdefault("parent_message_id", None)
        self._append_event(queue, "submit", normalized)
        return {**clone(normalized), "duplicate": False}

    def queue_claim(self, queue: str, worker: str = "local", limit: int = 1, lease_seconds: int = 60, now: int | None = None) -> dict[str, Any]:
        """Claim up to ``limit`` available messages by priority then sequence."""
        queue = self._queue_name(queue)
        worker = require_string(worker, "/payload/worker", allow_empty=False)
        limit = integer(limit, name="limit", path="/payload/limit", minimum=1, maximum=1000)
        lease_seconds = integer(lease_seconds, name="lease_seconds", path="/payload/lease_seconds", minimum=1)
        now = self._logical_now(now)
        with self._lock():
            claimed = self._queue_claim_locked(queue, worker=worker, limit=limit, lease_seconds=lease_seconds, now=now)
        return {"queue": queue, "messages": claimed, "count": len(claimed), "worker": worker, "now": now}

    def _queue_claim_locked(self, queue: str, *, worker: str, limit: int, lease_seconds: int, now: int) -> list[dict[str, Any]]:
        """Claim messages while the engine lock is already held."""
        self._recover_expired_locked(queue, now, reason="lease_expired")
        messages, _ = self._load_queue(queue)
        tasks = self._load_tasks() if queue == "execution_queue" else {}
        available = [
            item for item in messages.values()
            if item["status"] == "queued"
            and (queue != "execution_queue" or self._queue_message_retry_due(item, tasks, now))
        ]
        now_value = integer(now, name="now", path="/payload/now", minimum=0)
        available.sort(key=lambda item: (-self._queue_priority(item, now_value)[0], item["sequence"], item["message_id"]))
        claimed = []
        return self._claim_selected_locked(queue, available[:limit], worker=worker, lease_seconds=lease_seconds, now=now)

    def _claim_selected_locked(self, queue: str, selected: list[dict[str, Any]], *, worker: str, lease_seconds: int, now: int) -> list[dict[str, Any]]:
        """Append claim events for an already ordered eligible selection."""
        claimed = []
        for message in selected:
            attempt = message.get("attempt", 0) + 1
            token = content_hash({"message_id": message["message_id"], "attempt": attempt, "worker": worker})[:32]
            category = message.get("category") or self._route_category(str(message.get("message_type", "task.submit")), message.get("capability"))
            update = {
                "message_id": message["message_id"], "status": "leased", "worker": worker,
                "attempt": attempt, "lease_expires_at": now + lease_seconds, "lease_token": token,
                "run_id": message.get("run_id"), "task_id": message.get("task_id"),
                "step_id": message.get("step_id"), "category": clone(category),
            }
            self._append_event(queue, "claim", update)
            claimed.append({**clone(message), **update})
        return claimed

    def queue_ack(self, queue: str, message_id: str, lease_token: str | None = None, receipt: Any = None) -> dict[str, Any]:
        """Acknowledge a leased message; an already-acked message is idempotent."""
        queue = self._queue_name(queue)
        with self._lock():
            return self._queue_ack_locked(queue, message_id, lease_token, receipt)

    def _queue_ack_locked(self, queue: str, message_id: str, lease_token: str | None = None, receipt: Any = None) -> dict[str, Any]:
        """Acknowledge while the engine lock is already held."""
        messages, _ = self._load_queue(queue)
        if message_id not in messages:
            raise StableError("MESSAGE_NOT_FOUND", "message does not exist", "/payload/message_id")
        message = messages[message_id]
        if message["status"] == "acked":
            return {"message_id": message_id, "status": "acked", "duplicate": True, "applied": False}
        if message["status"] == "cancelled":
            # An operator can cancel a leased delivery while its handler is
            # running.  Its eventual ack is a benign replay, not a state error.
            return {"message_id": message_id, "status": "cancelled", "duplicate": True, "applied": False}
        if message["status"] != "leased":
            raise StableError("MESSAGE_STATE_INVALID", "only a leased message can be acknowledged", "/payload/message_id", details={"status": message["status"]})
        if message.get("lease_token") != lease_token:
            raise StableError("LEASE_TOKEN_INVALID", "lease token does not match current delivery", "/payload/lease_token", retryable=True)
        update = {
            "message_id": message_id, "status": "acked", "acked": True,
            "receipt": clone(receipt) if receipt is not None else None,
            "run_id": message.get("run_id"), "task_id": message.get("task_id"),
            "step_id": message.get("step_id"), "category": clone(message.get("category")),
        }
        self._append_event(queue, "ack", update)
        return {"message_id": message_id, "status": "acked", "duplicate": False, "applied": True}

    def queue_recover(self, queue: str, now: int | None = None, message_ids: list[str] | None = None, reason: str = "manual") -> dict[str, Any]:
        """Requeue expired leases or explicitly named leased messages."""
        queue = self._queue_name(queue)
        now = self._logical_now(now)
        with self._lock():
            recovered = self._recover_expired_locked(queue, now, message_ids=message_ids, reason=reason if message_ids else "lease_expired")
        return {"queue": queue, "recovered": recovered, "count": len(recovered), "now": now}

    def _recover_expired_locked(self, queue: str, now: int, *, message_ids: list[str] | None = None, reason: str) -> list[dict[str, Any]]:
        """Append recover events for expired or selected leased messages."""
        messages, _ = self._load_queue(queue)
        recovered = []
        for message in sorted(messages.values(), key=lambda item: item["sequence"]):
            if message["status"] != "leased":
                continue
            selected = message["message_id"] in message_ids if message_ids is not None else int(message.get("lease_expires_at", 0)) <= now
            if not selected:
                continue
            update = {"message_id": message["message_id"], "status": "queued", "worker": None, "lease_token": None, "lease_expires_at": None, "last_recovery_reason": reason, "recovery_count": message.get("recovery_count", 0) + 1}
            self._append_event(queue, "recover", update)
            recovered.append({"message_id": message["message_id"], "sequence": message["sequence"], "reason": reason, "attempt": message.get("attempt", 0)})
        return recovered

    def queue_view(self, queue: str, *, include_events: bool = True, now: int | None = None) -> dict[str, Any]:
        """Return deterministic queue messages, commands and event order.

        Message order is priority then submission sequence.  ``events`` uses
        the physical append order (``event_seq``), so a host can render the
        submit → claim → ack/recover history independently of priority order.
        Lease tokens are control secrets and are never exposed by a view.
        """
        queue = self._queue_name(queue)
        messages, last_event = self._load_queue(queue)
        view_now = self._logical_now(now, required=False)
        ordered = sorted(messages.values(), key=lambda item: (-self._queue_priority(item, view_now)[0], item["sequence"], item["message_id"]))
        safe_messages = []
        for message in ordered:
            safe = self._public_safe(clone(message))
            effective_priority, original_priority, waited = self._queue_priority(message, view_now)
            if self._resource_policy["starvation_after"] > 0:
                safe.update({
                    "effective_priority": effective_priority,
                    "original_priority": original_priority,
                    "waited_logical_time": waited,
                    "starvation_aging_enabled": True,
                })
            # Redaction still leaves a ``<redacted>`` marker; queue views must
            # omit the lease capability altogether.
            safe.pop("lease_token", None)
            commands = ["queue.view"]
            if message.get("status") == "queued":
                commands.append("queue.claim")
            elif message.get("status") == "leased":
                commands.extend(["queue.ack", "queue.recover"])
            safe["available_commands"] = commands
            safe["commands"] = list(commands)
            safe_messages.append(safe)
        events: list[dict[str, Any]] = []
        path = self._queue_path(queue)
        if include_events and path.exists():
            submissions: dict[str, dict[str, Any]] = {}
            with path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        continue
                    raw_event = parse_json(line)
                    message = raw_event.get("message") if isinstance(raw_event.get("message"), dict) else {}
                    if raw_event.get("event_type") == "submit":
                        submissions[message.get("message_id")] = clone(message)
                    message_ids = (
                        [item.get("message_id") for item in message.get("messages", []) if isinstance(item, dict)]
                        if raw_event.get("event_type") == "restore"
                        else [message.get("message_id")]
                    )
                    primary_id = message_ids[0] if message_ids else None
                    base = submissions.get(primary_id, {})
                    projection = self._public_safe({
                        "event_seq": raw_event.get("event_seq"),
                        "queue": queue,
                        "event_type": raw_event.get("event_type"),
                        "message_id": primary_id,
                        "message_ids": message_ids,
                        "message_type": message.get("message_type") or base.get("message_type"),
                        "sequence": message.get("sequence") or base.get("sequence"),
                        "task_id": message.get("task_id") or base.get("task_id"),
                        "task_uid": message.get("task_uid") or base.get("task_uid"),
                        "message_uid": message.get("message_uid") or base.get("message_uid"),
                        "root_task_id": message.get("root_task_id") or base.get("root_task_id"),
                        "root_task_uid": message.get("root_task_uid") or base.get("root_task_uid"),
                        "step_id": message.get("step_id") or base.get("step_id"),
                        "step_uid": message.get("step_uid") or base.get("step_uid"),
                        "run_id": message.get("run_id") or base.get("run_id"),
                        "run_uid": message.get("run_uid") or base.get("run_uid"),
                        "trajectory_id": message.get("trajectory_id") or base.get("trajectory_id"),
                        "trajectory_uid": message.get("trajectory_uid") or base.get("trajectory_uid"),
                        "parent_message_id": message.get("parent_message_id") or base.get("parent_message_id"),
                        "status": message.get("status"),
                        "attempt": message.get("attempt"),
                        "reason": message.get("reason") or message.get("last_recovery_reason"),
                    })
                    events.append(projection)
        events.sort(key=lambda item: integer(item["event_seq"], minimum=0))
        return {
            "queue": queue,
            "event_seq": last_event,
            "messages": safe_messages,
            "count": len(safe_messages),
            "ready_count": sum(item["status"] == "queued" for item in ordered),
            "leased_count": sum(item["status"] == "leased" for item in ordered),
            "acked_count": sum(item["status"] == "acked" for item in ordered),
            "events": events,
            "event_sequence": events,
            "message_order": "aged_effective_priority_desc,sequence_asc,message_id_asc" if self._resource_policy["starvation_after"] > 0 else "priority_desc,sequence_asc,message_id_asc",
            "event_order": "event_seq_asc",
            **({
                "logical_now": view_now,
                "resource_policy": clone(self._resource_policy),
                "capacity": {
                    "active": sum(item["status"] in {"queued", "leased"} for item in messages.values()),
                    "queued": sum(item["status"] == "queued" for item in messages.values()),
                    "max_queue_depth": self._resource_policy["max_queue_depth"],
                    "max_ready_per_queue": self._resource_policy["max_ready_per_queue"],
                    "admission_policy": "reject_new_message_before_event_append; duplicate_replays_still_idempotent",
                },
            } if self._resource_policy != DEFAULT_RESOURCE_POLICY else {}),
            "available_commands": ["queue.view", "queue.claim", "queue.recover"],
        }

    def _load_tasks(self) -> dict[str, dict[str, Any]]:
        """Read all task snapshots; task counts are small and disk is authoritative."""
        if not self.tasks_path.exists():
            return {}
        value = parse_json(self.tasks_path.read_text(encoding="utf-8"))
        tasks = require_object(value, "/tasks")
        for task in tasks.values():
            if isinstance(task, dict):
                TaskEngine._normalize_loaded_task(task)
        return tasks

    @staticmethod
    def _normalize_loaded_task(task: dict[str, Any]) -> None:
        """Migrate recovery metadata without discarding legacy memory objects."""
        extensions = TaskEngine._extensions(task)
        # Identity fields are additive extensions because the closed task
        # schema does not declare top-level UID properties.  Explicit legacy
        # IDs are preserved; deterministic content-derived UIDs make migration
        # independent of now/id/random injection.
        task_id = str(task.get("task_id", ""))
        run_id = extensions.get("run_id") or extensions.get("worker_run_id") or task.get("run_id") or f"run-{task_id}"
        extensions.setdefault("run_id", run_id)
        if not extensions.get("task_uid"):
            extensions["task_uid"] = task_id if parse_canonical_id(task_id) else migration_uid("task", task_id)
        if not extensions.get("run_uid"):
            extensions["run_uid"] = run_id if parse_canonical_id(str(run_id)) else migration_uid("run", run_id)
        extensions.setdefault("trajectory_id", f"trajectory-{task_id}")
        if not extensions.get("trajectory_uid"):
            extensions["trajectory_uid"] = migration_uid("trajectory", str(extensions["trajectory_id"]))
        if not extensions.get("step_uid"):
            extensions["step_uid"] = migration_uid("step", f"{task_id}:{task.get('step_id', 'step-1')}")
        extensions.setdefault("latest_step_uid", extensions.get("step_uid"))
        identity = extensions.setdefault("identity", {})
        if isinstance(identity, dict):
            identity.setdefault("id_version", ID_VERSION)
            identity.setdefault("task_uid", extensions.get("task_uid"))
            identity.setdefault("run_id", run_id)
            identity.setdefault("run_uid", extensions.get("run_uid"))
            identity.setdefault("trajectory_id", extensions.get("trajectory_id"))
            identity.setdefault("trajectory_uid", extensions.get("trajectory_uid"))
            identity.setdefault("step_uid", extensions.get("step_uid"))
        extensions.setdefault("event_log", [])
        extensions.setdefault("event_position", len(extensions["event_log"]))
        for key in (
            "active_correction_id", "current_memory_ref", "current_result_id",
            "current_checkpoint_ref", "current_attempt_id", "current_attempt_status",
            "last_recomputed_correction_id", "last_correction_id", "last_correction",
            "result_version", "step_version", "versions",
        ):
            if key in task:
                extensions.setdefault(key, task.pop(key))
        for key in ("result_history", "checkpoint_history"):
            if key in task:
                extensions.setdefault(key, clone(task.pop(key)))
        records = extensions.setdefault("memory_ref_records", [])
        memory_ids = task.setdefault("memory_refs", [])
        normalized_ids: list[str] = []
        for current in list(memory_ids):
            if isinstance(current, dict):
                if not any(TaskEngine._same_memory_ref(item, current) for item in records):
                    records.append(clone(current))
                memory_id = str(current.get("record_id") or current.get("memory_id") or current.get("received_seq"))
            else:
                memory_id = str(current)
            if memory_id not in normalized_ids:
                normalized_ids.append(memory_id)
        task["memory_refs"] = normalized_ids
        invalidated_records = extensions.setdefault("invalidated_memory_records", [])
        invalidated_ids: list[str] = []
        for current in list(task.get("invalidated_memory_refs", [])):
            if isinstance(current, dict):
                ref = current.get("memory_ref") if isinstance(current.get("memory_ref"), dict) else current
                if not any(TaskEngine._same_memory_ref(item.get("memory_ref"), ref) for item in invalidated_records):
                    invalidated_records.append(clone(current))
                invalidated_id = str(ref.get("record_id") or ref.get("memory_id") or ref.get("received_seq"))
            else:
                invalidated_id = str(current)
            if invalidated_id not in invalidated_ids:
                invalidated_ids.append(invalidated_id)
        task["invalidated_memory_refs"] = invalidated_ids
        for collection in ("pending_effects", "completed_effects"):
            for effect in task.get(collection) or []:
                TaskEngine._normalize_effect_record(effect)

    def _save_tasks(self, tasks: dict[str, dict[str, Any]]) -> None:
        """Atomically replace the task snapshot map.

        Each changed task appends one full state frame to its existing
        ``extensions.event_log``.  The frame omits only the log itself, which
        keeps the log append-only and avoids recursively embedding prior logs.
        This is task history, not a separate event file or an authoritative
        queue replacement.
        """
        event_uid_sequence = 0
        for existing_task in tasks.values():
            if not isinstance(existing_task, dict):
                continue
            existing_extensions = existing_task.get("extensions") if isinstance(existing_task.get("extensions"), dict) else {}
            for existing_event in existing_extensions.get("event_log", []) or []:
                if isinstance(existing_event, dict):
                    parsed = parse_canonical_id(existing_event.get("event_uid"))
                    if parsed is not None and parsed["family"] == "event":
                        event_uid_sequence = max(event_uid_sequence, parsed["sequence"])
        for task in tasks.values():
            if not isinstance(task, dict):
                continue
            TaskEngine._normalize_loaded_task(task)
            extensions = self._extensions(task)
            event_log = extensions.setdefault("event_log", [])
            if not isinstance(event_log, list):
                raise StableError("CHECKPOINT_CORRUPT", "event_log must be an array", "/task/extensions/event_log")
            position = integer(extensions.get("event_position", len(event_log)), minimum=0)
            if event_log:
                last = event_log[-1] if isinstance(event_log[-1], dict) else {}
                if integer(last.get("event_seq", 0), minimum=0) > position:
                    position = integer(last["event_seq"], minimum=0)
            state = clone(task)
            state_extensions = self._extensions(state)
            state_extensions.pop("event_log", None)
            state_extensions["event_position"] = position
            unchanged = False
            if event_log and isinstance(event_log[-1], dict):
                previous_state = event_log[-1].get("state")
                unchanged = previous_state is not None and canonical_json(previous_state) == canonical_json(state)
            if not unchanged:
                position += 1
                state_extensions["event_position"] = position
                logical_time = extensions.get("current_logical_time", extensions.get("last_active_at", extensions.get("created_at", 0)))
                try:
                    logical_time = integer(logical_time, minimum=0)
                except StableError:
                    # Legacy snapshots may carry a non-integer timestamp.  The
                    # frame position is authoritative; do not invent a clock.
                    logical_time = 0
                event_uid_sequence += 1
                event = {
                    "event_seq": position,
                    "event_uid": self._identity.next(
                        "event", now=logical_time, sequence=event_uid_sequence,
                    ),
                    "event_type": "task.state_frame",
                    "task_id": task["task_id"],
                    "task_uid": extensions.get("task_uid"),
                    "root_task_id": task.get("root_task_id"),
                    "run_id": self._task_run_id(task),
                    "run_uid": extensions.get("run_uid"),
                    "step_id": task.get("step_id"),
                    "step_uid": extensions.get("step_uid"),
                    "effect_id": task.get("last_effect_id"),
                    "trajectory_id": extensions.get("trajectory_id"),
                    "trajectory_uid": extensions.get("trajectory_uid"),
                    "logical_time": logical_time,
                    "time_source": "injected_now_or_existing_task_metadata_logical_zero",
                    "state": state,
                }
                event_log.append(event)
                extensions["event_position"] = position
                retention = event_retention_policy(task)
                if retention["enabled"] and len(event_log) > retention["max_state_frames"]:
                    # Keep an exact checkpoint anchor plus the newest suffix.
                    # Removed frames remain represented by ordered audit facts;
                    # replay from a compacted position reports the missing base
                    # explicitly instead of silently fabricating state.
                    anchor = event_log[0]
                    suffix_limit = retention["max_state_frames"] - 1
                    keep = event_log[-suffix_limit:] if suffix_limit else []
                    removed = event_log[1:len(event_log) - len(keep)]
                    first_removed = integer(removed[0]["event_seq"], minimum=1)
                    last_removed = integer(removed[-1]["event_seq"], minimum=1)
                    ledger = extensions.setdefault("event_compaction", {})
                    if not isinstance(ledger, dict):
                        raise StableError("CHECKPOINT_CORRUPT", "event_compaction must be an object", "/task/extensions/event_compaction")
                    ledger["schema_version"] = "task-event-compaction-v1"
                    ledger["compacted_frame_count"] = integer(ledger.get("compacted_frame_count", 0), minimum=0) + len(removed)
                    ledger["first_compacted_seq"] = min(first_removed, integer(ledger.get("first_compacted_seq", first_removed), minimum=1))
                    ledger["last_compacted_seq"] = max(last_removed, integer(ledger.get("last_compacted_seq", last_removed), minimum=1))
                    ledger["retained_anchor_seq"] = integer(anchor["event_seq"], minimum=1)
                    ledger["retained_suffix_from_seq"] = integer(keep[0]["event_seq"], minimum=1) if keep else None
                    ledger["latest_checkpoint"] = clone(keep[-1]["state"]) if keep else clone(anchor["state"])
                    ledger["audit_facts_retained"] = ["history", "operation_events", "receipts", "memory_ref_records", "result_refs"]
                    self.event_archive_dir.mkdir(parents=True, exist_ok=True)
                    archive_name = content_hash({"task_id": task["task_id"]})
                    archive_path = self.event_archive_dir / f"{archive_name}.jsonl"
                    archived_sequences = set()
                    if archive_path.exists():
                        for line in archive_path.read_text(encoding="utf-8").splitlines():
                            if line.strip():
                                archived = parse_json(line)
                                if isinstance(archived, dict) and archived.get("event_seq") is not None:
                                    archived_sequences.add(integer(archived["event_seq"], minimum=1))
                    with archive_path.open("a", encoding="utf-8") as archive:
                        for removed_event in removed:
                            if integer(removed_event["event_seq"], minimum=1) not in archived_sequences:
                                archive.write(canonical_json(removed_event) + "\n")
                        archive.flush()
                        os.fsync(archive.fileno())
                    ledger["archive"] = {
                        "path": str(archive_path.relative_to(self.root)),
                        "format": "canonical_jsonl_state_frames",
                        "appended_event_seqs": [first_removed, last_removed],
                        "history_deleted": False,
                    }
                    event_log[:] = [anchor, *keep]
        self.root.mkdir(parents=True, exist_ok=True)
        temporary = self.root / ".tasks.tmp"
        temporary.write_text(canonical_json(tasks), encoding="utf-8")
        os.replace(temporary, self.tasks_path)

    def submit_task(
        self,
        payload: dict[str, Any],
        request_id: str | None = None,
        *,
        _source_message: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a root task and its message/execution submissions.

        Local segmentation/spacetime work executes immediately when
        ``auto_execute`` is true (the default).  External/unknown capabilities
        deterministically enter ``waiting_external`` with a host effect.
        ``_source_message`` is reserved for the queue worker so consuming an
        existing ``task.submit`` does not append a second submission message.
        """
        payload = require_object(payload, "/payload")
        reject_secret_fields(payload, "/payload")
        with self._lock():
            return self._submit_task_locked(payload, request_id, source_message=_source_message)

    def _submit_task_locked(
        self,
        payload: dict[str, Any],
        request_id: str | None = None,
        *,
        source_message: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create a task while the engine lock is already held."""
        if source_message is not None and request_id is None:
            request_id = source_message.get("request_id")
        tasks = self._load_tasks()
        fingerprint = content_hash(payload)
        idem = payload.get("idempotency_key")
        is_openai_submission = payload.get("source") == "openai" or payload.get("capability") == "openai.chat"
        if is_openai_submission:
            # Transport controls do not change provider request semantics.
            # Ignore them only for duplicate detection; the persisted task still
            # retains the exact original submission payload.
            fingerprint = content_hash({key: value for key, value in payload.items() if key not in {
                "priority", "auto_execute", "now", "logical_time", "task_id",
                "root_task_id", "parent_task_id", "parent_message_id", "step_id",
                "run_id", "trajectory_id", "request_id", "idempotency_key",
            }})
        # OpenAI-compatible hosts may retry with the same provider request ID
        # but add transport-only fields (priority, task_id, source, etc.).  The
        # request identity remains durable while the full submission payload
        # still protects against accidental reuse with different messages.
        request_identity = payload.get("request_id") or request_id
        openai_request = payload.get("openai") if isinstance(payload.get("openai"), dict) else {}
        if is_openai_submission:
            request_identity = openai_request.get("request_id") or request_identity
        if idem is None and request_identity is not None and is_openai_submission:
            idem = f"openai-request:{request_identity}"
        if idem is not None:
            for task in tasks.values():
                same_key = task.get("idempotency_key") == idem
                same_openai_request = (
                    request_identity is not None
                    and isinstance(task.get("openai"), dict)
                    and (task.get("openai") or {}).get("request_id") == request_identity
                    and (task.get("source") == "openai" or task.get("capability") == "openai.chat")
                )
                if same_key or same_openai_request:
                    if task.get("content_fingerprint") != fingerprint:
                        self.store.append_submission({"accepted": False, "request_id": request_id, "reason": "IDEMPOTENCY_CONFLICT", "idempotency_key": idem})
                        raise StableError(
                            "IDEMPOTENCY_CONFLICT", "request idempotency key has different content",
                            "/payload/idempotency_key",
                            details={"request_id": request_identity, "task_id": task.get("task_id")},
                        )
                    return {**self._task_view(task), "duplicate": True}
        source = clone(source_message) if isinstance(source_message, dict) else None
        if source is None and request_id is None:
            request_id = payload.get("request_id")
        if source is None:
            # Root task creation writes both queue messages.  Check both logical
            # queues before allocating IDs or appending either one; duplicates
            # returned above remain idempotent even when capacity is full.
            self._check_queue_capacity_locked("message_queue")
            self._check_queue_capacity_locked("execution_queue")
        number = len(tasks) + 1
        source_task_id = source.get("task_id") if source is not None else None
        created_logical_now = self._logical_now(
            payload.get("now", payload.get("logical_time", (source or {}).get("logical_time")))
        )
        explicit_task_id = payload.get("task_id") or source_task_id or request_id
        if explicit_task_id:
            # Explicit IDs are never silently rewritten; canonical UIDs are
            # attached separately when the caller supplies a legacy/business ID.
            task_id = str(payload.get("task_id") or source_task_id or f"task-{request_id}")
            task_uid = payload.get("task_uid") or (source or {}).get("task_uid")
            if task_uid is None:
                task_uid = task_id if parse_canonical_id(task_id) else self._new_task_id(
                    self._durable_id_sequence("task", number), created_logical_now,
                )
        else:
            task_id = self._new_task_id(self._durable_id_sequence("task", number), created_logical_now)
            task_uid = task_id
        if task_id in tasks:
            raise StableError("TASK_ID_CONFLICT", "task_id already exists", "/payload/task_id")
        existing_uids = {item.get("task_uid") for item in tasks.values() if isinstance(item, dict)}
        if task_uid in existing_uids:
            raise StableError("TASK_ID_CONFLICT", "task_uid already exists", "/payload/task_uid")
        root_task_id = str(payload.get("root_task_id") or (source or {}).get("root_task_id") or task_id)
        parent_task_id = payload.get("parent_task_id", (source or {}).get("parent_task_id"))
        root_task_uid = payload.get("root_task_uid") or (source or {}).get("root_task_uid")
        parent_task_uid = payload.get("parent_task_uid") or (source or {}).get("parent_task_uid")
        if root_task_uid is None and root_task_id != task_id and root_task_id in tasks:
            root_task_uid = self._meta(tasks[root_task_id], "task_uid")
        if parent_task_uid is None and parent_task_id in tasks:
            parent_task_uid = self._meta(tasks[parent_task_id], "task_uid")
        run_id = str(payload.get("run_id") or (source or {}).get("run_id") or f"run-{task_id}")
        run_uid = payload.get("run_uid") or (source or {}).get("run_uid")
        if run_uid is None and parse_canonical_id(run_id):
            run_uid = run_id
        if run_uid is None:
            run_uid = self._identity.next("run", now=created_logical_now, sequence=self._durable_id_sequence("run", number))
        trajectory_id = payload.get("trajectory_id") or (source or {}).get("trajectory_id") or f"trajectory-{task_id}"
        trajectory_uid = payload.get("trajectory_uid") or (source or {}).get("trajectory_uid")
        if trajectory_uid is None and parse_canonical_id(str(trajectory_id)):
            trajectory_uid = trajectory_id
        if trajectory_uid is None:
            trajectory_uid = self._identity.next("trajectory", now=created_logical_now, sequence=self._durable_id_sequence("trajectory", number))
        step_id = str(payload.get("step_id") or "step-1")
        step_uid = payload.get("step_uid") or (source or {}).get("step_uid")
        if step_uid is None:
            step_uid = self._identity.next("step", now=created_logical_now, sequence=self._durable_id_sequence("step", number))
        parent_step_id = payload.get("parent_step_id", (source or {}).get("parent_step_id"))
        correlation = {
            "id_version": ID_VERSION,
            "task_uid": task_uid,
            "root_task_uid": root_task_uid,
            "parent_task_uid": parent_task_uid,
            "run_id": run_id,
            "run_uid": run_uid,
            "trajectory_id": trajectory_id,
            "trajectory_uid": trajectory_uid,
            "step_uid": step_uid,
            "parent_step_id": parent_step_id,
            "parent_step_uid": payload.get("parent_step_uid") or (source or {}).get("parent_step_uid"),
            "host": self._host,
            "logical_time": created_logical_now,
        }
        budget = dict(DEFAULT_BUDGETS)
        supplied_budget = payload.get("budget", {})
        if supplied_budget is not None:
            supplied_budget = require_object(supplied_budget, "/payload/budget")
            for key, value in supplied_budget.items():
                if key in RETRY_POLICY_ALIASES or key in DEFAULT_RETRY_POLICY:
                    # Retry controls share the request budget object for API
                    # convenience, but live in extensions rather than the
                    # closed legacy task-budget schema.
                    continue
                if key not in budget:
                    raise StableError("BUDGET_FIELD_UNKNOWN", "unknown budget field", f"/payload/budget/{key}")
                budget[key] = integer(value, name=key, path=f"/payload/budget/{key}", minimum=0 if key == "max_total_corrections" else 1)
        request_retry = payload.get("retry_policy", payload.get("retry"))
        if request_retry is None and payload.get("timeout_steps") is not None:
            request_retry = {"timeout_steps": payload["timeout_steps"]}
        if request_retry is None:
            request_retry = self._default_retry_policy
        retry_policy = self._normalize_retry_policy(
            request_retry,
            supplied_budget=supplied_budget if isinstance(supplied_budget, dict) else None,
        )
        retry_control_enabled = (
            request_retry is not None
            or payload.get("timeout_steps") is not None
            or any(
                key in RETRY_POLICY_ALIASES or key in DEFAULT_RETRY_POLICY
                for key in (supplied_budget or {})
            )
        )
        capability = payload.get("capability", payload.get("command", payload.get("task_type", "unknown")))
        task_input = payload.get("input", payload.get("payload"))
        if task_input is None:
            controls = {
                "task_id", "root_task_id", "parent_task_id", "step_id", "budget", "capability",
                "command", "task_type", "priority", "idempotency_key", "auto_execute", "source",
                "request_id", "openai", "parent_message_id", "result_version", "step_version", "versions",
                "retry", "retry_policy", "now", "timeout_steps", "timeout_at", "attempt", "max_attempts",
                "logic_ref", "logic", "logic_recompute", "recompute", "checkpoint_ref",
            }
            task_input = {key: clone(value) for key, value in payload.items() if key not in controls}
        if isinstance(task_input, dict) and "logic_ref" not in task_input and isinstance(payload.get("logic_ref"), dict):
            # The explicit submission alias is copied into durable task input;
            # execution never consults a mutable active pointer in its place.
            task_input = {**clone(task_input), "logic_ref": clone(payload["logic_ref"])}
        if isinstance(task_input, dict) and task_input.get("logic_ref") is not None:
            # Fail closed before allocating a task ID or queue message.  This
            # performs manifest/source verification only, never module import.
            binding = task_input["logic_ref"]
            registry = self._registry_for_logic_binding(binding)
            verified = registry.verify_binding(binding, path="/payload/input/logic_ref")
            task_input["logic_ref"] = clone(verified["binding"])
        correlation["root_task_uid"] = root_task_uid or (task_uid if root_task_id == task_id else None)
        root_task_uid = correlation["root_task_uid"]
        task = {
            "schema_version": SCHEMA_VERSION,
            "task_id": task_id,
            "root_task_id": root_task_id,
            "parent_task_id": parent_task_id,
            "step_id": step_id,
            "latest_step": step_id,
            "message_id": None,
            "request_id": request_id or payload.get("request_id"),
            "task_type": payload.get("task_type", capability),
            "capability": capability,
            "input": clone(task_input),
            "openai": clone(payload["openai"]) if "openai" in payload else None,
            "state": "received",
            "history": [],
            "budget": budget,
            "counts": {"correction_attempts": 0, "supplement_attempts": 0, "external_effects": 0, "total_steps": 0, "recomputed_steps": 0, "effects": 0},
            "problem_attempts": {},
            "pending_effects": [],
            "completed_effects": [],
            "receipts": [],
            "memory_refs": [],
            "result_refs": [],
            "invalidated_memory_refs": [],
            "step_checkpoints": {},
            "completed_steps": [],
            "result": None,
            "result_status": None,
            "extensions": {
                "identity": correlation,
                "task_uid": task_uid,
                "root_task_uid": correlation["root_task_uid"],
                "parent_task_uid": correlation["parent_task_uid"],
                "step_uid": step_uid,
                "latest_step_uid": step_uid,
                "run_id": run_id,
                "run_uid": run_uid,
                "trajectory_id": trajectory_id,
                "trajectory_uid": trajectory_uid,
                "parent_step_id": parent_step_id,
                "parent_step_uid": correlation["parent_step_uid"],
                "event_log": [],
                "event_position": 0,
                "result_version": clone(payload.get("result_version")),
                "step_version": clone(payload.get("step_version", payload.get("version"))),
                "versions": clone(payload["versions"]) if isinstance(payload.get("versions"), dict) else {},
                **({"resource_policy": clone(self._resource_policy)} if self._resource_policy != DEFAULT_RESOURCE_POLICY else {}),
                **({"created_at": created_logical_now, "last_active_at": created_logical_now} if self._resource_policy["max_logical_time"] else {}),
                "logic_ref": clone(task_input.get("logic_ref")) if isinstance(task_input, dict) else None,
                "preparation_enabled": bool(
                    isinstance(task_input, dict) and task_input.get("use_preparation") is True
                ) or payload.get("prepare") is True or payload.get("use_preparation") is True,
                "active_correction_id": None,
                **({
                    "retry_policy": retry_policy,
                    "attempt": 0,
                    "retry_count": 0,
                    "next_retry_at": None,
                    "timeout_at": None,
                    "retry_history": [],
                    "operation_events": [],
                    "created_at": created_logical_now,
                    "last_active_at": created_logical_now,
                } if retry_control_enabled else {}),
            },
            "error": None,
            "terminal_error": None,
            "last_correction_fingerprint": None,
            "content_fingerprint": fingerprint,
            "idempotency_key": idem,
            "created_sequence": number,
        }
        self._transition(task, "queued", "task accepted")
        if source is not None:
            message = clone(source)
        else:
            message = self._queue_submit_locked("message_queue", {
                "message_type": "task.submit", "task_id": task_id, "task_uid": task_uid,
                "root_task_id": root_task_id, "root_task_uid": correlation["root_task_uid"],
                "parent_task_id": parent_task_id, "parent_task_uid": correlation["parent_task_uid"],
                "parent_message_id": payload.get("parent_message_id"),
                "step_id": step_id, "step_uid": step_uid,
                "run_id": run_id, "run_uid": run_uid,
                "trajectory_id": trajectory_id, "trajectory_uid": trajectory_uid,
                "request_id": request_id,
                "priority": payload.get("priority", 0), "payload": clone(payload),
                "idempotency_key": idem,
            })
        task["message_id"] = message["message_id"]
        self._set_meta(task, "message_uid", message.get("message_uid"))
        existing_execution = None
        if source is not None:
            queue_messages, _ = self._load_queue("execution_queue")
            existing_execution = next((item for item in queue_messages.values() if item.get("task_id") == task_id and item.get("message_type") == "execution.decompose"), None)
        if existing_execution is not None:
            execution = existing_execution
        else:
            execution = self._queue_submit_locked("execution_queue", {
                "message_type": "execution.decompose", "task_id": task_id, "task_uid": task_uid,
                "root_task_id": root_task_id, "root_task_uid": correlation["root_task_uid"],
                "parent_task_id": parent_task_id, "parent_task_uid": correlation["parent_task_uid"],
                "parent_message_id": message["message_id"], "step_id": step_id, "step_uid": step_uid,
                "run_id": message.get("run_id") or run_id, "run_uid": run_uid,
                "trajectory_id": trajectory_id, "trajectory_uid": trajectory_uid,
                "priority": payload.get("priority", 0),
                "payload": {"capability": capability, "input": clone(task["input"])},
                "idempotency_key": f"decompose:{task_id}",
            })
        task["execution_message_id"] = execution["message_id"]
        self._set_meta(task, "execution_message_uid", execution.get("message_uid"))
        if source is not None and source.get("task_id") is None:
            linked_source = {
                **clone(source), "task_id": task_id, "root_task_id": root_task_id,
                "run_id": message.get("run_id"), "step_id": task["step_id"],
            }
            self._append_event("message_queue", "restore", {"messages": [linked_source], "worker_link": True})
        tasks[task_id] = task
        self._save_tasks(tasks)
        self.store.append_submission({"accepted": True, "task_id": task_id, "message_id": message["message_id"], "root_task_id": root_task_id, "queue": "message_queue", "sequence": message["sequence"], "request_id": request_id, "source": payload.get("source", "api"), "idempotency_key": idem})
        duplicate = False
        response = self._task_view(task)
        if payload.get("auto_execute", True) and source is None:
            response = self._execute_locked(task_id)
        elif task["capability"] == "openai.chat" and source is None:
            self._request_external_locked(task, "external.ai.request")
            self._save_tasks(tasks)
            response = self._task_view(task)
        return {**response, "duplicate": duplicate, "message_id": message["message_id"], "execution_message_id": execution["message_id"]}

    @staticmethod
    def _normalize_retry_policy(raw: Any, *, supplied_budget: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate deterministic retry/backoff/timeout settings.

        Logical clock units are intentionally the same integer units used by
        queue leases.  Legacy ``budget.timeout_steps`` is accepted as a
        convenience alias without widening the closed task-budget schema.
        """
        policy = dict(DEFAULT_RETRY_POLICY)
        supplied_values: dict[str, Any] = {}
        for source_name, values in (("budget", supplied_budget), ("retry_policy", raw)):
            if values is None:
                continue
            value = require_object(values, f"/payload/{source_name}")
            for key, child in value.items():
                canonical = RETRY_POLICY_ALIASES.get(key, key)
                if canonical not in policy:
                    if source_name == "retry_policy":
                        raise StableError(
                            "CONFIG_FIELD_UNKNOWN", "unknown retry policy field",
                            f"/payload/retry_policy/{key}",
                            details={"allowed": sorted(policy)},
                        )
                    continue
                if canonical in supplied_values and supplied_values[canonical] != child:
                    raise StableError(
                        "CONFIG_ALIAS_CONFLICT", "conflicting retry policy aliases",
                        f"/payload/{source_name}/{key}",
                        details={"field": canonical},
                    )
                supplied_values[canonical] = child
        policy.update(supplied_values)
        for key in ("base_backoff", "max_backoff", "max_attempts"):
            minimum = 0
            policy[key] = integer(
                policy[key], name=key, path=f"/payload/retry_policy/{key}",
                minimum=minimum, maximum=1_000_000,
            )
        if policy["timeout_steps"] is not None:
            policy["timeout_steps"] = integer(
                policy["timeout_steps"], name="timeout_steps",
                path="/payload/retry_policy/timeout_steps",
                minimum=1, maximum=10_000_000,
            )
        if policy["max_backoff"] < policy["base_backoff"]:
            raise StableError(
                "CONFIG_RETRY_RANGE_INVALID",
                "max_backoff must be greater than or equal to base_backoff",
                "/payload/retry_policy/max_backoff",
            )
        return policy

    def _retry_policy(self, task: dict[str, Any]) -> dict[str, Any]:
        """Return a backward-compatible complete retry policy."""
        raw = self._meta(task, "retry_policy")
        if not isinstance(raw, dict):
            raw = {}
        return self._normalize_retry_policy(raw)

    def _retry_state(self, task: dict[str, Any]) -> dict[str, Any]:
        """Return durable attempt/backoff/timeout metadata in extensions."""
        extensions = self._extensions(task)
        extensions.setdefault("retry_policy", dict(DEFAULT_RETRY_POLICY))
        extensions.setdefault("attempt", 0)
        extensions.setdefault("retry_count", 0)
        extensions.setdefault("operation_events", [])
        history = extensions.setdefault("retry_history", [])
        if not isinstance(history, list):
            raise StableError("CHECKPOINT_CORRUPT", "retry_history must be an array", "/task/extensions/retry_history")
        return {
            "attempt": integer(extensions.get("attempt", 0), name="attempt", path="/task/extensions/attempt", minimum=0),
            "next_retry_at": extensions.get("next_retry_at"),
            "timeout_at": extensions.get("timeout_at"),
            "retry_history": history,
        }

    def _record_operation_event(self, task: dict[str, Any], event_type: str, **fields: Any) -> None:
        """Append a compact command/event fact to the task audit projection."""
        events = self._extensions(task).setdefault("operation_events", [])
        events.append({
            "event_seq": len(events) + 1,
            "event_type": event_type,
            "task_id": task["task_id"],
            "message_id": task.get("message_id"),
            "message_uid": self._meta(task, "message_uid"),
            "task_uid": self._meta(task, "task_uid"),
            "root_task_id": task.get("root_task_id"),
            "root_task_uid": self._meta(task, "root_task_uid"),
            "run_id": self._task_run_id(task),
            "run_uid": self._meta(task, "run_uid"),
            "trajectory_id": self._meta(task, "trajectory_id"),
            "trajectory_uid": self._meta(task, "trajectory_uid"),
            "step_id": task.get("step_id"),
            "step_uid": self._meta(task, "step_uid"),
            "effect_id": fields.get("effect_id") or task.get("last_effect_id"),
            "step_version": self._meta(task, "step_version"),
            "result_version": self._meta(task, "result_version"),
            "attempt": self._meta(task, "attempt", 0),
            "logical_time": fields.pop("now", self._logical_now()),
            **clone(fields),
        })

    def _transition(self, task: dict[str, Any], target: str, reason: str, message_id: str | None = None) -> None:
        """Apply one legal task state transition or reject the command."""
        source = task["state"]
        if target == source:
            return
        if target not in TRANSITIONS.get(source, set()):
            raise StableError("TASK_STATE_TRANSITION_INVALID", "illegal task state transition", "/task/state", details={"from": source, "to": target, "task_id": task["task_id"]})
        task["state"] = target
        # Keep the legacy history object shape stable for snapshots/evidence.
        entry = {
            "from": source, "to": target, "reason": reason,
            "message_id": message_id, "logical_sequence": len(task["history"]) + 1,
        }
        task["history"].append(entry)
        extensions = self._extensions(task)
        if "operation_events" in extensions:
            logical_time = integer(
                self._meta(task, "current_logical_time", self._logical_now()),
                name="logical_time", path="/task/extensions/current_logical_time", minimum=0,
            )
            events = extensions["operation_events"]
            events.append({
                "event_seq": len(events) + 1,
                "event_type": "task.state_transition",
                "task_id": task["task_id"], "task_message_id": task.get("message_id"),
                "task_uid": self._meta(task, "task_uid"),
                "root_task_id": task.get("root_task_id"),
                "root_task_uid": self._meta(task, "root_task_uid"),
                "message_uid": self._meta(task, "message_uid"),
                "run_id": self._task_run_id(task), "run_uid": self._meta(task, "run_uid"),
                "trajectory_id": self._meta(task, "trajectory_id"),
                "trajectory_uid": self._meta(task, "trajectory_uid"),
                "step_id": task.get("step_id"), "step_uid": self._meta(task, "step_uid"),
                "effect_id": task.get("last_effect_id"),
                "step_version": self._meta(task, "step_version"),
                "result_version": self._meta(task, "result_version"),
                "attempt": self._meta(task, "attempt", 0),
                "logical_time": logical_time, "time_source": "injected_now",
                "from": source, "to": target, "reason": reason,
                "message_id": message_id,
                "logical_sequence": entry["logical_sequence"],
            })

    def _retry_not_due(self, task: dict[str, Any], now: int) -> bool:
        """Return whether a scheduled backoff interval is still active."""
        next_retry_at = self._meta(task, "next_retry_at")
        return next_retry_at is not None and now < integer(
            next_retry_at, name="next_retry_at",
            path="/task/extensions/next_retry_at", minimum=0,
        )

    def _retry_wait_view(self, task: dict[str, Any], now: int) -> dict[str, Any]:
        """Project an unexecuted task whose backoff has not elapsed."""
        view = self._execution_view(task, duplicate=True, applied=False)
        view.update({
            "retry_delayed": True,
            "retry_due": False,
            "reason": "retry_not_due",
            "now": now,
            "next_retry_at": self._meta(task, "next_retry_at"),
        })
        return view

    def _begin_retry_attempt(self, task: dict[str, Any], now: int) -> None:
        """Charge one logical attempt and establish the overall deadline."""
        extensions = self._extensions(task)
        if task["state"] == "running" and extensions.get("current_attempt_status") == "running":
            return
        if "retry_policy" not in extensions and "attempt" not in extensions:
            # Legacy tasks retain their original snapshot shape unless retry
            # control is explicitly enabled or a retry/operator command needs
            # the new metadata.
            return
        previous_attempt = integer(extensions.get("attempt", 0), minimum=0)
        extensions["attempt"] = previous_attempt + 1
        if extensions.pop("retry_resume", False) is True:
            extensions["retry_count"] = integer(extensions.get("retry_count", 0), minimum=0) + 1
        extensions["current_attempt_status"] = "running"
        extensions["last_attempt_at"] = now
        extensions["current_logical_time"] = now
        extensions["next_retry_at"] = None
        policy = self._retry_policy(task)
        if policy["timeout_steps"] is not None and extensions.get("timeout_at") is None:
            started = extensions.get("created_at")
            if started is None:
                started = now
            extensions["timeout_at"] = integer(started, minimum=0) + policy["timeout_steps"]

    def _clear_retry_after_success(self, task: dict[str, Any], now: int) -> None:
        """Clear pending retry/deadline state after durable completion."""
        extensions = self._extensions(task)
        if "retry_policy" in extensions or "attempt" in extensions:
            extensions["next_retry_at"] = None
            extensions["current_attempt_status"] = "completed"
            extensions["last_active_at"] = now
            extensions["current_logical_time"] = now
            extensions.pop("terminated_at", None)
        task["terminal_reason"] = None
        task["terminal_error"] = None

    def _task_resource_policy(self, task: dict[str, Any]) -> dict[str, int]:
        """Return the task-pinned resource policy, falling back to host policy."""
        stored = self._meta(task, "resource_policy")
        return self._normalize_resource_policy(stored) if isinstance(stored, dict) else self._resource_policy

    def _check_task_resource_limits(self, task: dict[str, Any], now: int) -> None:
        """Terminate on explicitly configured knowledge/logical-time budgets.

        Queue admission is checked before append; these per-task guards cover
        prepared knowledge volume and injected logical clock/work.  ``raise``
        callers route the stable budget error through the existing terminal
        state/audit path, never through an unbounded retry.
        """
        policy = self._task_resource_policy(task)
        time_limit = policy["max_logical_time"]
        created = integer(self._meta(task, "created_at", 0), minimum=0)
        elapsed = max(0, now - created)
        if time_limit and elapsed > time_limit:
            raise StableError(
                "TASK_BUDGET_EXHAUSTED", "task logical-time budget exhausted",
                "/payload/resource_policy/max_logical_time",
                details={"resource": "logical_time", "elapsed": elapsed, "limit": time_limit, "now": now, "created_at": created},
            )
        work_limit = policy["max_logical_work"]
        work = integer(task.get("counts", {}).get("total_steps", 0), minimum=0)
        if work_limit and work >= work_limit:
            raise StableError(
                "TASK_BUDGET_EXHAUSTED", "task logical-work budget exhausted",
                "/payload/resource_policy/max_logical_work",
                details={"resource": "logical_work", "used": work, "limit": work_limit},
            )

    def _check_prepared_knowledge_limits(self, prepared: dict[str, Any], task: dict[str, Any] | None = None) -> dict[str, Any]:
        """Measure selected prepared records by count and canonical JSON bytes."""
        policy = self._task_resource_policy(task) if task is not None else self._resource_policy
        collection = prepared.get("collection", {}) if isinstance(prepared, dict) else {}
        actual = collection.get("actual_versions", []) if isinstance(collection, dict) else []
        records: list[Any] = []
        groups = collection.get("records", {}) if isinstance(collection, dict) else {}
        if isinstance(groups, dict):
            for group in groups.values():
                if isinstance(group, list):
                    records.extend(group)
        record_count = len(actual) if isinstance(actual, list) else len(records)
        # Count each selected logical record once; actual_versions and grouped
        # records are two projections of the same collection.
        if not isinstance(actual, list):
            record_count = len(records)
        byte_count = len(canonical_json(records).encode("utf-8")) if records else 0
        record_limit = policy["max_knowledge_records"]
        byte_limit = policy["max_knowledge_bytes"]
        usage = {"records": record_count, "bytes": byte_count, "max_records": record_limit, "max_bytes": byte_limit}
        if record_limit and record_count > record_limit:
            raise StableError(
                "TASK_BUDGET_EXHAUSTED", "prepared knowledge record budget exhausted",
                "/payload/resource_policy/max_knowledge_records",
                details={"resource": "knowledge_records", **usage},
            )
        if byte_limit and byte_count > byte_limit:
            raise StableError(
                "TASK_BUDGET_EXHAUSTED", "prepared knowledge byte budget exhausted",
                "/payload/resource_policy/max_knowledge_bytes",
                details={"resource": "knowledge_bytes", **usage},
            )
        return usage

    def _expire_task_timeout_locked(
        self, task: dict[str, Any], tasks: dict[str, dict[str, Any]], now: int,
    ) -> bool:
        """Terminate a live task once its injected logical deadline is reached."""
        timeout_at = self._meta(task, "timeout_at")
        if timeout_at is None or task["state"] in TERMINAL_STATES | {"succeeded"}:
            return False
        timeout_at = integer(timeout_at, name="timeout_at", path="/task/extensions/timeout_at", minimum=0)
        if now < timeout_at:
            return False
        policy = self._retry_policy(task)
        error = {
            "code": "TASK_TIMEOUT",
            "message": "task logical timeout exceeded",
            "path": "/task/extensions/timeout_at",
            "retryable": False,
            "missing": [],
            "details": {
                "timeout_at": timeout_at, "now": now,
                "timeout_steps": policy["timeout_steps"],
                "attempt": self._meta(task, "attempt", 0),
            },
        }
        self._set_meta(task, "current_logical_time", now)
        self._terminate_with_error(task, error, "task logical timeout exceeded")
        if task["state"] != "terminated":
            self._transition(task, "terminated", "task logical timeout closed")
        self._set_meta(task, "current_attempt_status", "terminated")
        self._set_meta(task, "terminal_cause", "timeout")
        self._set_meta(task, "terminated_at", now)
        self._set_meta(task, "next_retry_at", None)
        self._close_pending_effects(task, "timed_out", now)
        self._cancel_task_messages_locked(task["task_id"], now, "task logical timeout")
        self._record_terminal_audit_memory(
            task, error, None, now,
            cause="timeout", identity_suffix=f"timeout-attempt-{self._meta(task, 'attempt', 0)}",
        )
        self._record_operation_event(task, "task.timeout", now=now, timeout_at=timeout_at)
        self._save_tasks(tasks)
        return True

    def _schedule_retry_locked(
        self, task: dict[str, Any], error: dict[str, Any], classification: dict[str, Any], now: int,
    ) -> bool:
        """Schedule a bounded exponential backoff; return False at the cap."""
        retry_state = self._retry_state(task)
        policy = self._retry_policy(task)
        attempt = max(1, retry_state["attempt"])
        self._extensions(task)["attempt"] = attempt
        history = retry_state["retry_history"]
        base = policy["base_backoff"]
        backoff = min(policy["max_backoff"], base * (2 ** max(0, attempt - 1)))
        can_retry = attempt < policy["max_attempts"] and task["state"] != "succeeded"
        next_retry_at = now + backoff if can_retry else None
        record = {
            "attempt": attempt,
            "step_id": task.get("step_id"),
            "error_code": error.get("code"),
            "category": classification["category"],
            "known": classification["known"],
            "retryable": True,
            "human_required": classification["human_required"],
            "logical_time": now,
            "backoff": backoff,
            "next_retry_at": next_retry_at,
            "outcome": "scheduled" if can_retry else "attempts_exhausted",
        }
        history.append(record)
        if not can_retry:
            error.setdefault("details", {})["termination_reason"] = "retry_attempts_exhausted"
            error["details"]["attempts"] = attempt
            error["details"]["max_attempts"] = policy["max_attempts"]
            self._terminate_with_error(task, error, "retry attempts exhausted")
            if task["state"] != "terminated":
                self._transition(task, "terminated", "retry attempt limit closed")
            self._set_meta(task, "current_attempt_status", "terminated")
            self._set_meta(task, "terminal_cause", "retry_attempts_exhausted")
            self._set_meta(task, "terminated_at", now)
            self._record_terminal_audit_memory(
                task, error, record, now,
                cause="retry_attempts_exhausted", identity_suffix=f"attempt-{attempt}",
            )
            self._record_operation_event(
                task, "task.retry_exhausted", now=now,
                attempts=attempt, max_attempts=policy["max_attempts"],
            )
            return False
        task["error"] = error
        task["terminal_error"] = None
        task["terminal_reason"] = None
        self._set_meta(task, "terminal_cause", None)
        self._set_meta(task, "terminated_at", None)
        self._set_meta(task, "next_retry_at", next_retry_at)
        self._set_meta(task, "retry_resume", True)
        self._set_meta(task, "last_retry_error", clone(error))
        self._set_meta(task, "current_attempt_status", "retry_wait")
        self._set_meta(task, "last_active_at", now)
        if task["state"] == "failed":
            self._transition(task, "queued", "retry scheduled after transient failure")
        elif task["state"] != "queued":
            self._transition(task, "queued", "transient failure scheduled bounded retry")
        self._record_operation_event(
            task, "task.retry_scheduled", now=now,
            attempt=attempt, error_code=error.get("code"),
            backoff=backoff, next_retry_at=next_retry_at,
        )
        self._ensure_retry_message_locked(task, attempt, now)
        return True

    def _ensure_retry_message_locked(self, task: dict[str, Any], attempt: int, now: int) -> dict[str, Any]:
        """Create the attempt-scoped queue entry released after backoff."""
        plan = self._meta(task, "worker_plan")
        step = None
        if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
            step = next((
                item for item in plan["steps"]
                if isinstance(item, dict) and item.get("step_id") == task.get("step_id")
            ), None)
        if step is not None:
            message_type = "execution.step"
            capability = str(step.get("capability") or task.get("capability") or "unknown")
            step_input = clone(step.get("input", task.get("input", {})))
            step_id = str(step.get("step_id") or task.get("step_id"))
            payload = {
                "capability": capability, "input": step_input,
                "step_index": step.get("step_index"), "step_count": len(plan["steps"]),
            }
        else:
            message_type = "execution.decompose"
            capability = str(task.get("capability") or "unknown")
            step_id = str(task.get("step_id") or "step-1")
            payload = {"capability": capability, "input": clone(task.get("input", {}))}
        message = self._queue_submit_locked("execution_queue", {
            "message_type": message_type,
            "task_id": task["task_id"], "root_task_id": task.get("root_task_id"),
            "parent_task_id": task.get("parent_task_id"),
            "parent_message_id": self._meta(task, "worker_step_message_id") or task.get("execution_message_id"),
            "step_id": step_id,
            "run_id": self._meta(task, "worker_run_id") or f"run-{task['task_id']}",
            "priority": 0,
            "capability": capability,
            "payload": payload,
            "idempotency_key": f"retry:{task['task_id']}:{step_id}:{attempt}",
            "logical_time": now,
        })
        self._set_meta(task, "retry_message_id", message["message_id"])
        return message

    def _record_terminal_audit_memory(
        self, task: dict[str, Any], error: dict[str, Any], last_retry: dict[str, Any] | None = None,
        now: int | None = None, *, cause: str = "terminal_failure", identity_suffix: str | None = None,
    ) -> dict[str, Any]:
        """Persist one idempotent terminal failure audit memory reference.

        Retry exhaustion keeps its historical deterministic ID.  Correction and
        budget terminals use a caller-supplied stable suffix so distinct stops
        on the same task cannot overwrite or alias each other.  The returned
        reference is also linked into ``task.memory_refs`` and extensions.
        """
        attempt = self._meta(task, "attempt", 0)
        logical_now = self._logical_now(now)
        suffix = identity_suffix or f"attempt-{attempt}"
        identity = f"terminal-{task['task_id']}-{suffix}"
        correction = self._active_correction(task)
        if correction is None and isinstance(self._meta(task, "last_correction"), dict):
            correction = self._meta(task, "last_correction")
        counts = clone(task.get("counts", {}))
        payload = {
            "type": "task.terminal_audit",
            "task_id": task["task_id"],
            "root_task_id": task.get("root_task_id"),
            "message_id": task.get("message_id"),
            "execution_message_id": task.get("execution_message_id"),
            "step_id": task.get("step_id"),
            "latest_step": task.get("latest_step"),
            "attempt": attempt,
            "terminal_reason": error.get("code"),
            "terminal_cause": cause,
            "terminal_error": clone(error),
            "error": clone(error),
            "terminal_state": task.get("state"),
            "counts": counts,
            "budget": clone(task.get("budget", {})),
            "problem_attempts": clone(task.get("problem_attempts", {})),
            "problem_last_patches": clone(task.get("problem_last_patches", {})),
            "correction_id": (correction or {}).get("correction_id"),
            "correction_attempt": (correction or {}).get("attempt"),
            "correction_history": clone(task.get("correction_history", [])),
            "last_correction": clone(self._meta(task, "last_correction")),
            "current_result_id": self._meta(task, "current_result_id"),
            "current_memory_ref": clone(self._meta(task, "current_memory_ref")),
            "result_versions": [
                {
                    "result_id": item.get("result_id"), "step_id": item.get("step_id"),
                    "version": item.get("version"), "version_source": item.get("version_source"),
                    "status": item.get("status"), "correction_id": item.get("correction_id"),
                    "memory_ref": clone(item.get("memory_ref")),
                }
                for item in task.get("result_refs", []) if isinstance(item, dict)
            ],
            "last_retry": clone(last_retry),
            "retry_history": clone(self._meta(task, "retry_history", [])),
            "pending_effect_ids": [item.get("effect_id") for item in task.get("pending_effects", [])],
            "logical_time": logical_now,
            "time_source": "injected_now",
        }
        extensions = self._memory_extensions(
            task, step_id=str(task.get("step_id") or "step-1"), correction=correction,
            version=None, version_source=None,
        )
        extensions.update({
            "attempt": attempt, "audit": True, "terminal": True,
            "terminal_reason": error.get("code"), "terminal_cause": cause,
        })
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "kind": "task.terminal_audit",
            "id": identity,
            "payload": payload,
            "extensions": extensions,
        }
        try:
            existing = self.store.get_memory(memory_id=identity)
        except StableError as exc:
            if exc.code != "MEMORY_NOT_FOUND":
                raise
            ref = self.store.append_memory(envelope, source="task_audit")["memory_ref"]
        else:
            # Repeated limit/stop commands return the first immutable audit,
            # even when a later logical clock value differs.
            ref = clone(existing["memory_ref"])
            ref["file_role"] = "main"
            ref["content_hash"] = content_hash(existing["envelope"])
            ref["source"] = "task_audit"
        ref.update({
            "kind": envelope["kind"], "memory_id": identity,
            "task_id": task["task_id"], "step_id": task.get("step_id"),
        })
        memory_ids = task.setdefault("memory_refs", [])
        if identity not in memory_ids:
            memory_ids.append(identity)
        records = self._extensions(task).setdefault("memory_ref_records", [])
        if not any(self._same_memory_ref(item, ref) for item in records):
            records.append(clone(ref))
        self._set_meta(task, "terminal_audit_ref", clone(ref))
        return ref

    def get_task(self, task_id: str) -> dict[str, Any]:
        """Return a full task snapshot by ID with full memory coordinates."""
        with self._lock():
            task = self._load_tasks().get(task_id)
            if task is None:
                raise StableError("TASK_NOT_FOUND", "task does not exist", "/payload/task_id")
            return self._task_view(task)

    @staticmethod
    def _public_safe(value: Any, key: str = "", sensitive_context: bool = False) -> Any:
        """Recursively redact credentials without altering IDs or state text."""
        if isinstance(value, dict):
            safe = {}
            for child_key, child in value.items():
                lowered = str(child_key).lower()
                secret = (
                    lowered in VIEW_SECRET_EXACT
                    or lowered.endswith(("_api_key", "_apikey", "_authorization", "_access_token", "_refresh_token", "_client_secret", "_password"))
                    or lowered in {"api_key", "apikey", "authorization", "proxy-authorization", "lease_token"}
                )
                if secret:
                    safe[child_key] = "<redacted>"
                else:
                    child_sensitive = sensitive_context or lowered in {
                        "input", "openai", "details", "result", "error",
                        "content", "text", "message", "output",
                    }
                    safe[child_key] = TaskEngine._public_safe(child, lowered, child_sensitive)
            return safe
        if isinstance(value, list):
            return [TaskEngine._public_safe(child, key, sensitive_context) for child in value]
        if isinstance(value, str) and sensitive_context:
            # Boundaries prevent ordinary IDs such as ``task-...`` from being
            # mistaken for an ``sk-...`` credential.
            return re.sub(
                r"(?i)((?<![a-z0-9_-])sk-[a-z0-9_-]{6,}|bearer\s+[a-z0-9._~+/-]{8,})",
                "<redacted>", value,
            )
        return value

    def _task_view(self, task: dict[str, Any]) -> dict[str, Any]:
        """Project the stable task fields returned by commands.

        Persisted tasks keep schema-compatible memory IDs; command responses
        retain the historical convenience of full coordinate references.
        Credential-like values are redacted only in this outward copy.
        """
        view = self._public_safe(task)
        records = self._extensions(task).get("memory_ref_records")
        if isinstance(records, list) and records:
            view["memory_refs"] = self._public_safe(clone(records))
        invalidated_records = self._extensions(task).get("invalidated_memory_records")
        if isinstance(invalidated_records, list) and invalidated_records:
            view["invalidated_memory_refs"] = self._public_safe(clone(invalidated_records))
        return view

    @staticmethod
    def _extensions(task: dict[str, Any]) -> dict[str, Any]:
        """Return the schema-allowed extension object for recovery metadata."""
        extensions = task.get("extensions")
        if not isinstance(extensions, dict):
            extensions = {}
            task["extensions"] = extensions
        return extensions

    @classmethod
    def _meta(cls, task: dict[str, Any], key: str, default: Any = None) -> Any:
        """Read new metadata from extensions, with legacy-top-level fallback."""
        extensions = cls._extensions(task)
        if key in extensions:
            return extensions[key]
        return task.get(key, default)

    @classmethod
    def _set_meta(cls, task: dict[str, Any], key: str, value: Any) -> None:
        """Write recovery metadata inside the task's allowed extensions."""
        cls._extensions(task)[key] = value
        # Migrate an intermediate/legacy top-level value when touched so the
        # persisted task remains valid under the closed task schema.
        task.pop(key, None)

    @staticmethod
    def _restore_worker_step_input(task: dict[str, Any], step_id: str, correction: dict[str, Any] | None = None) -> None:
        """Restore a plan input only for an explicit step recompute.

        Ordinary receipt/supplement resumptions may already have merged newer
        data into ``task.input``; replaying the original plan there would
        discard that information.  A correction input patch is copied into
        the plan when registered, so it is safe to restore in that case.
        """
        plan = TaskEngine._extensions(task).get("worker_plan")
        if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
            return
        step = next((item for item in plan["steps"] if isinstance(item, dict) and str(item.get("step_id")) == step_id), None)
        if step is None or not isinstance(step.get("input"), dict):
            return
        task["step_id"] = step_id
        if correction is not None:
            task["input"] = clone(step["input"])

    @staticmethod
    def _task_logic_ref(task: dict[str, Any], correction: dict[str, Any] | None = None) -> tuple[Any, str]:
        """Locate the explicit binding, preferring a correction's selection."""
        if correction is not None:
            for key in ("logic_ref", "recompute_logic_ref"):
                if correction.get(key) is not None:
                    return correction[key], f"/correction/{key}"
            selection = correction.get("logic_recompute")
            if isinstance(selection, dict) and selection.get("logic_ref") is not None:
                return selection["logic_ref"], "/correction/logic_recompute/logic_ref"
        step_id = str(task.get("step_id"))
        selections = TaskEngine._extensions(task).get("logic_step_selections")
        if isinstance(selections, dict) and isinstance(selections.get(step_id), dict):
            return selections[step_id], f"/task/extensions/logic_step_selections/{step_id}"
        task_input = task.get("input")
        if isinstance(task_input, dict) and task_input.get("logic_ref") is not None:
            return task_input["logic_ref"], "/task/input/logic_ref"
        extensions = TaskEngine._extensions(task)
        if isinstance(extensions.get("logic_ref"), dict):
            return extensions["logic_ref"], "/task/extensions/logic_ref"
        return None, "/task/input/logic_ref"

    def _registry_for_logic_binding(self, binding: dict[str, Any]) -> LogicRegistry:
        """Resolve exactly the registry root pinned by the task binding."""
        if self.logic_registry is not None:
            return self.logic_registry
        raw_root = binding.get("registry_root") if isinstance(binding, dict) else None
        if not isinstance(raw_root, str) or not raw_root:
            # verify_binding emits the field-level stable error; use the task
            # root only as a placeholder because no registry can be selected.
            raw_root = str(self.root / "logic-registry")
        registry = self._logic_registries.get(raw_root)
        if registry is None:
            registry = LogicRegistry(raw_root, trusted_roots=self.logic_trusted_roots)
            self._logic_registries[raw_root] = registry
        return registry

    def _verify_task_logic(self, task: dict[str, Any], correction: dict[str, Any] | None = None) -> dict[str, Any] | None:
        """Verify a task's complete binding before any module import/call."""
        binding, path = self._task_logic_ref(task, correction)
        if binding is None:
            capability = str(task.get("capability", ""))
            if capability in {"logic", "logic.execute", "logic.invoke", "code.logic"}:
                raise StableError(
                    "FIELD_REQUIRED", "logic execution requires an explicit task.input.logic_ref or payload.logic_ref",
                    path, details={"reason": "logic_binding_required", "required": ["registry_root", "name", "version", "entrypoint", "expected_sha256"]},
                )
            return None
        registry = self._registry_for_logic_binding(binding)
        verified = registry.verify_binding(binding, path=path)
        if self.logic_trusted_roots is not None:
            # Trust is checked again by invoke; this early check also makes
            # strict preflight fail before task mutation when configured.
            from .logic_registry import _trusted_root_values  # noqa: PLC0415
            roots = _trusted_root_values(self.logic_trusted_roots)
            source_path = Path(verified["logic"]["source_path"]).resolve()
            if not any(source_path.is_relative_to(root) for root in roots):
                raise StableError(
                    "PATH_POLICY_INVALID", "logic source is outside logic_trusted_roots",
                    f"{path}/registry_root", details={"reason": "trusted_root_required"},
                )
        # Only after every pre-execution check succeeds, normalize the pin in
        # the in-memory task.  No caller extras become hidden execution options.
        if isinstance(binding, dict) and correction is None:
            task_input = task.get("input")
            if isinstance(task_input, dict) and task_input.get("logic_ref") is binding:
                task_input["logic_ref"] = clone(verified["binding"])
        return verified

    @staticmethod
    def _logic_actual(verified: dict[str, Any], outcome: dict[str, Any], *, checkpoint_ref: Any = None) -> dict[str, Any]:
        """Build the actual, rather than merely requested, execution identity."""
        ref = verified["binding"]
        return {
            "registry_root": ref["registry_root"],
            "name": outcome.get("logic_id", ref["name"]),
            "logic_id": outcome.get("logic_id", ref["name"]),
            "version": outcome.get("logic_version", ref["version"]),
            "logic_version": outcome.get("logic_version", ref["version"]),
            "source_sha256": outcome.get("source_sha256", ref["expected_sha256"]),
            "expected_sha256": ref["expected_sha256"],
            "entrypoint": outcome.get("entrypoint", ref["entrypoint"]),
            "call_id": outcome.get("call_id"),
            "input_sha256": outcome.get("input_sha256"),
            "result_sha256": outcome.get("result_sha256"),
            "checkpoint_ref": checkpoint_ref,
            "executed": True,
            "model_called": False,
        }

    def _invoke_task_logic(
        self,
        task: dict[str, Any],
        verified: dict[str, Any],
        correction: dict[str, Any] | None,
        *,
        step_id: str,
        checkpoint_ref: Any,
    ) -> tuple[Any, dict[str, Any]]:
        """Invoke the pinned function with task input and audit coordinates."""
        registry = self._registry_for_logic_binding(verified["binding"])
        run_id = self._meta(task, "worker_run_id")
        context = clone(task.get("input") if isinstance(task.get("input"), dict) else {"value": task.get("input")})
        if isinstance(context, dict):
            # The binding is execution metadata, not a model/business input.
            context.pop("logic_ref", None)
        outcome = registry.invoke_binding(
            verified["binding"],
            context,
            trusted_roots=self.logic_trusted_roots,
            task_id=task["task_id"], run_id=run_id, step_id=step_id,
            checkpoint_id=checkpoint_ref,
        )
        if outcome.get("status") == "error" or outcome.get("ok") is False and outcome.get("error"):
            error = require_object(outcome.get("error"), "/logic/error")
            raise StableError(
                str(error.get("code") or "TASK_EXECUTION_FAILED"),
                str(error.get("message") or "logic entrypoint failed"),
                str(error.get("path") or "/entrypoint"),
                retryable=bool(error.get("retryable", False)),
                missing=error.get("missing") if isinstance(error.get("missing"), list) else [],
                details=error.get("details") if isinstance(error.get("details"), dict) else {},
            )
        return clone(outcome.get("result")), self._logic_actual(verified, outcome, checkpoint_ref=checkpoint_ref)

    def execute_task(self, task_id: str, now: int | None = None) -> dict[str, Any]:
        """Execute one queued local task or register its external effect."""
        if now is not None:
            previous = self._now_context
            self._now_context = now
            try:
                with self._lock():
                    return self._execute_locked(task_id)
            finally:
                self._now_context = previous
        with self._lock():
            return self._execute_locked(task_id)

    def execute_logic_task(
        self,
        payload: dict[str, Any] | str,
        logic_ref: dict[str, Any] | None = None,
        *,
        now: int | None = None,
        checkpoint_ref: Any = None,
        affected_steps: list[str] | None = None,
        impact_scope: dict[str, Any] | None = None,
        problem_key: str | None = None,
        force_recompute: bool = False,
    ) -> dict[str, Any]:
        """Explicit strict API for pinned logic tasks.

        A new payload may be a full task submission.  For an existing task,
        supplying a different ``logic_ref`` after success registers a bounded
        correction and recomputes from ``checkpoint_ref``.  Invalid/unknown
        bindings raise StableError before task mutation or code execution.
        This API does not claim that arbitrary external capabilities support
        registry-backed logic.
        """
        if isinstance(payload, str):
            request: dict[str, Any] = {"task_id": payload}
        else:
            request = require_object(payload, "/payload")
        if checkpoint_ref is None:
            checkpoint_ref = request.get("checkpoint_ref")
        if affected_steps is None:
            affected_steps = request.get("affected_steps")
        if impact_scope is None:
            impact_scope = request.get("impact_scope")
        if problem_key is None:
            problem_key = request.get("problem_key")
        selected_ref = logic_ref if logic_ref is not None else request.get("logic_ref")
        if selected_ref is None and isinstance(request.get("input"), dict):
            selected_ref = request["input"].get("logic_ref")
        if selected_ref is None:
            selected_ref = self._requested_logic_ref(request, request.get("correction"))
        if selected_ref is not None:
            registry = self._registry_for_logic_binding(selected_ref)
            verified = registry.verify_binding(selected_ref, path="/payload/logic_ref")
            if self.logic_trusted_roots is not None:
                from .logic_registry import _trusted_root_values  # noqa: PLC0415
                roots = _trusted_root_values(self.logic_trusted_roots)
                source_path = Path(verified["logic"]["source_path"]).resolve()
                if not any(source_path.is_relative_to(root) for root in roots):
                    raise StableError(
                        "PATH_POLICY_INVALID", "logic source is outside logic_trusted_roots",
                        "/payload/logic_ref/registry_root", details={"reason": "trusted_root_required"},
                    )
        task_id = request.get("task_id")
        if task_id is None:
            if selected_ref is None:
                raise StableError("FIELD_REQUIRED", "logic_ref is required for a new logic task", "/payload/logic_ref")
            submission = clone(request)
            submission["logic_ref"] = clone(selected_ref)
            submission["capability"] = submission.get("capability", "logic.execute")
            submission["auto_execute"] = False
            created = self.submit_task(submission)
            task_id = created["task_id"]
        else:
            task_id = require_string(task_id, "/payload/task_id", allow_empty=False)
            try:
                current = self.get_task(task_id)
            except StableError as exc:
                if exc.code != "TASK_NOT_FOUND" or "input" not in request:
                    raise
                submission = clone(request)
                submission["logic_ref"] = clone(selected_ref)
                submission["capability"] = submission.get("capability", "logic.execute")
                submission["auto_execute"] = False
                created = self.submit_task(submission)
                task_id = created["task_id"]
                current = self.get_task(task_id)
            if selected_ref is not None:
                current_ref, _ = self._task_logic_ref(current)
                if current_ref is None and current["state"] not in {"succeeded", "completed"}:
                    with self._lock():
                        tasks = self._load_tasks()
                        persisted = self._require_task(tasks, task_id)
                        persisted_input = persisted.get("input")
                        if not isinstance(persisted_input, dict):
                            raise StableError("INPUT_INVALID", "logic task input must be an object", "/task/input")
                        persisted["input"] = {**clone(persisted_input), "logic_ref": clone(selected_ref)}
                        self._save_tasks(tasks)
            if current["state"] == "succeeded" and selected_ref is not None:
                old_actual = self._checkpoint_logic(current, str(current.get("step_id"))) or self._meta(current, "last_logic")
                old_version = (old_actual or {}).get("version") or (old_actual or {}).get("logic_version")
                old_hash = (old_actual or {}).get("source_sha256")
                new_version = selected_ref["version"] if isinstance(selected_ref, dict) else None
                new_hash = selected_ref.get("expected_sha256", "").lower() if isinstance(selected_ref, dict) else None
                changed = old_version != new_version or old_hash != new_hash
                if changed or force_recompute:
                    correction_payload: dict[str, Any] = {
                        "task_id": task_id,
                        "problem_key": problem_key or f"logic-switch:{current.get('step_id')}:{new_version}",
                        "checkpoint_ref": checkpoint_ref,
                        "logic_ref": clone(selected_ref),
                        "affected_steps": clone(affected_steps or []),
                        "impact_scope": clone(impact_scope or {}),
                        "correction": {
                            "reason": request.get("reason", "explicit_logic_switch"),
                            "logic_ref": clone(selected_ref),
                        },
                    }
                    if request.get("input_patch") is not None:
                        correction_payload["input_patch"] = clone(request["input_patch"])
                    self.correct(correction_payload)
            elif selected_ref is not None:
                # A restored queued correction must use the latest explicitly
                # selected pin.  Never rewrite an already executing/committed
                # attempt; that would invalidate its deterministic result ID.
                with self._lock():
                    tasks = self._load_tasks()
                    persisted = self._require_task(tasks, task_id)
                    active = self._active_correction(persisted)
                    if active is not None and not active.get("execution_started"):
                        active["logic_ref"] = clone(verified["binding"])
                        active["requested_logic_ref"] = clone(selected_ref)
                        selection = active.get("logic_recompute")
                        if isinstance(selection, dict):
                            selection["logic_ref"] = clone(verified["binding"])
                            selection["to_version"] = verified["binding"]["version"]
                            selection["expected_sha256"] = verified["binding"]["expected_sha256"]
                            selection["entrypoint"] = verified["binding"]["entrypoint"]
                        self._save_tasks(tasks)
        return self.execute_task(task_id, now=now)

    def cancel_task(
        self, task_id: str, reason: str = "operator cancelled",
        *, now: int | None = None, request_id: str | None = None,
        _confirmation_source: str = "operator",
    ) -> dict[str, Any]:
        """Cancel a live task through its existing legal transition.

        Repeated cancellation is an idempotent replay.  Completed/failed/
        terminated tasks are never overwritten; cancellation of an already
        succeeded task is reported as a non-applying conflict outcome.
        """
        if isinstance(task_id, dict):
            payload = require_object(task_id, "/payload")
            task_id = payload.get("task_id")
            if reason == "operator cancelled":
                reason = payload.get("reason", reason)
            if now is None:
                now = payload.get("now", payload.get("logical_time"))
            if request_id is None:
                request_id = payload.get("request_id")
        task_id = require_string(task_id, "/payload/task_id", allow_empty=False)
        reason = require_string(reason, "/payload/reason", allow_empty=False)
        now = self._logical_now(now)
        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            state = task["state"]
            if state == "cancelled":
                return {
                    **self._task_view(task), "duplicate": True, "applied": False,
                    "late": True, "cancelled": True, "state_before": state,
                    **self._effect_receipt_fields(task),
                }
            if state in TERMINAL_STATES | {"succeeded", "failed"}:
                return {
                    **self._task_view(task), "duplicate": False, "applied": False,
                    "late": True, "cancelled": False, "ignored": True,
                    "reason": "terminal_state_not_overwritten",
                    "state_before": state,
                    **self._effect_receipt_fields(task),
                }
            state_before, cancelled = self._cancel_task_locked(
                task, now, reason, request_id, confirmation_source=_confirmation_source,
            )
            self._save_tasks(tasks)
            return {
                **self._task_view(task), "duplicate": False, "applied": True, "late": False,
                "cancelled": True, "state_before": state_before,
                "cancellation_confirmed": cancelled,
                **self._effect_receipt_fields(task),
            }

    def _cancel_task_locked(
        self,
        task: dict[str, Any],
        now: int,
        reason: str,
        request_id: str | None,
        *,
        confirmation_source: str,
    ) -> tuple[str, bool]:
        """Apply the single cancellation transition shared by operators/receipts."""
        state_before = task["state"]
        allowed = state_before in TRANSITIONS and "cancelled" in TRANSITIONS[state_before]
        if not allowed:
            raise StableError(
                "TASK_STATE_TRANSITION_INVALID", "task cannot be cancelled from this state",
                "/task/state",
                details={"from": state_before, "to": "cancelled", "task_id": task["task_id"]},
            )
        self._set_meta(task, "current_logical_time", now)
        self._transition(task, "cancelled", reason)
        self._set_meta(task, "cancelled_at", now)
        self._set_meta(task, "cancel_reason", reason)
        self._set_meta(task, "cancel_request_id", request_id)
        self._set_meta(task, "cancel_confirmation_source", confirmation_source)
        previous_reconciliation = self._meta(task, "reconciliation")
        unknown_cancel = (
            isinstance(previous_reconciliation, dict)
            and previous_reconciliation.get("status") in {"query_pending", "reconciling"}
        )
        if unknown_cancel:
            # Cancellation closes task orchestration, not the factual question
            # of whether the host committed the effect.  Keep the query fence
            # and effect-level unknown disposition available after cancellation.
            previous_reconciliation = clone(previous_reconciliation)
            previous_reconciliation["cancel_confirmed"] = True
            previous_reconciliation["cancel_confirmed_at"] = now
            previous_reconciliation["query_status"] = "host_query_required_after_cancel"
            self._set_meta(task, "reconciliation", previous_reconciliation)
            self._set_meta(task, "reconciliation_status", previous_reconciliation["status"])
            self._set_meta(task, "unknown_effect_id", previous_reconciliation.get("effect_id"))
        else:
            self._set_meta(task, "reconciliation", None)
            self._set_meta(task, "reconciliation_status", None)
            self._set_meta(task, "unknown_effect_id", None)
        self._set_meta(task, "next_retry_at", None)
        self._set_meta(task, "retry_resume", False)
        self._set_meta(task, "current_attempt_status", "cancelled")
        self._set_meta(task, "last_active_at", now)
        self._close_pending_effects(task, "cancelled", now)
        self._cancel_task_messages_locked(task["task_id"], now, reason)
        self._record_operation_event(
            task, "task.cancelled", now=now, request_id=request_id,
            confirmation_source=confirmation_source,
        )
        return state_before, True

    def _close_pending_effects(self, task: dict[str, Any], status: str, now: int) -> None:
        """Move unresolved effects to the closed audit collection."""
        pending = task.get("pending_effects") or []
        if not pending:
            return
        completed = task.setdefault("completed_effects", [])
        for effect in pending:
            if isinstance(effect, dict):
                self._normalize_effect_record(effect)
                semantics = self._effect_semantics(effect)
                # An unknown outcome cannot be rewritten as a definitely
                # unperformed cancellation.  The task is closed, while the
                # effect remains reconcilable until host evidence arrives.
                unknown = semantics.get("outcome") in {"unknown", "reconciling"} or effect.get("status") in RECEIPT_UNKNOWN_STATUSES | RECEIPT_RECONCILIATION_STATUSES
                if status == "cancelled" and unknown:
                    semantics["cancel_requested_at"] = semantics.get("cancel_requested_at") or now
                    semantics["cancel_confirmed_at"] = now
                    semantics["cancellation_confirmed"] = True
                    semantics["cancel_disposition"] = "task_cancelled_outcome_still_unknown"
                    semantics["closed_at"] = now
                    semantics["reconciliation_status"] = semantics.get("reconciliation_status") or "query_pending"
                else:
                    effect["status"] = status
                    semantics["closed_at"] = now
                    if status == "cancelled":
                        semantics["cancel_requested_at"] = semantics.get("cancel_requested_at") or now
                        semantics["cancel_confirmed_at"] = now
                        semantics["cancellation_confirmed"] = True
                self._normalize_effect_record(effect)
                completed.append(effect)
        task["pending_effects"] = []

    def _cancel_task_messages_locked(self, task_id: str, now: int, reason: str) -> int:
        """Cancel unclaimed task messages and fence leased queue deliveries."""
        cancelled = 0
        for queue in ("message_queue", "execution_queue"):
            messages, _ = self._load_queue(queue)
            for message in sorted(messages.values(), key=lambda item: item["sequence"]):
                if message.get("task_id") != task_id:
                    continue
                if message["status"] not in {"queued", "leased"}:
                    continue
                update = {
                    "message_id": message["message_id"], "status": "cancelled",
                    "cancelled_at": now, "cancel_reason": reason,
                    "worker": None, "lease_token": None, "lease_expires_at": None,
                }
                self._append_event(queue, "cancel", update)
                cancelled += 1
        return cancelled

    def terminate_task(
        self, task_id: str, reason: str = "operator terminated",
        *, now: int | None = None, error_code: str = "TASK_TERMINAL",
    ) -> dict[str, Any]:
        """Explicitly close a live/failed task without replacing a terminal one."""
        if isinstance(task_id, dict):
            payload = require_object(task_id, "/payload")
            task_id = payload.get("task_id")
            if reason == "operator terminated":
                reason = payload.get("reason", reason)
            if error_code == "TASK_TERMINAL":
                error_code = payload.get("error_code", error_code)
            if now is None:
                now = payload.get("now", payload.get("logical_time"))
        task_id = require_string(task_id, "/payload/task_id", allow_empty=False)
        reason = require_string(reason, "/payload/reason", allow_empty=False)
        error_code = require_string(error_code, "/payload/error_code", allow_empty=False)
        now = self._logical_now(now)
        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            if task["state"] in TERMINAL_STATES | {"succeeded"}:
                return {**self._task_view(task), "duplicate": task["state"] == "terminated", "applied": False}
            error = {
                "code": error_code, "message": reason, "path": "/payload/reason",
                "retryable": False, "missing": [], "details": {"operator": True},
            }
            self._set_meta(task, "current_logical_time", now)
            self._terminate_with_error(task, error, reason)
            if task["state"] != "terminated":
                self._transition(task, "terminated", "operator terminated task")
            self._set_meta(task, "terminal_cause", "operator")
            self._set_meta(task, "terminated_at", now)
            self._set_meta(task, "current_attempt_status", "terminated")
            self._set_meta(task, "next_retry_at", None)
            self._close_pending_effects(task, "terminated", now)
            self._cancel_task_messages_locked(task_id, now, reason)
            self._record_operation_event(task, "task.terminated", now=now, error_code=error_code)
            self._save_tasks(tasks)
            return {**self._task_view(task), "duplicate": False, "applied": True}

    def retry_task(
        self, task_id: str, *, now: int | None = None, force: bool = False,
        policy: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Explicitly schedule/release a retry for a retryable failed task.

        ``force`` permits an operator to retry a non-terminal failed task whose
        last error is not catalog-retryable.  It never resurrects cancelled,
        terminated or completed tasks, and does not bypass max_steps.
        """
        if isinstance(task_id, dict):
            payload = require_object(task_id, "/payload")
            task_id = payload.get("task_id")
            if now is None:
                now = payload.get("now", payload.get("logical_time"))
            if force is False:
                force = bool(payload.get("force", False))
            if policy is None and isinstance(payload.get("retry_policy"), dict):
                policy = payload["retry_policy"]
        task_id = require_string(task_id, "/payload/task_id", allow_empty=False)
        now = self._logical_now(now)
        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            if task["state"] in TERMINAL_STATES | {"succeeded"}:
                raise StableError("TASK_TERMINAL", "cannot retry a terminal task", "/task/state", details={"state": task["state"]})
            if policy is not None:
                normalized = self._normalize_retry_policy(policy)
                self._set_meta(task, "retry_policy", normalized)
            if self._retry_not_due(task, now):
                return self._retry_wait_view(task, now)
            if task["state"] != "failed" and self._meta(task, "next_retry_at") is None:
                return {
                    **self._task_view(task), "duplicate": True, "applied": False,
                    "retry_scheduled": False, "reason": "task_not_failed",
                }
            error = clone(task.get("error") or task.get("terminal_error") or {
                "code": "TASK_EXECUTION_FAILED", "message": "retry requested",
                "path": "/task/error", "retryable": False, "missing": [],
            })
            classification = classify_error(error)
            if not classification["retryable"] and not force:
                raise StableError(
                    "TASK_STATE_TRANSITION_INVALID",
                    "last error is not retryable; explicit force is required",
                    "/task/error/code", details={"code": error.get("code"), "category": classification["category"]},
                )
            attempt = integer(self._meta(task, "attempt", 0), minimum=0)
            max_attempts = self._retry_policy(task)["max_attempts"]
            if attempt >= max_attempts:
                error.setdefault("details", {})["termination_reason"] = "retry_attempts_exhausted"
                self._terminate_with_error(task, error, "manual retry rejected: attempt limit reached")
                if task["state"] != "terminated":
                    self._transition(task, "terminated", "retry attempt limit closed")
                self._save_tasks(tasks)
                raise StableError(
                    "TASK_BUDGET_EXHAUSTED", "retry attempt limit reached",
                    "/task/extensions/retry_policy/max_attempts",
                    details={"attempts": attempt, "max_attempts": max_attempts},
                )
            if task["state"] == "failed":
                self._transition(task, "queued", "explicit operator retry")
            self._set_meta(task, "next_retry_at", now)
            self._set_meta(task, "retry_resume", True)
            self._set_meta(task, "current_logical_time", now)
            self._ensure_retry_message_locked(task, attempt, now)
            self._record_operation_event(task, "task.retry_requested", now=now, forced=force)
            self._save_tasks(tasks)
            return {
                **self._task_view(task), "duplicate": False, "applied": True,
                "retry_scheduled": True, "retry_due": True, "next_retry_at": now,
            }

    def retry_due(
        self, now: int | None = None, *, limit: int = 100, task_id: str | None = None,
    ) -> dict[str, Any]:
        """List due retry tasks and release them to the eligible queued state."""
        now = self._logical_now(now)
        limit = integer(limit, name="limit", path="/payload/limit", minimum=1, maximum=1000)
        with self._lock():
            tasks = self._load_tasks()
            due = []
            expired = []
            for task in sorted(tasks.values(), key=lambda item: item["created_sequence"]):
                if task_id is not None and task["task_id"] != task_id:
                    continue
                if self._expire_task_timeout_locked(task, tasks, now):
                    expired.append(task["task_id"])
                    continue
                next_retry_at = self._meta(task, "next_retry_at")
                if next_retry_at is None or task["state"] in TERMINAL_STATES | {"succeeded"}:
                    continue
                if now < integer(next_retry_at, minimum=0):
                    continue
                if len(due) >= limit:
                    break
                if task["state"] == "failed":
                    self._transition(task, "queued", "retry backoff elapsed")
                self._set_meta(task, "next_retry_at", None)
                self._set_meta(task, "current_logical_time", now)
                self._record_operation_event(task, "task.retry_due", now=now)
                due.append(self._task_view(task))
            if due or expired:
                self._save_tasks(tasks)
            return {
                "now": now, "count": len(due), "tasks": due,
                "task_ids": [task["task_id"] for task in due],
                "expired_task_ids": expired,
            }

    @staticmethod
    def _task_preparation_enabled(task: dict[str, Any]) -> bool:
        """Return the explicit opt-in; absent/false keeps legacy execution."""
        extensions = TaskEngine._extensions(task)
        task_input = task.get("input")
        return extensions.get("preparation_enabled") is True or (
            isinstance(task_input, dict)
            and (task_input.get("use_preparation") is True or task_input.get("prepare") is True)
        )

    def _prepare_task_execution(
        self,
        task: dict[str, Any],
        *,
        step_id: str,
        correction: dict[str, Any] | None,
        checkpoint_ref: Any,
    ) -> dict[str, Any]:
        """Prepare and freeze one explicitly enabled local execution attempt.

        Missing data is raised as a stable error carrying standardized missing
        queries, allowing the existing receipt/state machine to pause without
        entering the capability.  A new run-context version is appended for
        every re-preparation; previous context documents are never rewritten.
        """
        task_input = require_object(task.get("input"), "/task/input")
        capability = str(task.get("capability", "unknown"))
        if capability in {"segment", "segmentation", "text.segment"}:
            prep_capability = "segment"
        elif capability in {"spacetime.add", "add"}:
            prep_capability = "spacetime.add"
        else:
            raise StableError(
                "OPERATION_UNKNOWN",
                "explicit preparation is currently wired only for segment and spacetime.add",
                "/task/capability",
                details={"capability": capability},
            )
        raw_options = task_input.get("preparation", {})
        if raw_options is None:
            raw_options = {}
        options = require_object(raw_options, "/task/input/preparation")

        records = options.get("records", task_input.get("preparation_records"))
        inline_dictionary = task_input.get("dictionary", task_input.get("entries"))
        if inline_dictionary is not None:
            if records is None:
                records = {"dictionary": inline_dictionary}
            elif isinstance(records, dict):
                supplied_dictionary = records.get("dictionary", [])
                if not isinstance(supplied_dictionary, list):
                    supplied_dictionary = [supplied_dictionary]
                records = {**records, "dictionary": [*supplied_dictionary, *clone(inline_dictionary)]}
            if isinstance(records, dict) and isinstance(inline_dictionary, list):
                # Declared logical requirements may name the same inline
                # records by key; index the supplied mapping without treating
                # this as a store scan or changing the records themselves.
                for entry in inline_dictionary:
                    if not isinstance(entry, dict):
                        continue
                    key = entry.get("key", entry.get("logical_key"))
                    if key is not None:
                        records.setdefault(str(key), []).append(entry)
        explicit_refs = options.get("explicit_refs", task_input.get("explicit_refs"))
        prepared = preparation.prepare_execution(
            prep_capability,
            command=task_input,
            input=task_input,
            store=self.store,
            records=records,
            requirements=options.get("requirements", task_input.get("requirements")),
            extra_requirements=options.get("extra_requirements", task_input.get("extra_requirements")),
            slots=options.get("slots"),
            rule_set=options.get("rule_set"),
            rules=options.get("rules"),
            explicit_refs=explicit_refs,
            allow_nondefault=options.get("allow_nondefault", False) is True,
            versions=options.get("versions", task_input.get("versions")),
            policy=options.get("policy", task_input.get("policy")),
            knowledge_versions=options.get("knowledge_versions"),
            capability_available=options.get("capability_available", True) is not False,
            user_required=options.get("user_required", False) is True,
            supplement_attempts=task["counts"].get("supplement_attempts", 0),
            max_supplements=task["budget"]["max_supplements"],
            budget_exhausted=options.get("budget_exhausted"),
            strict_slots=options.get("strict_slots", False) is True,
            steps=options.get("steps"),
        )
        extensions = self._extensions(task)
        previous = extensions.get("preparation")
        old_context = previous.get("run_context") if isinstance(previous, dict) else None
        if old_context is not None:
            preparation.verify_run_context(old_context)
        readiness_result = prepared["readiness"]
        clarification_codes = {
            "DIMENSION_MISSING", "TARGET_AMBIGUOUS", "TARGET_NOT_FOUND",
            "CROSS_DIMENSION_TARGET_REQUIRED", "SIX_ELEMENT_MISSING",
        }
        needs_clarification = any(
            item.get("code") in clarification_codes
            for item in [*readiness_result.get("missing", []), *readiness_result.get("issues", [])]
        )
        if needs_clarification and not options.get("user_required", False):
            # The standalone API preserves its historical missing-input
            # classification; task orchestration explicitly routes unknown
            # dimensions/targets to a human clarification wait.
            readiness_result = preparation.readiness(
                prepared["plan"],
                collection=prepared["collection"],
                slots=prepared["slots"],
                rules=prepared["rules"],
                capability_available=options.get("capability_available", True) is not False,
                user_required=True,
                supplement_attempts=task["counts"].get("supplement_attempts", 0),
                max_supplements=task["budget"]["max_supplements"],
                budget_exhausted=options.get("budget_exhausted"),
            )
            prepared["readiness"] = readiness_result
            prepared["execution_allowed"] = readiness_result["execution_allowed"]
        if old_context is not None:
            context = preparation.refresh_run_context(
                old_context,
                prepared,
                changes=options.get("changes"),
                checkpoint=checkpoint_ref if checkpoint_ref is not None else old_context.get("checkpoint"),
            )
        else:
            initial_completed = options.get("completed_steps")
            if initial_completed is None and prepared["execution_allowed"]:
                execution_step = prepared["plan"].get("execution_step")
                initial_completed = []
                for step in prepared["plan"].get("steps", []):
                    if step["step_id"] == execution_step:
                        break
                    initial_completed.append(step["step_id"])
            context = preparation.create_run_context(
                prepared,
                run_id=self._task_run_id(task),
                task_id=task["task_id"],
                step_id=step_id,
                checkpoint=checkpoint_ref,
                completed_steps=initial_completed,
                completed_results=options.get("completed_results"),
                input_ref=options.get("input_ref"),
            )
        summary = {
            "enabled": True,
            "preparation_version": prepared["schema_version"],
            "capability": prep_capability,
            "status": readiness_result["status"],
            "execution_allowed": prepared["execution_allowed"],
            "plan_sha256": prepared["plan"]["plan_sha256"],
            "policy_sha256": prepared["plan"].get("policy_sha256"),
            "ruleset_sha256": prepared["rules"].get("ruleset_sha256"),
            "ruleset_version": prepared["rules"].get("ruleset_version"),
            "rule_order": clone(prepared["rules"].get("rule_order", [])),
            "actual_versions": clone(prepared.get("versions", [])),
            "input_sha256": prepared["slots"].get("input_sha256"),
            "context_version": context["context_version"],
            "context_id": context["context_id"],
            "binding_sha256": context.get("binding_sha256"),
            "parent_context_version": context.get("parent_context_version"),
            "recompute_required": context.get("recompute_required", False),
            "recompute_steps": clone(context.get("recompute_steps", [])),
            "invalidated_completed_steps": clone(context.get("invalidated_completed_steps", [])),
            "affected_steps": clone(context.get("affected_steps", [])),
            "resume_from": context.get("resume_from"),
        }
        # The current extension holds all five artifacts; the context history
        # holds immutable prior versions for audit and later recomputation.
        extensions["preparation"] = {
            **summary,
            "run_context": clone(context),
            "collection_manifest": clone(prepared["collection_manifest"]),
            "slot_mapping": clone(prepared["slot_mapping"]),
            "readiness": clone(readiness_result),
            "knowledge_versions": clone(prepared.get("knowledge_versions", {})),
        }
        context_history = extensions.setdefault("preparation_contexts", [])
        if not isinstance(context_history, list):
            raise StableError("CHECKPOINT_CORRUPT", "preparation_contexts must be an array", "/task/extensions/preparation_contexts")
        context_history.append(clone(context))
        extensions["preparation_context_version"] = context["context_version"]
        memory_binding = clone(extensions["preparation"])

        self._set_meta(task, "last_preparation_binding", memory_binding)
        if not prepared["execution_allowed"]:
            candidates = [*readiness_result.get("missing", []), *readiness_result.get("issues", [])]
            user_codes = {
                "DIMENSION_MISSING", "TARGET_AMBIGUOUS", "TARGET_NOT_FOUND",
                "CROSS_DIMENSION_TARGET_REQUIRED", "SIX_ELEMENT_MISSING", "UNIT_MISMATCH",
            }
            selected = next((item for item in candidates if item.get("code") in user_codes), None)
            if selected is None and readiness_result["status"] == "waiting_user":
                selected = {"code": "TARGET_AMBIGUOUS", "path": "/clarification", "message": "user clarification is required", "retryable": False}
            if selected is None and readiness_result["status"] == "waiting_supplement":
                selected = next((item for item in candidates if item.get("required")), None)
            if selected is None and readiness_result["status"] == "failed":
                permanent_reasons = {
                    "version_incompatible", "type_error", "path_out_of_bounds",
                    "path_type_error", "pointer_invalid", "invalid",
                    "capability_unavailable", "enum_mismatch",
                }
                selected = next((item for item in candidates if item.get("reason") in permanent_reasons), None)
            if selected is None and readiness_result["status"] == "failed":
                selected = next((item for item in candidates if item.get("required")), None)
            if selected is None:
                code = "KNOWLEDGE_REQUIRED" if readiness_result["status"] == "waiting_supplement" else "TASK_EXECUTION_FAILED"
                selected = {"code": code, "path": "/preparation/readiness", "message": readiness_result["reason"], "retryable": False}
            code = str(selected.get("code") or "KNOWLEDGE_REQUIRED")
            raise StableError(
                code,
                str(selected.get("message") or readiness_result["reason"]),
                str(selected.get("path") or "/preparation/readiness"),
                retryable=bool(selected.get("retryable", False)),
                missing=clone(readiness_result.get("missing", [])),
                details={
                    **clone(selected.get("details", {})),
                    "preparation_status": readiness_result["status"],
                    "preparation_context_version": context["context_version"],
                    "readiness_reason": readiness_result["reason"],
                    "recompute_steps": clone(context.get("recompute_steps", [])),
                },
            )
        execution_input = preparation.build_execution_input(prepared, task_input)
        # Prepared records are the sole knowledge/rule snapshot for this run.
        # Do not let the downstream capability re-read a mutable default view.
        for key in ("storage", "storage_root", "dictionary_refs", "knowledge_refs", "preparation", "preparation_records"):
            execution_input.pop(key, None)
        execution_input.pop("use_preparation", None)
        execution_input.pop("prepare", None)
        return {"execution_input": execution_input, "memory_binding": memory_binding, "prepared": prepared}

    def _execute_locked(
        self,
        task_id: str,
        tasks: dict[str, dict[str, Any]] | None = None,
        *,
        complete_task: bool = True,
        logical_now: int | None = None,
    ) -> dict[str, Any]:
        """Execute without re-acquiring the engine lock.

        A successful task is a durable idempotency record: replaying the
        command returns its current result without charging a step or
        appending another memory.  A correction explicitly invalidates only
        its target checkpoint; unrelated completed checkpoints remain audit
        history and are not executed again by this single-step engine.
        """
        tasks = self._load_tasks() if tasks is None else tasks
        task = self._require_task(tasks, task_id)
        if logical_now is None and self._worker_now is not None:
            logical_now = self._worker_now
        now = self._logical_now(logical_now)
        if task["state"] not in TERMINAL_STATES | {"succeeded"}:
            try:
                self._check_task_resource_limits(task, now)
            except StableError as exc:
                error = exc.as_dict()
                self._terminate_with_error(task, error, "task resource budget exhausted")
                task["pending_result_memory_id"] = None
                self._save_tasks(tasks)
                return self._execution_view(task, duplicate=False, applied=False)
        if self._expire_task_timeout_locked(task, tasks, now):
            return self._execution_view(task, duplicate=False, applied=False)
        if task["state"] == "succeeded":
            if self._task_logic_ref(task, self._active_correction(task))[0] is not None:
                # Duplicate delivery never executes code, but a damaged pin
                # must not be presented as a verified logic result either.
                self._verify_task_logic(task, self._active_correction(task))
            return self._duplicate_execution_view(task)
        if task["state"] in TERMINAL_STATES:
            raise StableError("TASK_TERMINAL", "cannot execute a terminal task", "/task/state", details={"state": task["state"]})
        reconciliation = self._meta(task, "reconciliation")
        if isinstance(reconciliation, dict) and reconciliation.get("status") in {"query_pending", "reconciling"}:
            view = self._execution_view(task, duplicate=True, applied=False)
            view.update({
                "reconciliation_delayed": True,
                "reconciliation_status": reconciliation.get("status"),
                "query_pending": True,
                "ordinary_retry": False,
                "reason": "effect_outcome_reconciliation_pending",
                "next_retry_at": None,
            })
            return view
        if self._retry_not_due(task, now):
            return self._retry_wait_view(task, now)
        correction = self._active_correction(task)
        correction_step_id = str((correction or {}).get("step_id") or task["step_id"])
        self._restore_worker_step_input(task, correction_step_id, correction)
        recovered = self._recover_written_result(task, tasks, correction, complete_task=complete_task)
        if recovered is not None:
            return recovered
        # Verification is deliberately before step charging, import and every
        # entrypoint call.  Unknown/tampered pins leave the task untouched.
        verified_logic = self._verify_task_logic(task, correction)
        if correction is None and self._completed_checkpoint_matches_input(task, verified_logic):
            return self._recover_completed_step(task, tasks, complete_task=complete_task)
        capability = str(task.get("capability", "unknown"))
        logic_actual: dict[str, Any] | None = None
        try:
            retry_after_failure = correction is not None and correction.get("status") == "recompute_failed" and task["state"] == "failed"
            # ``correct`` reserves and charges the first recompute step.
            # Replaying that queued attempt or recovering the same running
            # attempt is not a new correction.  An explicitly failed recompute
            # retried through execute_task does consume another ordinary step,
            # so a caller cannot bypass max_steps by looping execute_task.
            # For ordinary work, a persisted pending ID proves the running
            # attempt's step was already charged before the snapshot write.
            already_charged = bool(task.get("pending_result_memory_id")) or (correction is not None and not retry_after_failure)
            self._begin_execution(task, correction)
            if not already_charged:
                self._consume_step(task)
            self._begin_retry_attempt(task, now)
            if correction is not None:
                correction["execution_started"] = True
            step_id = str((correction or {}).get("step_id") or task["step_id"])
            pending_id = self._result_identity(task, step_id, correction)
            task["pending_result_memory_id"] = pending_id
            if correction is not None:
                correction["result_memory_id"] = pending_id
            if task["state"] in {"queued", "decomposing", "ready", "correcting"}:
                self._transition(task, "running", "local execution started")
            elif task["state"] == "failed":
                self._transition(task, "running", "task retry started")
            # Persist the running attempt before invoking deterministic work.
            # A crash therefore cannot make a retry reuse the same step budget
            # reservation or silently report the old attempt as still queued.
            self._save_tasks(tasks)
            checkpoint_ref = None
            if correction is not None:
                checkpoint_ref = correction.get("checkpoint_ref")
            else:
                checkpoint_ref = self._meta(task, "current_checkpoint_ref")
            preparation_binding: dict[str, Any] | None = None
            prepared_execution_input: dict[str, Any] | None = None
            if verified_logic is None and self._task_preparation_enabled(task):
                prepared_run = self._prepare_task_execution(
                    task, step_id=step_id, correction=correction,
                    checkpoint_ref=checkpoint_ref,
                )
                knowledge_usage = self._check_prepared_knowledge_limits(prepared_run["prepared"], task)
                preparation_binding = prepared_run["memory_binding"]
                task_policy = self._task_resource_policy(task)
                if any(task_policy[key] for key in ("max_knowledge_records", "max_knowledge_bytes")):
                    preparation_binding = {**preparation_binding, "knowledge_usage": knowledge_usage}
                prepared_execution_input = prepared_run["execution_input"]
            if verified_logic is not None:
                result, logic_actual = self._invoke_task_logic(
                    task, verified_logic, correction, step_id=step_id,
                    checkpoint_ref=checkpoint_ref,
                )
            elif capability in {"reference.resolve", "reference_resolve", "nl.reference.resolve"}:
                from .adapters import resolve_references  # noqa: PLC0415
                reference_input = clone(task["input"]) if isinstance(task["input"], dict) else {}
                reference_input.setdefault("task_id", task["task_id"])
                reference_input.setdefault("step_id", step_id)
                reference_input.setdefault("message_id", task.get("message_id"))
                reference_input.setdefault("storage", {"root": str(self.root)})
                result = resolve_references(reference_input)
            elif capability in {"segment", "segmentation", "text.segment"}:
                result = segment(prepared_execution_input if prepared_execution_input is not None else task["input"])
            elif capability.startswith("spacetime.") or capability in {"guard", "add", "subtract", "move", "cross_dimension", "penetrate", "merge", "intersect"}:
                operation = capability.split(".", 1)[1] if "." in capability else capability
                result = execute_operation(operation, prepared_execution_input if prepared_execution_input is not None else task["input"], record=False)
            elif capability in self.step_handlers:
                result = self.step_handlers[capability](clone(task["input"]))
                require_object({"result": result}, "/handler/result")
            else:
                self._request_external_locked(task, f"external.{capability}" if not capability.startswith("external") else capability)
                task["pending_result_memory_id"] = None
                self._save_tasks(tasks)
                return self._execution_view(task, duplicate=False, applied=task["state"] != "failed")
        except StableError as exc:
            error = exc.as_dict()
            classification = classify_error(error)
            # The versioned catalog is authoritative; an injected or raised
            # retryable flag can never turn an unknown/permanent code into a
            # bounded retry.
            task["error"] = error
            if "retry_policy" in self._extensions(task) or "attempt" in self._extensions(task):
                self._set_meta(task, "last_error_classification", {
                    "known": classification["known"],
                    "category": classification["category"],
                    "retryable": classification["retryable"],
                    "human_required": classification["human_required"],
                    "action": classification["action"],
                })
            needs_user = exc.code in {"DIMENSION_MISSING", "TARGET_AMBIGUOUS", "TARGET_NOT_FOUND", "CROSS_DIMENSION_TARGET_REQUIRED", "SIX_ELEMENT_MISSING", "UNIT_MISMATCH"}
            preparation_failed = error.get("details", {}).get("preparation_status") == "failed"
            missing_knowledge = not needs_user and not preparation_failed and (
                exc.code in {"KNOWLEDGE_REQUIRED", "DICTIONARY_REQUIRED", "KNOWLEDGE_MISSING"}
                or bool(exc.missing)
            )
            if needs_user or (
                capability in {"reference.resolve", "reference_resolve", "nl.reference.resolve"}
                and error.get("code") in {"TARGET_AMBIGUOUS", "TARGET_NOT_FOUND"}
            ):
                self._request_user_locked(task, error)
            elif missing_knowledge:
                self._request_supplement_locked(task, error)
            elif classification["retryable"]:
                self._schedule_retry_locked(task, error, classification, now)
            else:
                self._terminate_with_error(task, error, "local deterministic execution failed")
            if correction is not None and task["state"] in {"failed", "terminated"}:
                correction["status"] = "recompute_failed"
                correction["last_error"] = clone(error)
            task["pending_result_memory_id"] = None
            self._save_tasks(tasks)
            return self._execution_view(task, duplicate=False, applied=False)
        self._store_successful_result(task, result, correction, logic_actual=logic_actual)
        if complete_task or correction is not None:
            self._transition(task, "succeeded", "correction recompute verified" if correction is not None else "local deterministic result verified")
        else:
            self._transition(task, "queued", "sequential worker step completed; next step is eligible")
        if correction is not None:
            correction["status"] = "recomputed"
            correction["recomputed_sequence"] = task["counts"]["total_steps"]
            self._set_meta(task, "last_recomputed_correction_id", correction["correction_id"])
            self._set_meta(task, "active_correction_id", None)
        task["error"] = None
        task["terminal_error"] = None
        task["terminal_reason"] = None
        self._clear_retry_after_success(task, now)
        self._save_tasks(tasks)
        return self._execution_view(task, duplicate=False, applied=True)

    def _execution_view(self, task: dict[str, Any], *, duplicate: bool, applied: bool) -> dict[str, Any]:
        """Project an execution outcome with explicit replay semantics."""
        return {**self._task_view(task), "duplicate": duplicate, "applied": applied}

    def _duplicate_execution_view(self, task: dict[str, Any]) -> dict[str, Any]:
        """Return the durable successful result without any new side effect."""
        return {
            **self._task_view(task),
            "result": clone(task.get("result")),
            "duplicate": True,
            "applied": False,
            "replayed": True,
            "state": "succeeded",
        }

    def _active_correction(self, task: dict[str, Any]) -> dict[str, Any] | None:
        """Return the correction allowed to resume the current recompute."""
        history = task.get("correction_history", [])
        correction_id = self._meta(task, "active_correction_id")
        if correction_id is not None:
            for correction in reversed(history):
                if correction.get("correction_id") == correction_id:
                    return correction if correction.get("status") != "recomputed" else None
            return None
        if "active_correction_id" in task or "active_correction_id" in self._extensions(task):
            return None
        # Legacy snapshots did not carry the active pointer; recover their
        # latest unfinished correction only in that case.
        for correction in reversed(history):
            if correction.get("status") in {"queued", "recompute_failed", "running"}:
                return correction
        return None

    def _begin_execution(self, task: dict[str, Any], correction: dict[str, Any] | None) -> None:
        """Mark a correction attempt running before its step is charged."""
        if correction is not None and correction.get("status") in {"queued", "recompute_failed"}:
            correction["status"] = "running"
            correction["execution_attempts"] = correction.get("execution_attempts", 0) + 1

    def _completed_checkpoint_matches_input(self, task: dict[str, Any], verified_logic: dict[str, Any] | None = None) -> bool:
        """Detect a reusable checkpoint with identical input and logic pins."""
        if task["state"] not in {"queued", "running", "ready", "decomposing"}:
            return False
        checkpoint = (task.get("step_checkpoints") or {}).get(task["step_id"])
        if not (
            checkpoint
            and checkpoint.get("status") == "completed"
            and checkpoint.get("input_hash") == content_hash(task["input"])
            and checkpoint.get("result") is not None
        ):
            return False
        actual = checkpoint.get("logic")
        if verified_logic is None:
            # A logic-produced checkpoint can never silently fall back to a
            # built-in capability if its binding was removed or changed.
            return not isinstance(actual, dict)
        if not isinstance(actual, dict):
            return False
        binding = verified_logic["binding"]
        return (
            actual.get("registry_root") == binding["registry_root"]
            and (actual.get("name") or actual.get("logic_id")) == binding["name"]
            and (actual.get("version") or actual.get("logic_version")) == binding["version"]
            and actual.get("source_sha256") == binding["expected_sha256"]
            and actual.get("entrypoint") == binding["entrypoint"]
        )

    def _recover_completed_step(self, task: dict[str, Any], tasks: dict[str, dict[str, Any]], *, complete_task: bool = True) -> dict[str, Any]:
        """Restore a succeeded task from its checkpoint with no new step/memory."""
        checkpoint = task["step_checkpoints"][task["step_id"]]
        task["result"] = clone(checkpoint["result"])
        task["result_status"] = "active"
        task["error"] = None
        task["terminal_error"] = None
        task["terminal_reason"] = None
        self._clear_retry_after_success(task, self._logical_now())
        if task["state"] != "succeeded":
            target = "succeeded" if complete_task else "queued"
            self._transition(task, target, "completed checkpoint recovered")
        self._save_tasks(tasks)
        return self._duplicate_execution_view(task) if complete_task else self._execution_view(task, duplicate=True, applied=False)

    def _result_identity(self, task: dict[str, Any], step_id: str, correction: dict[str, Any] | None) -> str:
        """Return the stable result ID for the current input/attempt.

        The correction ID (or the ordinary step-attempt number) distinguishes
        real recomputation from a retry after a partially committed result.
        """
        if correction is not None:
            return f"result-{task['task_id']}-{step_id}-{correction['correction_id']}"
        # Keep the original ordinary-result ID format for compatibility.
        return f"result-{task['task_id']}-{task['counts']['total_steps']}"

    def _recover_written_result(
        self,
        task: dict[str, Any],
        tasks: dict[str, dict[str, Any]],
        correction: dict[str, Any] | None,
        *,
        complete_task: bool = True,
    ) -> dict[str, Any] | None:
        """Recover after a result/invalidation append but before snapshot save."""
        memory_id = (correction or {}).get("result_memory_id") or task.get("pending_result_memory_id")
        if not memory_id:
            return None
        try:
            stored = self.store.get_memory(memory_id=memory_id)
        except StableError as exc:
            if exc.code == "MEMORY_NOT_FOUND":
                return None
            raise
        envelope = stored["envelope"]
        extensions = envelope.get("extensions") if isinstance(envelope.get("extensions"), dict) else {}
        result = clone(envelope.get("payload"))
        if extensions.get("result_shape") == "envelope" and isinstance(envelope.get("kind"), str):
            result = {"kind": envelope["kind"], "payload": result}
            stored_version = extensions.get("version")
            if extensions.get("version_source") == "result" and stored_version is not None:
                result["version"] = clone(stored_version)
        logic_actual = clone(extensions.get("logic")) if isinstance(extensions.get("logic"), dict) else None
        # ``_store_successful_result`` replays the same deterministic IDs for
        # both result and invalidation memories, then rebuilds all projections
        # from the retained old/new refs without appending duplicates.
        self._store_successful_result(task, result, correction, logic_actual=logic_actual)
        target = "succeeded" if complete_task or correction is not None else "queued"
        self._transition(task, target, "written result recovered")
        if correction is not None:
            correction["status"] = "recomputed"
            self._set_meta(task, "active_correction_id", None)
        task["pending_result_memory_id"] = None
        self._save_tasks(tasks)
        return self._duplicate_execution_view(task) if complete_task or correction is not None else self._execution_view(task, duplicate=True, applied=False)

    def _terminate_with_error(self, task: dict[str, Any], error: dict[str, Any], reason: str) -> None:
        """Persist one explicit terminal error and machine-readable reason."""
        code = str(error.get("code") or "TASK_EXECUTION_FAILED")
        task["error"] = clone(error)
        task["terminal_error"] = clone(error)
        task["terminal_reason"] = code
        self._set_meta(task, "current_attempt_status", "failed")
        details = error.get("details") if isinstance(error.get("details"), dict) else {}
        if details.get("resource") in {"queue_depth", "ready_queue", "knowledge_records", "knowledge_bytes", "logical_time", "logical_work"}:
            self._set_meta(task, "backpressure", {
                "resource": details["resource"], "policy": details.get("policy", "terminate_task"),
                "observed": {key: value for key, value in details.items() if key not in {"resource", "policy"}},
                "terminal_reason": code,
            })
        if task["state"] != "failed":
            self._transition(task, "failed", reason)

    @staticmethod
    def _same_memory_ref(left: Any, right: Any) -> bool:
        """Compare stable memory coordinates without requiring identical views."""
        if not isinstance(left, dict) or not isinstance(right, dict):
            return False
        left_seq, right_seq = left.get("received_seq"), right.get("received_seq")
        if left_seq is not None and right_seq is not None:
            return left_seq == right_seq
        left_hash = left.get("raw_sha256") or left.get("content_hash")
        right_hash = right.get("raw_sha256") or right.get("content_hash")
        return left_hash is not None and left_hash == right_hash

    @classmethod
    def _result_version(cls, task: dict[str, Any], result: Any) -> tuple[Any, str | None]:
        """Return only an explicitly supplied result/step version, never schema version."""
        candidates: list[tuple[str, Any]] = []
        if isinstance(result, dict):
            for key in ("result_version", "record_version", "version"):
                if key in result:
                    candidates.append(("result", result[key]))
        for source, value in (
            ("task", cls._meta(task, "result_version")),
            ("task", cls._meta(task, "step_version")),
            ("input", task.get("input", {}).get("version") if isinstance(task.get("input"), dict) else None),
        ):
            if value is not None:
                candidates.append((source, value))
        if not candidates:
            return None, None
        source, value = candidates[0]
        return clone(value), source

    def _memory_extensions(
        self,
        task: dict[str, Any],
        *,
        step_id: str,
        correction: dict[str, Any] | None,
        version: Any,
        version_source: str | None,
        receipt_id: str | None = None,
        run_id: str | None = None,
        step_message_id: str | None = None,
    ) -> dict[str, Any]:
        """Assemble task/message/step/version lineage for a memory envelope."""
        extensions: dict[str, Any] = {
            "id_version": ID_VERSION,
            "task_id": task["task_id"],
            "task_uid": self._meta(task, "task_uid"),
            "root_task_id": task.get("root_task_id"),
            "root_task_uid": self._meta(task, "root_task_uid"),
            "parent_task_id": task.get("parent_task_id"),
            "parent_task_uid": self._meta(task, "parent_task_uid"),
            "message_id": task.get("message_id"),
            "message_uid": self._meta(task, "message_uid"),
            "execution_message_id": task.get("execution_message_id"),
            "execution_message_uid": self._meta(task, "execution_message_uid"),
            "parent_message_id": task.get("parent_message_id"),
            "step_id": step_id,
            "step_uid": self._meta(task, "step_uid"),
            "run_id": run_id or self._task_run_id(task),
            "run_uid": self._meta(task, "run_uid"),
            "trajectory_id": self._meta(task, "trajectory_id"),
            "trajectory_uid": self._meta(task, "trajectory_uid"),
            "effect_id": task.get("last_effect_id"),
            "latest_step": task.get("latest_step"),
            "version": version,
            "version_source": version_source,
            "version_status": "explicit" if version_source is not None else "unknown_not_fabricated",
            "input_hash": content_hash(task["input"]),
        }
        worker_run_id = run_id or self._meta(task, "worker_run_id")
        worker_step_message_id = step_message_id or self._meta(task, "worker_step_message_id")
        if worker_run_id is not None:
            extensions["run_id"] = worker_run_id
        if worker_step_message_id is not None:
            extensions["step_message_id"] = worker_step_message_id
        if isinstance(self._meta(task, "versions"), dict):
            extensions["versions"] = clone(self._meta(task, "versions"))
        input_value = task.get("input")
        if isinstance(input_value, dict):
            for key in ("data_versions", "knowledge_refs", "data_refs"):
                if input_value.get(key) is not None:
                    extensions[f"input_{key}"] = clone(input_value[key])
        if correction is not None:
            extensions.update({
                "correction_id": correction.get("correction_id"),
                "problem_key": correction.get("problem_key"),
                "correction_attempt": correction.get("attempt"),
                "recompute_attempt": task["counts"].get("recomputed_steps"),
            })
        if receipt_id is not None:
            extensions["receipt_id"] = receipt_id
        preparation_binding = self._meta(task, "last_preparation_binding")
        if isinstance(preparation_binding, dict):
            extensions["preparation"] = clone(preparation_binding)
            if preparation_binding.get("context_version") is not None:
                extensions["preparation_context_version"] = preparation_binding["context_version"]
        if "result_shape" not in extensions:
            extensions["result_shape"] = "payload"
        return extensions

    def _append_memory_idempotent(self, envelope: dict[str, Any], *, source: str = "execution") -> dict[str, Any]:
        """Append a deterministic memory ID once, replaying an earlier write.

        The storage layer remains append-only.  Looking up the deterministic
        envelope ID closes the crash window between memory append and task
        snapshot save without inventing a second result or invalidation.
        """
        memory_id = str(envelope["id"])
        try:
            existing = self.store.get_memory(memory_id=memory_id)
        except StableError as exc:
            if exc.code != "MEMORY_NOT_FOUND":
                raise
        else:
            if canonical_json(existing["envelope"]) != canonical_json(envelope):
                raise StableError(
                    "MEMORY_ID_CONFLICT",
                    "deterministic memory id already contains a different envelope",
                    "/memory/id",
                    details={"memory_id": memory_id, "received_seq": existing["memory_ref"].get("received_seq")},
                )
            ref = clone(existing["memory_ref"])
            ref["file_role"] = "main"
            ref["content_hash"] = content_hash(envelope)
            ref["source"] = source
            return ref
        return self.store.append_memory(envelope, source=source)["memory_ref"]

    def _result_memory(
        self,
        task: dict[str, Any],
        result: Any,
        *,
        step_id: str,
        correction: dict[str, Any] | None,
        receipt_id: str | None = None,
        run_id: str | None = None,
        step_message_id: str | None = None,
        logic_actual: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], str, Any, str | None]:
        """Append/preserve the capability result in its original kind/payload."""
        version, version_source = self._result_version(task, result)
        result_shape = "payload"
        if isinstance(result, dict) and isinstance(result.get("kind"), str) and result["kind"]:
            kind = result["kind"]
            payload = clone(result["payload"]) if "payload" in result else clone(result)
            result_shape = "envelope"
        else:
            kind = "task.external_result" if receipt_id is not None else "task.result"
            payload = clone(result)
        input_hash = content_hash(task["input"])
        identity = f"receipt-{receipt_id}" if receipt_id is not None else self._result_identity(task, step_id, correction)
        extensions = self._memory_extensions(
            task, step_id=step_id, correction=correction, version=version,
            version_source=version_source, receipt_id=receipt_id,
            run_id=run_id, step_message_id=step_message_id,
        )
        extensions["result_shape"] = result_shape
        if logic_actual is not None:
            extensions["logic"] = clone(logic_actual)
            extensions["logic_ref"] = {
                key: clone(logic_actual[key])
                for key in ("registry_root", "name", "version", "entrypoint", "expected_sha256")
                if key in logic_actual
            }
            extensions["logic_name"] = logic_actual.get("name") or logic_actual.get("logic_id")
            extensions["logic_version"] = logic_actual.get("version") or logic_actual.get("logic_version")
            extensions["logic_sha256"] = logic_actual.get("source_sha256")
            extensions["logic_entrypoint"] = logic_actual.get("entrypoint")
        if correction is not None and correction.get("old_memory_ref") is not None:
            extensions["supersedes_memory_ref"] = clone(correction["old_memory_ref"])
            extensions["previous_memory_ref"] = clone(correction["old_memory_ref"])
            old_logic = correction.get("old_logic")
            if isinstance(old_logic, dict):
                extensions["previous_logic"] = clone(old_logic)
            if isinstance(correction.get("logic_recompute"), dict):
                extensions["logic_recompute"] = clone(correction["logic_recompute"])
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "kind": kind,
            "id": identity,
            "payload": payload,
            "extensions": extensions,
        }
        ref = self._append_memory_idempotent(envelope, source="receipt" if receipt_id is not None else "execution")
        ref.update({
            "status": "active",
            "invalidated": False,
            "memory_id": identity,
            "kind": kind,
            "task_id": task["task_id"],
            "message_id": task.get("message_id"),
            "step_id": step_id,
            "version": version,
            "correction_id": correction.get("correction_id") if correction else None,
        })
        if correction is not None and correction.get("old_memory_ref") is not None:
            ref["supersedes_memory_ref"] = clone(correction["old_memory_ref"])
        return ref, identity, version, version_source

    def _append_invalidation_memory(
        self,
        task: dict[str, Any],
        correction: dict[str, Any],
        old_ref: dict[str, Any] | None,
        new_ref: dict[str, Any],
        *,
        step_id: str,
        version: Any,
        version_source: str | None,
        logic_actual: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append exactly one correction/invalidation audit record per correction."""
        correction_id = correction["correction_id"]
        envelope = {
            "schema_version": SCHEMA_VERSION,
            "kind": "correction/invalidation",
            "id": f"invalidation-{correction_id}",
            "payload": {
                "type": "correction/invalidation",
                "status": "superseded",
                "invalidated": True,
                "reason": "correction_recomputed",
                "correction_id": correction_id,
                "problem_key": correction.get("problem_key"),
                "old_result_status": "superseded",
                "target_memory_ref": clone(old_ref),
                "superseded_memory_ref": clone(old_ref),
                "replacement_memory_ref": clone(new_ref),
                "old_logic": clone(correction.get("old_logic")),
                "new_logic": clone(correction.get("new_logic") or logic_actual),
                "affected_steps": clone(correction.get("affected_steps") or []),
                "impact_scope": clone(correction.get("impact_scope") or {}),
            },
            "extensions": self._memory_extensions(
                task, step_id=step_id, correction=correction,
                version=version, version_source=version_source,
            ),
        }
        ref = self._append_memory_idempotent(envelope, source="correction")
        ref.update({
            "kind": "correction/invalidation",
            "status": "invalidated",
            "invalidated": True,
            "memory_id": envelope["id"],
            "task_id": task["task_id"],
            "message_id": task.get("message_id"),
            "step_id": step_id,
            "correction_id": correction_id,
            "target_memory_ref": clone(old_ref),
            "replacement_memory_ref": clone(new_ref),
        })
        return ref

    def _mark_old_ref_superseded(
        self,
        task: dict[str, Any],
        old_ref: dict[str, Any] | None,
        new_ref: dict[str, Any],
        invalidation_ref: dict[str, Any],
        correction_id: str,
    ) -> None:
        """Mark every task projection of the old ref while preserving history."""
        if old_ref is None:
            return
        marker = {
            "status": "superseded",
            "result_status": "superseded",
            "invalidated": True,
            "superseded_by_memory_ref": clone(new_ref),
            "replacement_memory_ref": clone(new_ref),
            "invalidation_memory_ref": clone(invalidation_ref),
            "invalidated_by_correction": correction_id,
        }
        result_refs = []
        for current in task.get("result_refs", []):
            if self._same_memory_ref(current.get("memory_ref"), old_ref):
                current = clone(current)
                current.update(marker)
                if isinstance(current.get("memory_ref"), dict):
                    current["memory_ref"].update(marker)
            result_refs.append(current)
        task["result_refs"] = result_refs
        # Keep both the public full-ref projection and persisted ID list in
        # sync when an old result becomes superseded.
        memory_ids = task.setdefault("memory_refs", [])
        old_id = str(old_ref.get("record_id") or old_ref.get("memory_id") or old_ref.get("received_seq"))
        if old_id not in memory_ids:
            memory_ids.append(old_id)
        memory_records = self._extensions(task).setdefault("memory_ref_records", [])
        for index, current in enumerate(memory_records):
            if self._same_memory_ref(current, old_ref):
                memory_records[index] = {**clone(current), **marker}
        history = self._extensions(task).get("result_history", [])
        for entry in history:
            if self._same_memory_ref(entry.get("memory_ref"), old_ref):
                entry.update({
                    "status": "superseded",
                    "invalidated": True,
                    "superseded_by_memory_ref": clone(new_ref),
                    "invalidation_memory_ref": clone(invalidation_ref),
                    "correction_id_invalidated_by": correction_id,
                })
        for correction in task.get("correction_history", []):
            if self._same_memory_ref(correction.get("old_memory_ref"), old_ref):
                correction["old_memory_ref"] = {**clone(old_ref), **marker}
                correction["old_result_status"] = "superseded"
                correction["old_result_superseded"] = True
                correction["old_result_marker"] = clone(marker)
        invalidated = task.setdefault("invalidated_memory_refs", [])
        invalidated_id = str(old_ref.get("record_id") or old_ref.get("memory_id") or old_ref.get("received_seq"))
        if invalidated_id not in invalidated:
            invalidated.append(invalidated_id)
        records = self._extensions(task).setdefault("invalidated_memory_records", [])
        if not any(self._same_memory_ref(item.get("memory_ref"), old_ref) for item in records):
            records.append({"memory_ref": clone(old_ref), **marker})

    def _store_successful_result(
        self,
        task: dict[str, Any],
        result: Any,
        correction: dict[str, Any] | None,
        *,
        receipt_id: str | None = None,
        run_id: str | None = None,
        step_message_id: str | None = None,
        logic_actual: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Persist result lineage, checkpoint and correction invalidation."""
        step_id = str((correction or {}).get("step_id") or task["step_id"])
        old_ref = None
        if correction is not None:
            old_ref = correction.get("old_memory_ref")
        if old_ref is None and receipt_id is None:
            old_ref = self._meta(task, "current_memory_ref")
        ref, identity, version, version_source = self._result_memory(
            task, result, step_id=step_id, correction=correction, receipt_id=receipt_id,
            run_id=run_id, step_message_id=step_message_id, logic_actual=logic_actual,
        )
        invalidation_ref = None
        if correction is not None:
            invalidation_ref = self._append_invalidation_memory(
                task, correction, old_ref, ref, step_id=step_id,
                version=version, version_source=version_source,
                logic_actual=logic_actual,
            )
            correction["status"] = "recomputed"
            correction["new_memory_ref"] = clone(ref)
            correction["invalidation_memory_ref"] = clone(invalidation_ref)
            correction["new_logic"] = clone(logic_actual)
            correction["actual_logic"] = clone(logic_actual)
            if logic_actual is not None:
                correction["logic_version"] = logic_actual.get("version")
                correction["logic_source_sha256"] = logic_actual.get("source_sha256")
                correction["logic_entrypoint"] = logic_actual.get("entrypoint")
            correction["old_result_status"] = "superseded"
            correction["old_result_superseded"] = True
            correction["old_result_marker"] = {
                "status": "superseded",
                "invalidated": True,
                "by_memory_ref": clone(ref),
                "invalidation_memory_ref": clone(invalidation_ref),
            }
        memory_ids = task.setdefault("memory_refs", [])
        memory_records = self._extensions(task).setdefault("memory_ref_records", [])
        for memory_ref in ((ref, invalidation_ref) if invalidation_ref is not None else (ref,)):
            memory_id = str(memory_ref.get("record_id") or memory_ref.get("memory_id") or memory_ref.get("received_seq"))
            if memory_id not in memory_ids:
                memory_ids.append(memory_id)
            if not any(self._same_memory_ref(item, memory_ref) for item in memory_records):
                memory_records.append(clone(memory_ref))
        result_record = {
            "result_id": identity,
            "memory_ref": clone(ref),
            "status": "active",
            "invalidated": False,
            "kind": ref["kind"],
            "step_id": step_id,
            "input_hash": content_hash(task["input"]),
            "attempt": task["counts"]["total_steps"],
            "correction_id": correction.get("correction_id") if correction else None,
            "version": version,
            "version_source": version_source,
            "logic": clone(logic_actual),
            "logic_version": (logic_actual or {}).get("version"),
            "logic_source_sha256": (logic_actual or {}).get("source_sha256"),
        }
        task.setdefault("result_refs", []).append(result_record)
        self._extensions(task).setdefault("result_history", []).append({**clone(result_record), "result": clone(result)})
        self._set_meta(task, "current_memory_ref", clone(ref))
        self._set_meta(task, "current_result_id", identity)
        if logic_actual is not None:
            self._set_meta(task, "last_logic", clone(logic_actual))
            if correction is not None and isinstance(correction.get("logic_recompute"), dict):
                correction["logic_recompute"]["status"] = "recomputed"
                correction["logic_recompute"]["actual"] = clone(logic_actual)
                impact = self._meta(task, "logic_impact")
                if isinstance(impact, dict):
                    impact["target_status"] = "recomputed"
                    impact["target_result_id"] = identity
        if run_id is not None:
            self._set_meta(task, "worker_run_id", run_id)
        if step_message_id is not None:
            self._set_meta(task, "worker_step_message_id", step_message_id)
        preparation_state = self._extensions(task).get("preparation")
        if isinstance(preparation_state, dict) and isinstance(preparation_state.get("run_context"), dict):
            progressed = preparation_state["run_context"]
            known_steps = {step["step_id"] for step in progressed.get("steps", [])}
            for completed_step in (step_id, "validate.result", "memory.append"):
                if completed_step not in known_steps:
                    continue
                progressed = preparation.record_run_progress(
                    progressed, completed_step, ref,
                    checkpoint={"result_id": identity, "memory_ref": clone(ref)},
                )
                self._extensions(task).setdefault("preparation_contexts", []).append(clone(progressed))
            preparation_state["run_context"] = progressed
            preparation_state["context_version"] = progressed["context_version"]
            preparation_state["context_id"] = progressed["context_id"]
            preparation_state["parent_context_version"] = progressed.get("parent_context_version")
            preparation_state["resume_from"] = progressed.get("resume_from")
            preparation_state["completed_steps"] = clone(progressed.get("completed_steps", []))
            self._set_meta(task, "preparation_context_version", progressed["context_version"])
            self._set_meta(task, "last_preparation_binding", {**preparation_state, "run_context": clone(progressed)})
        task["result_status"] = "active"
        task["result"] = clone(result)
        task["error"] = None
        task["terminal_error"] = None
        task["terminal_reason"] = None
        task["pending_result_memory_id"] = None
        self._set_meta(task, "current_attempt_status", "completed")
        checkpoint = {
            "step_id": step_id,
            "status": "completed",
            "input_hash": content_hash(task["input"]),
            "result": clone(result),
            "memory_ref": clone(ref),
            "result_id": identity,
            "completed_sequence": task["counts"]["total_steps"],
            "correction_id": correction.get("correction_id") if correction else None,
            "version": version,
            "version_source": version_source,
            "logic": clone(logic_actual),
            "logic_version": (logic_actual or {}).get("version"),
            "logic_source_sha256": (logic_actual or {}).get("source_sha256"),
            "logic_entrypoint": (logic_actual or {}).get("entrypoint"),
            "affected_steps": clone(correction.get("affected_steps") or []) if correction is not None else [],
            "impact_scope": clone(correction.get("impact_scope") or {}) if correction is not None else {},
            "recompute": clone(correction.get("logic_recompute")) if correction is not None and isinstance(correction.get("logic_recompute"), dict) else None,
        }
        previous = task.get("step_checkpoints", {}).get(step_id)
        if previous is not None:
            archived = clone(previous)
            if correction is not None:
                archived.update({
                    "status": "superseded",
                    "invalidated": True,
                    "superseded_by_result_id": identity,
                    "invalidated_by_correction": correction.get("correction_id"),
                    "invalidation_memory_ref": clone(invalidation_ref),
                })
            self._extensions(task).setdefault("checkpoint_history", []).append(archived)
        task.setdefault("step_checkpoints", {})[step_id] = checkpoint
        if correction is not None and correction.get("checkpoint_ref") is not None:
            checkpoint["checkpoint_ref"] = clone(correction["checkpoint_ref"])
            self._set_meta(task, "current_checkpoint_ref", clone(correction["checkpoint_ref"]))
        completed = task.setdefault("completed_steps", [])
        if step_id not in completed:
            completed.append(step_id)
        if correction is not None and old_ref is not None:
            self._mark_old_ref_superseded(task, old_ref, ref, invalidation_ref, correction["correction_id"])
        return ref

    def _capture_correction_history(self, task: dict[str, Any], correction: dict[str, Any], checkpoint_ref: Any) -> None:
        """Save old result/memory/checkpoint before reopening a succeeded step."""
        old_ref = self._meta(task, "current_memory_ref")
        if old_ref is None and task.get("result_refs"):
            old_ref = task["result_refs"][-1].get("memory_ref")
        memory_records = self._extensions(task).get("memory_ref_records", [])
        if old_ref is None and memory_records:
            old_ref = memory_records[-1]
        correction["old_result"] = clone(task.get("result"))
        correction["old_memory_ref"] = clone(old_ref)
        correction["old_result_status"] = task.get("result_status") or ("active" if old_ref is not None else None)
        correction["old_result_superseded"] = False
        correction["old_result_marker"] = None
        correction["checkpoint_ref"] = checkpoint_ref if checkpoint_ref is not None else self._meta(task, "current_checkpoint_ref")
        step_id = correction["step_id"]
        checkpoint = task.get("step_checkpoints", {}).get(step_id)
        if checkpoint is None and step_id == task["step_id"]:
            checkpoint = task.get("step_checkpoints", {}).get(task["step_id"])
        correction["old_checkpoint"] = clone(checkpoint)
        if old_ref is not None and task.get("result") is not None:
            history = self._extensions(task).setdefault("result_history", [])
            if not any(self._same_memory_ref(entry.get("memory_ref"), old_ref) for entry in history):
                history.append({
                    "result_id": (old_ref or {}).get("record_id"),
                    "memory_ref": clone(old_ref),
                    "result": clone(task.get("result")),
                    "step_id": step_id,
                    "status": "retained_pending_recompute",
                    "invalidated": False,
                    "correction_id": correction["correction_id"],
                    "checkpoint_ref": correction["checkpoint_ref"],
                })
        # Do not mutate the old checkpoint/reference as invalid before the
        # replacement has durably succeeded.  The active correction prevents
        # this retained checkpoint from being mistaken for the new input.
        task["result_status"] = "correction_pending"
        self._set_meta(task, "current_attempt_id", correction["correction_id"])
        self._set_meta(task, "current_attempt_status", "queued")

    def _require_task(self, tasks: dict[str, dict[str, Any]], task_id: str) -> dict[str, Any]:
        """Fetch a task or raise a stable not-found error."""
        if task_id not in tasks:
            raise StableError("TASK_NOT_FOUND", "task does not exist", "/payload/task_id")
        return tasks[task_id]

    def _consume_step(self, task: dict[str, Any]) -> None:
        """Charge one execution/recompute step against the task budget."""
        counts = task["counts"]
        budget = task["budget"]
        if counts["total_steps"] + 1 > budget["max_steps"]:
            raise StableError("TASK_STEP_BUDGET_EXCEEDED", "total step budget exhausted", "/task/budget", details={"max_steps": budget["max_steps"]})
        counts["total_steps"] += 1

    @staticmethod
    def _catalog_identity(effect_type: Any) -> str:
        """Return the canonical catalog ID for aliases, else the raw type."""
        catalog = EXTERNAL_EFFECT_CATALOG.get(str(effect_type))
        return catalog[0] if catalog is not None else str(effect_type)

    @staticmethod
    def _effect_input_details(details: Any) -> Any:
        """Remove engine-injected correlation from canonical host input.

        The stored request may echo the correlation bag and its mirrored
        fields.  Those fields identify the engine attempt, not the host effect
        input, so they must not turn a faithful retry into a conflict.
        """
        if not isinstance(details, dict):
            return clone(details)
        normalized = clone(details)
        correlation = normalized.pop("correlation", None)
        if isinstance(correlation, dict):
            for key, value in correlation.items():
                if normalized.get(key) == value:
                    normalized.pop(key, None)
        return normalized

    @classmethod
    def _effect_idempotency_fingerprint(
        cls, task_id: Any, step_id: Any, effect_type: Any, details: Any,
    ) -> str:
        """Fingerprint canonical input plus task/step/type idempotency scope."""
        return content_hash({
            "task_id": task_id,
            "step_id": step_id,
            "effect_type": cls._catalog_identity(effect_type),
            "details": cls._effect_input_details(details),
        })

    @staticmethod
    def _effect_outcome(status: Any) -> str:
        """Map every supported wire status to one uniform effect outcome."""
        if status in EFFECT_SUCCESS_STATUSES:
            return "success"
        if status in {"cancel_request", "cancel_requested", "cancellation_requested"}:
            return "cancel_requested"
        if status in EFFECT_CANCELLED_STATUSES:
            return "cancelled"
        if status in EFFECT_UNKNOWN_STATUSES:
            return "unknown"
        if status in EFFECT_RECONCILING_STATUSES:
            return "reconciling"
        if status in EFFECT_FAILURE_STATUSES:
            return "failure"
        return "pending"

    EFFECT_SEMANTIC_KEYS = {
        "effect_schema_version", "effect_version", "receipt_status", "catalog_effect_id", "idempotency_scope",
        "idempotency_fingerprint", "request_fingerprint", "input_hash",
        "input_ref", "output_hash", "output_ref", "outcome", "error", "result",
        "reconciliation_status", "cancel_requested_at", "cancel_confirmed_at",
        "cancellation_confirmed", "cancel_request_id", "cancel_disposition",
        "execution_mode", "registered_external", "registered_at",
        "registration_source", "receipt_at", "updated_at", "closed_at",
    }

    @classmethod
    def _effect_semantics(cls, effect: dict[str, Any]) -> dict[str, Any]:
        """Return the schema-allowed extension bag for effect semantics.

        ``effect-request`` is closed, so fields beyond its standard identity
        fields live under ``extensions.effect_semantics``.  Earlier in-memory
        values placed at top level are migrated inward and removed so every
        returned pending request remains schema-valid.
        """
        extensions = effect.get("extensions")
        if not isinstance(extensions, dict):
            extensions = {}
            effect["extensions"] = extensions
        semantics = extensions.get("effect_semantics")
        if not isinstance(semantics, dict):
            semantics = {}
            extensions["effect_semantics"] = semantics
        for key in list(effect):
            if key in cls.EFFECT_SEMANTIC_KEYS:
                semantics[key] = effect.pop(key)
        return semantics

    @classmethod
    def _normalize_effect_record(cls, effect: Any) -> None:
        """Add versioned identity/I-O/outcome metadata to legacy records.

        This is a deterministic migration of persisted audit data, not a new
        host operation.  Missing hashes stay ``None`` (not fabricated), while
        existing records retain their original wire status and result.
        """
        if not isinstance(effect, dict):
            return
        semantics = cls._effect_semantics(effect)
        effect_type = str(effect.get("effect_type") or "unknown")
        catalog = EXTERNAL_EFFECT_CATALOG.get(effect_type)
        if catalog is not None:
            catalog_id, catalog_version = catalog
        else:
            catalog_id, catalog_version = None, None
        effect.setdefault("schema_version", SCHEMA_VERSION)
        semantics.setdefault("effect_schema_version", catalog_version or "1.0.0")
        semantics.setdefault("effect_version", semantics["effect_schema_version"])
        semantics.setdefault("receipt_status", effect.get("status"))
        if catalog_id is not None:
            semantics.setdefault("catalog_effect_id", catalog_id)
        semantics.setdefault("idempotency_scope", "task_id+effect_type+idempotency_key")
        semantics.setdefault("output_ref", None)
        details = effect.get("details") if isinstance(effect.get("details"), dict) else {}
        if "idempotency_fingerprint" not in semantics:
            semantics["idempotency_fingerprint"] = cls._effect_idempotency_fingerprint(
                effect.get("task_id"), effect.get("step_id"), effect_type, details,
            )
        if "request_fingerprint" not in semantics:
            semantics["request_fingerprint"] = content_hash({
                "task_id": effect.get("task_id"),
                "step_id": effect.get("step_id"),
                "effect_id": effect.get("effect_id"),
                "effect_type": effect_type,
                "details": details,
            })
        if "input_hash" not in semantics:
            semantics["input_hash"] = content_hash(cls._effect_input_details(details))
        if semantics.get("input_ref") is None:
            semantics["input_ref"] = {
                "kind": "embedded_effect_details",
                "effect_id": effect.get("effect_id"),
                "sha256": semantics["input_hash"],
            }
        if "output_hash" not in semantics:
            result = semantics.get("result", effect.get("output"))
            semantics["output_hash"] = content_hash(result) if result is not None else None
        status = effect.get("status", "pending")
        semantics["outcome"] = cls._effect_outcome(status)
        semantics["receipt_status"] = status
        semantics.setdefault("receipt_id", effect.get("receipt_id"))
        semantics.setdefault("error", None)
        semantics.setdefault("result", None)
        semantics.setdefault("reconciliation_status", None)
        semantics.setdefault("cancel_requested_at", None)
        semantics.setdefault("cancel_confirmed_at", None)
        semantics.setdefault("cancellation_confirmed", semantics["outcome"] == "cancelled")
        semantics.setdefault("execution_mode", "host_external" if semantics.get("registered_external") else "engine_request")

    @staticmethod
    def _find_effect(task: dict[str, Any], effect_id: str) -> tuple[dict[str, Any] | None, bool]:
        """Return an effect and whether it is still pending."""
        for effect in task.get("pending_effects") or []:
            if isinstance(effect, dict) and effect.get("effect_id") == effect_id:
                return effect, True
        for effect in task.get("completed_effects") or []:
            if isinstance(effect, dict) and effect.get("effect_id") == effect_id:
                return effect, False
        return None, False

    @classmethod
    def _effect_view(cls, task: dict[str, Any], effect: dict[str, Any], *, pending: bool) -> dict[str, Any]:
        """Project one effect without exposing its full task event log."""
        cls._normalize_effect_record(effect)
        semantics = cls._effect_semantics(effect)
        reconciliation = cls._meta(task, "reconciliation")
        if not isinstance(reconciliation, dict) or reconciliation.get("effect_id") != effect.get("effect_id"):
            reconciliation = None
        outcome = semantics.get("outcome")
        return {
            "task_id": task["task_id"],
            "effect_id": effect.get("effect_id"),
            "effect_type": effect.get("effect_type"),
            "catalog_effect_id": semantics.get("catalog_effect_id"),
            "effect_schema_version": semantics.get("effect_schema_version"),
            "effect_version": semantics.get("effect_version"),
            "receipt_status": semantics.get("receipt_status"),
            "schema_version": effect.get("schema_version"),
            "step_id": effect.get("step_id"),
            "status": effect.get("status"),
            "state": outcome,
            "effect_state": outcome,
            "outcome": outcome,
            "pending": pending,
            "terminal": outcome in EFFECT_TERMINAL_OUTCOMES,
            "idempotency_key": effect.get("idempotency_key"),
            "idempotency_scope": semantics.get("idempotency_scope"),
            "request_fingerprint": semantics.get("request_fingerprint"),
            "input_ref": clone(semantics.get("input_ref")),
            "output_ref": clone(semantics.get("output_ref")),
            "input_hash": semantics.get("input_hash"),
            "output_hash": semantics.get("output_hash"),
            "receipt_id": effect.get("receipt_id") or semantics.get("receipt_id"),
            "result": clone(semantics.get("result")),
            "error": clone(semantics.get("error")),
            "registered_external": bool(semantics.get("registered_external")),
            "execution_mode": semantics.get("execution_mode"),
            "io_performed_by_core": False,
            "reconciliation_status": semantics.get("reconciliation_status") or (reconciliation.get("status") if reconciliation else None),
            "reconciling": outcome in {"unknown", "reconciling"} or bool(reconciliation),
            "query_pending": bool(reconciliation and reconciliation.get("status") == "query_pending"),
            "ordinary_retry": False if outcome in {"unknown", "reconciling"} or reconciliation else None,
            "cancel_requested": outcome == "cancel_requested" or bool(semantics.get("cancel_requested_at") is not None and not semantics.get("cancellation_confirmed")),
            "cancellation_confirmed": bool(semantics.get("cancellation_confirmed")),
            "cancel_request_id": semantics.get("cancel_request_id"),
            "cancel_requested_at": semantics.get("cancel_requested_at"),
            "cancel_confirmed_at": semantics.get("cancel_confirmed_at"),
            "closed_at": semantics.get("closed_at"),
        }

    @classmethod
    def _apply_effect_receipt(
        cls,
        effect: dict[str, Any],
        payload: dict[str, Any],
        *,
        status: str,
        receipt_id: str,
        now: int,
        result: Any = None,
        result_supplied: bool = False,
    ) -> None:
        """Persist host-reported outcome evidence on one effect record."""
        cls._normalize_effect_record(effect)
        semantics = cls._effect_semantics(effect)
        effect["status"] = "succeeded" if status in RECEIPT_SUCCESS_STATUSES else status
        effect["receipt_id"] = receipt_id
        semantics["receipt_at"] = now
        if payload.get("idempotency_key") is not None:
            effect["idempotency_key"] = payload["idempotency_key"]
        if result_supplied:
            semantics["result"] = clone(result)
            semantics["output_hash"] = content_hash(result) if result is not None else None
            receipt_extensions = payload.get("extensions") if isinstance(payload.get("extensions"), dict) else {}
            supplied_ref = payload.get("output_ref", payload.get("result_ref", receipt_extensions.get("output_ref")))
            if supplied_ref is not None:
                semantics["output_ref"] = clone(supplied_ref)
            elif result is not None:
                semantics["output_ref"] = {
                    "kind": "embedded_receipt_result",
                    "receipt_id": receipt_id,
                    "sha256": semantics["output_hash"],
                }
        if payload.get("error") is not None:
            semantics["error"] = clone(payload["error"])
        if status in RECEIPT_UNKNOWN_STATUSES:
            semantics["reconciliation_status"] = "query_pending"
        elif status in RECEIPT_RECONCILIATION_STATUSES:
            semantics["reconciliation_status"] = "reconciling"
        else:
            semantics["reconciliation_status"] = None
        cls._normalize_effect_record(effect)

    def _effect_receipt_fields(self, task: dict[str, Any], effect_id: Any = None) -> dict[str, Any]:
        """Add compact effect disposition fields to a receipt response."""
        effect = None
        pending = False
        if effect_id is not None:
            effect, pending = self._find_effect(task, str(effect_id))
        if effect is None and task.get("last_effect_id"):
            effect, pending = self._find_effect(task, str(task["last_effect_id"]))
        if effect is None:
            return {}
        view = self._effect_view(task, effect, pending=pending)
        return {
            "effect_id": view["effect_id"],
            "effect_type": view["effect_type"],
            "effect_status": view["status"],
            "effect_outcome": view["outcome"],
            "cancellation_confirmed": view["cancellation_confirmed"],
        }

    def _new_effect(
        self,
        task: dict[str, Any],
        effect_type: str,
        details: dict[str, Any],
        *,
        effect_id: str | None = None,
        idempotency_key: str | None = None,
        input_ref: Any = None,
        registered_external: bool = False,
    ) -> dict[str, Any]:
        """Create a deterministic pending host effect and charge effect budget."""
        budget = task["budget"]
        if task["counts"]["effects"] + 1 > budget["max_effects"]:
            raise StableError("TASK_EFFECT_BUDGET_EXCEEDED", "effect budget exhausted", "/task/budget")
        task["counts"]["effects"] += 1
        effect_sequence = task["counts"]["effects"]
        effect_id = effect_id or self._new_effect_id(task, effect_sequence)
        correlation = {
            "id_version": ID_VERSION,
            "effect_uid": effect_id,
            "task_uid": self._meta(task, "task_uid"),
            "root_task_id": task.get("root_task_id"),
            "root_task_uid": self._meta(task, "root_task_uid"),
            "run_id": self._task_run_id(task),
            "run_uid": self._meta(task, "run_uid"),
            "step_uid": self._meta(task, "step_uid"),
            "message_id": task.get("message_id"),
            "message_uid": self._meta(task, "message_uid"),
            "execution_message_id": task.get("execution_message_id"),
            "execution_message_uid": self._meta(task, "execution_message_uid"),
            "trajectory_id": self._meta(task, "trajectory_id"),
            "trajectory_uid": self._meta(task, "trajectory_uid"),
        }
        raw_details = clone(details)
        effect_details = clone(details)
        effect_details.setdefault("correlation", correlation)
        for key, value in correlation.items():
            effect_details.setdefault(key, clone(value))
        if idempotency_key is None:
            idempotency_key = content_hash({"task_id": task["task_id"], "type": effect_type, "sequence": effect_sequence})
        effect = {
            "schema_version": SCHEMA_VERSION,
            "effect_id": effect_id,
            "effect_type": effect_type,
            "task_id": task["task_id"],
            "step_id": task["step_id"],
            "status": "pending",
            "idempotency_key": idempotency_key,
            "details": effect_details,
            "registered_external": registered_external,
        }
        self._normalize_effect_record(effect)
        semantics = self._effect_semantics(effect)
        # The request fingerprint binds canonical input to task/step/effect
        # identity.  Idempotency scope itself is task+type+key per catalog.
        semantics["request_fingerprint"] = content_hash({
            "task_id": task["task_id"],
            "step_id": task["step_id"],
            "effect_id": effect_id,
            "effect_type": effect_type,
            "details": effect_details,
        })
        semantics["input_hash"] = content_hash(self._effect_input_details(raw_details))
        semantics["idempotency_fingerprint"] = self._effect_idempotency_fingerprint(
            task["task_id"], task["step_id"], effect_type, raw_details,
        )
        semantics["input_ref"] = {
            "kind": "embedded_effect_details",
            "effect_id": effect_id,
            "sha256": semantics["input_hash"],
        }
        task["pending_effects"].append(effect)
        return effect

    def _request_supplement_locked(self, task: dict[str, Any], error: dict[str, Any]) -> None:
        """Enter waiting_supplement unless the supplement budget is exhausted."""
        if task["counts"]["supplement_attempts"] >= task["budget"]["max_supplements"]:
            limit_error = {
                "code": "SUPPLEMENT_LIMIT",
                "message": "knowledge supplement budget exhausted",
                "path": "/task/budget/max_supplements",
                "retryable": False,
                "missing": clone(error.get("missing", [])),
                "details": {"max_supplements": task["budget"]["max_supplements"], "cause": clone(error)},
            }
            self._terminate_with_error(task, limit_error, "supplement budget exhausted")
            return
        try:
            effect = self._new_effect(task, "knowledge.supplement", {"missing": error.get("missing", []), "error": error})
        except StableError as exc:
            self._terminate_with_error(task, exc.as_dict(), "effect budget exhausted while requesting supplement")
            return
        task["counts"]["supplement_attempts"] += 1
        if task["state"] != "waiting_supplement":
            if task["state"] in {"queued", "ready", "correcting"}:
                self._transition(task, "running", "supplement discovered during execution")
            self._transition(task, "waiting_supplement", "knowledge missing; deterministic execution paused")
        task["last_effect_id"] = effect["effect_id"]

    def _request_user_locked(self, task: dict[str, Any], error: dict[str, Any]) -> None:
        """Enter waiting_user with a deterministic clarification effect."""
        try:
            effect = self._new_effect(task, "user.clarification", {"question": "请补充缺失维度或唯一目标项。", "error": error})
        except StableError as exc:
            self._terminate_with_error(task, exc.as_dict(), "effect budget exhausted while requesting clarification")
            return
        if task["state"] in {"queued", "ready", "correcting"}:
            self._transition(task, "running", "input validation requires user clarification")
        if task["state"] != "waiting_user":
            self._transition(task, "waiting_user", "missing/ambiguous target requires user input")
        task["last_effect_id"] = effect["effect_id"]

    def _request_external_locked(self, task: dict[str, Any], effect_type: str) -> None:
        """Enter waiting_external with a host request, never calling a model."""
        if task["counts"]["external_effects"] >= task["budget"]["max_external_effects"]:
            limit_error = {
                "code": "EXTERNAL_EFFECT_LIMIT",
                "message": "external effect budget exhausted",
                "path": "/task/budget/max_external_effects",
                "retryable": False,
                "missing": [],
                "details": {"max_external_effects": task["budget"]["max_external_effects"], "effect_type": effect_type},
            }
            self._terminate_with_error(task, limit_error, "external effect budget exhausted")
            return
        details = {"capability": task["capability"], "input": clone(task["input"]), "openai": clone(task.get("openai")), "model_called": False}
        # Optional reference to logic.ai_provider_config.  The host resolves
        # non-sensitive defaults and its own secret/base_url adapter; the task
        # never carries an API key or hard-codes a provider model.
        openai_value = task.get("openai") if isinstance(task.get("openai"), dict) else {}
        input_value = task.get("input") if isinstance(task.get("input"), dict) else {}
        params_value = input_value.get("params") if isinstance(input_value.get("params"), dict) else {}
        api_config_ref = (
            openai_value.get("api_config_ref")
            or input_value.get("api_config_ref")
            or params_value.get("api_config_ref")
        )
        if api_config_ref is not None:
            details["api_config_ref"] = api_config_ref
        try:
            effect = self._new_effect(task, effect_type, details)
        except StableError as exc:
            self._terminate_with_error(task, exc.as_dict(), "effect budget exhausted while requesting external effect")
            return
        task["counts"]["external_effects"] += 1
        if task["state"] in {"queued", "ready", "correcting"}:
            self._transition(task, "running", "local capability unavailable")
        if task["state"] != "waiting_external":
            self._transition(task, "waiting_external", "host/external effect pending")
        task["last_effect_id"] = effect["effect_id"]

    def register_external_effect(
        self,
        payload: dict[str, Any] | str | None = None,
        effect_type: str | None = None,
        details: dict[str, Any] | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Register a host-owned catalog effect without performing its I/O.

        The request follows ``effect-request`` identity fields: task/step,
        effect type, idempotency key and ``details`` input.  Registration only
        persists a pending effect record; read/write/search/model/event work
        remains the host adapter's responsibility and is reported through
        :meth:`receipt`.  Reusing ``(task_id, effect_type, idempotency_key)``
        with the same canonical input returns the existing view.  A different
        input raises ``IDEMPOTENCY_CONFLICT`` and never creates a second effect.
        """
        request: dict[str, Any] = {}
        if isinstance(payload, str) and payload in EXTERNAL_EFFECT_CATALOG and (
            effect_type is None or isinstance(effect_type, dict)
        ):
            if isinstance(effect_type, dict) and details is None:
                details = effect_type
            effect_type, payload = payload, None
        if isinstance(payload, str):
            request["task_id"] = payload
        elif payload is not None:
            request.update(require_object(payload, "/payload"))
        if effect_type is not None:
            request["effect_type"] = effect_type
        if details is not None:
            request["details"] = details
        request.update(fields)
        reject_secret_fields(request, "/payload")
        schema_version = request.get("schema_version")
        if schema_version not in (None, SCHEMA_VERSION):
            raise StableError("SCHEMA_VERSION_UNSUPPORTED", "unsupported effect schema_version", "/payload/schema_version")
        task_id = require_string(request.get("task_id"), "/payload/task_id", allow_empty=False)
        effect_type = require_string(request.get("effect_type"), "/payload/effect_type", allow_empty=False)
        if len(effect_type) > 128:
            raise StableError("SCHEMA_VALIDATION_FAILED", "effect_type is too long", "/payload/effect_type")
        details = require_object(request.get("details", request.get("input", {})), "/payload/details")
        supplied_key = request.get("idempotency_key")
        if supplied_key is not None:
            supplied_key = require_string(supplied_key, "/payload/idempotency_key", allow_empty=False)
        step_id = request.get("step_id")
        if step_id is not None:
            step_id = require_string(step_id, "/payload/step_id", allow_empty=False)
        effect_id = request.get("effect_id")
        if effect_id is not None:
            effect_id = require_string(effect_id, "/payload/effect_id", allow_empty=False)
        input_ref = request.get("input_ref", request.get("source_ref"))
        output_ref = request.get("output_ref", request.get("result_ref"))
        now = self._logical_now(request.get("now", request.get("logical_time")))

        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            if step_id is not None and step_id not in {task.get("step_id"), task.get("latest_step")}:
                raise StableError("SOURCE_INVALID", "effect step_id does not match the current task step", "/payload/step_id")
            step_id = step_id or task["step_id"]
            fingerprint = self._effect_idempotency_fingerprint(task_id, step_id, effect_type, details)
            idempotency_key = supplied_key or fingerprint
            all_effects = [
                *(item for item in task.get("pending_effects") or [] if isinstance(item, dict)),
                *(item for item in task.get("completed_effects") or [] if isinstance(item, dict)),
            ]
            same_key = next((
                item for item in all_effects
                if item.get("idempotency_key") == idempotency_key
                and (item.get("effect_type") == effect_type or (
                    EXTERNAL_EFFECT_CATALOG.get(str(item.get("effect_type")), (None,))[0]
                    == EXTERNAL_EFFECT_CATALOG.get(effect_type, (None,))[0]
                    and EXTERNAL_EFFECT_CATALOG.get(effect_type) is not None
                ))
            ), None)
            same_id = next((item for item in all_effects if effect_id is not None and item.get("effect_id") == effect_id), None)
            existing = same_key or same_id
            if existing is not None:
                self._normalize_effect_record(existing)
                existing_semantics = self._effect_semantics(existing)
                if existing_semantics.get("idempotency_fingerprint") != fingerprint or (
                    same_id is not None and supplied_key is not None and existing.get("idempotency_key") != supplied_key
                ) or (
                    same_key is not None and effect_id is not None and same_key.get("effect_id") != effect_id
                ):
                    raise StableError(
                        "IDEMPOTENCY_CONFLICT", "effect identity reused with different request content",
                        "/payload/idempotency_key",
                        details={
                            "task_id": task_id, "effect_id": existing.get("effect_id"),
                            "idempotency_key": existing.get("idempotency_key"),
                        },
                    )
                pending = any(item is existing for item in task.get("pending_effects") or [])
                view = self._effect_view(task, existing, pending=pending)
                return {
                    **view, "effect": view, "task_state": task["state"],
                    "applied": False, "duplicate": True, "registered": False,
                    "io_performed_by_core": False,
                }
            if effect_id is not None and any(item.get("effect_id") == effect_id for item in all_effects):
                raise StableError("IDEMPOTENCY_CONFLICT", "effect_id already exists", "/payload/effect_id")
            if task["state"] in TERMINAL_STATES | {"succeeded", "failed"}:
                raise StableError(
                    "TASK_STATE_TRANSITION_INVALID", "cannot register a new effect on a closed task",
                    "/task/state", details={"state": task["state"]},
                )
            before_step = task["step_id"]
            if step_id != task["step_id"]:
                task["step_id"] = step_id
            try:
                effect = self._new_effect(
                    task, effect_type, details,
                    effect_id=effect_id, idempotency_key=idempotency_key,
                    registered_external=True,
                )
            finally:
                task["step_id"] = before_step
            # Keep the caller's explicit references.  The embedded input hash
            # remains available even when the host stores payload elsewhere.
            effect_semantics = self._effect_semantics(effect)
            if input_ref is not None:
                effect_semantics["input_ref"] = clone(input_ref)
            if output_ref is not None:
                effect_semantics["output_ref"] = clone(output_ref)
            effect_semantics["registered_at"] = now
            effect_semantics["registration_source"] = "register_external_effect"
            task["last_effect_id"] = effect["effect_id"]
            self._record_operation_event(
                task, "effect.registered", now=now,
                effect_id=effect["effect_id"], effect_type=effect_type,
                idempotency_key=idempotency_key,
                catalog_effect_id=effect.get("catalog_effect_id"),
            )
            self._save_tasks(tasks)
            view = self._effect_view(task, effect, pending=True)
            return {
                **view, "effect": view, "task_state": task["state"],
                "applied": True, "duplicate": False, "registered": True,
                "io_performed_by_core": False,
            }

    def effect_submit(self, payload: dict[str, Any] | str | None = None, effect_type: str | None = None, details: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
        """Alias for the generic effect registration/submission surface."""
        return self.register_external_effect(payload, effect_type, details, **fields)

    def submit_effect(self, payload: dict[str, Any] | str | None = None, effect_type: str | None = None, details: dict[str, Any] | None = None, **fields: Any) -> dict[str, Any]:
        """Compatibility alias for hosts using ``submit_effect`` terminology."""
        return self.register_external_effect(payload, effect_type, details, **fields)

    def _resolve_effect_query(
        self,
        tasks: dict[str, dict[str, Any]],
        *,
        task_id: str | None,
        effect_id: str | None,
        idempotency_key: str | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], bool]:
        """Locate one effect under the engine lock."""
        if task_id is None:
            if effect_id is None and idempotency_key is None:
                raise StableError("FIELD_REQUIRED", "task_id or effect_id is required", "/payload/task_id")
            candidates = list(tasks.values())
        else:
            if task_id not in tasks:
                raise StableError("TASK_NOT_FOUND", "task does not exist", "/payload/task_id")
            candidates = [tasks[task_id]]
        for task in candidates:
            if effect_id is None and idempotency_key is None:
                selected_id = task.get("last_effect_id")
                effect, pending = self._find_effect(task, str(selected_id)) if selected_id else (None, False)
                if effect is None:
                    pending_effects = [item for item in task.get("pending_effects") or [] if isinstance(item, dict)]
                    completed_effects = [item for item in task.get("completed_effects") or [] if isinstance(item, dict)]
                    effect = pending_effects[-1] if pending_effects else (completed_effects[-1] if completed_effects else None)
                    pending = bool(pending_effects)
                if effect is not None:
                    return task, effect, pending
                continue
            all_effects = [
                *((item, True) for item in task.get("pending_effects") or [] if isinstance(item, dict)),
                *((item, False) for item in task.get("completed_effects") or [] if isinstance(item, dict)),
            ]
            for item, pending in all_effects:
                if effect_id is not None and item.get("effect_id") != effect_id:
                    continue
                if idempotency_key is not None and item.get("idempotency_key") != idempotency_key:
                    continue
                return task, item, pending
        raise StableError(
            "EFFECT_UNKNOWN", "effect does not exist", "/payload/effect_id",
            details={"task_id": task_id, "effect_id": effect_id, "idempotency_key": idempotency_key},
        )

    def effect_status(
        self,
        task_id: dict[str, Any] | str | None = None,
        effect_id: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Return the unified status/I-O/reconciliation view of one effect."""
        request: dict[str, Any] = {}
        if isinstance(task_id, dict):
            request.update(require_object(task_id, "/payload"))
            task_id = None
        elif task_id is not None:
            request["task_id"] = task_id
        request.update(fields)
        task_value = request.get("task_id")
        effect_value = effect_id if effect_id is not None else request.get("effect_id")
        key_value = request.get("idempotency_key")
        if task_value is not None:
            task_value = require_string(task_value, "/payload/task_id", allow_empty=False)
        if effect_value is not None:
            effect_value = require_string(effect_value, "/payload/effect_id", allow_empty=False)
        if key_value is not None:
            key_value = require_string(key_value, "/payload/idempotency_key", allow_empty=False)
        with self._lock():
            tasks = self._load_tasks()
            task, effect, pending = self._resolve_effect_query(
                tasks, task_id=task_value, effect_id=effect_value, idempotency_key=key_value,
            )
            view = self._effect_view(task, effect, pending=pending)
            return {**view, "effect": view, "task_state": task["state"], "found": True}

    def query_effect(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Alias for :meth:`effect_status`."""
        return self.effect_status(*args, **kwargs)

    def effect_query(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Alias for :meth:`effect_status`."""
        return self.effect_status(*args, **kwargs)

    def query_reconcile(
        self,
        task_id: dict[str, Any] | str | None = None,
        effect_id: str | None = None,
        **fields: Any,
    ) -> dict[str, Any]:
        """Query/poll an unknown effect without replaying its side effect.

        With only identity fields this records a local query intent and returns
        ``host_query_performed=False``; no network/storage/model status call is
        fabricated.  Hosts may supply ``receipt``/``query_result`` (or explicit
        ``status`` plus ``receipt_id``) to fold a definite answer through the
        normal idempotent receipt path.
        """
        request: dict[str, Any] = {}
        if isinstance(task_id, dict):
            request.update(require_object(task_id, "/payload"))
            task_id = None
        elif task_id is not None:
            request["task_id"] = task_id
        request.update(fields)
        receipt = request.get("receipt", request.get("host_receipt", request.get("query_result")))
        if receipt is not None:
            receipt_payload = self._decode_receipt_payload(receipt)
            for field_name, field_value in (
                ("task_id", request.get("task_id")),
                ("effect_id", effect_id or request.get("effect_id")),
                ("step_id", request.get("step_id")),
            ):
                if field_value is not None:
                    receipt_payload.setdefault(field_name, field_value)
            return self.receipt(receipt_payload)
        if request.get("status") is not None and request.get("receipt_id") is not None:
            receipt_payload = {
                key: clone(value) for key, value in request.items()
                if key not in {"receipt", "host_receipt", "query_result"}
            }
            if effect_id is not None:
                receipt_payload["effect_id"] = effect_id
            return self.receipt(receipt_payload)

        task_value = request.get("task_id")
        effect_value = effect_id if effect_id is not None else request.get("effect_id")
        now = self._logical_now(request.get("now", request.get("logical_time")))
        if task_value is not None:
            task_value = require_string(task_value, "/payload/task_id", allow_empty=False)
        if effect_value is not None:
            effect_value = require_string(effect_value, "/payload/effect_id", allow_empty=False)
        with self._lock():
            tasks = self._load_tasks()
            task, effect, pending = self._resolve_effect_query(
                tasks, task_id=task_value, effect_id=effect_value,
                idempotency_key=request.get("idempotency_key"),
            )
            self._normalize_effect_record(effect)
            semantics = self._effect_semantics(effect)
            reconciliation = self._meta(task, "reconciliation")
            active = isinstance(reconciliation, dict) and reconciliation.get("effect_id") == effect.get("effect_id")
            if semantics.get("outcome") in {"unknown", "reconciling"} or (active and reconciliation.get("status") in {"query_pending", "reconciling"}):
                if not isinstance(reconciliation, dict) or reconciliation.get("effect_id") != effect.get("effect_id"):
                    reconciliation = {
                        "status": "reconciling",
                        "effect_id": effect.get("effect_id"),
                        "receipt_id": effect.get("receipt_id"),
                        "query_status": "pending",
                        "query_count": 0,
                        "ordinary_retry_suppressed": True,
                        "reason": (semantics.get("error") or {}).get("code", "EFFECT_RESULT_UNKNOWN") if isinstance(semantics.get("error"), dict) else "EFFECT_RESULT_UNKNOWN",
                    }
                else:
                    reconciliation = clone(reconciliation)
                reconciliation["status"] = "reconciling"
                reconciliation["query_status"] = "host_query_required"
                reconciliation["query_count"] = integer(reconciliation.get("query_count", 0), minimum=0) + 1
                reconciliation["last_query_at"] = now
                reconciliation["updated_at"] = now
                self._set_meta(task, "reconciliation", reconciliation)
                self._set_meta(task, "reconciliation_status", "reconciling")
                self._set_meta(task, "unknown_effect_id", effect.get("effect_id"))
                self._set_meta(task, "next_retry_at", None)
                effect["status"] = "reconciling"
                semantics["reconciliation_status"] = "reconciling"
                semantics["updated_at"] = now
                self._record_operation_event(
                    task, "effect.reconcile_query", now=now,
                    effect_id=effect.get("effect_id"), query_count=reconciliation["query_count"],
                    host_query_performed=False,
                )
                self._save_tasks(tasks)
            view = self._effect_view(task, effect, pending=pending)
            current = self._meta(task, "reconciliation")
            current_status = current.get("status") if isinstance(current, dict) else semantics.get("reconciliation_status")
            return {
                **view, "effect": view, "task_state": task["state"],
                "reconciliation_status": current_status,
                "query_pending": current_status == "query_pending",
                "reconciling": current_status in {"query_pending", "reconciling"},
                "ordinary_retry": False if current_status in {"query_pending", "reconciling"} else None,
                "next_retry_at": None if current_status in {"query_pending", "reconciling"} else self._meta(task, "next_retry_at"),
                "host_query_performed": False,
                "io_performed_by_core": False,
                "query_status": (current or {}).get("query_status") if isinstance(current, dict) else semantics.get("reconciliation_status"),
            }

    def cancel_request(self, payload: dict[str, Any] | str | None = None, **fields: Any) -> dict[str, Any]:
        """Record/operator-apply a cancellation request for a task.

        The same legal cancellation transition as :meth:`cancel_task` is used;
        repeated request IDs and already-cancelled tasks do not append another
        cancellation transition.
        """
        request = self._coerce_command_payload(payload, fields)
        return self.cancel_task(
            request.get("task_id"), request.get("reason", "operator cancellation requested"),
            now=request.get("now", request.get("logical_time")),
            request_id=request.get("request_id", request.get("cancel_request_id")),
            _confirmation_source="cancel_request",
        )

    def cancel_confirm(self, payload: dict[str, Any] | str | None = None, **fields: Any) -> dict[str, Any]:
        """Confirm cancellation through the shared operator cancellation path.

        If cancellation was already applied, this is a non-advancing replay;
        late confirmations never reopen or overwrite a terminal task/effect.
        """
        request = self._coerce_command_payload(payload, fields)
        task_id = require_string(request.get("task_id"), "/payload/task_id", allow_empty=False)
        now = self._logical_now(request.get("now", request.get("logical_time")))
        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            if task["state"] == "cancelled":
                requested_effect_id = request.get("effect_id")
                effect = None
                if requested_effect_id is not None:
                    effect, _ = self._find_effect(task, str(requested_effect_id))
                effect_fields = self._effect_receipt_fields(task, requested_effect_id)
                return {
                    **self._task_view(task), "duplicate": True, "applied": False,
                    "late": True, "cancelled": True, "cancellation_confirmed": True,
                    "confirmation_status": "cancelled",
                    "effect_status": (effect or {}).get("status") or effect_fields.get("effect_status"),
                    "state_before": "cancelled", **effect_fields,
                }
            if task["state"] in TERMINAL_STATES | {"succeeded", "failed"}:
                return {
                    **self._task_view(task), "duplicate": False, "applied": False,
                    "late": True, "cancelled": task["state"] == "cancelled",
                    "cancellation_confirmed": task["state"] == "cancelled",
                    "ignored": True, "reason": "terminal_state_not_overwritten",
                    "state_before": task["state"],
                }
            state_before, _ = self._cancel_task_locked(
                task, now, str(request.get("reason") or "host cancellation confirmed"),
                request.get("request_id", request.get("cancel_request_id")),
                confirmation_source="cancel_confirm",
            )
            self._save_tasks(tasks)
            return {
                **self._task_view(task), "duplicate": False, "applied": True,
                "late": False, "cancelled": True, "state_before": state_before,
                "cancellation_confirmed": True, "confirmation_status": "cancelled",
                "effect_status": "cancelled",
            }

    @staticmethod
    def _coerce_command_payload(payload: dict[str, Any] | str | None, fields: dict[str, Any]) -> dict[str, Any]:
        """Decode the flexible task/effect command call form."""
        if payload is None:
            request: dict[str, Any] = {}
        elif isinstance(payload, str):
            request = {"task_id": payload}
        else:
            request = require_object(payload, "/payload")
        request = {**clone(request), **fields}
        if isinstance(request.get("payload"), dict):
            nested = clone(request.pop("payload"))
            nested.update(request)
            request = nested
        return request

    @staticmethod
    def _receipt_epoch(task: dict[str, Any]) -> int:
        """Return the snapshot restoration generation for a task."""
        value = TaskEngine._meta(task, "restore_epoch", 0)
        return integer(value, name="restore_epoch", path="/task/extensions/restore_epoch", minimum=0)

    def _load_receipt_dedupe(self) -> dict[tuple[str, str], list[dict[str, Any]]]:
        """Read the durable receipt index from disk, without snapshot projection.

        The log is append-only and lives outside ``tasks.json``.  Consequently
        restoring an old task cannot erase IDs observed after that snapshot.
        Multiple records per key are retained so even a damaged/conflicting
        append is detected instead of being hidden by the newest record.
        """
        records: dict[tuple[str, str], list[dict[str, Any]]] = {}
        path = self.receipts_path
        if not path.exists():
            return records
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    entry = parse_json(line)
                except StableError as exc:
                    raise StableError(
                        "STORAGE_READ_FAILED",
                        "receipt dedupe log is damaged",
                        f"/receipts.jsonl/{line_number}",
                        retryable=True,
                    ) from exc
                if not isinstance(entry, dict):
                    raise StableError(
                        "STORAGE_READ_FAILED",
                        "receipt dedupe record must be an object",
                        f"/receipts.jsonl/{line_number}",
                        retryable=True,
                    )
                task_id = entry.get("task_id")
                receipt_id = entry.get("receipt_id")
                fingerprint = entry.get("fingerprint")
                if not isinstance(task_id, str) or not task_id or not isinstance(receipt_id, str) or not receipt_id or not isinstance(fingerprint, str):
                    raise StableError(
                        "STORAGE_READ_FAILED",
                        "receipt dedupe record is missing its identity or fingerprint",
                        f"/receipts.jsonl/{line_number}",
                        retryable=True,
                    )
                records.setdefault((task_id, receipt_id), []).append(entry)
        return records

    def _append_receipt_dedupe(self, record: dict[str, Any]) -> None:
        """Durably append one prepared/committed receipt index record."""
        entry = {
            "schema_version": SCHEMA_VERSION,
            "kind": "task.receipt_dedupe",
            **clone(record),
        }
        self.store._append_line(self.receipts_path, canonical_json(entry))

    @staticmethod
    def _task_receipt_record(task: dict[str, Any], receipt_id: str) -> dict[str, Any] | None:
        """Find a receipt in the currently restored task, if present."""
        for previous in task.get("receipts") or []:
            if isinstance(previous, dict) and previous.get("receipt_id") == receipt_id:
                return previous
        return None

    @staticmethod
    def _receipt_duplicate_view(task_id: str, task: dict[str, Any], memory_refs: list[dict[str, Any]]) -> dict[str, Any]:
        """Describe a duplicate using the *current* restored task state.

        Historical result/memory objects remain readable in storage, but a
        later receipt must not be projected into an intentionally old task.
        """
        extensions = TaskEngine._extensions(task)
        reconciliation = extensions.get("reconciliation")
        reconciliation_status = reconciliation.get("status") if isinstance(reconciliation, dict) else None
        cancelled = task["state"] == "cancelled"
        return {
            "task_id": task_id,
            "applied": False,
            "duplicate": True,
            "late": False,
            "state": task["state"],
            "result": task["result"],
            "memory_refs": memory_refs,
            "cancelled": cancelled,
            "cancellation_confirmed": cancelled,
            "confirmation_status": "cancelled" if cancelled else None,
            "reconciliation_status": reconciliation_status,
            "query_pending": reconciliation_status == "query_pending",
            "reconciling": reconciliation_status == "reconciling",
            "ordinary_retry": False if reconciliation_status else None,
            "next_retry_at": extensions.get("next_retry_at") if reconciliation_status else None,
        }

    def _commit_prepared_receipt(
        self,
        prepared: dict[str, Any],
        receipt_record: dict[str, Any],
    ) -> None:
        """Mark a prepared operation as committed after its task save."""
        self._append_receipt_dedupe({
            **prepared,
            **clone(receipt_record),
            "phase": "committed",
        })

    def _export_task_receipts_to_dedupe(self, task: dict[str, Any], epoch: int) -> None:
        """Preserve legacy task-local receipt history before replacing a task.

        Older engines had no independent journal.  Exporting the current
        task's valid history during restore prevents those IDs from becoming
        unseen when the task document is rolled back to an older snapshot.
        """
        task_id = task["task_id"]
        existing = self._load_receipt_dedupe()
        for previous in task.get("receipts") or []:
            if not isinstance(previous, dict):
                continue
            receipt_id = previous.get("receipt_id")
            fingerprint = previous.get("fingerprint")
            if not isinstance(receipt_id, str) or not receipt_id or not isinstance(fingerprint, str):
                continue
            records = existing.get((task_id, receipt_id), [])
            if any(record.get("phase") == "committed" and record.get("fingerprint") == fingerprint for record in records):
                continue
            record = {
                "task_id": task_id,
                "receipt_id": receipt_id,
                "fingerprint": fingerprint,
                "restore_epoch": epoch,
                "phase": "committed",
                "applied": bool(previous.get("applied", False)),
            }
            for key in ("status", "reason"):
                if key in previous:
                    record[key] = clone(previous[key])
            self._append_receipt_dedupe(record)
            existing.setdefault((task_id, receipt_id), []).append(record)

    @staticmethod
    def _decode_receipt_payload(payload: Any) -> dict[str, Any]:
        """Decode a raw JSON receipt or validate an already decoded object.

        Invalid JSON is rejected before the receipt dedupe journal or memory is
        touched.  Callers may also wrap raw JSON text in ``raw``/``receipt_json``
        for transports that deliver the envelope as a string.
        """
        if isinstance(payload, str):
            payload = parse_json(payload)
        payload = require_object(payload, "/payload")
        raw = payload.get("receipt_json", payload.get("raw_json"))
        if raw is not None:
            if not isinstance(raw, str):
                raise StableError("JSON_INVALID", "raw receipt JSON must be text", "/payload/receipt_json")
            decoded = parse_json(raw)
            if not isinstance(decoded, dict):
                raise StableError("OBJECT_INVALID", "receipt JSON must decode to an object", "/payload/receipt_json")
            payload = decoded
        return payload

    @staticmethod
    def _receipt_is_cancel_confirmation(payload: dict[str, Any], status: str | None = None) -> bool:
        """Recognize explicit host cancel confirmation without treating ordinary success as cancellation."""
        status = str(status if status is not None else payload.get("status", "success"))
        return status in RECEIPT_CANCEL_STATUSES or (
            status in RECEIPT_SUCCESS_STATUSES
            and (
                payload.get("cancellation_confirmed") is True
                or payload.get("confirmation") in {"cancel", "cancelled", "cancel_confirmed"}
                or payload.get("operation") in {"cancel", "cancellation"}
            )
        )

    @staticmethod
    def _validate_receipt_shape(task: dict[str, Any], payload: dict[str, Any]) -> None:
        """Fail closed on malformed or mis-bound receipts before any write.

        The shared effect schema describes requests rather than host receipts,
        so the receipt-specific required fields and result envelope checks are
        kept here.  When an effect declares an expected source, the receipt must
        prove the same source; a mismatched/unknown effect is never accepted as
        the task's latest effect.
        """
        if not isinstance(payload, dict):
            raise StableError("OBJECT_INVALID", "receipt must be a JSON object", "/payload")
        if payload.get("schema_version") not in (None, SCHEMA_VERSION):
            raise StableError("SCHEMA_VERSION_UNSUPPORTED", "unsupported receipt schema_version", "/payload/schema_version")
        task_id = require_string(payload.get("task_id"), "/payload/task_id", allow_empty=False)
        if task_id != task["task_id"]:
            raise StableError("SOURCE_INVALID", "receipt task_id does not match the loaded task", "/payload/task_id")
        if "receipt_id" in payload and payload["receipt_id"] is not None:
            require_string(payload["receipt_id"], "/payload/receipt_id", allow_empty=False)
        status = payload.get("status", "success")
        if status not in RECEIPT_SUCCESS_STATUSES | RECEIPT_SUPPLEMENT_STATUSES | RECEIPT_PENDING_STATUSES | RECEIPT_FAILURE_STATUSES | {"missing", "knowledge_missing"}:
            raise StableError(
                "SCHEMA_VALIDATION_FAILED", "unsupported receipt status", "/payload/status",
                details={"issue_code": "ENUM_MISMATCH", "status": status},
            )
        for field in ("effect_id", "step_id", "source", "source_ref", "producer", "origin", "host"):
            if field in payload and payload[field] is not None and not isinstance(payload[field], (str, dict)):
                raise StableError("SCHEMA_VALIDATION_FAILED", f"receipt {field} has an invalid type", f"/payload/{field}", details={"issue_code": "TYPE_MISMATCH"})
        if isinstance(payload.get("source"), dict):
            source = payload["source"]
            require_string(source.get("type", source.get("kind", source.get("ref"))), "/payload/source/type", allow_empty=False)
        result = payload.get("result", payload.get("output"))
        if "result_json" in payload:
            raw_result = payload["result_json"]
            if not isinstance(raw_result, str):
                raise StableError("JSON_INVALID", "result_json must be JSON text", "/payload/result_json")
            result = parse_json(raw_result)
            payload["result"] = result
        if isinstance(result, str) and str(payload.get("result_format", payload.get("content_type", ""))).lower() in {"json", "application/json"}:
            result = parse_json(result)
            payload["result"] = result
        if isinstance(result, dict) and "kind" in result:
            if not isinstance(result["kind"], str) or not result["kind"]:
                raise StableError("SCHEMA_VALIDATION_FAILED", "result.kind must be a nonempty string", "/payload/result/kind", details={"issue_code": "TYPE_MISMATCH"})
            if "payload" not in result:
                raise StableError("SCHEMA_VALIDATION_FAILED", "structured result requires payload", "/payload/result/payload", details={"issue_code": "REQUIRED_MISSING"})
            if payload.get("prompt_id") == "PR-09" or result.get("kind") == "correction.plan_candidate":
                from .prompts import validate_candidate  # noqa: PLC0415
                validate_candidate(result, "PR-09")
                candidate_payload = require_object(result["payload"], "/payload/result/payload")
                required = (
                    "diagnosis", "root_cause", "correction_type", "target_ref",
                    "proposed_patch", "expected_effect", "recompute_from",
                    "should_retry", "no_change", "needs_human", "reason",
                )
                missing = [key for key in required if key not in candidate_payload]
                if missing:
                    raise StableError(
                        "SCHEMA_VALIDATION_FAILED", "PR-09 candidate is missing required fields",
                        "/payload/result/payload", details={"issue_code": "REQUIRED_MISSING", "missing": missing},
                    )
        records = payload.get("knowledge_records")
        if records is not None:
            if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
                raise StableError("KNOWLEDGE_RECORDS_INVALID", "knowledge_records must be an array of objects", "/payload/knowledge_records")

        effect_id = payload.get("effect_id")
        pending = [item for item in task.get("pending_effects", []) if isinstance(item, dict)]
        known_effects = [
            *pending,
            *[item for item in task.get("completed_effects", []) if isinstance(item, dict)],
        ]
        matched = None
        known_effect = None
        if effect_id is not None:
            matched = next((item for item in pending if item.get("effect_id") == effect_id), None)
            known_effect = next((item for item in known_effects if item.get("effect_id") == effect_id), None)
            # A duplicate after retry scheduling or a snapshot restore may no
            # longer have a pending effect.  Dedupe by receipt ID below; only an
            # effect unknown to this task is a source violation.
            if matched is None and known_effect is None and task["state"] not in TERMINAL_STATES | {"succeeded", "failed"}:
                raise StableError(
                    "SOURCE_INVALID", "receipt effect_id does not match a task effect",
                    "/payload/effect_id", details={"task_id": task["task_id"], "effect_id": effect_id},
                )
        elif pending and (task["state"].startswith("waiting_") or payload.get("idempotency_key") is not None):
            key = payload.get("idempotency_key")
            if key is not None:
                matched = next((item for item in pending if item.get("idempotency_key") == key), None)
            if matched is None and task["state"].startswith("waiting_"):
                matched = next((item for item in pending if item.get("effect_id") == task.get("last_effect_id")), pending[-1])
        bound_effect = matched or known_effect
        if bound_effect is not None:
            supplied_type = payload.get("effect_type")
            if supplied_type is not None and TaskEngine._catalog_identity(supplied_type) != TaskEngine._catalog_identity(bound_effect.get("effect_type")):
                raise StableError(
                    "SOURCE_INVALID", "receipt effect_type does not match the registered effect",
                    "/payload/effect_type",
                    details={"expected": bound_effect.get("effect_type"), "actual": supplied_type},
                )
            supplied_idempotency_key = payload.get("idempotency_key")
            if supplied_idempotency_key is not None and supplied_idempotency_key != bound_effect.get("idempotency_key"):
                raise StableError(
                    "IDEMPOTENCY_CONFLICT", "receipt idempotency_key does not match the registered effect",
                    "/payload/idempotency_key",
                    details={"effect_id": effect_id, "expected": bound_effect.get("idempotency_key")},
                )
            details = bound_effect.get("details") if isinstance(bound_effect.get("details"), dict) else {}
            expected = details.get("receipt_source", details.get("expected_source", details.get("source")))
            supplied = payload.get("source_ref", payload.get("producer", payload.get("origin")))
            if supplied is None and isinstance(payload.get("source"), str):
                supplied = payload["source"]
            if expected is not None and supplied is not None and str(expected) != str(supplied):
                raise StableError(
                    "SOURCE_INVALID", "receipt source does not match the requested effect source",
                    "/payload/source", details={"expected": expected, "actual": supplied},
                )
        if status in RECEIPT_FAILURE_STATUSES and payload.get("error") is not None:
            require_object(payload["error"], "/payload/error")

    def receipt(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Fold a duplicate, current or late external/execution receipt.

        Dedupe is deliberately split from the restorable task document.  A
        prepared record allows same-generation crash recovery, while a
        restoration epoch prevents an interrupted operation from being
        mechanically replayed into an older snapshot.
        """
        payload = self._decode_receipt_payload(payload)
        task_id = require_string(payload.get("task_id"), "/payload/task_id", allow_empty=False)
        receipt_id = require_string(payload.get("receipt_id", payload.get("message_id", content_hash(payload))), "/payload/receipt_id", allow_empty=False)
        fingerprint = content_hash({key: value for key, value in payload.items() if key != "receipt_id"})
        key = (task_id, receipt_id)
        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            # Validate before dedupe writes, state changes or knowledge/memory
            # appends.  Replays remain idempotent even after a snapshot restore
            # because the duplicate branch below runs after shape validation
            # against the restored pending effect.
            self._validate_receipt_shape(task, payload)
            epoch = self._receipt_epoch(task)
            disk_records = self._load_receipt_dedupe().get(key, [])
            task_previous = self._task_receipt_record(task, receipt_id)

            for previous in disk_records:
                if previous.get("fingerprint") != fingerprint:
                    raise StableError("RECEIPT_ID_CONFLICT", "receipt_id reused with different content", "/payload/receipt_id")
            if task_previous is not None and task_previous.get("fingerprint") != fingerprint:
                raise StableError("RECEIPT_ID_CONFLICT", "receipt_id reused with different content", "/payload/receipt_id")

            latest = disk_records[-1] if disk_records else None
            interrupted_same_attempt = (
                latest is not None
                and latest.get("phase") in {"prepared", "result_written"}
                and latest.get("restore_epoch", 0) == epoch
                and task_previous is None
            )
            if (latest is not None or task_previous is not None) and not interrupted_same_attempt:
                # A crash after the task save but before the committed index
                # append is repaired from the task-local receipt audit.  After
                # a restore, this only writes the independent index; it never
                # copies the future result back into the restored task.
                if task_previous is not None and (latest is None or latest.get("phase") in {"prepared", "result_written"}):
                    prepared = latest or {
                        "task_id": task_id,
                        "receipt_id": receipt_id,
                        "fingerprint": fingerprint,
                        "restore_epoch": epoch,
                    }
                    self._commit_prepared_receipt(prepared, task_previous)
                duplicate_view = self._receipt_duplicate_view(task_id, task, self._task_view(task)["memory_refs"])
                duplicate_view.update(self._effect_receipt_fields(task, payload.get("effect_id")))
                return duplicate_view

            if latest is None:
                prepared = {
                    "task_id": task_id,
                    "receipt_id": receipt_id,
                    "fingerprint": fingerprint,
                    "restore_epoch": epoch,
                    "phase": "prepared",
                }
                self._append_receipt_dedupe(prepared)
            else:
                prepared = latest
            return self._fold_receipt_locked(
                payload,
                tasks,
                task,
                receipt_id=receipt_id,
                fingerprint=fingerprint,
                prepared=prepared,
            )

    def _fold_receipt_locked(
        self,
        payload: dict[str, Any],
        tasks: dict[str, dict[str, Any]],
        task: dict[str, Any],
        *,
        receipt_id: str,
        fingerprint: str,
        prepared: dict[str, Any],
    ) -> dict[str, Any]:
        """Apply a new or same-attempt interrupted receipt under the lock."""
        task_id = task["task_id"]
        effect_id = payload.get("effect_id")
        step_id = str(payload.get("step_id", task["step_id"]))
        if step_id != task["step_id"] and step_id != task.get("latest_step"):
            receipt_record = {"receipt_id": receipt_id, "fingerprint": fingerprint, "applied": False, "reason": "late_receipt"}
            task["receipts"].append(receipt_record)
            self._save_tasks(tasks)
            self._commit_prepared_receipt(prepared, receipt_record)
            return {"task_id": task_id, "applied": False, "duplicate": False, "late": True, "state": task["state"]}
        receipt_now = self._logical_now(payload.get("now", payload.get("logical_time")))
        if self._expire_task_timeout_locked(task, tasks, receipt_now):
            receipt_record = {"receipt_id": receipt_id, "fingerprint": fingerprint, "applied": False, "reason": "terminal_state", "error_code": "TASK_TIMEOUT"}
            task["receipts"].append(receipt_record)
            self._save_tasks(tasks)
            self._commit_prepared_receipt(prepared, receipt_record)
            return {"task_id": task_id, "applied": False, "duplicate": False, "late": True, "reason": "timeout", "state": task["state"]}
        if task["state"] in TERMINAL_STATES | {"succeeded", "failed"}:
            status = payload.get("status", "success")
            cancel_confirmation = self._receipt_is_cancel_confirmation(payload, status)
            terminal_effect = None
            if effect_id is not None or task.get("last_effect_id"):
                terminal_effect, _ = self._find_effect(task, str(effect_id or task.get("last_effect_id")))
            terminal_semantics = self._effect_semantics(terminal_effect) if terminal_effect is not None else {}
            reconcile_cancelled_effect = (
                task["state"] == "cancelled"
                and terminal_effect is not None
                and terminal_semantics.get("outcome") in {"unknown", "reconciling"}
                and status not in RECEIPT_CANCEL_STATUSES
                and not cancel_confirmation
            )
            reason = "terminal_state"
            if reconcile_cancelled_effect:
                # A terminal task must not advance or acquire a task result from
                # a late host answer.  However, an effect whose outcome was
                # unknown at cancellation can still gain query evidence.
                receipt_result = payload.get("result", payload.get("output"))
                self._apply_effect_receipt(
                    terminal_effect, payload, status=status, receipt_id=receipt_id,
                    now=receipt_now, result=receipt_result,
                    result_supplied=("result" in payload or "output" in payload),
                )
                if status not in RECEIPT_UNKNOWN_STATUSES | RECEIPT_RECONCILIATION_STATUSES:
                    self._set_meta(task, "reconciliation", None)
                    self._set_meta(task, "reconciliation_status", None)
                    self._set_meta(task, "unknown_effect_id", None)
                reason = "terminal_state_effect_reconciled"
            receipt_record = {"receipt_id": receipt_id, "fingerprint": fingerprint, "applied": False, "reason": reason}
            if reconcile_cancelled_effect:
                receipt_record["effect_reconciled"] = True
                receipt_record["effect_status"] = terminal_effect.get("status")
            task["receipts"].append(receipt_record)
            self._save_tasks(tasks)
            self._commit_prepared_receipt(prepared, receipt_record)
            response = {
                "task_id": task_id, "applied": False, "duplicate": False, "late": True,
                "reason": reason, "state": task["state"],
                "effect_applied": bool(reconcile_cancelled_effect),
            }
            response.update(self._effect_receipt_fields(task, effect_id))
            if cancel_confirmation and task["state"] == "cancelled":
                response.update({
                    "cancelled": True, "cancellation_confirmed": True,
                    "confirmation_status": "cancelled",
                    "effect_status": response.get("effect_status", "cancelled"),
                })
            return response
        status = payload.get("status", "success")
        cancellation_confirmation = self._receipt_is_cancel_confirmation(payload, status)
        if cancellation_confirmation:
            reason = str(payload.get("reason") or "host cancellation confirmed")
            request_id = payload.get("request_id") or payload.get("cancel_request_id")
            state_before, _ = self._cancel_task_locked(
                task, receipt_now, reason, request_id,
                confirmation_source=f"receipt:{receipt_id}",
            )
            receipt_record = {
                "receipt_id": receipt_id, "fingerprint": fingerprint,
                "applied": True, "status": "cancelled",
                "confirmation": "cancelled", "state_before": state_before,
            }
            task["receipts"].append(receipt_record)
            self._save_tasks(tasks)
            self._commit_prepared_receipt(prepared, receipt_record)
            return {
                "task_id": task_id, "applied": True, "duplicate": False, "late": False,
                "state": "cancelled", "cancelled": True, "cancellation_confirmed": True,
                "confirmation_status": "cancelled",
                "result": task["result"], "error": task["error"],
                "memory_refs": self._task_view(task)["memory_refs"],
                **self._effect_receipt_fields(task, effect_id),
            }
        if status in RECEIPT_UNKNOWN_STATUSES | RECEIPT_RECONCILIATION_STATUSES:
            error = require_object(payload.get("error") or {
                "code": "EFFECT_RESULT_UNKNOWN", "message": "effect outcome requires reconciliation query",
                "path": "/payload/error", "retryable": False,
            }, "/payload/error")
            unknown_effect = None
            if effect_id is not None or task.get("last_effect_id"):
                unknown_effect, _ = self._find_effect(task, str(effect_id or task.get("last_effect_id")))
            if unknown_effect is None:
                unknown_effect = next((item for item in task.get("pending_effects") or [] if isinstance(item, dict)), None)
            if unknown_effect is not None:
                self._apply_effect_receipt(
                    unknown_effect, payload, status=status,
                    receipt_id=receipt_id, now=receipt_now,
                )
            reconciliation = {
                "status": "reconciling" if status == "reconciling" else "query_pending",
                "effect_id": (unknown_effect or {}).get("effect_id") or effect_id or task.get("last_effect_id"),
                "receipt_id": receipt_id,
                "query_status": "pending",
                "query_count": 0,
                "next_query_at": payload.get("next_query_at"),
                "ordinary_retry_suppressed": True,
                "reason": error.get("code", "EFFECT_RESULT_UNKNOWN"),
                "updated_at": receipt_now,
            }
            self._set_meta(task, "reconciliation", reconciliation)
            self._set_meta(task, "reconciliation_status", reconciliation["status"])
            self._set_meta(task, "unknown_effect_id", reconciliation["effect_id"])
            self._set_meta(task, "next_retry_at", None)
            self._set_meta(task, "retry_resume", False)
            self._set_meta(task, "current_attempt_status", "reconciling")
            task["error"] = clone(error)
            task["terminal_error"] = None
            if task["state"] != "queued":
                if task["state"].startswith("waiting_") or task["state"] in {"running", "correcting", "ready"}:
                    self._transition(task, "queued", "unknown effect outcome requires reconciliation, not ordinary retry")
            receipt_record = {
                "receipt_id": receipt_id, "fingerprint": fingerprint,
                "applied": True, "status": status,
                "reconciliation_status": reconciliation["status"],
            }
            task["receipts"].append(receipt_record)
            self._record_operation_event(
                task, "effect.reconciliation_pending", now=receipt_now,
                effect_id=reconciliation["effect_id"], receipt_id=receipt_id,
                reconciliation_status=reconciliation["status"],
            )
            self._save_tasks(tasks)
            self._commit_prepared_receipt(prepared, receipt_record)
            return {
                "task_id": task_id, "applied": True, "duplicate": False, "late": False,
                "state": task["state"], "reconciliation_status": reconciliation["status"],
                "query_pending": True, "reconciling": True,
                "ordinary_retry": False, "next_retry_at": None,
                "effect_id": reconciliation["effect_id"], "error": task["error"],
                "result": task["result"], "memory_refs": self._task_view(task)["memory_refs"],
                **self._effect_receipt_fields(task, reconciliation["effect_id"]),
            }
        matched_effect = None
        for effect in task["pending_effects"]:
            if effect_id is not None and effect["effect_id"] == effect_id:
                matched_effect = effect
                break
            if effect_id is None and effect["effect_id"] == task.get("last_effect_id"):
                matched_effect = effect
                break
            if effect_id is None and payload.get("idempotency_key") == effect.get("idempotency_key"):
                matched_effect = effect
                break
        if effect_id is not None and matched_effect is None and task["state"] not in TERMINAL_STATES | {"succeeded", "failed"}:
            # Validation normally catches this; retain a fail-closed guard for
            # callers of the internal fold method.
            raise StableError("SOURCE_INVALID", "receipt does not match the current pending effect", "/payload/effect_id")
        if matched_effect is not None:
            receipt_result = payload.get("result", payload.get("output"))
            self._apply_effect_receipt(
                matched_effect, payload, status=status, receipt_id=receipt_id,
                now=receipt_now, result=receipt_result,
                result_supplied=("result" in payload or "output" in payload),
            )
            if self._effect_outcome(matched_effect.get("status")) != "pending":
                task["pending_effects"].remove(matched_effect)
                task["completed_effects"].append(matched_effect)
        receipt_record = {"receipt_id": receipt_id, "fingerprint": fingerprint, "applied": True, "status": status}
        task["receipts"].append(receipt_record)
        # A definite success/failure/pending result resolves the earlier
        # unknown-query fence.  Cancellation was cleared by the shared cancel
        # transition above.
        self._set_meta(task, "reconciliation", None)
        self._set_meta(task, "reconciliation_status", None)
        self._set_meta(task, "unknown_effect_id", None)
        local_capability = task["capability"] in {"segment", "segmentation", "text.segment"} or task["capability"].startswith("spacetime.")
        if local_capability and (status in {"supplemented", "knowledge_supplement", "clarification", "user_input"} or (status == "success" and payload.get("resume_local") is True)):
            patch = payload.get("input_patch")
            if patch is not None:
                task["input"] = merge_objects(task["input"], require_object(patch, "/payload/input_patch"))
            knowledge_records = payload.get("knowledge_records")
            if knowledge_records is not None:
                require_object({"records": knowledge_records}, "/payload/knowledge_records")
                if not isinstance(knowledge_records, list):
                    raise StableError("KNOWLEDGE_RECORDS_INVALID", "knowledge_records must be an array", "/payload/knowledge_records")
                task["input"].setdefault("dictionary", []).extend(clone(knowledge_records))
            if task["state"].startswith("waiting_"):
                self._transition(task, "queued", "supplement receipt accepted; local recompute queued")
            self._save_tasks(tasks)
            self._commit_prepared_receipt(prepared, receipt_record)
            return self._execute_locked(task_id)
        if status in RECEIPT_SUCCESS_STATUSES:
            result = payload.get("result", payload.get("output"))
            if result is None:
                result = {"receipt_status": "success", "note": "external receipt contained no structured result"}
            if task["state"].startswith("waiting_") or task["state"] in {"correcting", "ready", "queued"}:
                self._transition(task, "running", "matching success receipt resumed task")
            correction = self._active_correction(task)
            result_ref = self._store_successful_result(task, result, correction, receipt_id=receipt_id)
            # The result is durable before the task snapshot.  Journaling this
            # intermediate phase makes a crash/restart recovery distinguish
            # "memory written, task not committed" from a mere prepared request.
            self._append_receipt_dedupe({
                **prepared, "phase": "result_written",
                "result_memory_id": result_ref.get("memory_id"),
                "result_memory_ref": clone(result_ref),
            })
            if correction is not None:
                correction["status"] = "recomputed"
                self._set_meta(task, "active_correction_id", None)
            plan = self._meta(task, "worker_plan")
            steps = plan.get("steps") if isinstance(plan, dict) else None
            current_index = next((
                index for index, step in enumerate(steps or [])
                if isinstance(step, dict) and str(step.get("step_id")) == str(payload.get("step_id", task["step_id"]))
            ), None)
            has_remaining_steps = (
                correction is None and isinstance(steps, list) and current_index is not None
                and current_index + 1 < len(steps)
            )
            if has_remaining_steps:
                # The receipt completes only the original external step.  Move
                # the durable cursor now so its redelivery is a late duplicate
                # and only the next queued execution.step can continue.
                plan["cursor"] = current_index + 1
                plan["last_completed_step_id"] = task["step_id"]
                plan["last_result_id"] = self._meta(task, "current_result_id")
                self._transition(task, "queued", "external step result committed; sequential continuation eligible")
                self._set_meta(task, "external_resume", {
                    "receipt_id": receipt_id,
                    "completed_step_id": task["step_id"],
                    "next_step_id": steps[current_index + 1].get("step_id"),
                    "status": "ready",
                })
                self._set_meta(task, "current_attempt_status", "completed")
            else:
                self._transition(task, "succeeded", "success receipt accepted; final step completed")
                self._set_meta(task, "external_resume", None)
                self._clear_retry_after_success(task, receipt_now)
        elif status in {"missing", "knowledge_missing"}:
            error = payload.get("error") or {"code": "KNOWLEDGE_REQUIRED", "missing": payload.get("missing", [])}
            error = require_object(error, "/payload/error")
            task["error"] = clone(error)
            self._request_supplement_locked(task, error)
        elif status in RECEIPT_PENDING_STATUSES:
            target = "waiting_external" if str(payload.get("effect_type", "")).startswith("external") else "waiting_supplement"
            if task["state"] != target:
                self._transition(task, target, "receipt reports pending effect")
        else:
            error = require_object(payload.get("error", {"code": "EXTERNAL_EFFECT_FAILED", "message": "effect failed"}), "/payload/error")
            classification = classify_error(error)
            if classification["retryable"]:
                self._schedule_retry_locked(task, error, classification, receipt_now)
            else:
                self._terminate_with_error(task, error, "failure receipt accepted")
        self._save_tasks(tasks)
        self._commit_prepared_receipt(prepared, receipt_record)
        return {
            "task_id": task_id, "applied": True, "duplicate": False, "late": False,
            "state": task["state"], "result": task["result"], "error": task["error"],
            "memory_refs": self._task_view(task)["memory_refs"],
            **self._effect_receipt_fields(task, effect_id),
        }

    @staticmethod
    def _correction_input_patch(payload: dict[str, Any], correction_value: Any) -> tuple[dict[str, Any] | None, Any]:
        """Extract explicit input patches while retaining the legacy patch echo.

        Only an explicit ``input_patch`` changes execution input.  The legacy
        ``correction``/``patch`` value remains an audit echo, so callers that
        used it merely to count attempts keep their previous task input.
        """
        nested = correction_value.get("input_patch") if isinstance(correction_value, dict) else None
        top_level = payload.get("input_patch")
        patch: dict[str, Any] | None = None
        if nested is not None:
            patch = require_object(nested, "/payload/correction/input_patch")
        if top_level is not None:
            top_object = require_object(top_level, "/payload/input_patch")
            patch = top_object if patch is None else merge_objects(patch, top_object)
        if patch is not None:
            reject_secret_fields(patch, "/payload/input_patch")
        return clone(patch), clone(correction_value)

    def _terminate_correction_budget(
        self, task: dict[str, Any], exc: StableError, tasks: dict[str, dict[str, Any]],
        *, cause: str = "correction_budget_exhausted", suffix: str | None = None,
        terminal_code: str | None = None,
    ) -> dict[str, Any]:
        """Persist a terminal correction stop and its versioned memory audit."""
        if task["state"] == "succeeded":
            self._transition(task, "correcting", "correction stop requested")
        error = exc.as_dict()
        if terminal_code is not None:
            error["details"] = {**error.get("details", {}), "audit_error_code": error["code"]}
            error["code"] = terminal_code
        self._terminate_with_error(task, error, "correction stopped with terminal audit")
        # ``failed`` is an explicit terminal correction outcome but remains
        # correctable through an independent problem_key, preserving the
        # per-problem/total-budget distinction.  Operators can still terminate
        # or cancel it explicitly.
        self._set_meta(task, "current_attempt_status", "failed")
        self._set_meta(task, "terminal_cause", cause)
        self._set_meta(task, "terminated_at", self._logical_now())
        self._set_meta(task, "next_retry_at", None)
        self._close_pending_effects(task, "failed", self._logical_now())
        self._cancel_task_messages_locked(task["task_id"], self._logical_now(), cause)
        identity_suffix = suffix or f"{error['code']}-{task['counts'].get('correction_attempts', 0)}"
        ref = self._record_terminal_audit_memory(
            task, error, None, self._logical_now(), cause=cause, identity_suffix=identity_suffix,
        )
        self._record_operation_event(task, "task.correction_terminal", reason=error["code"], cause=cause)
        self._save_tasks(tasks)
        return ref

    @staticmethod
    def _uncorrectable_correction(payload: dict[str, Any], correction_value: Any, error: dict[str, Any]) -> str | None:
        """Return a stable reason for forbidden/unverifiable correction commands.

        Only declarative input/knowledge/parameter/mapping patches and pinned
        logic selections are accepted here.  Arbitrary shell/code/history or
        permission mutations can never be executed by ``task.correct``.
        """
        classification = classify_error(error) if error.get("code") else None
        if (
            classification is not None and classification["known"]
            and error.get("code") not in TERMINAL_CORRECTION_REASONS
            and not classification["correctable"]
        ):
            # Human-input/knowledge-missing errors have their own waiting
            # branches and may still be corrected with the requested data.
            if classification["category"] not in {"human_input", "knowledge_missing", "conflict"}:
                return "CORRECTION_UNCORRECTABLE"
        forbidden_keys = {
            "command", "shell", "exec", "execute", "subprocess", "code", "source_code",
            "patch_code", "history", "memory", "permissions", "policy", "secret",
        }
        candidates = [payload]
        if isinstance(correction_value, dict):
            candidates.append(correction_value)
        for candidate in candidates:
            for key in candidate:
                lowered = str(key).lower()
                if lowered in forbidden_keys or lowered.endswith(("_command", "_executable")):
                    return "CORRECTION_UNCORRECTABLE"
        command = payload.get("command")
        if command is not None and str(command).lower() not in {"correct", "input_patch", "logic_recompute"}:
            return "CORRECTION_UNCORRECTABLE"
        return None

    @staticmethod
    def _checkpoint_logic(task: dict[str, Any], step_id: str) -> dict[str, Any] | None:
        """Read the actual logic identity recorded at a step checkpoint."""
        checkpoint = (task.get("step_checkpoints") or {}).get(step_id)
        if not isinstance(checkpoint, dict):
            return None
        actual = checkpoint.get("logic")
        if isinstance(actual, dict):
            return clone(actual)
        if checkpoint.get("logic_version") is None:
            return None
        return {
            "version": checkpoint.get("logic_version"),
            "source_sha256": checkpoint.get("logic_source_sha256"),
            "entrypoint": checkpoint.get("logic_entrypoint"),
        }

    @staticmethod
    def _requested_logic_ref(payload: dict[str, Any], correction_value: Any) -> Any:
        """Extract an explicit recompute binding from supported API aliases."""
        if payload.get("logic_ref") is not None:
            return clone(payload["logic_ref"])
        for key in ("logic_recompute", "recompute"):
            selection = payload.get(key)
            if isinstance(selection, dict) and selection.get("logic_ref") is not None:
                return clone(selection["logic_ref"])
        if isinstance(correction_value, dict):
            if correction_value.get("logic_ref") is not None:
                return clone(correction_value["logic_ref"])
            for key in ("logic_recompute", "recompute"):
                selection = correction_value.get(key)
                if isinstance(selection, dict) and selection.get("logic_ref") is not None:
                    return clone(selection["logic_ref"])
        return None

    def _invalidate_logic_impact(
        self,
        task: dict[str, Any],
        *,
        step_id: str,
        affected_steps: list[str],
        impact_scope: dict[str, Any],
        target_ref: dict[str, Any] | None,
        switch_id: str | None = None,
    ) -> None:
        """Mark dependent checkpoints stale and rewind a sequential worker plan.

        Historical checkpoint envelopes remain append-only audit data.  Only
        the task's projections are marked; the recomputed target is replaced
        after successful execution by the existing correction flow.
        """
        affected = list(dict.fromkeys([step_id, *affected_steps]))
        checkpoint_ids = list(task.get("step_checkpoints") or {})
        for current_id in checkpoint_ids:
            if current_id == step_id and step_id not in affected_steps:
                continue
            if current_id not in affected_steps and current_id != step_id:
                continue
            checkpoint = task["step_checkpoints"][current_id]
            if not isinstance(checkpoint, dict):
                continue
            if current_id == step_id:
                checkpoint["recompute_requested"] = True
                checkpoint["recompute_reason"] = "logic_version_switch"
                continue
            archived = clone(checkpoint)
            archived.update({
                "status": "pending_recompute",
                "invalidated": True,
                "invalidated_by_logic_switch": True,
                "recompute_reason": "dependent_logic_impact",
                "invalidated_by_switch_id": switch_id,
                "impact_scope": clone(impact_scope),
                "target_checkpoint_ref": clone(target_ref),
            })
            self._extensions(task).setdefault("checkpoint_history", []).append(archived)
            checkpoint.update({
                "status": "pending_recompute",
                "invalidated": True,
                "recompute_requested": True,
                "invalidated_by_logic_switch": True,
                "invalidated_by_switch_id": switch_id,
            })
            completed = task.get("completed_steps")
            if isinstance(completed, list):
                task["completed_steps"] = [item for item in completed if item != current_id]
        plan = self._meta(task, "worker_plan")
        if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
            indexes = [
                index for index, step in enumerate(plan["steps"])
                if isinstance(step, dict) and str(step.get("step_id")) in affected
            ]
            if indexes:
                plan["cursor"] = min(integer(plan.get("cursor", 0), minimum=0), min(indexes))
                plan["logic_recompute_pending"] = True
                plan["affected_steps"] = clone(affected)
        self._set_meta(task, "logic_impact", {
            "target_step_id": step_id,
            "affected_steps": clone(affected),
            "impact_scope": clone(impact_scope),
            "target_checkpoint_ref": clone(target_ref),
            "status": "pending_recompute",
        })

    def correct(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Register one bounded correction attempt for an independent problem.

        The fourth attempt for the same normalized ``problem_key`` fails with
        ``CORRECTION_LIMIT``.  Distinct steps/targets/error codes have separate
        counters, while the task-wide correction and recompute budgets still
        apply.  An object ``input_patch`` is merged into ``task.input`` and the
        old result/memory/checkpoint is retained before recomputation.
        """
        payload = require_object(payload, "/payload")
        task_id = require_string(payload.get("task_id"), "/payload/task_id", allow_empty=False)
        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            if task["state"] in TERMINAL_STATES:
                terminal_ref = self._meta(task, "terminal_audit_ref")
                raise StableError(
                    "TASK_TERMINAL", "cannot correct a terminal task", "/task/state",
                    details={"state": task["state"], "terminal_reason": task.get("terminal_reason"), "memory_ref": clone(terminal_ref)},
                )
            if (
                task["state"] == "failed"
                and task.get("terminal_reason") in TERMINAL_CORRECTION_REASONS
                and not (
                    task.get("terminal_reason") == "CORRECTION_LIMIT"
                    and self._meta(task, "terminal_cause") == "per_problem_limit"
                )
            ):
                terminal_ref = self._meta(task, "terminal_audit_ref")
                raise StableError(
                    str(task["terminal_reason"]), "correction stop is terminal for this task", "/task/state",
                    details={"state": task["state"], "terminal_cause": self._meta(task, "terminal_cause"), "memory_ref": clone(terminal_ref)},
                )
            error = payload.get("error") or task.get("error") or {}
            if not isinstance(error, dict):
                raise StableError("OBJECT_INVALID", "error must be a JSON object", "/payload/error")
            target_ref = payload.get("target_ref", error.get("path", ""))
            step_id = str(payload.get("step_id", task["step_id"]))
            problem_key = payload.get("problem_key") or f"{task_id}:{step_id}:{error.get('code', 'UNKNOWN')}:{target_ref}"
            attempts = task["problem_attempts"].get(problem_key, 0)
            per_problem_limit = task["budget"]["max_corrections_per_problem"]
            correction_value = payload.get("correction", payload.get("patch", {}))
            uncorrectable = self._uncorrectable_correction(payload, correction_value, error)
            if uncorrectable is not None:
                exc = StableError(
                    uncorrectable, "correction command or source error cannot be corrected",
                    "/payload/correction",
                    details={"problem_key": problem_key, "error_code": error.get("code"), "reason": "forbidden_or_uncorrectable"},
                )
                self._terminate_correction_budget(task, exc, tasks, cause="uncorrectable", suffix=f"uncorrectable-{problem_key}")
                raise exc
            if attempts >= per_problem_limit:
                exc = StableError("CORRECTION_LIMIT", f"per-problem correction limit of {per_problem_limit} reached", "/payload/problem_key", details={"problem_key": problem_key, "attempts": attempts, "max": per_problem_limit})
                self._terminate_correction_budget(task, exc, tasks, cause="per_problem_limit", suffix=f"limit-{problem_key}")
                exc.details["terminal_audit_ref"] = clone(self._meta(task, "terminal_audit_ref"))
                exc.details["memory_ref"] = clone(self._meta(task, "terminal_audit_ref"))
                raise exc
            if task["counts"]["correction_attempts"] >= task["budget"]["max_total_corrections"]:
                exc = StableError("TASK_CORRECTION_BUDGET_EXCEEDED", "task-wide correction budget exhausted", "/task/counts/correction_attempts", details={"max_total_corrections": task["budget"]["max_total_corrections"]})
                ref = self._terminate_correction_budget(task, exc, tasks, cause="total_correction_budget", suffix="total-correction-budget")
                exc.details["terminal_audit_ref"] = clone(ref)
                exc.details["memory_ref"] = clone(ref)
                raise exc
            if task["counts"]["recomputed_steps"] >= task["budget"]["max_recomputed_steps"]:
                exc = StableError("RECOMPUTE_BUDGET_EXCEEDED", "recomputed-step budget exhausted", "/task/counts/recomputed_steps", details={"max_recomputed_steps": task["budget"]["max_recomputed_steps"]})
                ref = self._terminate_correction_budget(task, exc, tasks, cause="recompute_budget", suffix="recompute-budget")
                exc.details["terminal_audit_ref"] = clone(ref)
                exc.details["memory_ref"] = clone(ref)
                raise exc
            input_patch, patch_echo = self._correction_input_patch(payload, correction_value)
            requested_logic_ref = self._requested_logic_ref(payload, correction_value)
            recompute_selection = payload.get("logic_recompute")
            if recompute_selection is None and isinstance(correction_value, dict):
                recompute_selection = correction_value.get("logic_recompute")
            if recompute_selection is None:
                recompute_selection = payload.get("recompute")
            if recompute_selection is None and isinstance(correction_value, dict):
                recompute_selection = correction_value.get("recompute")
            if recompute_selection is not None:
                recompute_selection = require_object(recompute_selection, "/payload/logic_recompute")
            checkpoint_ref = payload.get("checkpoint_ref")
            if checkpoint_ref is None and isinstance(correction_value, dict):
                checkpoint_ref = correction_value.get("checkpoint_ref")
            affected_steps = payload.get("affected_steps")
            if affected_steps is None and isinstance(recompute_selection, dict):
                affected_steps = recompute_selection.get("affected_steps")
            if affected_steps is None and isinstance(correction_value, dict):
                affected_steps = correction_value.get("affected_steps")
            if affected_steps is None:
                affected_steps = []
            if not isinstance(affected_steps, list) or not all(isinstance(item, str) and item for item in affected_steps):
                raise StableError("FIELD_TYPE_INVALID", "affected_steps must be a nonempty-string array", "/payload/affected_steps")
            impact_scope = payload.get("impact_scope")
            if impact_scope is None and isinstance(recompute_selection, dict):
                impact_scope = recompute_selection.get("impact_scope")
            if impact_scope is None and isinstance(correction_value, dict):
                impact_scope = correction_value.get("impact_scope")
            if impact_scope is None:
                impact_scope = {}
            require_object(impact_scope, "/payload/impact_scope")
            # Verify the selected v2 before consuming correction budgets or
            # mutating task state.  No module import occurs in verify_binding.
            requested_verified = None
            if requested_logic_ref is not None:
                selection_task = clone(task)
                selection_task["input"] = clone(task["input"])
                requested_verified = self._verify_task_logic(selection_task, {"logic_ref": requested_logic_ref})
            old_logic = self._checkpoint_logic(task, step_id)
            if old_logic is None:
                old_logic = clone(self._meta(task, "last_logic"))
            logic_changed = bool(
                requested_verified is not None
                and (
                    not isinstance(old_logic, dict)
                    or (old_logic.get("version") or old_logic.get("logic_version")) != requested_verified["binding"]["version"]
                    or old_logic.get("source_sha256") != requested_verified["binding"]["expected_sha256"]
                )
            )
            correction_fingerprint = content_hash({
                "correction": correction_value,
                "logic_ref": requested_logic_ref,
                "checkpoint_ref": checkpoint_ref,
                "affected_steps": affected_steps,
            })
            problem_patches = task.setdefault("problem_last_patches", {})
            if payload.get("no_change") is True or (
                correction_fingerprint == problem_patches.get(problem_key)
                and payload.get("allow_repeat") is not True
                and not logic_changed
            ):
                task["no_change_count"] = task.get("no_change_count", 0) + 1
                no_change_error = {
                    "code": NO_IMPROVEMENT_REASON,
                    "message": "correction did not change the proposed patch",
                    "path": "/payload/correction",
                    "retryable": False,
                    "missing": [],
                    "details": {"problem_key": problem_key, "count": task["no_change_count"]},
                }
                task["last_correction_error"] = no_change_error
                ref = self._terminate_correction_budget(
                    task, StableError(NO_IMPROVEMENT_REASON, no_change_error["message"], "/payload/correction", details=no_change_error["details"]),
                    tasks, cause="no_improvement", suffix=f"no-improvement-{problem_key}",
                )
                return {
                    "task_id": task_id, "problem_key": problem_key, "accepted": False,
                    "reason": NO_IMPROVEMENT_REASON, "state": task["state"], "attempts": attempts,
                    "terminal_reason": NO_IMPROVEMENT_REASON, "legacy_terminal_reason": NO_IMPROVEMENT_REASON,
                    "terminal_error": clone(task["terminal_error"]),
                    "memory_ref": clone(ref), "terminal_audit_ref": clone(ref),
                }
            try:
                self._consume_step(task)
            except StableError as exc:
                ref = self._terminate_correction_budget(task, exc, tasks, cause="step_budget", suffix="step-budget")
                exc.details["terminal_audit_ref"] = clone(ref)
                exc.details["memory_ref"] = clone(ref)
                raise
            task["counts"]["correction_attempts"] += 1
            task["counts"]["recomputed_steps"] += 1
            task["problem_attempts"][problem_key] = attempts + 1
            problem_patches[problem_key] = correction_fingerprint
            task["last_correction_fingerprint"] = correction_fingerprint
            if input_patch is not None:
                task["input"] = merge_objects(task["input"], input_patch, path="/task/input")
                plan = self._meta(task, "worker_plan")
                if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
                    for planned_step in plan["steps"]:
                        if isinstance(planned_step, dict) and str(planned_step.get("step_id")) == step_id and isinstance(planned_step.get("input"), dict):
                            planned_step["input"] = merge_objects(planned_step["input"], clone(input_patch), path="/task/input")
                            task["input"] = clone(planned_step["input"])
                            break
            if task["state"] != "correcting":
                self._transition(task, "correcting", "correction requested after failure" if task["state"] == "failed" else "bounded correction requested")
            effective_affected_steps = list(dict.fromkeys([step_id, *affected_steps])) if (
                requested_verified is not None or recompute_selection is not None or affected_steps or impact_scope
            ) else []
            correction = {
                "correction_id": f"correction-{task['counts']['correction_attempts']}",
                "problem_key": problem_key,
                "attempt": attempts + 1,
                "step_id": step_id,
                "patch": patch_echo,
                "input_patch": clone(input_patch),
                "checkpoint_ref": clone(checkpoint_ref),
                "status": "queued",
                "execution_started": False,
                "old_result": None,
                "old_memory_ref": None,
                "new_memory_ref": None,
                "invalidation_memory_ref": None,
                "error": clone(error),
                "old_logic": clone(old_logic),
                "new_logic": clone(requested_verified["logic"] if requested_verified is not None else None),
                "requested_logic_ref": clone(requested_logic_ref),
                "logic_ref": clone(requested_logic_ref),
                "logic_recompute": {
                    "from_version": (old_logic or {}).get("version") or (old_logic or {}).get("logic_version"),
                    "to_version": requested_verified["binding"]["version"] if requested_verified is not None else None,
                    "expected_sha256": requested_verified["binding"]["expected_sha256"] if requested_verified is not None else None,
                    "entrypoint": requested_verified["binding"]["entrypoint"] if requested_verified is not None else None,
                    "checkpoint_ref": clone(checkpoint_ref),
                    "affected_steps": clone(effective_affected_steps),
                    "impact_scope": clone(impact_scope),
                    "status": "selected",
                } if requested_verified is not None or recompute_selection is not None else None,
                "affected_steps": clone(effective_affected_steps),
                "impact_scope": clone(impact_scope),
            }
            self._capture_correction_history(task, correction, checkpoint_ref)
            if requested_verified is not None or recompute_selection is not None or affected_steps or impact_scope:
                self._invalidate_logic_impact(
                    task, step_id=step_id, affected_steps=affected_steps,
                    impact_scope=impact_scope, target_ref=checkpoint_ref,
                    switch_id=correction["correction_id"],
                )
                if requested_verified is not None:
                    selections = self._extensions(task).setdefault("logic_step_selections", {})
                    for affected_id in effective_affected_steps:
                        selections[affected_id] = clone(requested_verified["binding"])
                plan = self._meta(task, "worker_plan")
                if isinstance(plan, dict) and isinstance(plan.get("steps"), list):
                    for affected_id in effective_affected_steps:
                        self._queue_submit_locked("execution_queue", {
                            "message_type": "execution.step",
                            "task_id": task["task_id"],
                            "root_task_id": task["root_task_id"],
                            "parent_task_id": task.get("parent_task_id"),
                            "parent_message_id": task.get("execution_message_id"),
                            "step_id": affected_id,
                            "run_id": self._meta(task, "worker_run_id"),
                            "priority": payload.get("priority", 10),
                            "capability": task.get("capability"),
                            "payload": {"capability": task.get("capability"), "recompute_from_checkpoint": checkpoint_ref},
                            "idempotency_key": f"logic-switch:{correction['correction_id']}:{affected_id}",
                        })
            # Friendly aliases make the audit record independent of the
            # caller's chosen old/new terminology.
            correction["previous_result"] = clone(correction["old_result"])
            correction["previous_memory_ref"] = clone(correction["old_memory_ref"])
            task.setdefault("correction_history", []).append(correction)
            self._set_meta(task, "active_correction_id", correction["correction_id"])
            self._set_meta(task, "last_correction_id", correction["correction_id"])
            self._set_meta(task, "last_correction", clone(correction))
            task["error"] = None
            task["terminal_error"] = None
            task["terminal_reason"] = None
            self._queue_submit_locked("execution_queue", {"message_type": "computation.correct", "task_id": task_id, "root_task_id": task["root_task_id"], "step_id": step_id, "payload": correction, "priority": payload.get("priority", 10)})
            self._transition(task, "queued", "correction queued for recompute")
            self._save_tasks(tasks)
            return {"task_id": task_id, "problem_key": problem_key, "attempt": attempts + 1, "remaining": per_problem_limit - (attempts + 1), "correction": correction, "state": task["state"]}

    def task_events(
        self,
        task_id: str,
        *,
        after_sequence: int = 0,
        include_states: bool = False,
        limit: int | None = None,
        cursor: str | int | None = None,
    ) -> dict[str, Any]:
        """Return one deterministic checkpoint page of the task event suffix.

        ``after_sequence`` is the initial exclusive sequence checkpoint and
        ``cursor`` is the opaque ``next_cursor`` returned by a previous page.
        Pages never scan beyond the retained embedded log; the caller can use
        ``next_after_sequence`` without loading all events at once.  Missing
        sequences caused by explicit frame compaction are reported as gaps,
        not silently renumbered.  No separate event file is created.
        """
        if cursor is not None:
            if after_sequence not in (0, None):
                raise StableError("INPUT_INVALID", "use either after_sequence or cursor, not both", "/payload/cursor")
            if isinstance(cursor, str) and cursor.startswith("event-seq:"):
                cursor_value = cursor.removeprefix("event-seq:")
            else:
                cursor_value = cursor
            after_sequence = integer(cursor_value, name="cursor", path="/payload/cursor", minimum=0)
        after_sequence = integer(after_sequence, name="after_sequence", path="/payload/after_sequence", minimum=0)
        page_limit = None if limit is None else integer(limit, name="limit", path="/payload/limit", minimum=1, maximum=1000)
        with self._lock():
            task = self._require_task(self._load_tasks(), task_id)
            extensions = self._extensions(task)
            events = extensions.get("event_log", [])
            retained_sequences = sorted(
                integer(event.get("event_seq"), minimum=1)
                for event in events if isinstance(event, dict) and event.get("event_seq") is not None
            )
            selected = []
            next_after = after_sequence
            has_more = False
            for event in events:
                if not isinstance(event, dict):
                    continue
                seq = integer(event.get("event_seq"), minimum=1)
                if seq <= after_sequence:
                    continue
                if page_limit is not None and len(selected) >= page_limit:
                    has_more = True
                    break
                item = clone(event)
                if not include_states:
                    item.pop("state", None)
                selected.append(item)
                next_after = seq
            position = task_event_position(task)
            later_sequences = [seq for seq in retained_sequences if seq > after_sequence]
            expected = after_sequence + 1
            gaps = []
            for seq in later_sequences:
                if seq > expected:
                    gaps.append({"after": expected - 1, "next": seq, "missing_count": seq - expected})
                expected = max(expected, seq + 1)
            compaction = clone(extensions.get("event_compaction")) if isinstance(extensions.get("event_compaction"), dict) else None
            return {
                "task_id": task_id,
                "task_uid": extensions.get("task_uid"),
                "run_id": self._task_run_id(task),
                "run_uid": extensions.get("run_uid"),
                "trajectory_id": extensions.get("trajectory_id"),
                "trajectory_uid": extensions.get("trajectory_uid"),
                "position": position,
                "next_position": position,
                "after_sequence": after_sequence,
                "events": selected,
                "count": len(selected),
                "limit": page_limit,
                "has_more": has_more,
                "next_after_sequence": next_after if has_more else None,
                "next_cursor": f"event-seq:{next_after}" if has_more else None,
                "checkpoint": {
                    "after_sequence": after_sequence,
                    "last_event_sequence": next_after,
                    "position": position,
                    "complete_suffix_retained": not gaps,
                },
                "gaps": gaps,
                "compaction": compaction,
                "event_source": "task.extensions.event_log",
                "separate_event_log_created": False,
            }

    def replay_task_events(
        self,
        payload: dict[str, Any],
        events: Iterable[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Fold a stored/external event suffix for one task without saving it."""
        payload = require_object(payload, "/payload")
        task_id = require_string(payload.get("task_id"), "/payload/task_id", allow_empty=False)
        snapshot = payload.get("snapshot")
        if snapshot is None:
            snapshot_id = payload.get("snapshot_id")
            if snapshot_id is not None:
                snapshot_id = require_string(snapshot_id, "/payload/snapshot_id", allow_empty=False)
                path = self.snapshots_dir / f"{snapshot_id}.json"
                if not path.exists():
                    raise StableError("SNAPSHOT_NOT_FOUND", "snapshot does not exist", "/payload/snapshot_id")
                snapshot = parse_json(path.read_text(encoding="utf-8"))
            else:
                with self._lock():
                    snapshot = self._require_task(self._load_tasks(), task_id)
        snapshot = require_object(snapshot, "/payload/snapshot")
        snapshot_task = snapshot.get("task") if isinstance(snapshot.get("task"), dict) else snapshot
        if snapshot_task.get("task_id") != task_id:
            raise StableError("SOURCE_INVALID", "snapshot task_id does not match replay task_id", "/payload/task_id")
        suffix = events if events is not None else payload.get("events")
        if suffix is None and payload.get("snapshot_id") is not None:
            # The stored snapshot ends before the current embedded task log;
            # read the real suffix from the existing task history.  No new
            # event file or independent queue log is introduced.
            with self._lock():
                current_task = self._require_task(self._load_tasks(), task_id)
            current_extensions = self._extensions(current_task)
            snapshot_position = task_event_position(snapshot_task)
            suffix = [
                clone(event) for event in current_extensions.get("event_log", [])
                if isinstance(event, dict) and integer(event.get("event_seq", 0), minimum=0) > snapshot_position
            ]
        archive_relative = None
        if isinstance(snapshot_task.get("extensions"), dict):
            compaction = snapshot_task["extensions"].get("event_compaction")
            if isinstance(compaction, dict) and isinstance(compaction.get("archive"), dict):
                archive_relative = compaction["archive"].get("path")
        if archive_relative is None and payload.get("snapshot_id") is not None:
            with self._lock():
                current_for_archive = self._require_task(self._load_tasks(), task_id)
            current_compaction = self._extensions(current_for_archive).get("event_compaction")
            if isinstance(current_compaction, dict) and isinstance(current_compaction.get("archive"), dict):
                archive_relative = current_compaction["archive"].get("path")
        events_to_fold = suffix
        archive_replay = None
        if archive_relative:
            archive_path = (self.root / str(archive_relative)).resolve()
            if self.event_archive_dir.resolve() not in archive_path.parents or archive_path.suffix != ".jsonl" or not archive_path.is_file():
                raise StableError("CHECKPOINT_CORRUPT", "compacted event archive path is invalid", "/snapshot/task/extensions/event_compaction/archive/path")
            archived_events = [parse_json(line) for line in archive_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            events_to_fold = [*archived_events, *suffix]
            archive_replay = {"path": archive_relative, "archived_event_count": len(archived_events), "history_preserved": True}
        result = fold_task_event_suffix(
            snapshot, events_to_fold,
            after_sequence=payload.get("after_sequence"),
            strict=payload.get("strict", True) is not False,
        )
        if archive_replay is not None:
            result["archive_replay"] = archive_replay
        result["comparison"] = None
        if payload.get("compare_current") is True:
            with self._lock():
                current = self._require_task(self._load_tasks(), task_id)
            differences = canonical_compare(current, result["next_state"])
            result["comparison"] = {
                "matches_current": not differences,
                "difference_count": len(differences),
                "differences": differences[:100],
                "compared": "full_task_state_including_embedded_event_log",
            }
        return result

    def save_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Persist a restorable task snapshot and its queue positions."""
        payload = require_object(payload, "/payload")
        task_id = require_string(payload.get("task_id"), "/payload/task_id", allow_empty=False)
        snapshot_id = payload.get("snapshot_id") or f"snapshot-{task_id}"
        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            positions = {}
            for queue in QUEUES:
                messages, event_seq = self._load_queue(queue)
                task_messages = [clone(message) for message in messages.values() if message.get("task_id") == task_id]
                positions[queue] = {"event_seq": event_seq, "message_ids": [message["message_id"] for message in task_messages], "messages": task_messages}
            plan = self._meta(task, "worker_plan")
            snapshot = {
                "schema_version": SCHEMA_VERSION, "snapshot_id": snapshot_id, "task_id": task_id,
                "event_version": ID_VERSION,
                "event_position": task_event_position(task),
                "task": clone(task), "queue_positions": positions,
                "pending_effects": clone(task["pending_effects"]),
                "checkpoint_ref": payload.get("checkpoint_ref", self._meta(task, "current_checkpoint_ref")),
                "checkpoint_matrix": {
                    "phase": payload.get("phase") or task.get("result_status") or "pending",
                    "state": task["state"],
                    "latest_step": task.get("latest_step"),
                    "result_written": bool(self._meta(task, "current_memory_ref") or task.get("pending_result_memory_id")),
                    "committed": task["state"] in {"succeeded", "failed", "terminated", "cancelled"} or bool(task.get("receipts")),
                    "current_result_id": self._meta(task, "current_result_id"),
                    "current_memory_ref": clone(self._meta(task, "current_memory_ref")),
                    "restore_epoch": self._receipt_epoch(task),
                    "receipt_ids": [item.get("receipt_id") for item in task.get("receipts", []) if isinstance(item, dict)],
                    "worker_cursor": plan.get("cursor") if isinstance(plan, dict) else None,
                },
                "memory_refs": clone(task["memory_refs"]),
            }
            snapshot["snapshot_hash"] = content_hash(snapshot)
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
            path = self.snapshots_dir / f"{snapshot_id}.json"
            if path.exists() and payload.get("overwrite") is not True:
                raise StableError("SNAPSHOT_EXISTS", "snapshot_id already exists; set overwrite=true explicitly", "/payload/snapshot_id")
            path.write_text(canonical_json(snapshot), encoding="utf-8")
        return {"snapshot_id": snapshot_id, "task_id": task_id, "path": path.name, "state": task["state"], "event_position": task_event_position(task), "queue_positions": positions}

    def restore_snapshot(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Restore task state, counters and pending effects from a snapshot."""
        payload = require_object(payload, "/payload")
        snapshot_id = require_string(payload.get("snapshot_id"), "/payload/snapshot_id", allow_empty=False)
        path = self.snapshots_dir / f"{snapshot_id}.json"
        if not path.exists():
            raise StableError("SNAPSHOT_NOT_FOUND", "snapshot does not exist", "/payload/snapshot_id")
        snapshot = parse_json(path.read_text(encoding="utf-8"))
        if not isinstance(snapshot, dict):
            raise StableError("CHECKPOINT_CORRUPT", "snapshot root must be an object", "/snapshot")
        if snapshot.get("schema_version") != SCHEMA_VERSION:
            raise StableError(
                "SCHEMA_VERSION_UNSUPPORTED", "snapshot schema_version is incompatible",
                "/snapshot/schema_version",
                details={"supported": SCHEMA_VERSION, "actual": snapshot.get("schema_version")},
            )
        if snapshot.get("event_version") != ID_VERSION:
            raise StableError(
                "SCHEMA_VERSION_UNSUPPORTED", "snapshot event_version is incompatible",
                "/snapshot/event_version",
                details={"supported": ID_VERSION, "actual": snapshot.get("event_version")},
            )
        integrity = "legacy_unverified"
        if snapshot.get("snapshot_hash") is not None:
            expected_hash = snapshot["snapshot_hash"]
            unsigned = {key: value for key, value in snapshot.items() if key != "snapshot_hash"}
            if content_hash(unsigned) != expected_hash:
                raise StableError("CHECKPOINT_CORRUPT", "snapshot content hash mismatch", "/snapshot/snapshot_hash")
            integrity = "sha256_verified"
        task = require_object(snapshot.get("task"), "/snapshot/task")
        if task.get("schema_version") != SCHEMA_VERSION:
            raise StableError(
                "SCHEMA_VERSION_UNSUPPORTED", "snapshot task schema_version is incompatible",
                "/snapshot/task/schema_version",
                details={"supported": SCHEMA_VERSION, "actual": task.get("schema_version")},
            )
        task_id = task["task_id"]
        with self._lock():
            tasks = self._load_tasks()
            current = tasks.get(task_id)
            previous_epoch = self._receipt_epoch(current if current is not None else task)
            if current is not None:
                self._export_task_receipts_to_dedupe(current, previous_epoch)
            task = clone(task)
            # A restore starts a new receipt-attempt generation.  Prepared
            # journal entries from before this point must not be replayed into
            # the older task state; committed IDs remain permanent duplicates.
            self._set_meta(task, "restore_epoch", previous_epoch + 1)
            tasks[task_id] = task
            self._save_tasks(tasks)
            restored_positions = {}
            for queue, position in (snapshot.get("queue_positions") or {}).items():
                if queue not in QUEUES or not isinstance(position, dict):
                    continue
                messages = position.get("messages", [])
                if messages:
                    self._append_event(queue, "restore", {"messages": messages, "restored_from": snapshot_id})
                restored_positions[queue] = {"restored_messages": len(messages), "snapshot_event_seq": position.get("event_seq")}
        return {"restored": True, "snapshot_id": snapshot_id, "task_id": task_id, "state": task["state"], "snapshot_integrity": integrity, "queue_positions": restored_positions, "pending_effects": task["pending_effects"], "memory_refs": self._task_view(task)["memory_refs"]}

    COMMAND_REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
        "task.get": ("task_id",),
        "task.view": ("task_id",),
        "task.events": ("task_id",),
        "task.replay": ("task_id",),
        "task.execute": ("task_id",),
        "task.cancel": ("task_id",),
        "task.terminate": ("task_id",),
        "task.retry": ("task_id",),
        "task.retry_due": (),
        "task.receipt": ("task_id", "receipt_id", "status"),
        "task.correct": ("task_id", "problem_key"),
        "task.snapshot": ("task_id", "snapshot_id"),
        "task.restore": ("snapshot_id",),
        "task.archive": ("task_id",),
        "task.cleanup": ("task_id",),
        "task.diagnostics": ("task_id",),
        "queue.view": ("queue",),
        "queue.claim": ("queue",),
        "queue.ack": ("queue", "message_id", "lease_token"),
        "queue.recover": ("queue",),
    }

    def archive_task(self, task_id: str, *, now: int | None = None, reason: str = "operator archive") -> dict[str, Any]:
        """Mark a terminal task archived without deleting audit state.

        Repeated archive is idempotent.  Active tasks must be cancelled or
        terminated first; archival never removes history, receipts, result
        references or event frames.
        """
        now = self._logical_now(now)
        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            extensions = self._extensions(task)
            if extensions.get("archived") is True:
                return {**self._task_view(task), "duplicate": True, "applied": False, "archived": True}
            if task["state"] not in TERMINAL_STATES | {"succeeded", "failed"}:
                raise StableError("TASK_STATE_TRANSITION_INVALID", "only terminal tasks can be archived", "/task/state", details={"state": task["state"]})
            extensions["archived"] = True
            extensions["archived_at"] = now
            extensions["archive_reason"] = reason
            extensions["archive_audit"] = {
                "history": clone(task.get("history", [])),
                "receipt_ids": [item.get("receipt_id") for item in task.get("receipts", []) if isinstance(item, dict)],
                "memory_refs": clone(task.get("memory_refs", [])),
                "result_refs": clone(task.get("result_refs", [])),
                "event_position": task_event_position(task),
            }
            self._record_operation_event(task, "task.archived", now=now, reason=reason)
            self._save_tasks(tasks)
            return {**self._task_view(task), "duplicate": False, "applied": True, "archived": True}

    def cleanup_task(self, task_id: str, *, now: int | None = None, retain_audit: bool = True) -> dict[str, Any]:
        """Return an explicit cleanup plan; authoritative JSONL is not deleted.

        The implementation deliberately defaults to audit retention.  A caller
        may request removal of *rebuildable* queue projections only after
        archiving, but this method itself never unlinks task, receipt, memory,
        snapshot or event-log files.
        """
        now = self._logical_now(now)
        with self._lock():
            tasks = self._load_tasks()
            task = self._require_task(tasks, task_id)
            if not self._meta(task, "archived", False):
                raise StableError("TASK_STATE_TRANSITION_INVALID", "archive before cleanup", "/task/extensions/archived")
            extensions = self._extensions(task)
            report = {
                "task_id": task_id, "cleanup_at": now, "applied": False,
                "audit_retained": True, "rebuildable_projections": ["queue_view", "indexes"],
                "retained": ["tasks.json", "receipts.jsonl", "memory.jsonl", "snapshots", "event_log", "history"],
                "deleted_files": [], "reason": "authoritative_audit_retention_policy",
            }
            extensions["last_cleanup_report"] = clone(report)
            self._record_operation_event(task, "task.cleanup_planned", now=now, retain_audit=retain_audit)
            self._save_tasks(tasks)
            return report

    def task_diagnostics(self, task_id: str) -> dict[str, Any]:
        """Export a redacted diagnostic bundle with recovery/failure facts."""
        view = self.task_view(task_id)
        extensions = view.get("extensions", {}) if isinstance(view.get("extensions"), dict) else {}
        return {
            "task_id": task_id, "state": view["state"], "terminal_reason": view.get("terminal_reason"),
            "error": view.get("error"), "terminal_error": view.get("terminal_error"),
            "counts": view.get("counts"), "budget": view.get("budget"),
            "resource_policy": view.get("resource_policy"), "resource_usage": view.get("resource_usage"),
            "backpressure": view.get("backpressure"), "retry_history": view.get("retry_history"),
            "reconciliation": clone(extensions.get("reconciliation")),
            "restore_epoch": extensions.get("restore_epoch", 0),
            "event_position": extensions.get("event_position", 0),
            "pending_effects": view.get("pending_effects"),
            "completed_effect_count": len(view.get("completed_effects", [])),
            "receipt_count": len(view.get("receipts", [])),
            "checkpoint_count": len(view.get("step_checkpoints", {})),
            "memory_ref_count": len(view.get("memory_refs", [])),
            "events": view.get("events", []), "secrets_redacted": True,
        }

    def validate_view_command(self, task_id: str, command: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate a host command against the current view and required fields.

        This is a fail-closed projection/preflight, not a replacement for the
        authoritative command handlers' transition and lease checks.  Missing
        fields and unavailable commands are rejected before dispatch.
        """
        require_string(command, "/payload/command", allow_empty=False)
        payload = require_object(payload or {}, "/payload/command_payload")
        if command.startswith("queue."):
            return self.validate_queue_command(
                str(payload.get("queue") or "message_queue"), command, payload,
            )
        view = self.task_view(task_id, now=payload.get("now"))
        allowed = set(view.get("available_commands", []))
        if command not in self.COMMAND_REQUIRED_FIELDS:
            raise StableError("COMMAND_UNKNOWN", "unknown or unsupported view command", "/payload/command", details={"command": command})
        if command in {"queue.claim", "queue.ack", "queue.recover"}:
            return self.validate_queue_command(str(payload.get("queue") or "message_queue"), command, payload)
        if command not in allowed:
            raise StableError("TASK_STATE_TRANSITION_INVALID", "command is not available in the current task state", "/payload/command", details={"command": command, "state": view["state"], "available_commands": view["available_commands"]})
        missing = []
        for field in self.COMMAND_REQUIRED_FIELDS[command]:
            value = payload.get(field)
            if value is None or value == "":
                missing.append(field)
        if missing:
            raise StableError("FIELD_REQUIRED", "view command is missing required fields", "/payload/command_payload", details={"command": command, "missing": missing})
        if command == "task.receipt" and payload.get("effect_id") is not None:
            effect_ids = {effect.get("effect_id") for effect in view.get("pending_effects", [])}
            known_ids = effect_ids | {effect.get("effect_id") for effect in view.get("completed_effects", [])}
            if payload["effect_id"] not in known_ids:
                raise StableError("EFFECT_UNKNOWN", "receipt effect is not registered for this task", "/payload/command_payload/effect_id")
        return {
            "valid": True,
            "command": command,
            "task_id": task_id,
            "state": view["state"],
            "payload": clone(payload),
            "available_commands": view["available_commands"],
            "checked_against": "current_durable_task_view",
            "authorization": "not_performed_by_projection",
        }

    def validate_queue_command(self, queue: str, command: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Validate queue-level/message-level commands against current state."""
        payload = require_object(payload or {}, "/payload/command_payload")
        queue = self._queue_name(queue)
        if command not in {"queue.view", "queue.claim", "queue.ack", "queue.recover"}:
            raise StableError("COMMAND_UNKNOWN", "unsupported queue view command", "/payload/command")
        missing = [field for field in self.COMMAND_REQUIRED_FIELDS[command]
                   if payload.get(field) in {None, ""}]
        if missing:
            raise StableError("FIELD_REQUIRED", "queue command is missing required fields", "/payload/command_payload", details={"missing": missing})
        message = None
        if payload.get("message_id") is not None:
            messages, _ = self._load_queue(queue)
            message = messages.get(str(payload["message_id"]))
            if message is None:
                raise StableError("MESSAGE_NOT_FOUND", "queue message does not exist", "/payload/command_payload/message_id")
            expected = {"queue.claim": {"queued"}, "queue.ack": {"leased"}, "queue.recover": {"leased"}}
            allowed_states = expected.get(command)
            if allowed_states is not None and message.get("status") not in allowed_states:
                raise StableError("MESSAGE_STATE_INVALID", "queue message cannot accept this command in its current state", "/payload/command", details={"command": command, "status": message.get("status"), "allowed": sorted(allowed_states)})
        return {
            "valid": True, "command": command, "queue": queue,
            "message_id": payload.get("message_id"),
            "message_status": message.get("status") if message else None,
            "payload": clone(payload), "checked_against": "current_durable_queue_view",
            "authoritative_recheck_required": True,
        }

    def view_task(self, task_id: str) -> dict[str, Any]:
        """Return an interaction/operations projection of one task.

        Legacy fields are retained and the explicit command/budget/retry and
        event projections are additive.  Querying never releases a due retry;
        use ``retry_due`` or the worker for that state transition.
        """
        view = self.task_view(task_id)
        view.update({
            "current_memory_ref": clone(view.get("extensions", {}).get("current_memory_ref")),
            "result_refs": clone(view.get("result_refs", [])),
            "invalidated_memory_refs": clone(view.get("invalidated_memory_refs", [])),
            "correction_history": clone(view.get("correction_history", [])),
            "completed_steps": clone(view.get("completed_steps", [])),
            "history": clone(view.get("history", [])),
        })
        return view

    @staticmethod
    def available_commands(task: dict[str, Any], now: int | None = None) -> list[str]:
        """Return only controls legal for the task's current state/time."""
        state = task.get("state")
        commands = ["task.get", "task.view", "task.events"]
        if isinstance(task.get("extensions"), dict) and task["extensions"].get("event_log"):
            commands.append("task.replay")
        cancellable = state in {"received", "queued", "decomposing", "ready", "running", "correcting", "waiting_supplement", "waiting_external", "waiting_user"}
        if cancellable:
            commands.append("task.cancel")
        if state not in TERMINAL_STATES and state != "succeeded":
            commands.append("task.terminate")
        if state not in TERMINAL_STATES | {"succeeded"}:
            commands.append("task.correct")
        next_retry_at = (task.get("extensions") or {}).get("next_retry_at")
        retry_due = next_retry_at is None or now is None or now >= int(next_retry_at)
        retryable = bool(((task.get("error") or {}).get("retryable")))
        attempts = integer((task.get("extensions") or {}).get("attempt", 0), minimum=0)
        max_attempts = ((task.get("extensions") or {}).get("retry_policy") or {}).get("max_attempts", DEFAULT_RETRY_POLICY["max_attempts"])
        if state == "failed" and retry_due and retryable and attempts < max_attempts:
            commands.append("task.retry")
        reconciliation = (task.get("extensions") or {}).get("reconciliation")
        reconciliation_pending = isinstance(reconciliation, dict) and reconciliation.get("status") in {"query_pending", "reconciling"}
        if not reconciliation_pending:
            if next_retry_at is not None and state not in TERMINAL_STATES | {"succeeded", "failed"}:
                commands.append("task.retry_due")
                if retry_due:
                    commands.append("task.execute")
            elif state in {"queued", "ready", "decomposing"} or (state == "failed" and retry_due and retryable):
                commands.append("task.execute")
        if state in {"waiting_supplement", "waiting_external", "waiting_user"} or reconciliation_pending:
            commands.append("task.receipt")
        if state == "succeeded":
            commands.append("task.correct")
        return list(dict.fromkeys(commands))

    def task_view(self, task_id: str, *, now: int | None = None) -> dict[str, Any]:
        """Return the read-only operations console projection.

        Unlike ``view_task`` this includes normalized retry/budget/deadline
        data, legal commands and an ordered event projection.  The persisted
        task and queues are not mutated by a query.
        """
        now = self._logical_now(now, required=False)
        with self._lock():
            task = self._load_tasks().get(task_id)
            if task is None:
                raise StableError("TASK_NOT_FOUND", "task does not exist", "/payload/task_id")
            safe = self._task_view(task)
            extensions = safe.get("extensions", {})
            state = safe["state"]
            policy = self._retry_policy(task)
            next_retry_at = extensions.get("next_retry_at")
            retry_due = next_retry_at is None or now >= integer(next_retry_at, minimum=0)
            timeout_at = extensions.get("timeout_at")
            events = [
                {
                    "event_seq": index + 1,
                    "event_type": "task.state_transition",
                    "sequence": item.get("logical_sequence", index + 1),
                    "logical_time": item.get("logical_time", extensions.get("created_at", 0)),
                    "from": item.get("from"), "to": item.get("to"),
                    "reason": item.get("reason"), "message_id": item.get("message_id"),
                    "task_id": safe.get("task_id"),
                    "task_uid": extensions.get("task_uid"),
                    "root_task_id": safe.get("root_task_id"),
                    "root_task_uid": extensions.get("root_task_uid"),
                    "message_uid": extensions.get("message_uid"),
                    "step_id": safe.get("step_id"),
                    "step_uid": extensions.get("step_uid"),
                    "effect_id": safe.get("last_effect_id"),
                    "trajectory_id": extensions.get("trajectory_id"),
                    "trajectory_uid": extensions.get("trajectory_uid"),
                    "run_id": extensions.get("worker_run_id") or extensions.get("run_id"),
                    "run_uid": extensions.get("run_uid"),
                    "attempt": extensions.get("attempt", 0),
                    "result_version": extensions.get("result_version"),
                    "step_version": extensions.get("step_version"),
                }
                for index, item in enumerate(safe.get("history", []))
            ]
            for event in extensions.get("operation_events", []):
                if event.get("event_type") == "task.state_transition":
                    continue
                events.append(clone(event))
            events.sort(key=lambda item: (
                item.get("logical_time") is None,
                item.get("logical_time") or 0,
                0 if item.get("event_type") == "task.state_transition" else 1,
                item.get("event_seq") or item.get("sequence") or 0,
            ))
            command_names = self.available_commands(safe, now)
            command_descriptions = []
            for name in command_names:
                fields = list(self.COMMAND_REQUIRED_FIELDS.get(name, ()))
                if name == "task.receipt":
                    fields = [*fields, "effect_id?", "input_patch?"]
                command_descriptions.append({
                    "command": name,
                    "enabled": True,
                    "required_fields": fields,
                    "reason": "state_and_retry_budget_eligible",
                    "endpoint": "python_dispatch",
                })
            queue_projection = {}
            for queue_name in QUEUES:
                path = self._queue_path(queue_name)
                if path.exists():
                    queue_projection[queue_name] = self.queue_view(queue_name)
            return {
                **safe,
                "task_id": safe["task_id"],
                "state": state,
                "available_commands": command_names,
                "commands": command_names,
                "command_descriptors": command_descriptions,
                "command_validation": {
                    "method": "TaskEngine.validate_view_command",
                    "authoritative_recheck_required": True,
                    "supported_commands": sorted(self.COMMAND_REQUIRED_FIELDS),
                },
                "queues": queue_projection,
                "queue_order": {name: projection["message_order"] for name, projection in queue_projection.items()},
                "budget": clone(safe.get("budget", {})),
                "retry_policy": clone(policy),
                "attempt": extensions.get("attempt", 0),
                "retry_count": extensions.get("retry_count", 0),
                "next_retry_at": next_retry_at,
                "retry_due": retry_due,
                "timeout_at": timeout_at,
                "timed_out": bool(timeout_at is not None and now >= timeout_at and state not in TERMINAL_STATES),
                "retry_history": clone(extensions.get("retry_history", [])),
                **({
                    "resource_policy": clone(self._task_resource_policy(task)),
                    "resource_usage": {
                        "total_steps": safe.get("counts", {}).get("total_steps", 0),
                        "effects": safe.get("counts", {}).get("effects", 0),
                        "logical_time_elapsed": max(0, now - integer(extensions.get("created_at", 0), minimum=0)),
                        "knowledge": clone(extensions.get("preparation", {}).get("knowledge_usage")) if isinstance(extensions.get("preparation"), dict) else None,
                        "cache": {"scope": "RecordStore.process_local_bounded_lru", "limit": self.store.cache.capacity, "entries": len(self.store.cache)},
                    },
                    "backpressure": clone(extensions.get("backpressure")),
                } if self._resource_policy != DEFAULT_RESOURCE_POLICY or extensions.get("backpressure") is not None else {}),
                "pending_effects": clone(safe.get("pending_effects", [])),
                "events": events,
                "event_sequence": events,
                "logical_now": now,
                "terminal_reason": safe.get("terminal_reason"),
                "terminal_error": clone(safe.get("terminal_error")),
            }

    # ------------------------------------------------------------------
    # Explicit deterministic queue worker (same-process or one-shot CLI).
    # ------------------------------------------------------------------

    def worker_run_once(
        self,
        queue: str = "execution_queue",
        *,
        worker: str | None = None,
        now: int | None = None,
        lease_seconds: int = 60,
        limit: int = 1,
    ) -> dict[str, Any]:
        """Claim and process up to ``limit`` currently eligible messages.

        Unlike a background consumer this performs exactly one bounded batch
        and returns a machine-readable report.  Leases are recovered using
        only injected logical time.  A non-eligible later step is never claimed
        ahead of its predecessor.
        """
        queue = self._queue_name(queue)
        worker = require_string(worker or f"{self._host}-worker", "/payload/worker", allow_empty=False)
        now = self._logical_now(now)
        lease_seconds = integer(lease_seconds, name="lease_seconds", path="/payload/lease_seconds", minimum=1)
        limit = integer(limit, name="limit", path="/payload/limit", minimum=1, maximum=1000)
        with self._lock():
            self._recover_expired_locked(queue, now, reason="lease_expired")
            messages, _ = self._load_queue(queue)
            tasks = self._load_tasks()
            for task in tasks.values():
                self._expire_task_timeout_locked(task, tasks, now)
            available = [
                item for item in messages.values()
                if item["status"] == "queued" and self._queue_message_retry_due(item, tasks, now)
            ]
            if queue == "message_queue":
                available = [item for item in available if item.get("message_type") == "task.submit"]
            else:
                available = [item for item in available if self._worker_message_eligible(item, tasks)]
            available.sort(key=lambda item: (-item["priority"], item["sequence"], item["message_id"]))
            selected = []
            selected_tasks = set()
            for item in available:
                if len(selected) >= limit:
                    break
                task_key = item.get("task_id")
                if queue == "execution_queue" and task_key is not None:
                    if task_key in selected_tasks:
                        continue
                    selected_tasks.add(task_key)
                selected.append(item)
            claimed = self._claim_selected_locked(queue, selected, worker=worker, lease_seconds=lease_seconds, now=now)
            processed = []
            previous_worker_now = self._worker_now
            self._worker_now = now
            try:
                for message in claimed:
                    processed.append(self._process_claimed_message_locked(queue, message))
            finally:
                self._worker_now = previous_worker_now
            remaining = sum(item["status"] == "queued" for item in self._load_queue(queue)[0].values())
        return {
            "queue": queue, "worker": worker, "now": now, "claimed": len(claimed),
            "count": len(processed), "processed": processed, "ready_count": remaining,
            "scope": "one-shot sequential worker; no background process or DAG scheduler",
        }

    def worker_drain(
        self,
        *,
        worker: str | None = None,
        now: int | None = None,
        lease_seconds: int = 60,
        max_messages: int = 1000,
    ) -> dict[str, Any]:
        """Drain currently runnable submit/decompose/step messages in order.

        Message submissions are handled before execution work on each pass.
        The loop stops at empty queues, at a waiting/failed task, or at the
        explicit message cap.  It does not wait for leases or external hosts.
        """
        worker = require_string(worker or f"{self._host}-worker", "/payload/worker", allow_empty=False)
        now = self._logical_now(now)
        max_messages = integer(max_messages, name="max_messages", path="/payload/max_messages", minimum=1, maximum=100000)
        processed = []
        iterations = 0
        exhausted = False
        while len(processed) < max_messages:
            before = len(processed)
            for queue in ("message_queue", "execution_queue"):
                if len(processed) >= max_messages:
                    break
                report = self.worker_run_once(queue, worker=worker, now=now, lease_seconds=lease_seconds)
                processed.extend(report["processed"])
                iterations += 1
            if len(processed) == before:
                exhausted = True
                break
        return {
            "worker": worker, "now": now, "count": len(processed), "processed": processed,
            "iterations": iterations, "exhausted": exhausted,
            "message_ready": self.queue_view("message_queue")["ready_count"],
            "execution_ready": self.queue_view("execution_queue")["ready_count"],
            "scope": "bounded sequential drain; not an independent worker process",
        }

    def _queue_message_retry_due(
        self, message: dict[str, Any], tasks: dict[str, dict[str, Any]], now: int,
    ) -> bool:
        """Block claims for cancelled/terminal or backoff-waiting tasks."""
        task_id = message.get("task_id")
        if task_id is None:
            return True
        task = tasks.get(str(task_id))
        if task is None:
            return True  # Preserve not-found/decomposition diagnostics.
        # Succeeded/failed tasks still permit their historical decompose or
        # duplicate-step message to be acknowledged by the existing worker
        # handlers.  Only closed/cancelled tasks and backoff waits are blocked
        # before claim, preserving the established replay/ack semantics.
        if task["state"] in {"cancelled", "terminated"}:
            return False
        reconciliation = self._meta(task, "reconciliation")
        if isinstance(reconciliation, dict) and reconciliation.get("status") in {"query_pending", "reconciling"}:
            return False
        next_retry_at = self._meta(task, "next_retry_at")
        return next_retry_at is None or now >= integer(
            next_retry_at, name="next_retry_at",
            path="/task/extensions/next_retry_at", minimum=0,
        )

    def _worker_message_eligible(self, message: dict[str, Any], tasks: dict[str, dict[str, Any]]) -> bool:
        """Return whether an execution message may be claimed in order."""
        message_type = message.get("message_type")
        if message_type == "execution.decompose":
            return True
        if message_type != "execution.step":
            return False
        task = tasks.get(str(message.get("task_id")))
        if task is None:
            return True  # Process once to surface TASK_NOT_FOUND under lock.
        plan = self._meta(task, "worker_plan")
        if not isinstance(plan, dict):
            return str(message.get("step_id") or "step-1") == task["step_id"]
        steps = plan.get("steps")
        if not isinstance(steps, list):
            return True
        index = next((i for i, step in enumerate(steps) if isinstance(step, dict) and (step.get("message_id") == message["message_id"] or step.get("step_id") == message.get("step_id"))), None)
        if index is None:
            return False
        cursor = integer(plan.get("cursor", 0), name="cursor", path="/task/extensions/worker_plan/cursor", minimum=0)
        return index <= cursor

    def _process_claimed_message_locked(self, queue: str, message: dict[str, Any]) -> dict[str, Any]:
        """Process one claimed message and ack it after durable commit."""
        message_type = message.get("message_type")
        if message_type == "task.submit" and queue == "message_queue":
            outcome = self._worker_submit_locked(message)
        elif message_type == "execution.decompose" and queue == "execution_queue":
            outcome = self._worker_decompose_locked(message)
        elif message_type == "execution.step" and queue == "execution_queue":
            outcome = self._worker_step_locked(message)
        else:
            raise StableError(
                "INPUT_INVALID", "worker cannot process this queue/message type",
                "/payload/message_type",
                details={"queue": queue, "message_type": message_type, "reason": "unsupported_worker_message"},
            )
        ack = self._queue_ack_locked(
            queue, message["message_id"], message.get("lease_token"),
            {key: outcome.get(key) for key in ("task_id", "state", "duplicate", "applied", "step_id", "step_count") if key in outcome},
        )
        return {
            "queue": queue, "message_id": message["message_id"], "message_type": message_type,
            "run_id": message.get("run_id"), "task_id": message.get("task_id"),
            "step_id": message.get("step_id"), "category": clone(message.get("category")),
            "ack": ack, **outcome,
        }

    def _worker_submit_locked(self, message: dict[str, Any]) -> dict[str, Any]:
        """Validate a queue submission and create its task/decompose record."""
        payload = require_object(message.get("payload"), "/message/payload")
        reject_secret_fields(payload, "/message/payload")
        task_id = message.get("task_id")
        tasks = self._load_tasks()
        existing = tasks.get(str(task_id)) if task_id is not None else None
        if existing is not None and existing["state"] in {"cancelled", "terminated"}:
            return {
                "task_id": task_id, "state": existing["state"], "duplicate": True,
                "applied": False, "cancelled": existing["state"] == "cancelled",
                "execution_message_id": existing.get("execution_message_id"),
            }
        if existing is not None:
            expected_fingerprint = existing.get("content_fingerprint")
            actual_fingerprint = content_hash(payload)
            if (
                expected_fingerprint != actual_fingerprint
                and existing.get("capability") == "openai.chat"
                and payload.get("capability") == "openai.chat"
            ):
                # The original API submission contains transport fields added
                # by openai_to_task (e.g. auto_execute=False), while a queued
                # host message may carry only the provider body.  Compare the
                # same transport-insensitive OpenAI fingerprint used by
                # submit_task before declaring a conflict.
                ignored = {
                    "priority", "auto_execute", "now", "logical_time", "task_id",
                    "root_task_id", "parent_task_id", "parent_message_id", "step_id",
                    "run_id", "trajectory_id", "request_id", "idempotency_key",
                }
                original_payload = existing.get("input")
                actual_payload = payload.get("input") if isinstance(payload.get("input"), dict) else payload
                # The durable task.input is the provider body projection for
                # OpenAI submissions and remains available after restart.
                if isinstance(original_payload, dict):
                    expected_fingerprint = content_hash({key: value for key, value in original_payload.items() if key not in ignored})
                    actual_fingerprint = content_hash({key: value for key, value in actual_payload.items() if key not in ignored})
            if expected_fingerprint != actual_fingerprint:
                raise StableError("IDEMPOTENCY_CONFLICT", "task_id already exists with different submission content", "/message/payload", details={"task_id": task_id})
            task = existing
            duplicate = True
        else:
            result = self._submit_task_locked(payload, request_id=message.get("request_id"), source_message=message)
            duplicate = bool(result.get("duplicate"))
            task = self._require_task(self._load_tasks(), result["task_id"])
        self._ensure_decompose_locked(task, message)
        return {
            "task_id": task["task_id"], "state": task["state"], "duplicate": duplicate,
            "applied": not duplicate, "execution_message_id": task.get("execution_message_id"),
        }

    def _ensure_decompose_locked(self, task: dict[str, Any], source_message: dict[str, Any]) -> dict[str, Any]:
        """Reconcile a missing decompose message after a crash/retry."""
        messages, _ = self._load_queue("execution_queue")
        existing = next((item for item in messages.values() if item.get("task_id") == task["task_id"] and item.get("message_type") == "execution.decompose"), None)
        if existing is not None:
            return existing
        payload = {"capability": task["capability"], "input": clone(task["input"])}
        return self._queue_submit_locked("execution_queue", {
            "message_type": "execution.decompose", "task_id": task["task_id"], "root_task_id": task["root_task_id"],
            "parent_task_id": task.get("parent_task_id"), "parent_message_id": source_message["message_id"],
            "step_id": task["step_id"], "run_id": source_message.get("run_id"), "priority": source_message.get("priority", 0),
            "payload": payload, "idempotency_key": f"decompose:{task['task_id']}",
        })

    def _worker_decompose_locked(self, message: dict[str, Any]) -> dict[str, Any]:
        """Create a bounded sequential plan and its execution.step messages."""
        task_id = require_string(message.get("task_id"), "/message/task_id", allow_empty=False)
        tasks = self._load_tasks()
        task = self._require_task(tasks, task_id)
        if task["state"] in {"cancelled", "terminated"}:
            return {
                "task_id": task_id, "state": task["state"], "duplicate": True,
                "applied": False, "step_count": len(task.get("completed_steps", [])),
                "cancelled": task["state"] == "cancelled",
            }
        plan = self._meta(task, "worker_plan")
        if not isinstance(plan, dict) and task["state"] not in {"queued", "ready", "decomposing", "running"}:
            # submit_task(auto_execute=True) leaves a historical decompose
            # message after completing/waiting; never run it a second time.
            return {
                "task_id": task_id, "state": task["state"], "duplicate": True,
                "applied": False, "step_count": len(task.get("completed_steps", [])),
            }
        if not isinstance(plan, dict):
            raw_steps = task["input"].get("steps") if isinstance(task["input"], dict) else None
            if raw_steps is None:
                raw_steps = (message.get("payload") or {}).get("steps") if isinstance(message.get("payload"), dict) else None
            if raw_steps is None:
                raw_steps = [{}]
            if not isinstance(raw_steps, list) or not raw_steps:
                raise StableError("INPUT_INVALID", "input.steps must be a nonempty array", "/task/input/steps")
            used_steps = integer(task["counts"].get("total_steps", 0), name="total_steps", path="/task/counts/total_steps", minimum=0)
            if used_steps + len(raw_steps) > task["budget"]["max_steps"]:
                error = {
                    "code": "TASK_STEP_BUDGET_EXCEEDED", "message": "decomposition exceeds the total step budget",
                    "path": "/task/input/steps", "retryable": False, "missing": [],
                    "details": {"step_count": len(raw_steps), "used_steps": used_steps, "max_steps": task["budget"]["max_steps"]},
                }
                self._terminate_with_error(task, error, "worker decomposition rejected by step budget")
                self._save_tasks(tasks)
                return {"task_id": task_id, "state": task["state"], "duplicate": False, "applied": False, "step_count": 0}
            steps = []
            seen = set()
            step_uid_sequence = self._durable_id_sequence("step", len(raw_steps))
            for index, raw in enumerate(raw_steps):
                raw = require_object(raw, f"/task/input/steps/{index}") if raw else {}
                reject_secret_fields(raw, f"/task/input/steps/{index}")
                dependencies = raw.get("depends_on")
                prior_ids = [str(step["step_id"]) for step in steps]
                sequential = dependencies in (None, [])
                if isinstance(dependencies, str):
                    sequential = index > 0 and dependencies == prior_ids[-1]
                elif isinstance(dependencies, list):
                    sequential = all(dependency in prior_ids for dependency in dependencies)
                if not sequential:
                    raise StableError(
                        "INPUT_INVALID", "this worker executes only list-ordered sequential steps",
                        f"/task/input/steps/{index}/depends_on",
                        details={"reason": "non_sequential_dependency_unsupported", "prior_step_ids": prior_ids},
                    )
                step_id = str(raw.get("step_id") or f"step-{index + 1}")
                if step_id in seen:
                    raise StableError("INPUT_INVALID", "duplicate worker step_id", f"/task/input/steps/{index}/step_id")
                seen.add(step_id)
                capability = str(raw.get("capability", raw.get("command", task["capability"])))
                if "input" in raw:
                    step_input = raw["input"]
                elif "payload" in raw:
                    step_input = raw["payload"]
                else:
                    controls = {"step_id", "capability", "command", "depends_on"}
                    direct_input = {key: clone(value) for key, value in raw.items() if key not in controls}
                    step_input = direct_input or (clone(task["input"]) if len(raw_steps) == 1 else {})
                require_object(step_input, f"/task/input/steps/{index}/input")
                if capability in {"logic", "logic.execute", "logic.invoke", "code.logic"} and step_input.get("logic_ref") is None:
                    inherited_ref = self._meta(task, "logic_ref")
                    if inherited_ref is not None:
                        step_input = {**clone(step_input), "logic_ref": clone(inherited_ref)}
                step_uid = raw.get("step_uid")
                if step_uid is None:
                    step_uid = self._identity.next(
                        "step", now=self._meta(task, "current_logical_time", self._meta(task, "created_at", 0)),
                        sequence=step_uid_sequence,
                    )
                    step_uid_sequence += 1
                steps.append({
                    "step_id": step_id, "step_uid": step_uid,
                    "parent_step_id": raw.get("parent_step_id", task.get("step_id") if index else None),
                    "parent_step_uid": raw.get("parent_step_uid"),
                    "trajectory_id": self._meta(task, "trajectory_id"),
                    "trajectory_uid": self._meta(task, "trajectory_uid"),
                    "task_uid": self._meta(task, "task_uid"),
                    "run_id": message.get("run_id"), "run_uid": message.get("run_uid"),
                    "capability": capability, "input": clone(step_input),
                    "step_index": index, "message_id": None, "message_uid": None,
                })
            plan = {
                "version": 1, "mode": "sequential", "run_id": message.get("run_id") or f"run-{task_id}",
                "decompose_message_id": message["message_id"], "cursor": 0, "steps": steps,
            }
            self._set_meta(task, "worker_plan", plan)
            if task["state"] == "queued":
                self._transition(task, "decomposing", "worker decomposition started", message["message_id"])
            self._save_tasks(tasks)
        elif not isinstance(plan.get("steps"), list) or plan.get("mode") != "sequential":
            raise StableError("INPUT_INVALID", "unsupported persisted worker plan", "/task/extensions/worker_plan")
        steps = plan["steps"]
        for index, step in enumerate(steps):
            if not isinstance(step, dict):
                raise StableError("INPUT_INVALID", "worker plan step must be an object", "/task/extensions/worker_plan/steps")
            existing_id = step.get("message_id")
            if existing_id:
                continue
            step_message = self._queue_submit_locked("execution_queue", {
                "message_type": "execution.step", "task_id": task_id, "task_uid": self._meta(task, "task_uid"),
                "root_task_id": task["root_task_id"], "root_task_uid": self._meta(task, "root_task_uid"),
                "parent_task_id": task.get("parent_task_id"), "parent_task_uid": self._meta(task, "parent_task_uid"),
                "parent_message_id": message["message_id"],
                "step_id": step["step_id"], "step_uid": step.get("step_uid"),
                "parent_step_id": step.get("parent_step_id"), "parent_step_uid": step.get("parent_step_uid"),
                "run_id": plan.get("run_id"), "run_uid": self._meta(task, "run_uid"),
                "trajectory_id": self._meta(task, "trajectory_id"), "trajectory_uid": self._meta(task, "trajectory_uid"),
                "priority": message.get("priority", 0),
                "capability": step["capability"], "step_index": index, "step_count": len(steps),
                "payload": {"capability": step["capability"], "input": clone(step["input"]), "step_index": index, "step_count": len(steps)},
                "idempotency_key": f"step:{task_id}:{step['step_id']}:{index}",
            })
            step["message_id"] = step_message["message_id"]
            step["message_uid"] = step_message.get("message_uid")
            self._save_tasks(tasks)
        if task["state"] == "decomposing":
            self._transition(task, "ready", "sequential worker plan persisted", message["message_id"])
            self._save_tasks(tasks)
        return {
            "task_id": task_id, "state": task["state"], "duplicate": bool(message.get("attempt", 0) > 1),
            "applied": True, "step_count": len(steps), "run_id": plan.get("run_id"),
        }

    def _worker_step_locked(self, message: dict[str, Any]) -> dict[str, Any]:
        """Execute the current sequential step and advance its durable cursor."""
        task_id = require_string(message.get("task_id"), "/message/task_id", allow_empty=False)
        tasks = self._load_tasks()
        task = self._require_task(tasks, task_id)
        if task["state"] in {"cancelled", "terminated"}:
            return {
                "task_id": task_id, "state": task["state"], "duplicate": True,
                "applied": False, "step_id": message.get("step_id"), "cursor": None,
                "cancelled": task["state"] == "cancelled",
            }
        plan = self._meta(task, "worker_plan")
        if not isinstance(plan, dict) or not isinstance(plan.get("steps"), list):
            if task["state"] in TERMINAL_STATES | {"succeeded", "failed", "waiting_external", "waiting_supplement", "waiting_user"}:
                return {
                    "task_id": task_id, "state": task["state"], "duplicate": True,
                    "applied": False, "step_id": message.get("step_id"), "cursor": None,
                }
            if self._meta(task, "worker_plan") is None:
                result = self._execute_locked(task_id, tasks)
                return {
                    "task_id": task_id, "state": task["state"], "duplicate": bool(result.get("duplicate")),
                    "applied": bool(result.get("applied")), "step_id": task["step_id"], "cursor": None,
                    "result": clone(task.get("result")), "error": clone(task.get("error")),
                }
            raise StableError("INPUT_INVALID", "execution.step requires a decomposed worker plan", "/task/extensions/worker_plan")
        steps = plan["steps"]
        index = next((i for i, step in enumerate(steps) if step.get("message_id") == message["message_id"] or step.get("step_id") == message.get("step_id")), None)
        if index is None:
            raise StableError("INPUT_INVALID", "execution.step is absent from worker plan", "/message/step_id")
        cursor = integer(plan.get("cursor", 0), name="cursor", path="/task/extensions/worker_plan/cursor", minimum=0)
        if index < cursor:
            return {
                "task_id": task_id, "state": task["state"], "duplicate": True, "applied": False,
                "step_id": steps[index]["step_id"], "step_index": index, "cursor": cursor,
            }
        if index > cursor:
            raise StableError("MESSAGE_STATE_INVALID", "later sequential step cannot run before its predecessor", "/message/step_id", details={"status": "blocked"})
        if task["state"] in {"waiting_external", "waiting_supplement", "waiting_user"}:
            return {
                "task_id": task_id, "state": task["state"], "duplicate": True, "applied": False,
                "step_id": steps[index]["step_id"], "step_index": index, "cursor": cursor,
            }
        step = steps[index]
        task["step_id"] = str(step["step_id"])
        task["latest_step"] = str(step["step_id"])
        task["capability"] = str(step["capability"])
        task["input"] = clone(step["input"])
        self._set_meta(task, "worker_run_id", message.get("run_id") or plan.get("run_id"))
        if message.get("run_uid"):
            self._set_meta(task, "run_uid", message["run_uid"])
        if message.get("task_uid"):
            self._set_meta(task, "task_uid", message["task_uid"])
        if message.get("step_uid"):
            self._set_meta(task, "step_uid", message["step_uid"])
            self._set_meta(task, "latest_step_uid", message["step_uid"])
        if message.get("trajectory_uid"):
            self._set_meta(task, "trajectory_uid", message["trajectory_uid"])
        self._set_meta(task, "worker_step_message_id", message["message_id"])
        checkpoint = (task.get("step_checkpoints") or {}).get(step["step_id"])
        active_correction = self._active_correction(task)
        if isinstance(checkpoint, dict) and checkpoint.get("status") == "pending_recompute" and active_correction is None:
            switch_id = str(checkpoint.get("invalidated_by_switch_id") or self._meta(task, "last_correction_id") or "switch")
            correction_id = f"logic-recompute-{switch_id}-{step['step_id']}"
            existing = next((item for item in task.get("correction_history", []) if item.get("correction_id") == correction_id), None)
            if existing is None:
                if task["counts"]["recomputed_steps"] >= task["budget"]["max_recomputed_steps"]:
                    exc = StableError("RECOMPUTE_BUDGET_EXCEEDED", "recomputed-step budget exhausted", "/task/counts/recomputed_steps", details={"max_recomputed_steps": task["budget"]["max_recomputed_steps"], "step_id": step["step_id"]})
                    self._terminate_with_error(task, exc.as_dict(), "dependent logic recompute budget exhausted")
                    self._save_tasks(tasks)
                    raise exc
                old_ref = clone(checkpoint.get("memory_ref"))
                old_result = clone(checkpoint.get("result"))
                old_logic = clone(checkpoint.get("logic"))
                selected_ref, _ = self._task_logic_ref(task, None)
                correction = {
                    "correction_id": correction_id,
                    "problem_key": f"logic-impact:{switch_id}:{step['step_id']}",
                    "attempt": 1,
                    "step_id": step["step_id"],
                    "patch": {"reason": "dependent_logic_recompute"},
                    "input_patch": None,
                    "checkpoint_ref": checkpoint.get("checkpoint_ref"),
                    "status": "queued",
                    "execution_started": False,
                    "old_result": old_result,
                    "old_memory_ref": old_ref,
                    "old_logic": old_logic,
                    "new_logic": None,
                    "new_memory_ref": None,
                    "invalidation_memory_ref": None,
                    "error": {},
                    "affected_steps": [step["step_id"]],
                    "logic_ref": clone(selected_ref),
                    "logic_recompute": {
                        "logic_ref": clone(selected_ref),
                        "from_version": (old_logic or {}).get("version"),
                        "to_version": selected_ref.get("version") if isinstance(selected_ref, dict) else None,
                        "status": "selected",
                        "checkpoint_ref": checkpoint.get("checkpoint_ref"),
                        "affected_steps": [step["step_id"]],
                        "impact_scope": {},
                    },
                }
                task["counts"]["correction_attempts"] += 1
                task["counts"]["recomputed_steps"] += 1
                task["counts"]["total_steps"] += 1
                task["problem_attempts"][correction["problem_key"]] = 1
                task.setdefault("correction_history", []).append(correction)
                existing = correction
            self._set_meta(task, "active_correction_id", existing["correction_id"])
            if task["state"] == "succeeded":
                self._transition(task, "correcting", "dependent checkpoint logic recompute requested")
                self._transition(task, "queued", "dependent checkpoint recompute queued")
            active_correction = existing
        reusable_checkpoint = (
            isinstance(checkpoint, dict)
            and checkpoint.get("status") == "completed"
            and checkpoint.get("result") is not None
        )
        was_succeeded = task["state"] == "succeeded" and active_correction is None and reusable_checkpoint
        if not was_succeeded:
            result = self._execute_locked(task_id, tasks, complete_task=index == len(steps) - 1)
        else:
            result = self._duplicate_execution_view(task)
        checkpoint = (task.get("step_checkpoints") or {}).get(step["step_id"])
        completed = bool(checkpoint and checkpoint.get("status") == "completed") or task["state"] == "succeeded"
        duplicate = bool(result.get("duplicate"))
        applied = bool(result.get("applied"))
        if index < integer(plan.get("cursor", 0), minimum=0):
            return {
                "task_id": task_id, "state": task["state"], "duplicate": True, "applied": False,
                "step_id": step["step_id"], "step_index": index, "cursor": plan.get("cursor"),
                "result": clone(task.get("result")), "error": clone(task.get("error")),
            }
        if completed and task["state"] in {"succeeded", "queued"}:
            plan["cursor"] = index + 1
            plan["last_completed_step_id"] = step["step_id"]
            plan["last_result_id"] = (checkpoint or {}).get("result_id")
            if index + 1 >= len(steps) and task["state"] != "succeeded":
                self._transition(task, "succeeded", "last sequential step completed")
            if index + 1 >= len(steps):
                self._set_meta(task, "external_resume", None)
                self._clear_retry_after_success(task, self._logical_now())
            self._save_tasks(tasks)
        return {
            "task_id": task_id, "state": task["state"], "duplicate": duplicate, "applied": applied,
            "step_id": step["step_id"], "step_index": index, "step_count": len(steps),
            "cursor": plan.get("cursor"), "result": clone(task.get("result")),
            "error": clone(task.get("error")),
        }


def register_external_effect(root: str | os.PathLike[str], payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Module-level convenience wrapper for host adapter registration."""
    return TaskEngine(root, **kwargs).register_external_effect(payload)


def effect_submit(root: str | os.PathLike[str], payload: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Module-level generic effect submit/register entry point."""
    return TaskEngine(root, **kwargs).effect_submit(payload)


def effect_status(root: str | os.PathLike[str], task_id: dict[str, Any] | str, effect_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """Module-level effect status query."""
    return TaskEngine(root, **kwargs).effect_status(task_id, effect_id)


def query_reconcile(root: str | os.PathLike[str], task_id: dict[str, Any] | str, effect_id: str | None = None, **kwargs: Any) -> dict[str, Any]:
    """Module-level unknown-effect reconciliation query/poll entry point."""
    return TaskEngine(root, **kwargs).query_reconcile(task_id, effect_id)


def worker_run_once(root: str | os.PathLike[str], *args: Any, **kwargs: Any) -> dict[str, Any]:
    """Open one engine instance and run one bounded worker batch."""
    return TaskEngine(root).worker_run_once(*args, **kwargs)


def worker_drain(root: str | os.PathLike[str], **kwargs: Any) -> dict[str, Any]:
    """Open one engine instance and drain currently runnable queue messages."""
    return TaskEngine(root).worker_drain(**kwargs)


def execute_logic_task(root: str | os.PathLike[str], payload: dict[str, Any] | str, **kwargs: Any) -> dict[str, Any]:
    """Open one engine and invoke its explicit registry-backed logic API."""
    registry = kwargs.pop("logic_registry", None)
    trusted_roots = kwargs.pop("logic_trusted_roots", None)
    engine = TaskEngine(root, logic_registry=registry, logic_trusted_roots=trusted_roots)
    return engine.execute_logic_task(payload, **kwargs)


def openai_protocol_contract(request: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the host/core boundary for OpenAI-compatible enqueue.

    HTTP, authentication, SDK, callbacks and streaming transport stay in the
    host.  The core owns durable task/message/effect correlation, idempotent
    request identity, receipt folding and candidate validation.  This pure
    descriptor creates no task and performs no network I/O.
    """
    request_id = None
    if request is not None:
        request = require_object(request, "/payload/request")
        request_id = request.get("request_id", request.get("id"))
        if request_id is not None:
            request_id = require_string(request_id, "/payload/request_id", allow_empty=False)
    return {
        "protocol": "openai-compatible-chat",
        "service": {
            "name": "epoch-law",
            "abbreviation": "EL",
            "version": "1.0.0",
            "module": "python/superintelligence/openai_service.py",
            "entrypoint": "python -m superintelligence.openai_service --host 127.0.0.1 --port 11433 --state-root state",
            "launcher": "web/start-epoch-law.bat",
            "transport_owner": "host",
            "disk_mode": "coordinate reads with bounded page cache; no bulk loading of data files",
        },
        "ollama": {
            "compatible": True,
            "default_port": 11434,
            "model_names": ["epoch-law(python):latest", "epoch-law(zig):latest"],
            "model_aliases": ["epoch-law", "epoch-law:latest", "EL", "EL:latest", "epoch-law(python)", "epoch-law(zig)", "EL(python)", "EL(zig)"],
            "default_runtime": "python",
            "runtime_note": "epoch-law(zig) is catalogued; requests route to the zig runtime once it serves HTTP, currently stable 503 MODEL_RUNTIME_UNAVAILABLE",
            "endpoints": [
                {"method": "GET", "path": "/api/version"},
                {"method": "GET", "path": "/api/tags"},
                {"method": "POST", "path": "/api/show"},
                {"method": "POST", "path": "/api/chat"},
                {"method": "POST", "path": "/api/generate"},
            ],
            "streaming": "NDJSON 增量帧（Ollama 默认），内容确定性分片，created_at 使用确定性逻辑时间",
        },
        "model": {
            "canonical": "epoch-law",
            "aliases": ["epoch-law", "EL"],
            "language_variants": ["epoch-law(python)", "epoch-law(zig)"],
            "default_runtime": "python",
            "owned_by": "epoch-law",
            "model_called": False,
            "note": "core never calls external models; host receipts activate external results as pending-validation only",
        },
        "endpoints": [
            {"method": "GET", "path": "/health"},
            {"method": "GET", "path": "/v1/models"},
            {"method": "GET", "path": "/v1/models/{model}"},
            {"method": "POST", "path": "/v1/chat/completions"},
            {"method": "GET", "path": "/api/version"},
            {"method": "GET", "path": "/api/tags"},
            {"method": "POST", "path": "/api/show"},
            {"method": "POST", "path": "/api/chat"},
            {"method": "POST", "path": "/api/generate"},
        ],
        "parameters": {
            "model": {"type": "string", "required": True, "accepted": ["epoch-law(python)", "epoch-law(zig)", "epoch-law", "EL"]},
            "messages": {"type": "array", "required": True},
            "temperature": {"type": "number", "default": 1, "range": [0, 2]},
            "top_p": {"type": "number", "default": 1, "range": [0, 1]},
            "n": {"type": "integer", "default": 1, "range": [1, 128]},
            "stream": {"type": "boolean", "default": False},
            "stream_options": {"type": "object", "fields": {"include_usage": "boolean"}},
            "stop": {"type": "string|array", "max_items": 4},
            "max_tokens": {"type": "integer", "minimum": 1},
            "max_completion_tokens": {"type": "integer", "minimum": 1},
            "presence_penalty": {"type": "number", "default": 0, "range": [-2, 2]},
            "frequency_penalty": {"type": "number", "default": 0, "range": [-2, 2]},
            "logit_bias": {"type": "object"},
            "logprobs": {"type": "boolean", "default": False},
            "top_logprobs": {"type": "integer", "range": [0, 20]},
            "response_format": {"type": "object"},
            "seed": {"type": "integer"},
            "tools": {"type": "array"},
            "tool_choice": {"type": "string|object"},
            "parallel_tool_calls": {"type": "boolean", "default": True},
            "user": {"type": "string"},
            "service_tier": {"type": "string"},
            "metadata": {"type": "object"},
            "store": {"type": "boolean", "default": False},
            "request_id": {"type": "string", "note": "idempotency extension (§4.3)"},
        },
        "error_envelope": {
            "shape": {"error": {"message": "string", "type": "invalid_request_error", "param": "string|null", "code": "string"}},
            "status_mapping": {
                "400": ["INPUT_INVALID", "OUT_OF_RANGE", "FIELD_REQUIRED", "REQUEST_UTF8_INVALID"],
                "404": ["MODEL_NOT_SUPPORTED", "not_found"],
                "409": ["IDEMPOTENCY_CONFLICT", "RECEIPT_ID_CONFLICT"],
                "503": ["MODEL_RUNTIME_UNAVAILABLE"],
                "500": ["internal_error"],
            },
        },
        "request_id": request_id,
        "idempotency": {
            "key": request_id,
            "scope": "same root task store",
            "same_request": "return existing task with duplicate=true and no new message/effect",
            "changed_provider_body": "IDEMPOTENCY_CONFLICT before task creation",
        },
        "enqueue_mapping": {
            "command": "task.submit",
            "capability": "openai.chat",
            "preserved": ["model", "messages", "params", "request_id", "api_key_ref"],
            "task_state_source": "not the raw OpenAI body; TaskEngine owns state/budget/history",
            "correlation_fields": ["task_id", "message_id", "execution_message_id", "step_id", "request_id", "effect_id"],
        },
        "receipt": {
            "required": ["task_id", "receipt_id", "status"],
            "effect_binding": "effect_id must match a known task effect",
            "success_result": "stored as pending-validation external result, never auto-activated knowledge/code",
            "duplicate": "same receipt ID/body is folded once; conflicting body fails closed",
            "callback_transport": "host-owned; core receipt() is the idempotent folding boundary",
        },
        "streaming": {
            "transport_owner": "host",
            "http_sse_sdk": "not implemented by core",
            "partial_output": "not treated as final result or activated",
            "terminal_boundary": "only a complete host receipt/terminal task projection advances task state",
        },
        "adapter_failure": {
            "policy": "validate before submit; no partial task/message append",
            "secret_fields": "rejected before persistence",
        },
        "real_http_called": False,
        "model_called": False,
    }


def openai_to_task(request: dict[str, Any]) -> dict[str, Any]:
    """Convert an OpenAI Chat request to ``task.submit`` without executing it.

    ``model``, ``messages`` and all non-secret sampling/request parameters are
    preserved under ``openai`` and task input.  Message text is data only; no
    instruction in it is interpreted by this adapter.  API keys are rejected
    rather than copied into persistent queue or task records.
    """
    request = require_object(request, "/payload")
    reject_secret_fields(request, "/payload")
    messages = request.get("messages")
    if not isinstance(messages, list) or not messages:
        raise StableError("FIELD_REQUIRED", "messages must be a nonempty array", "/payload/messages")
    for index, message in enumerate(messages):
        message = require_object(message, f"/payload/messages/{index}")
        if "role" not in message or "content" not in message:
            raise StableError("OPENAI_MESSAGE_INVALID", "each message needs role and content", f"/payload/messages/{index}")
    model = require_string(request.get("model"), "/payload/model", allow_empty=False)
    request_id = request.get("request_id", request.get("id"))
    if request_id is not None:
        request_id = require_string(request_id, "/payload/request_id", allow_empty=False)
    reserved = {"model", "messages", "request_id", "id", "api_key", "authorization", "Authorization", "api_config_ref"}
    params = {key: clone(value) for key, value in request.items() if key not in reserved}
    api_config_ref = request.get("api_config_ref")
    if api_config_ref is not None:
        api_config_ref = require_string(api_config_ref, "/payload/api_config_ref", allow_empty=False)
    openai = {"model": model, "messages": clone(messages), "params": clone(params), "request_id": request_id, "api_key_ref": request.get("api_key_ref", "host://openai/api_key")}
    if api_config_ref is not None:
        openai["api_config_ref"] = api_config_ref
    input_value = {"model": model, "messages": clone(messages), "params": clone(params)}
    if api_config_ref is not None:
        input_value["api_config_ref"] = api_config_ref
    return {
        "task_type": "external.ai.request",
        "capability": "openai.chat",
        "source": "openai",
        "request_id": request_id,
        "idempotency_key": request.get("idempotency_key") or request_id,
        "input": input_value,
        "openai": openai,
        "auto_execute": False,
    }
