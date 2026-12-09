"""Versioned, deterministic identity and random-source contexts.

The canonical identifier does not read a system clock, UUID source or global
random generator.  ``now`` is either a non-negative logical tick (the default)
or an injected Unix second count; microseconds are injected separately.  A
process-local monotonic sequence and an explicit host are always included so
equal timestamps and clock rollback do not alias two generated objects.

Explicit caller identifiers remain valid for compatibility.  When a legacy
identifier cannot be parsed as ``cid-v1`` it is *not* rewritten; callers can
retain it and use the separate canonical ``*_uid`` correlation field.
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable
from typing import Any

from .contracts import StableError, integer

ID_VERSION = "cid-v1"
MISSING_CONTEXT = "MISSING_CONTEXT"
ID_TIME_BASES = {"L": "logical_tick", "U": "unix_seconds"}
_ID_FAMILIES = {"task", "message", "step", "effect", "run", "trajectory", "event", "queue"}
_HOST_INVALID = re.compile(r"[^A-Za-z0-9_.-]+")


def missing_context_error(source: str, path: str, *, reason: str) -> StableError:
    """Build the stable error used by strict mutation contexts."""
    return StableError(
        MISSING_CONTEXT,
        f"required controlled context is missing: {source}",
        path,
        details={"source": source, "reason": reason, "context_version": ID_VERSION},
    )


def normalize_host(host: str) -> str:
    """Return a bounded, comparable host component without losing collisions."""
    if not isinstance(host, str) or not host:
        raise missing_context_error("host", "/payload/host", reason="empty_host")
    cleaned = _HOST_INVALID.sub("_", host)
    if len(cleaned) > 64:
        digest = hashlib.sha256(host.encode("utf-8")).hexdigest()[:12]
        cleaned = f"{cleaned[:51]}-{digest}"
    if cleaned != host:
        digest = hashlib.sha256(host.encode("utf-8")).hexdigest()[:10]
        cleaned = f"{cleaned[:53]}-{digest}"
    return cleaned


def canonical_id(
    family: str,
    *,
    now: int = 0,
    sequence: int = 1,
    host: str = "local",
    microsecond: int = 0,
    time_base: str = "logical",
) -> str:
    """Build a fixed-width lexicographically comparable ``cid-v1`` identifier.

    Layout::

        cid-v1:<family>:<L|U>:<seconds-or-tick>:<microsecond>:<seq>:<host>

    ``L`` denotes an injected logical tick and ``U`` denotes injected Unix
    seconds.  The epoch is deliberately not inferred from the integer; callers
    choosing ``U`` assert that ``now`` is Unix seconds.  No timezone conversion
    or system clock access occurs here.
    """
    family = str(family)
    if family not in _ID_FAMILIES:
        raise StableError(
            "INPUT_INVALID", "unsupported canonical identifier family",
            "/payload/id_family", details={"family": family, "allowed": sorted(_ID_FAMILIES), "reason": "id_family_invalid"},
        )
    if time_base in {"logical", "logical_tick", "L"}:
        base = "L"
    elif time_base in {"unix", "unix_seconds", "U"}:
        base = "U"
    else:
        raise StableError(
            "INPUT_INVALID", "time_base must be logical_tick or unix_seconds",
            "/payload/time_base", details={"reason": "id_time_base_invalid"},
        )
    seconds = integer(now, name="now", path="/payload/now", minimum=0)
    micros = integer(microsecond, name="microsecond", path="/payload/microsecond", minimum=0, maximum=999_999)
    seq = integer(sequence, name="sequence", path="/payload/sequence", minimum=1)
    return (
        f"{ID_VERSION}:{family}:{base}:{seconds:020d}:{micros:06d}:"
        f"{seq:012d}:{normalize_host(host)}"
    )


def migration_uid(family: str, stable_key: str) -> str:
    """Derive a deterministic UID for legacy data without clock/random input.

    The hashed host component keeps different legacy keys disjoint even when
    their logical timestamp and sequence are both zero/one.  This is a local
    migration identity, not proof of cross-host uniqueness for newly generated
    IDs; preserved explicit IDs are never rewritten.
    """
    if not isinstance(stable_key, str) or not stable_key:
        raise missing_context_error("stable_key", "/payload/stable_key", reason="required_for_migration")
    digest = hashlib.sha256(stable_key.encode("utf-8")).hexdigest()
    return canonical_id(family, now=0, sequence=1, host=f"migration-{digest[:20]}", time_base="logical")


def parse_canonical_id(value: str) -> dict[str, Any] | None:
    """Parse a canonical ID, returning ``None`` for explicit/legacy IDs."""
    if not isinstance(value, str):
        return None
    parts = value.split(":")
    if len(parts) != 7 or parts[0] != ID_VERSION or parts[2] not in ID_TIME_BASES:
        return None
    try:
        seconds = int(parts[3])
        microsecond = int(parts[4])
        sequence = int(parts[5])
    except ValueError:
        return None
    if len(parts[3]) != 20 or len(parts[4]) != 6 or len(parts[5]) != 12:
        return None
    if seconds < 0 or not 0 <= microsecond <= 999_999 or sequence < 1 or not parts[6]:
        return None
    return {
        "version": parts[0],
        "family": parts[1],
        "time_base": parts[2],
        "time_base_name": ID_TIME_BASES[parts[2]],
        "seconds": seconds,
        "microsecond": microsecond,
        "sequence": sequence,
        "host": parts[6],
        "comparison_key": value,
    }


class CanonicalIdGenerator:
    """Monotonic per-process generator with injectable time and sequence.

    The generator never decreases its sequence, including when ``now`` moves
    backwards.  Callers may pass a durable sequence (for example a queue's
    next sequence); it is folded into the monotonic local counter.  Independent
    processes using the same host still need durable uniqueness enforcement at
    the shared append/compare-and-swap boundary; see the cross-host limitation
    in the acceptance report.
    """

    def __init__(
        self,
        *,
        host: str = "local",
        now: int | Callable[[], int] = 0,
        microsecond: int | Callable[[], int] = 0,
        time_base: str = "logical",
        sequence: int = 0,
        strict_context: bool = False,
    ) -> None:
        self.host = normalize_host(host)
        self._now = now
        self._microsecond = microsecond
        self.time_base = time_base
        self._sequence = max(0, integer(sequence, name="sequence", minimum=0))
        self._sequences: dict[str, int] = {}
        self._strict_context = strict_context
        self.rollback_count = 0
        self.last_now: int | None = None

    def _resolve(self, value: int | Callable[[], int], source: str) -> int:
        if callable(value):
            value = value()
        if value is None and self._strict_context:
            raise missing_context_error(source, f"/payload/{source}", reason="not_injected")
        return 0 if value is None else integer(value, name=source, path=f"/payload/{source}", minimum=0)

    def next(
        self,
        family: str,
        *,
        now: int | Callable[[], int] | None = None,
        sequence: int | None = None,
        microsecond: int | Callable[[], int] | None = None,
    ) -> str:
        """Return the next ID for ``family`` without consulting global state."""
        tick = self._resolve(self._now if now is None else now, "now")
        micros = self._resolve(self._microsecond if microsecond is None else microsecond, "microsecond")
        if self.last_now is not None and tick < self.last_now:
            self.rollback_count += 1
        self.last_now = tick
        requested = 0 if sequence is None else integer(sequence, name="sequence", minimum=0)
        family_sequence = max(self._sequences.get(family, 0) + 1, requested)
        self._sequences[family] = family_sequence
        self._sequence = max(self._sequence + 1, family_sequence)
        return canonical_id(
            family,
            now=tick,
            microsecond=micros,
            sequence=family_sequence,
            host=self.host,
            time_base=self.time_base,
        )

    def parse(self, value: str) -> dict[str, Any] | None:
        """Parse an ID using the same versioned grammar."""
        return parse_canonical_id(value)


class SeededRandom:
    """Deterministic random-source adapter backed by SHA-256 counter mode.

    TaskEngine and preparation do not require randomness for their current
    migrations.  This adapter exists for future explicit random choices and
    tests; no module-level ``random`` object is imported or consumed.
    """

    def __init__(self, seed: str | int | bytes, *, context: str = "task-engine") -> None:
        if isinstance(seed, bytes):
            seed_bytes = seed
        else:
            seed_bytes = f"{context}:{seed}".encode("utf-8")
        self._seed = hashlib.sha256(seed_bytes).digest()
        self._counter = 0

    def _bytes(self, count: int) -> bytes:
        output = bytearray()
        while len(output) < count:
            output.extend(hashlib.sha256(self._seed + self._counter.to_bytes(8, "big")).digest())
            self._counter += 1
        return bytes(output[:count])

    def random(self) -> float:
        """Return a deterministic float in ``[0, 1)`` using 53 explicit bits."""
        value = int.from_bytes(self._bytes(8), "big") >> 11
        return value / (2**53)

    def randint(self, minimum: int, maximum: int) -> int:
        """Return a deterministic integer in the inclusive range."""
        minimum = integer(minimum, name="minimum", path="/random/minimum")
        maximum = integer(maximum, name="maximum", path="/random/maximum", minimum=minimum)
        span = maximum - minimum + 1
        if span == 1:
            return minimum
        bits = max(8, (span.bit_length() + 7) // 8 * 8)
        mask = (1 << bits) - 1
        while True:
            candidate = int.from_bytes(self._bytes(bits // 8), "big") & mask
            if candidate < span:
                return minimum + candidate

    def choice(self, values: Iterable[Any]) -> Any:
        """Choose one item from a non-empty sequence deterministically."""
        items = list(values)
        if not items:
            raise StableError("INPUT_INVALID", "cannot choose from an empty random sequence", "/random/values", details={"reason": "random_choice_empty"})
        return items[self.randint(0, len(items) - 1)]

    def token(self, length: int = 32) -> str:
        """Return a deterministic hexadecimal token of the requested length."""
        length = integer(length, name="length", path="/random/length", minimum=1, maximum=1024)
        return self._bytes((length + 1) // 2).hex()[:length]

    def state(self) -> dict[str, int]:
        """Expose the replay counter without revealing the seed."""
        return {"counter": self._counter}
