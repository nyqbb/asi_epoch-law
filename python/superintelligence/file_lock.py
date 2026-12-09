"""Inter-process exclusive file locks for the supported host platforms.

The lock file itself carries no authoritative records.  Unix uses ``fcntl``
whole-file advisory locks and blocks until available.  Windows uses
``msvcrt`` byte-range locks on the first byte; ``LK_LOCK`` retries for roughly
ten seconds and may raise ``OSError`` if the lock remains unavailable.  Both
implementations release a successfully acquired lock in ``finally``; a failed
acquisition never enters the caller's critical section.  In-process callers
must not nest a lock on the same state root; the original modules already
serialize their public operations.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
from typing import IO, Iterator

if os.name == "nt":
    import msvcrt
else:
    import fcntl


def _lock_handle(handle: IO[bytes]) -> None:
    if os.name == "nt":
        # Lock offset zero even when the file is empty.  Reading or writing
        # the range before locking would fail while another process owns it.
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)


def _unlock_handle(handle: IO[bytes]) -> None:
    if os.name == "nt":
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def exclusive_file_lock(path: Path) -> Iterator[IO[bytes]]:
    """Open ``path`` and hold an exclusive process lock until exit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        _lock_handle(handle)
        try:
            yield handle
        finally:
            _unlock_handle(handle)
