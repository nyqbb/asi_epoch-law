"""Resource roots shared by the Python core, source tree and zipapp hosts.

The authoritative development layout is ``<home>/python/superintelligence``.
A source release keeps the same layout.  A zipapp cannot use ``__file__`` to
find adjacent resources inside its archive, so ``EL_HOME`` or the directory
containing the ``.pyz`` selects the release bundle root.  Explicit
``EL_SHARED_ROOT`` / ``EL_DATA_ROOT`` / ``EL_STATE_ROOT`` always take priority.

This module only performs path calculation.  It never creates or writes the
authoritative data directory and it reads no provider credentials.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _path_from_env(name: str) -> Path | None:
    value = os.environ.get(name, "").strip()
    return Path(value).expanduser().resolve() if value else None


def _artifact_home() -> Path | None:
    """Return the directory beside a running zipapp/executable, if any."""
    candidates: list[Path] = []
    argv0 = sys.argv[0] if sys.argv else ""
    if argv0 and argv0.endswith((".pyz", ".zip")):
        candidates.append(Path(argv0).resolve().parent)
    # __main__.__file__ points at archive-path/__main__.py for zipimport.
    main_file = getattr(sys.modules.get("__main__"), "__file__", "") or ""
    if ".pyz" in main_file or ".zip" in main_file:
        archive = main_file.split(".pyz", 1)[0] + ".pyz" if ".pyz" in main_file else main_file.split(".zip", 1)[0] + ".zip"
        candidates.append(Path(archive).resolve().parent)
    for candidate in candidates:
        if (candidate / "shared").is_dir() or (candidate / "data").is_dir():
            return candidate
    return candidates[0] if candidates else None


def home() -> Path:
    """Resolve the release/development home (contains shared/, data/, state/)."""
    explicit = _path_from_env("EL_HOME")
    if explicit is not None:
        return explicit
    artifact = _artifact_home()
    if artifact is not None:
        return artifact
    # .../python/superintelligence/paths.py -> repository/source home.
    return Path(__file__).resolve().parents[2]


def shared_root() -> Path:
    return _path_from_env("EL_SHARED_ROOT") or (home() / "shared")


def data_root() -> Path:
    return _path_from_env("EL_DATA_ROOT") or (home() / "data")


def state_root() -> Path:
    return _path_from_env("EL_STATE_ROOT") or (home() / "state")


def resolve_root(value: str | os.PathLike[str] | None, *, default: Path | None = None) -> Path:
    """Resolve a caller root without treating it as an EL_* override."""
    if value is not None:
        return Path(value).expanduser().resolve()
    return (default or state_root()).resolve()
