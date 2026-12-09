"""Copy only the small business configuration files beside the zipapp.

PowerShell 5 parses BOM-less scripts as ANSI, which corrupts Chinese path
literals.  This helper keeps the copy step in Python so the packaged
``data/`` reliably contains 规则/逻辑 without shipping the 2.38 GB dictionary.
"""
from __future__ import annotations

import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TARGET = REPO / "python" / "dist" / "data"
STEMS = ("规则", "逻辑")
SUFFIXES = (".json", ".inc", ".inode")


def main() -> int:
    if TARGET.exists():
        shutil.rmtree(TARGET)
    TARGET.mkdir(parents=True)
    copied: list[str] = []
    for stem in STEMS:
        for suffix in SUFFIXES:
            source = REPO / "data" / f"{stem}{suffix}"
            if source.exists():
                shutil.copy2(source, TARGET / source.name)
                copied.append(source.name)
    print("packaged data: " + ", ".join(copied))
    return 0 if len(copied) == len(STEMS) * len(SUFFIXES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
