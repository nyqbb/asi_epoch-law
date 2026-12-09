#!/usr/bin/env python3
"""Build separated source/ and bin/ release trees.

The authoritative development tree stays in python/, zig/, web/, tests/,
shared/ and data/.  This script only replaces the managed generated folders:

  source/  original source layout + tests/config/shared acceptance evidence
  bin/     superintelligence.pyz, client.pyz, Zig EXE, launchers, runtime data

No 2.38GB dictionary, runtime state, caches, tools or local secrets are copied.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipapp
from pathlib import Path

from audit_secrets import scan as scan_secrets

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source"
BIN = ROOT / "bin"
COPY_DIRS = ("python", "zig", "web", "tests", "config", "other", "shared", "docs")
COPY_ROOT_FILES = ("README.md", "LICENSE", "目录说明.md")
EXCLUDE_DIRS = {
    "__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "tools", "trae", "screenshots", "zig-out", ".zig-cache", "dist", "state", "node_modules", ".venv", "venv",
}
EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".tmp", ".log"}
RUNTIME_SHARED = ("schemas", "prompts", "logic", "spec", "vectors", "words.json", "templates.json")
SMALL_DATA = ("规则", "逻辑")


def ignore(directory: str, names: list[str]) -> set[str]:
    path = Path(directory)
    ignored: set[str] = set()
    for name in names:
        candidate = path / name
        if name in EXCLUDE_DIRS or name.endswith((".pyz", ".exe")):
            ignored.add(name)
        elif candidate.is_file() and candidate.suffix in EXCLUDE_SUFFIXES:
            ignored.add(name)
        elif candidate.is_file() and name.startswith(".") and name.endswith((".env", ".key", ".pem")):
            ignored.add(name)
    return ignored


def reset_managed(path: Path, *, preserve: set[str] | None = None) -> None:
    if path.exists():
        resolved = path.resolve()
        if resolved != (ROOT / path.name).resolve() or path.name not in {"source", "bin"}:
            raise RuntimeError(f"refusing to reset unmanaged path: {path}")
        if preserve:
            for child in list(path.iterdir()):
                if child.name not in preserve:
                    if child.is_dir() and not child.is_symlink():
                        shutil.rmtree(child)
                    else:
                        child.unlink()
        else:
            shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def copy_source() -> dict[str, int]:
    counts: dict[str, int] = {}
    for name in COPY_DIRS:
        source = ROOT / name
        if not source.is_dir():
            continue
        target = SOURCE / name
        shutil.copytree(source, target, ignore=ignore)
        counts[name] = sum(1 for p in target.rglob("*") if p.is_file())
    for name in COPY_ROOT_FILES:
        source = ROOT / name
        if source.is_file():
            shutil.copy2(source, SOURCE / name)
    # Source release also needs small read-only configuration when EL_HOME is
    # source/.  Never copy the dictionary or user memory/log history.
    source_data = SOURCE / "data"
    source_data.mkdir(exist_ok=True)
    for stem in SMALL_DATA:
        for suffix in (".json", ".inc", ".inode"):
            source = ROOT / "data" / f"{stem}{suffix}"
            if source.is_file():
                shutil.copy2(source, source_data / source.name)
    counts["data"] = sum(1 for p in source_data.iterdir() if p.is_file())
    return counts


def make_zipapp(package_dir: Path, output: Path, launcher: str) -> None:
    with tempfile.TemporaryDirectory(prefix="asi-zipapp-") as td:
        build = Path(td) / "app"
        build.mkdir()
        # Preserve the importable top-level package directory.
        shutil.copytree(package_dir, build / package_dir.name, ignore=ignore)
        (build / "__main__.py").write_text(launcher, encoding="utf-8")
        zipapp.create_archive(build, output, interpreter="/usr/bin/env python3")


def copy_runtime_resources() -> None:
    shared_target = BIN / "shared"
    shared_target.mkdir(parents=True, exist_ok=True)
    for name in RUNTIME_SHARED:
        source = ROOT / "shared" / name
        if not source.exists():
            continue
        target = shared_target / name
        if source.is_dir():
            shutil.copytree(source, target, ignore=ignore)
        else:
            shutil.copy2(source, target)
    data_target = BIN / "data"
    data_target.mkdir(exist_ok=True)
    for stem in SMALL_DATA:
        for suffix in (".json", ".inc", ".inode"):
            source = ROOT / "data" / f"{stem}{suffix}"
            if source.is_file():
                shutil.copy2(source, data_target / source.name)
    model_source = ROOT / "config" / "model.json"
    if model_source.is_file():
        config_target = BIN / "config"
        config_target.mkdir(exist_ok=True)
        shutil.copy2(model_source, config_target / "model.json")


def build_zig() -> dict[str, object]:
    zig_root = ROOT / "zig"
    command = ["zig", "build", "-Doptimize=ReleaseSafe"]
    run = subprocess.run(command, cwd=zig_root, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if run.returncode:
        raise RuntimeError(f"Zig release build failed\n{run.stdout}\n{run.stderr}")
    exe = zig_root / "zig-out" / "bin" / "superintelligence-zig.exe"
    if not exe.is_file():
        candidates = list((zig_root / "zig-out" / "bin").glob("superintelligence-zig*"))
        exe = candidates[0] if candidates else exe
    target = BIN / exe.name
    shutil.copy2(exe, target)
    return {"artifact": target.name, "bytes": target.stat().st_size, "build_output": (run.stdout + run.stderr)[-2000:]}


def write_launchers() -> None:
    cli = """@echo off
setlocal
set "EL_HOME=%~dp0"
set "PYTHONPATH=%~dp0python;%~dp0.."
python "%~dp0superintelligence.pyz" %*
exit /b %ERRORLEVEL%
"""
    # The PYZ is beside shared/data; EL_HOME must be its own directory, not ..
    cli = cli.replace('set "PYTHONPATH=%~dp0python;%~dp0.."', 'set "PYTHONPATH="')
    (BIN / "el-cli.cmd").write_bytes(cli.replace("\n", "\r\n").encode("ascii"))
    client = """@echo off
setlocal EnableExtensions EnableDelayedExpansion
set "EL_HOME=%~dp0"
set "EL_BIN_DIR=%~dp0"
if not defined EL_PYTHON if exist "%LOCALAPPDATA%\\Programs\\Python\\Python315\\python.exe" set "EL_PYTHON=%LOCALAPPDATA%\\Programs\\Python\\Python315\\python.exe"
if not defined EL_PYTHON set "EL_PYTHON=python"
if not defined EL_STATE_ROOT set "EL_STATE_ROOT=%EL_HOME%state"
set "ARGS="
set "UPSTREAM="
:parse_args
if "%~1"=="" goto args_done
if /I "%~1"=="http" (set "UPSTREAM=http") else (set ARGS=!ARGS! "%~1")
shift
goto parse_args
:args_done
if /I not "%UPSTREAM%"=="http" goto launch
if not defined EL_MODEL_CONFIG set "EL_MODEL_CONFIG=%EL_HOME%config\\model.json"
"%EL_PYTHON%" "%EL_BIN_DIR%client.pyz" reply --http-config "%EL_MODEL_CONFIG%" --check-config
if errorlevel 1 exit /b 2
set "FILE_ROOT=%EL_STATE_ROOT%\\client\\file-model"
start "epoch-law-bin-http-responder" /MIN "%EL_PYTHON%" "%EL_BIN_DIR%client.pyz" reply --root "%FILE_ROOT%" --watch --http-config "%EL_MODEL_CONFIG%"
set "HOST_ARGS=--file-model --file-model-root "%FILE_ROOT%" --no-browser"
:launch
"%EL_PYTHON%" "%EL_BIN_DIR%client.pyz" --host 127.0.0.1 --port 11433 --state-root "%EL_STATE_ROOT%\\client" %HOST_ARGS% %ARGS%
set "RC=%ERRORLEVEL%"
if defined HOST_ARGS taskkill /FI "WINDOWTITLE eq epoch-law-bin-http-responder" /T /F >nul 2>&1
exit /b %RC%
"""
    (BIN / "el-client.cmd").write_bytes(client.replace("\n", "\r\n").encode("ascii"))
    readme = """epoch-law / EL binary bundle

el-cli.cmd --file request.json     Python zipapp CLI
el-client.cmd                     HTML + dispatch + real protocol core at
                                  http://127.0.0.1:11433/ (no separate core)
el-client.cmd http                Use config/model.json + EL_MODEL_API_KEY;
                                  starts the file responder with the web host.
                                  Additional server options may follow, e.g.
                                  el-client.cmd http --port 11440 --no-browser
superintelligence-zig.exe         Native Zig CLI (JSON request file argument)

The source-tree web/start-epoch-law.bat offers ONE of core/web/sanic; do not
start all three. core is API-only; web and sanic each include the same real
protocol core. The local deterministic service does not autostart Ollama or
a public LLM. EL_PYTHON overrides the interpreter (Python 3.15 preferred).

EL_HOME defaults to this folder. EL_STATE_ROOT can point to a writable state
directory. EL_MODEL_CONFIG overrides config/model.json. The API key is read
only from the environment variable named by api_key_env, never from the JSON.
data/ contains only small rule/logic configuration; the 2.38GB dictionary is
intentionally not copied. No API keys are included.
"""
    (BIN / "START-HERE.txt").write_text(readme, encoding="utf-8")


def hashes() -> list[dict[str, str]]:
    rows = []
    for path in sorted(BIN.rglob("*")):
        if not path.is_file() or path.name == "SHA256SUMS.txt":
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        rows.append({"file": path.relative_to(BIN).as_posix(), "sha256": digest.hexdigest(), "bytes": str(path.stat().st_size)})
    lines = [f"{row['sha256']}  {row['file']}" for row in rows]
    (BIN / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-zig", action="store_true")
    parser.add_argument("--skip-source", action="store_true")
    args = parser.parse_args()
    if not args.skip_source:
        reset_managed(SOURCE)
        counts = copy_source()
    else:
        counts = {}
    preserve = {"superintelligence-zig.exe"} if args.skip_zig else None
    reset_managed(BIN, preserve=preserve)
    copy_runtime_resources()
    make_zipapp(
        ROOT / "python" / "superintelligence", BIN / "superintelligence.pyz",
        "from superintelligence.cli import main\nraise SystemExit(main())\n",
    )
    with tempfile.TemporaryDirectory(prefix="asi-client-zipapp-") as td:
        client_build = Path(td) / "client"
        client_build.mkdir()
        for name in ("server.py", "sanic_bridge.py", "file_model_reply.py"):
            source = ROOT / "web" / name
            if source.is_file():
                shutil.copy2(source, client_build / name)
        shutil.copy2(ROOT / "web" / "index.html", client_build / "index.html")
        shutil.copytree(ROOT / "python" / "superintelligence", client_build / "superintelligence", ignore=ignore)
        # The host finds index.html beside the PYZ first; archive resources are
        # a fallback.  Keep this launcher explicit for zipimport semantics.
        (client_build / "__main__.py").write_text(
            "import sys\n"
            "if sys.argv[1:2] == ['reply']:\n"
            "    sys.argv = [sys.argv[0], *sys.argv[2:]]\n"
            "    from file_model_reply import main\n"
            "else:\n"
            "    from server import main\n"
            "raise SystemExit(main())\n",
            encoding="utf-8",
        )
        zipapp.create_archive(client_build, BIN / "client.pyz", interpreter="/usr/bin/env python3")
    zig_info = {"skipped": True}
    if not args.skip_zig:
        zig_info = build_zig()
    write_launchers()
    # Scan source, final bin and the authoritative inputs used to construct
    # this build.  The last group matters with --skip-source: an old source/
    # copy must never make changed zipapp/EXE inputs look audited.
    build_input_targets = [
        "python/superintelligence", "web/server.py", "web/sanic_bridge.py",
        "web/index.html", "zig/build.zig", "zig/src",
    ]
    build_input_targets.extend(name for name in RUNTIME_SHARED if (ROOT / "shared" / name).exists())
    build_input_targets.extend(
        f"data/{stem}{suffix}"
        for stem in SMALL_DATA for suffix in (".json", ".inc", ".inode")
        if (ROOT / "data" / f"{stem}{suffix}").is_file()
    )
    input_report = scan_secrets(ROOT, build_input_targets)
    secret_reports = [scan_secrets(SOURCE, ["."]), scan_secrets(BIN, ["."]), input_report]
    blockers = [item for report in secret_reports for item in report["blockers"]]
    if blockers:
        raise RuntimeError(f"high-confidence secrets block release: {blockers}")
    report = {
        "source_files": counts,
        "zig": zig_info,
        "source": "source/",
        "bin": "bin/",
        "authoritative_data_modified": False,
        "secret_scan": {
            "blockers": len(blockers),
            "targets": ["source", "bin", "actual_build_inputs"],
            "source_files": secret_reports[0]["files_scanned"],
            "bin_files": secret_reports[1]["files_scanned"],
            "build_input_files": input_report["files_scanned"],
            "archive_members_scanned": sum(item["archive_members_scanned"] for item in secret_reports),
            "values_included": False,
        },
    }
    # Write build-info before hashing; never mutate a covered file afterwards.
    (BIN / "build-info.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    rows = hashes()
    report["bin_hashed_files"] = len(rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
