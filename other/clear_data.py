#!/usr/bin/env python3
"""交互式清空 data/ 的业务记录（不可在无备份时自动执行）。

默认行为（用户确认的口径）：
  * 数据.json：仅保留含 ``__模板__`` 的原始 JSON 行；删除词条、__时空__ 等；
  * 记忆.json / 日志.json / 规则.json / 逻辑.json：清空为 0 字节；
  * 所有被清理组的 .inc/.inode 与 JSON 一样保留原文件名，仅原子截断为空；
    不删除 data/ 下的任何文件，派生索引可在后续使用中从权威记录重建；
  * --keep-config：保留规则/逻辑及其 .inc/.inode，便于继续使用提示词。

安全措施：
  * 必须交互输入 CLEAR，或自动化显式传 --yes；--dry-run 只输出计划；
  * 修改前把 data 全部文件备份到同级 data-backup-<UTC时间>/，优先硬链接；
  * 拒绝符号链接文件、根目录/主目录/仓库根和非预期 data 目录；
  * JSON 通过同目录临时文件流式复制并原子替换，绝不 truncate 原文件，
    因而硬链接备份仍保留旧内容；备份失败则不做任何修改。

注意：本脚本不调用任何索引构建或补词脚本。空 .inode 是无效但可丢弃的
派生缓存，存储层按既有逻辑从 .json/.inc 重建；重新填充业务数据后也可
运行专门的索引构建流程。
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "data"
GROUPS = {
    "数据": "knowledge",
    "规则": "rule",
    "逻辑": "logic",
    "记忆": "memory",
    "日志": "submission_log",
}
CONFIG_STEMS = {"规则", "逻辑"}
EXPECTED_SUFFIXES = {".json", ".inc", ".inode"}


class ClearSafetyError(RuntimeError):
    pass


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
        return True
    except ValueError:
        return False


def validate_data_root(data_root: Path) -> Path:
    if data_root.is_symlink():
        raise ClearSafetyError("--data-root 本身不能是符号链接")
    resolved = data_root.resolve()
    forbidden = {
        Path(resolved.anchor).resolve(),
        Path.home().resolve(),
        ROOT.resolve(),
        (ROOT / "python").resolve(),
        (ROOT / "shared").resolve(),
    }
    if resolved in forbidden or resolved.parent == resolved:
        raise ClearSafetyError(f"拒绝清理高风险目录：{resolved}")
    if not resolved.is_dir():
        raise ClearSafetyError(f"data 目录不存在：{resolved}")
    expected = [resolved / f"{stem}.json" for stem in GROUPS]
    if not any(path.is_file() for path in expected):
        raise ClearSafetyError("目录中没有任何预期的五类 .json；如路径错误请停止")
    for path in resolved.iterdir():
        if path.is_symlink():
            raise ClearSafetyError(f"data 内存在符号链接，拒绝继续：{path.name}")
        if path.is_dir():
            raise ClearSafetyError(f"data 内存在子目录，拒绝继续：{path.name}")
        if path.is_file() and path.suffix in EXPECTED_SUFFIXES and path.stem not in GROUPS:
            raise ClearSafetyError(f"发现非预期组文件，拒绝继续：{path.name}")
    return resolved


def selected_stems(keep_config: bool) -> list[str]:
    return [stem for stem in GROUPS if not (keep_config and stem in CONFIG_STEMS)]


def plan(data_root: Path, keep_config: bool) -> dict[str, Any]:
    stems = selected_stems(keep_config)
    actions: list[dict[str, str]] = []
    for stem in stems:
        main = data_root / f"{stem}.json"
        inc = data_root / f"{stem}.inc"
        inode = data_root / f"{stem}.inode"
        if main.exists():
            actions.append({"file": main.name, "action": "keep_only___模板__" if stem == "数据" else "empty_json"})
        if inc.exists():
            actions.append({"file": inc.name, "action": "truncate_atomic"})
        if inode.exists():
            actions.append({"file": inode.name, "action": "truncate_atomic_keep_file"})
    return {
        "data_root": str(data_root),
        "keep_config": keep_config,
        "cleared_groups": stems,
        "preserved_config": sorted(CONFIG_STEMS) if keep_config else [],
        "actions": actions,
    }


def _template_line(raw: bytes) -> bool:
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(value, dict) and "__模板__" in value


def _atomic_write_bytes(path: Path, writer) -> int:
    """Write via a sibling temp file and os.replace, preserving backup links."""
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.clear-", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as target:
            size = writer(target)
            target.flush()
            os.fsync(target.fileno())
        os.replace(temp_path, path)
        return size
    finally:
        if temp_path.exists():
            temp_path.unlink()


def clear_main_json(path: Path, stem: str) -> dict[str, int]:
    if stem != "数据":
        size = _atomic_write_bytes(path, lambda target: 0)
        return {"input_lines": 0, "kept_template_lines": 0, "output_bytes": size}

    stats = {"input_lines": 0, "kept_template_lines": 0, "output_bytes": 0}
    # If no template exists, the temp file is removed and the original is
    # untouched; os.replace happens only after successful validation.
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.clear-", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with path.open("rb") as source, os.fdopen(fd, "wb") as target:
            written = 0
            for raw in source:
                stats["input_lines"] += 1
                if _template_line(raw):
                    target.write(raw)
                    written += len(raw)
                    stats["kept_template_lines"] += 1
            if stats["kept_template_lines"] == 0:
                raise ClearSafetyError("数据.json 未找到 __模板__；已中止，原文件未替换")
            target.flush()
            os.fsync(target.fileno())
            stats["output_bytes"] = written
        os.replace(temp_path, path)
    finally:
        if temp_path.exists():
            temp_path.unlink()
    return stats


def backup_all(data_root: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    backup = data_root.parent / f"{data_root.name}-backup-{stamp}"
    backup.mkdir(parents=False, exist_ok=False)
    manifest: list[dict[str, Any]] = []
    try:
        for source in sorted(data_root.iterdir()):
            if not source.is_file():
                continue
            if source.is_symlink():
                raise ClearSafetyError(f"备份时发现符号链接：{source.name}")
            target = backup / source.name
            method = "hardlink"
            try:
                os.link(source, target)
            except OSError:
                method = "copy"
                with source.open("rb") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
                shutil.copystat(source, target)
            stat = source.stat()
            manifest.append({
                "name": source.name,
                "bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "backup_method": method,
            })
        (backup / "manifest.json").write_text(
            json.dumps({"schema_version": "1.0.0", "source": str(data_root), "files": manifest}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except Exception:
        # Keep the partial backup for recovery, but do not modify source.
        raise
    return backup


def execute(data_root: Path, keep_config: bool, backup: Path) -> dict[str, Any]:
    report: dict[str, Any] = {"backup": str(backup), "files": {}}
    for stem in selected_stems(keep_config):
        main = data_root / f"{stem}.json"
        if main.exists():
            report["files"][main.name] = clear_main_json(main, stem)
        inc = data_root / f"{stem}.inc"
        if inc.exists():
            size = _atomic_write_bytes(inc, lambda target: 0)
            report["files"][inc.name] = {"output_bytes": size}
        inode = data_root / f"{stem}.inode"
        if inode.exists():
            # “清空”不等于删除：保留派生索引的文件名和路径，只截断内容。
            size = _atomic_write_bytes(inode, lambda target: 0)
            report["files"][inode.name] = {"output_bytes": size, "file_retained": True}
    return report


def confirm_interactive() -> None:
    if not sys.stdin.isatty():
        raise ClearSafetyError("非交互环境必须显式传 --yes；未做任何修改")
    answer = input("这将清空所选 data 记录。请输入 CLEAR 继续，其他输入取消：").strip()
    if answer != "CLEAR":
        raise ClearSafetyError("用户取消；未做任何修改")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="备份后清空 data 记录（默认保留数据.json 的 __模板__）")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--keep-config", action="store_true", help="保留规则.json/逻辑.json及索引（含16份提示词）")
    parser.add_argument("--dry-run", action="store_true", help="只输出计划，不备份、不确认、不修改")
    parser.add_argument("--yes", action="store_true", help="非交互自动化的显式确认；仍会先完整备份")
    args = parser.parse_args(argv)
    try:
        data_root = validate_data_root(args.data_root)
        action_plan = plan(data_root, args.keep_config)
        if args.dry_run:
            print(json.dumps({"dry_run": True, **action_plan}, ensure_ascii=False, indent=2))
            return 0
        print(json.dumps(action_plan, ensure_ascii=False, indent=2))
        if not args.yes:
            confirm_interactive()
        backup = backup_all(data_root)
        report = execute(data_root, args.keep_config, backup)
        print(json.dumps({"ok": True, **report}, ensure_ascii=False, indent=2))
        return 0
    except ClearSafetyError as exc:
        print(json.dumps({"ok": False, "error": "CLEAR_ABORTED", "message": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
