#!/usr/bin/env python3
"""Fill 规则.json policies and 逻辑.json logic records (超级智能.md §3.4/§5.2).

Idempotent: re-running rewrites the same deterministic content.
Every value traces to the specification or to implemented behavior; nothing
is invented.  Logic records are registrations, not execution authorizations
(trust_required=true, status=pending_validation).
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PKG = ROOT / "python" / "superintelligence"
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fill_rules() -> dict:
    path = DATA / "规则.json"
    rules = json.loads(path.read_text(encoding="utf-8"))
    payload = rules["payload"]
    policies = {
        "candidate_filter": {
            "max_candidates_per_position": 128,
            "first_char_filter": True,
            "dedup": "exact_edge",
            "max_entries_per_first_char": 10000,
            "max_dictionary_key_chars": 128,
        },
        "frequency_selection": {
            "ambiguity_mode": "frequency_after_longest",
            "frequency_missing_policy": "missing_not_invented",
            "overflow_policy": "error_or_saturate",
        },
        "retract": {
            "max_backtracks": 10000,
            "max_steps": 10000000,
            "path_failure_policy": "unknown_fallback",
        },
        "dimension": {
            "same_dimension_same_type": True,
            "cross_dimension_policy": "explicit_mapping_required",
        },
        "priority": {
            "layer_priorities": [100, 90, 80, 70, 60, 50, 40],
            "extended_layers_version_gate": "rules_version>=2",
        },
        "conflict": {
            "cross_bucket_policy": "degrade_stable",
            "unknown_layer_policy": "reject",
            "boundary_suppression": "lower_layer_boundary_wins",
        },
    }
    changed = payload.get("policies") != policies
    payload["policies"] = policies
    # §3.5 primary identity fields.  This document is the registered
    # segmentation.rule_set envelope (not the smaller rule.record schema);
    # _rule_document unwraps payload for the deterministic interpreter.
    rules.setdefault("id", "rules-seg-v1")
    rules["record_version"] = 2
    rules.setdefault("logical_key", "rules-seg-v1")
    rules.setdefault("source", "超级智能.md#43-分词规则+A8符号规则+30-12层级+70-07方向")
    rules.setdefault("status", "pending_validation")
    ext = rules.setdefault("extensions", {})
    ext["policies_source"] = "超级智能.md#34-四类业务文件 + implemented DEFAULT_PROFILE"
    ext["validation_status"] = "pending_validation"
    # 规则.json keeps the .json suffix but is JSONL in essence: exactly one
    # compact JSON document per line, newline-terminated (统一行导向格式).
    path.write_text(json.dumps(rules, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    return {"changed": changed, "policy_groups": sorted(policies)}


def logic_record(logic_id: str, entrypoint: str, source_path: Path, permissions: list[str], dependencies: list[str], description: str) -> dict:
    return {
        "schema_version": "1.0.0",
        "kind": "logic.record",
        "id": f"logic-{logic_id}-1",
        "record_version": 1,
        "logical_key": logic_id,
        "source": f"超级智能.md#52-逻辑可以包含代码",
        "status": "pending_validation",
        "payload": {
            "logic_id": logic_id,
            "version": "1.0.0",
            "runtime": "python",
            "entrypoint": entrypoint,
            "source_sha256": sha256_file(source_path),
            "hash_algorithm": "sha256",
            "source_bytes": source_path.stat().st_size,
            "source_path": source_path.relative_to(ROOT).as_posix(),
            "dependencies": dependencies,
            "permissions": permissions,
            "trust_required": True,
        },
        "extensions": {"description": description},
    }


def _md_text() -> str:
    return (ROOT / "docs" / "超级智能.md").read_text(encoding="utf-8")


def prompt_registry_record(md: str | None = None) -> dict:
    """Copy the authoritative §5.4.2 registry into 逻辑.json.

    The specification explicitly requires the registry to live in the logic
    file (§5.4.2).  shared/prompts remains the runtime versioned-file mirror;
    tests compare the two so neither copy can silently drift.
    """
    md = md if md is not None else _md_text()
    section = md.split("#### 5.4.2 提示词注册表", 1)[1].split("#### 5.4.3 ", 1)[0]
    match = re.search(r"```json\s*(\{.*?\})\s*```", section, re.S)
    if match is None:
        raise SystemExit("§5.4.2 prompt registry JSON block not found")
    document = json.loads(match.group(1))
    if document.get("kind") != "logic.prompt_registry" or len(document["payload"]["prompts"]) != 16:
        raise SystemExit("unexpected §5.4.2 prompt registry")
    document["status"] = "pending_validation"
    document["record_version"] = 1
    document["source"] = "超级智能.md#542-提示词注册表"
    document["extensions"] = {
        **(document.get("extensions") if isinstance(document.get("extensions"), dict) else {}),
        "runtime_mirror": "shared/prompts/registry.json",
        "bodies_record_id": "prompt-bodies-v1",
    }
    return document


def prompt_bodies_record(md: str | None = None) -> dict:
    """Copy all sixteen §5.4.3 bodies verbatim into the logic file."""
    md = md if md is not None else _md_text()
    section = md.split("#### 5.4.3 提示词正文", 1)[1].split("#### 5.4.3A ", 1)[0]
    bodies: list[dict] = []
    for prompt_id in [f"PR-{index:02d}" for index in range(1, 17)]:
        marker = f"##### {prompt_id}："
        if marker not in section:
            raise SystemExit(f"prompt body heading missing: {prompt_id}")
        part = section.split(marker, 1)[1]
        match = re.search(r"```text\s*(.*?)\s*```", part, re.S)
        if match is None:
            raise SystemExit(f"prompt body block missing: {prompt_id}")
        body = match.group(1)
        use_line = part.splitlines()[2] if len(part.splitlines()) > 2 else ""
        output_kind = ""
        kind_match = re.search(r"输出类型：`([^`]+)`", use_line)
        if kind_match:
            output_kind = kind_match.group(1)
        bodies.append({
            "id": prompt_id,
            "version": "1.0.0",
            "output_kind": output_kind,
            "body": body,
            "location": "logic_file",
        })
    return {
        "schema_version": "1.0.0",
        "kind": "logic.prompt_bodies",
        "id": "prompt-bodies-v1",
        "record_version": 1,
        "source": "超级智能.md#543-提示词正文",
        "status": "pending_validation",
        "payload": {
            "version": "1.0.0",
            "common_prefix": (
                "你是超级智能架构中的辅助组件。任务ID={{task_id}}，运行ID={{run_id}}，"
                "步骤ID={{step_id}}，第 {{attempt}} 次尝试。用户原话：{{user_input}}。"
                "上下文 JSON：{{context_json}}。上一轮反馈：{{feedback_json}}。"
                "输出必须符合：{{output_schema}}。\n"
            ),
            "bodies": bodies,
        },
        "extensions": {"runtime_mirror": "shared/prompts/PR-xx/1.0.0.json"},
    }


def ai_provider_config() -> dict:
    """外部模型调用配置（超级智能.md §5.4.4）：大模型只作辅助老师/候选/数据兜底。

    只保存配置 ID、模型引用和非敏感参数；api_key、实际密钥和受限 base_url 由
    宿主密钥/环境适配提供，绝不能写入知识、提示词、记忆或队列正文（只存 *_ref）。
    """
    return {
        "schema_version": "1.0.0",
        "kind": "logic.ai_provider_config",
        "id": "openai-default-v1",
        "record_version": 1,
        "source": "超级智能.md#544-openai-兼容协议与-api-配置模板",
        "status": "pending_validation",
        "payload": {
            "protocol": "openai_compatible_chat",
            "endpoint_path": "/chat/completions",
            "base_url_ref": "host-secret-or-config-ref",
            "api_key_ref": "host-secret-ref",
            "auth_scheme": "bearer",
            "model": "configured-model-name",
            "temperature": 0,
            "timeout_ms": 60000,
            "max_output_tokens": 8192,
            "response_format": {"type": "json_schema", "strict": True, "schema_ref": "output_schema"},
            "max_request_bytes": 1048576,
            "retry_policy_ref": "ai-retry-v1",
        },
        "extensions": {
            "description": "大模型数据收集/蒸馏兜底配置：请求经宿主发出，响应转换为 external.receipt；不支持 json_schema 的提供方降级 json_object 并本地全量校验",
            "purpose": "knowledge.distill_collect",
        },
    }


def fill_logic() -> dict:
    path = DATA / "逻辑.json"
    records = [
        logic_record(
            "query.segment",
            "superintelligence.cli.dispatch",
            PKG / "cli.py",
            ["data.read", "index.query", "memory.append", "submission.log"],
            ["segmentation", "contracts", "util"],
            "查询场景：输入信封 → 规则绑定词典数据 → segmentation 分词 → 结果写入 记忆.json，输入事实写入 日志.json",
        ),
        logic_record(
            "code.segmentation",
            "main",
            PKG / "segmentation.py",
            ["data.read", "index.query"],
            ["contracts", "storage", "util"],
            "代码型逻辑：main(context)->result 约定；声明式解释器不使用 eval",
        ),
        logic_record(
            "prepare.collect",
            "main",
            ROOT / "config" / "fill_data.py",
            ["data.read", "data.append", "index.build"],
            [],
            "收集填充步骤：读 data/数据.json → 生成 dictionary.entry → 供 build_indexes.py 重建 .inc/.inode",
        ),
        ai_provider_config(),
        prompt_registry_record(),
        prompt_bodies_record(),
    ]
    before = path.read_text(encoding="utf-8") if path.exists() else ""
    after = "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in records)
    changed = before != after
    path.write_text(after, encoding="utf-8")
    return {
        "changed": changed,
        "records": len(records),
        "logic_ids": [r["payload"]["logic_id"] for r in records if r.get("kind") == "logic.record"],
        "kinds": [r["kind"] for r in records],
    }


def validate_provider_config(record: dict) -> None:
    """Targeted check for logic.ai_provider_config (no JSON Schema registered yet)."""
    payload = record["payload"]
    required = {
        "protocol", "endpoint_path", "base_url_ref", "api_key_ref", "auth_scheme",
        "model", "temperature", "timeout_ms", "max_output_tokens", "response_format",
        "max_request_bytes", "retry_policy_ref",
    }
    missing = required - set(payload)
    if missing:
        raise SystemExit(f"ai_provider_config missing payload keys: {sorted(missing)}")
    secrets = {"api_key", "base_url", "authorization"} & set(payload)
    if secrets:
        raise SystemExit(f"ai_provider_config must only store *_ref, found literals: {sorted(secrets)}")


def main() -> int:
    from superintelligence.validation import validate_named  # noqa: E402
    import os  # noqa: E402

    report = {"rules": fill_rules(), "logic": fill_logic()}
    for line in (DATA / "逻辑.json").read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record.get("kind") == "logic.record":
                check = validate_named(record, "logic-record")
                if not check.valid:
                    raise SystemExit(f"logic record invalid: {check.errors[:2]}")
            elif record.get("kind") == "logic.ai_provider_config":
                validate_provider_config(record)
            elif record.get("kind") == "logic.prompt_registry":
                prompts = record["payload"]["prompts"]
                if len(prompts) != 16 or len({item["id"] for item in prompts}) != 16:
                    raise SystemExit("prompt registry must contain 16 unique prompt IDs")
            elif record.get("kind") == "logic.prompt_bodies":
                bodies = record["payload"]["bodies"]
                if len(bodies) != 16 or any(not item["body"] for item in bodies):
                    raise SystemExit("prompt bodies must contain 16 nonempty bodies")
            else:
                raise SystemExit(f"unexpected kind in 逻辑.json: {record.get('kind')!r}")
    report["logic_schema_valid"] = True
    rules = json.loads((DATA / "规则.json").read_text(encoding="utf-8"))
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    from superintelligence.segmentation import segment  # noqa: E402

    result = segment({"text": "查询天气。苹果", "rules": rules})
    report["segment_smoke"] = result.get("status")
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
