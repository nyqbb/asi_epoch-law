#!/usr/bin/env python3
"""Fill the raw word list back into data/数据.json itself.

Unified layout (data/ = 5 groups × .json main + .inc buffer + .inode index):
  数据.json   line 1 = {"__模板__": <dictionary.entry template>}
              lines  = {"<word>": <filled dictionary.entry record>}
              then   {"__时空__": [...]}
  规则.json   all rules (7 layers + symbols + hierarchies + directions + policies)
  逻辑.json   logic records (filled by fill_rules_logic.py)
  记忆.json   runtime results (appended by the CLI at runtime)
  日志.json   input submission facts (appended by the CLI at runtime)

Pipeline: fill_data.py → fill_rules_logic.py → build_indexes.py

The raw word keys are preserved exactly, in the original order.  Fields
without evidence are marked as missing instead of being invented.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "数据.json"
RULES = ROOT / "data" / "规则.json"
LOG = ROOT / "data" / "日志.jsonl"

CJK_RE = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
LATIN_RE = re.compile(r"[A-Za-z]")
NUMBER_CHARS = set("0123456789.+-年月日秒米个次%％")
SYMBOLS = set(
    "。，、；：？！.,;:!?/＼\\｜|（）【】〔〕［］｛｝《》〈〉()[]{}<>“”‘’「」『』\"'«»‹›…—–～~·・•※§¶†‡"
)
SENTENCE_MARKS = set("。！？；…")

# 木→林→森 hierarchy chain knowledge (超级智能.md 30-12).
HIERARCHY = [
    {"hierarchy_id": "hier-木", "key": "木", "rank": 1, "small": [], "same": ["木"], "large": ["林", "森"], "parents": [], "status": "ok"},
    {"hierarchy_id": "hier-林", "key": "林", "rank": 2, "small": ["木"], "same": ["林"], "large": ["森"], "parents": ["木"], "status": "ok"},
    {"hierarchy_id": "hier-森", "key": "森", "rank": 3, "small": ["木", "林"], "same": ["森"], "large": [], "parents": ["林"], "status": "ok"},
]

# 1D～3D unified six-element spacetime units (超级智能.md 40-02).
SPACETIME = [
    {"id": "unit-st-1d-001", "time_base": None, "time_coefficient": None, "time_range": None, "space_base": None, "space_coefficient": None, "space_range": None, "dimension": 1, "shape": [0], "coordinates": [], "layers": [], "attributes": {"time_dimension": 1, "space_dimension": 0}, "source": "text", "status": "missing"},
    {"id": "unit-st-2d-001", "time_base": None, "time_coefficient": None, "time_range": None, "space_base": None, "space_coefficient": None, "space_range": None, "dimension": 2, "shape": [0, 0], "coordinates": [], "layers": [], "attributes": {"time_dimension": 0, "space_dimension": 2}, "source": "image", "status": "missing"},
    {"id": "unit-st-3d-001", "time_base": None, "time_coefficient": None, "time_range": None, "space_base": None, "space_coefficient": None, "space_range": None, "dimension": 3, "shape": [0, 0, 0], "coordinates": [], "layers": [], "attributes": {"time_dimension": 1, "space_dimension": 2}, "source": "video", "status": "missing"},
]


HIERARCHY_BY_WORD = {entry["hierarchy_id"].replace("hier-", ""): entry for entry in HIERARCHY}


def classify(text: str) -> tuple[str, str]:
    has_cjk = bool(CJK_RE.search(text))
    has_latin = bool(LATIN_RE.search(text))
    if has_cjk and has_latin:
        language = "mixed"
    elif has_cjk:
        language = "zh-CN"
    elif has_latin:
        language = "en"
    else:
        language = "unknown"

    if text and all(char in SYMBOLS for char in text):
        word_type = "symbol"
    elif text and any(char.isdigit() for char in text) and all(char in NUMBER_CHARS for char in text):
        word_type = "number"
    elif any(char.isspace() for char in text) or any(char in SENTENCE_MARKS for char in text) or len(text) > 32:
        word_type = "unknown"
    elif text:
        word_type = "common"
    else:
        word_type = "unknown"
    return language, word_type


def build_record(text: str, line_number: int) -> dict:
    language, word_type = classify(text)
    record = {
        "schema_version": "1.0.0",
        "kind": "dictionary.entry",
        "status": "pending_validation",
        "payload": {
            "key": text,
            "display_text": text,
            "frequency": 0,
            "pos": None,
            "hierarchy_ref": None,
            "flags": {
                "known": False,
                "enabled": False,
                "new_word": False,
            },
            "source": "data/数据.json",
            "record_version": 1,
        },
        "extensions": {
            "content_hash": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "language": language,
            "word_type": word_type,
            "length": len(text),
            "utf8_length": len(text.encode("utf-8")),
            "frequency_source": "missing",
            "frequency_missing": True,
            "pos_status": "missing",
            "validation_status": "pending_validation",
            "provenance": {"source": "data/数据.json", "line": line_number},
        },
    }
    info = HIERARCHY_BY_WORD.get(text)
    if info:
        hierarchy = dict(info)
        record["payload"]["hierarchy_ref"] = hierarchy.pop("hierarchy_id")
        record["extensions"]["hierarchy"] = hierarchy
    return record


TEMPLATE = {
    "schema_version": "1.0.0",
    "kind": "dictionary.entry",
    "status": "<pending_validation|valid|active|quarantined|rejected>",
    "payload": {
        "key": "<key>",
        "display_text": "<key>",
        "frequency": 0,
        "pos": None,
        "hierarchy_ref": None,
        "flags": {
            "known": False,
            "enabled": False,
            "new_word": False,
        },
        "source": "data/数据.json",
        "record_version": 1,
    },
    "extensions": {
        "content_hash": "<64-hex>",
        "language": "<zh-CN|en|mixed|unknown>",
        "word_type": "<common|symbol|number|unknown>",
        "length": "<code_points>",
        "utf8_length": "<bytes>",
        "frequency_source": "missing",
        "frequency_missing": True,
        "pos_status": "missing",
        "validation_status": "pending_validation",
        "provenance": {"source": "data/数据.json", "line": "<line>"},
    },
}


def main() -> int:
    if not DATA.is_file():
        print(f"missing raw data: {DATA}", file=sys.stderr)
        return 2

    source_lines = 0
    parsed = 0
    template_lines = 0
    invalid = 0
    malformed = 0
    duplicates = 0
    empty_keys = 0
    records = 0
    errors: list[dict] = []

    tmp = DATA.with_suffix(".json.tmp")
    with DATA.open("r", encoding="utf-8") as source, tmp.open("w", encoding="utf-8", newline="\n") as target:
        for line_number, raw_line in enumerate(source, 1):
            source_lines += 1
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as error:
                invalid += 1
                if len(errors) < 1000:
                    errors.append({"line": line_number, "error": str(error)})
                continue
            parsed += 1
            if not isinstance(obj, dict) or len(obj) != 1:
                malformed += 1
                continue
            text = next(iter(obj))
            if text == "__模板__":
                template_lines += 1
                target.write(json.dumps({"__模板__": TEMPLATE}, ensure_ascii=False, separators=(",", ":")) + "\n")
                continue
            if text.startswith("__"):
                continue
            if not isinstance(text, str) or not text:
                empty_keys += 1
                continue

            target.write(
                json.dumps({text: build_record(text, line_number)}, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            records += 1

            if source_lines % 500000 == 0:
                print(f"processed={source_lines} records={records}", flush=True)

        target.write(json.dumps({"__时空__": SPACETIME}, ensure_ascii=False, separators=(",", ":")) + "\n")

    if errors:
        with LOG.open("a", encoding="utf-8", newline="\n") as log:
            for event in errors:
                log.write(
                    json.dumps(
                        {
                            "schema_version": "1.0.0",
                            "event_id": "event-fill-" + hashlib.sha256(json.dumps(event).encode()).hexdigest()[:12],
                            "event_type": "data.fill_error",
                            "payload": event,
                            "extensions": {},
                        },
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n"
                )

    tmp.replace(DATA)

    print(
        json.dumps(
            {
                "raw_lines": source_lines,
                "template_lines": template_lines,
                "records": records,
                "invalid": invalid,
                "malformed": malformed,
                "empty_keys": empty_keys,
                "meta_lines": 2,
                "bytes": DATA.stat().st_size,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
