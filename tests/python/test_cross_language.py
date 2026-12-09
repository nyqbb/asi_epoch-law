"""Language-neutral 10-10 core vectors for Python dispatch and the Zig CLI.

The test executes every vector through Python's real ``dispatch`` function and
through one local Zig process per request.  It compares only the JSON Pointers
declared by each vector inside a explicitly normalized observation.  No test
writes storage, reads the network or depends on a temporary directory.
"""
from __future__ import annotations

import copy
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
ZIG_ROOT = REPO_ROOT / "zig"
VECTOR_PATH = REPO_ROOT / "shared" / "vectors" / "core-v1.json"
DEFAULT_ZIG = REPO_ROOT / "tools" / "zig-x86_64-linux-0.17.1" / "zig"
ZIG_TIMEOUT_SECONDS = 120

sys.path.insert(0, str(PYTHON_ROOT))

from superintelligence.cli import dispatch  # noqa: E402
from superintelligence.contracts import StableError  # noqa: E402

MISSING = object()

SEGMENT_TOKEN_FIELDS = {
    "texts": "text",
    "origins": "origin",
    "unknown": "unknown",
    "symbols": "is_symbol",
    "cuts": "cut",
    "frequencies": "frequency",
    "dictionary_frequencies": "dictionary_frequency",
    "rank_frequencies": "rank_frequency",
    "frequency_sources": "frequency_source",
    "frequency_statuses": "frequency_status",
}


def pointer_tokens(pointer: str) -> list[str]:
    """Split and unescape an RFC 6901 JSON Pointer."""
    if not pointer.startswith("/"):
        raise ValueError(f"comparison pointer must start with '/': {pointer}")
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def pointer_get(value: Any, pointer: str) -> Any:
    """Resolve a pointer, returning ``MISSING`` instead of conflating null."""
    current = value
    for token in pointer_tokens(pointer):
        if isinstance(current, dict):
            if token not in current:
                return MISSING
            current = current[token]
        elif isinstance(current, list):
            if not token.isdigit() or int(token) >= len(current):
                return MISSING
            current = current[int(token)]
        else:
            return MISSING
    return current


def _put_present(target: dict[str, Any], key: str, source: dict[str, Any]) -> None:
    """Copy a result field only when the implementation actually emitted it."""
    if key in source:
        target[key] = source[key]


def _dimension_number(value: Any) -> Any:
    """Canonicalize Zig's decimal-string dimensions without touching freqs."""
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return value


def _normalize_error(kind: str, error: StableError | dict[str, Any]) -> dict[str, Any]:
    """Keep the stable error code; diagnostic prose/details are explicitly ignored."""
    code = error.code if isinstance(error, StableError) else error["code"]
    return {"kind": kind, "error": {"code": code}}


def normalize_observation(envelope: dict[str, Any], normalization: dict[str, Any] | str) -> dict[str, Any]:
    """Project one language envelope onto the vector's language-neutral schema."""
    kind = "error" if envelope["kind"] == "error" else "success"
    if kind == "error":
        return _normalize_error(kind, envelope["payload"]["error"])

    payload = envelope["payload"]
    config = {} if isinstance(normalization, str) else normalization
    name = normalization if isinstance(normalization, str) else normalization["name"]
    if name == "text_offsets_v1":
        result: dict[str, Any] = {}
        for key in ("text_length", "utf8_length", "span"):
            _put_present(result, key, payload)
        if "offsets" in payload:
            result["offsets"] = payload["offsets"]
        elif "utf8_offsets" in payload:
            result["offsets"] = payload["utf8_offsets"]
        return {"kind": kind, "result": result}

    if name == "frequency_add_v1":
        return {
            "kind": kind,
            "result": {
                "updated_frequency": payload.get("updated_frequency", MISSING),
                "warning_codes": sorted({warning["code"] for warning in payload.get("warnings", [])}),
            },
        }

    if name == "segment_tokens_v1":
        config = normalization if isinstance(normalization, dict) else {}
        selected = config.get("token_fields", ["texts", "spans", "utf8_spans", "origins", "unknown"])
        tokens: dict[str, Any] = {}
        for field in selected:
            if field == "spans":
                tokens[field] = [[token.get("start", MISSING), token.get("end", MISSING)] for token in payload["tokens"]]
            elif field == "utf8_spans":
                tokens[field] = [[token.get("utf8_start", MISSING), token.get("utf8_end", MISSING)] for token in payload["tokens"]]
            else:
                source_key = SEGMENT_TOKEN_FIELDS[field]
                tokens[field] = [token.get(source_key, MISSING) for token in payload["tokens"]]
        statistics = {}
        raw_statistics = payload.get("statistics")
        if isinstance(raw_statistics, dict):
            for key in ("token_count", "known_count", "unknown_count", "backtrack_count"):
                if key in raw_statistics:
                    statistics[key] = raw_statistics[key]
        new_words = []
        for candidate in payload.get("new_word_candidates", []):
            new_words.append({
                "text": candidate.get("text", MISSING),
                "count": candidate.get("count", MISSING),
                "status": candidate.get("status", MISSING),
                "automatically_activated": candidate.get("automatically_activated", MISSING),
            })
        new_words.sort(key=lambda item: str(item["text"]))
        result = {
            "text_length": payload.get("text_length", MISSING),
            "tokens": tokens,
            "new_words": new_words,
            "warning_codes": sorted({warning["code"] for warning in payload.get("warnings", [])}),
            "statistics": statistics,
        }
        return {"kind": kind, "result": result}

    if name == "six_validate_v1":
        result = {}
        for key in ("valid", "element_count", "fixed_elements", "units", "formula_status"):
            _put_present(result, key, payload)
        if config.get("include_chinese", True):
            _put_present(result, "fixed_elements_chinese", payload)
        return {"kind": kind, "result": result}

    if name == "spacetime_guard_v1":
        result = {}
        for key in ("allowed", "same_dimensions", "result_dimension", "result_dimensions", "mismatch_sides", "formula_status"):
            if key in payload:
                value = payload[key]
                if key == "result_dimensions" and isinstance(value, dict):
                    value = {side: _dimension_number(dimension) for side, dimension in value.items()}
                elif key == "formula_status" and value in {"guard_only", "not_applied_00_06_required"}:
                    value = "not_applied"
                result[key] = value
        checks = []
        for raw_check in payload.get("checks", []):
            check = {}
            for key in ("side", "source_dimension", "target_dimension", "compatible", "result_dimension"):
                if key in raw_check:
                    check[key] = _dimension_number(raw_check[key]) if key.endswith("dimension") else raw_check[key]
            checks.append(check)
        result["checks"] = checks
        return {"kind": kind, "result": result}

    raise ValueError(f"unknown normalization: {name}")


def json_compare(expected: Any, actual: Any, path: str = "") -> list[dict[str, Any]]:
    """Return bounded recursive differences, retaining the first field path."""
    if expected is MISSING and actual is MISSING:
        return []
    if expected is MISSING or actual is MISSING:
        return [{"path": path or "/", "expected": expected, "actual": actual, "kind": "missing"}]
    if isinstance(expected, bool) or isinstance(actual, bool):
        if type(expected) is not type(actual) or expected != actual:
            return [{"path": path, "expected": expected, "actual": actual, "kind": "value"}]
        return []
    if isinstance(expected, dict) and isinstance(actual, dict):
        differences = []
        for key in sorted(set(expected) | set(actual)):
            child = f"{path}/{key.replace('~', '~0').replace('/', '~1')}"
            if key not in expected:
                differences.append({"path": child, "expected": MISSING, "actual": actual[key], "kind": "unexpected"})
            elif key not in actual:
                differences.append({"path": child, "expected": expected[key], "actual": MISSING, "kind": "missing"})
            else:
                differences.extend(json_compare(expected[key], actual[key], child))
            if len(differences) >= 20:
                break
        return differences
    if isinstance(expected, list) and isinstance(actual, list):
        differences = []
        if len(expected) != len(actual):
            differences.append({"path": path, "expected_length": len(expected), "actual_length": len(actual), "kind": "length"})
        for index, (left, right) in enumerate(zip(expected, actual)):
            differences.extend(json_compare(left, right, f"{path}/{index}"))
            if len(differences) >= 20:
                break
        return differences
    if type(expected) is not type(actual) or expected != actual:
        return [{"path": path or "/", "expected": expected, "actual": actual, "kind": "value"}]
    return []


def _jsonable(value: Any) -> Any:
    """Render the missing sentinel without exposing a non-JSON object in reports."""
    if value is MISSING:
        return "<missing>"
    if isinstance(value, dict):
        return {key: _jsonable(child) for key, child in value.items()}
    if isinstance(value, list):
        return [_jsonable(child) for child in value]
    return value


def _zig_executable() -> Path:
    """Locate the host Zig compiler without depending on a Linux absolute path."""
    configured = os.environ.get("ZIG")
    if configured:
        executable = Path(configured)
        if not executable.is_file():
            raise RuntimeError(f"ZIG does not exist: {executable}")
        return executable
    if DEFAULT_ZIG.is_file() and os.name != "nt":
        return DEFAULT_ZIG
    located = shutil.which("zig")
    if not located:
        raise RuntimeError("Zig CLI is absent and no local zig executable was found")
    return Path(located)


def zig_output_path() -> Path:
    """Return the native CLI path produced by the current Zig target."""
    suffix = ".exe" if os.name == "nt" else ""
    return ZIG_ROOT / "zig-out" / "bin" / f"superintelligence-zig{suffix}"


def run_python_process(arguments: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    """Python-owned local process boundary for explicit build/test commands."""
    options = {"text": True, "encoding": "utf-8", "errors": "replace", "capture_output": True, "check": False}
    options.update(kwargs)
    return subprocess.run(arguments, **options)


def run_zig_compiler(*arguments: str, timeout: int = ZIG_TIMEOUT_SECONDS) -> subprocess.CompletedProcess[str]:
    """Run one explicit Zig compiler/build/test command from the Zig directory."""
    return run_python_process(
        [str(_zig_executable()), *arguments], cwd=ZIG_ROOT, timeout=timeout,
    )


@lru_cache(maxsize=1)
def find_zig_binary() -> Path:
    """Build once per Python test process and return the fresh native CLI."""
    configured = os.environ.get("SUPERINTELLIGENCE_ZIG_BIN")
    if configured:
        binary = Path(configured)
        if not binary.is_file():
            raise RuntimeError(f"SUPERINTELLIGENCE_ZIG_BIN does not exist: {binary}")
        return binary

    completed = run_zig_compiler("build")
    if completed.returncode != 0:
        raise RuntimeError(f"zig build failed:\n{completed.stdout}\n{completed.stderr}")
    binary = zig_output_path()
    if not binary.is_file():
        raise RuntimeError(f"zig build did not produce {binary}")
    return binary


def run_zig_json(request: dict[str, Any], *, timeout: int = 30, binary: Path | None = None) -> dict[str, Any]:
    """Execute one JSON request through the Python-owned Zig subprocess boundary."""
    executable = binary or find_zig_binary()
    completed = run_python_process(
        [str(executable)],
        input=json.dumps(request, ensure_ascii=False, separators=(",", ":")),
        cwd=REPO_ROOT,
        timeout=timeout,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"Zig exited {completed.returncode}: stdout={completed.stdout!r} stderr={completed.stderr!r}"
        )
    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Zig returned non-JSON: {completed.stdout!r}") from exc
    if not isinstance(response, dict) or "kind" not in response or "payload" not in response:
        raise RuntimeError(f"Zig returned an invalid envelope: {response!r}")
    return response


class CoreCrossLanguageVectors(unittest.TestCase):
    """Execute every 10-10 vector in both implementations and report all failures."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load and structurally validate the shared vector document."""
        cls.document = json.loads(VECTOR_PATH.read_text(encoding="utf-8"))
        cls.vectors = cls.document["vectors"]
        cls.zig_binary = find_zig_binary()

    def _run_python(self, vector: dict[str, Any]) -> dict[str, Any]:
        """Dispatch a deep copy so a command cannot mutate shared vector data."""
        request = vector["input"]
        try:
            result = dispatch(request["command"], copy.deepcopy(request["payload"]), vector["context"]["request_id"])
            return {"kind": "success", "payload": result}
        except StableError as exc:
            return {"kind": "error", "payload": {"error": exc.as_dict()}}

    def _run_zig(self, vector: dict[str, Any]) -> dict[str, Any]:
        """Invoke the local CLI once and parse exactly one response envelope."""
        request = vector["input"]
        wire_request = {
            "schema_version": "1.0.0",
            "id": vector["context"]["request_id"],
            "command": request["command"],
            "payload": request["payload"],
        }
        return run_zig_json(wire_request, timeout=20, binary=self.zig_binary)

    def test_vector_document_is_valid_and_unique(self) -> None:
        """Check the 10-10 minimum fields, pointer syntax and vector count."""
        self.assertGreaterEqual(len(self.vectors), 20)
        identifiers = [vector["id"] for vector in self.vectors]
        self.assertEqual(len(identifiers), len(set(identifiers)))
        supported = {"text.offsets", "frequency.add", "segment", "six.validate", "spacetime.guard"}
        for vector in self.vectors:
            for field in ("input", "context", "expect", "compare_paths"):
                self.assertIn(field, vector, vector.get("id"))
            self.assertIn("request_id", vector["context"])
            self.assertIn("effects", vector["context"])
            self.assertEqual([], vector["context"]["effects"])
            self.assertIn(vector["input"]["command"], supported)
            self.assertIsInstance(vector["input"]["payload"], dict)
            self.assertTrue(vector["compare_paths"])
            self.assertEqual("exact", vector.get("tolerance"))
            serialized_input = json.dumps(vector["input"], ensure_ascii=False)
            self.assertNotIn("/tmp/", serialized_input)
            self.assertNotIn("tempfile", serialized_input)
            for storage_key in ("state_root", "storage_root", "root", "dictionary_refs"):
                self.assertNotIn(storage_key, vector["input"]["payload"])
            for pointer in vector["compare_paths"]:
                expected = pointer_get(vector["expect"], pointer)
                self.assertIsNot(expected, MISSING, f"{vector['id']}: expected lacks {pointer}")

    def test_core_vectors_python_zig_and_expectations(self) -> None:
        """Compare every declared pointer and print aggregate pass/fail counts."""
        python_passed = 0
        zig_passed = 0
        cross_passed = 0
        failures: list[dict[str, Any]] = []

        for vector in self.vectors:
            normalization = vector["normalize"]
            try:
                python = normalize_observation(self._run_python(vector), normalization)
                zig = normalize_observation(self._run_zig(vector), normalization)
            except Exception as exc:  # Keep later vectors running and report infrastructure failures.
                failures.append({"id": vector["id"], "implementation": "harness", "differences": [str(exc)]})
                continue

            pointers = vector["compare_paths"]
            python_differences = []
            zig_differences = []
            cross_differences = []
            for pointer in pointers:
                expected = pointer_get(vector["expect"], pointer)
                python_value = pointer_get(python, pointer)
                zig_value = pointer_get(zig, pointer)
                python_differences.extend(
                    {"pointer": pointer, **difference} for difference in json_compare(expected, python_value, pointer)
                )
                zig_differences.extend(
                    {"pointer": pointer, **difference} for difference in json_compare(expected, zig_value, pointer)
                )
                cross_differences.extend(
                    {"pointer": pointer, **difference} for difference in json_compare(python_value, zig_value, pointer)
                )

            if not python_differences:
                python_passed += 1
            else:
                failures.append({"id": vector["id"], "implementation": "python-expect", "differences": python_differences})
            if not zig_differences:
                zig_passed += 1
            else:
                failures.append({"id": vector["id"], "implementation": "zig-expect", "differences": zig_differences})
            if not cross_differences:
                cross_passed += 1
            else:
                failures.append({"id": vector["id"], "implementation": "cross-language", "differences": cross_differences})

        total = len(self.vectors)
        failed_ids = sorted({failure["id"] for failure in failures})
        print(
            "\n10-10 core vector summary: "
            f"total={total}, python_expect_pass={python_passed}, zig_expect_pass={zig_passed}, "
            f"cross_language_pass={cross_passed}, failed_vectors={len(failed_ids)}"
        )
        if failures:
            print("Failed vector IDs: " + ", ".join(failed_ids))
            for failure in failures[:24]:
                print(f"\n[{failure['id']}] {failure['implementation']}")
                for difference in failure["differences"][:4]:
                    if isinstance(difference, str):
                        print("  " + difference)
                        continue
                    path = difference.get("path", difference.get("pointer", "/"))
                    if difference.get("kind") == "length":
                        print(
                            f"  first-diff {path}: expected length {difference.get('expected_length')}, "
                            f"actual length {difference.get('actual_length')}"
                        )
                    else:
                        print(
                            f"  first-diff {path}: expected={json.dumps(_jsonable(difference.get('expected')), ensure_ascii=False)}, "
                            f"actual={json.dumps(_jsonable(difference.get('actual')), ensure_ascii=False)}"
                        )

        self.assertEqual(
            0,
            len(failures),
            f"{len(failed_ids)} core vector(s) failed; see report above. IDs: {', '.join(failed_ids)}",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
