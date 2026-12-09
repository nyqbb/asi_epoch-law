"""Immutable, hash-pinned Python logic registration and audited invocation.

The registry never discovers code from model output, notes or arbitrary JSON
fields.  Registration reads exactly one caller-supplied source *path*, verifies
its bytes, performs non-executing AST checks and snapshots those bytes under a
versioned registry root.  Registration and metadata reads do not import code.

Execution is opt-in through :meth:`LogicRegistry.load` / :meth:`invoke`.  A
module is imported only after its version identity and SHA-256 are verified,
and its recorded source path must lie below an explicitly configured trusted
root.  This module is not a sandbox: the host remains responsible for CPU,
memory, filesystem, network and dependency isolation and for enforcing the
declared permissions.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import hashlib
import re
import sys
from pathlib import Path
from typing import Any, Callable, Iterator

from .contracts import StableError, canonical_json, content_hash, parse_json
from . import paths
from .file_lock import exclusive_file_lock
from .util import clone, reject_secret_fields, require_object, require_string

ROOT = paths.home()
LOGIC_ROOT = paths.shared_root() / "logic"
POLICY_PATH = LOGIC_ROOT / "policy.json"
HASH_ALGORITHM = "sha256"
MAX_SOURCE_BYTES = 1_048_576
MAX_CALL_AUDIT_BYTES = 16_777_216
SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
ENTRYPOINT_PART = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
LOGIC_REF_FIELDS = frozenset({
    "registry_root", "name", "version", "entrypoint", "expected_sha256",
})

# Reuse only the established, catalogued stable error vocabulary.  Detailed
# machine-readable reasons distinguish registry-specific failure stages.
FORBIDDEN_PERMISSION_PARTS = (
    "network", "internet", "socket", "http", "https", "dns", "ftp", "ssh",
    "secret", "credential", "api_key", "apikey", "token", "password",
    "private_key", "environment", "env", "shell", "subprocess", "admin",
    "root", "privilege",
)
FORBIDDEN_DEPENDENCY_PARTS = (
    "requests", "urllib3", "httpx", "aiohttp", "socket", "dnspython",
    "paramiko", "ftplib", "smtplib", "telnetlib", "websocket", "keyring",
    "dotenv", "secret",
)
DANGEROUS_PERMISSIONS = {"*", "all", "full", "unrestricted"}
FORBIDDEN_IMPORT_ROOTS = {
    "ctypes", "dotenv", "ftplib", "http", "httpx", "importlib", "keyring",
    "os", "paramiko", "requests", "smtplib", "socket", "subprocess", "sys",
    "telnetlib", "urllib", "websockets",
}
DYNAMIC_CALLS = {"__import__", "eval", "exec", "compile"}


def _error(code: str, reason: str, message: str, path: str = "", **details: Any) -> StableError:
    """Create a stable error without source code or credential values."""
    return StableError(code, message, path, details={"reason": reason, **details})


def _sha256(raw: bytes) -> str:
    """Hash exact source bytes."""
    return hashlib.sha256(raw).hexdigest()


def _safe_component(value: Any, field: str) -> str:
    """Validate a logic ID or version used as one physical path component."""
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str) or not value:
        raise _error("TARGET_PATH_INVALID", "invalid_identity", f"{field} must be a nonempty string", f"/{field}")
    text = value
    if text in {".", ".."} or not SAFE_IDENTIFIER.fullmatch(text):
        raise _error("PATH_POLICY_INVALID", "unsafe_path_component", f"{field} contains unsupported characters", f"/{field}")
    return text


def _string_array(value: Any, field: str) -> list[str]:
    """Validate a string array and return a sorted, duplicate-free copy."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) and item for item in value):
        raise _error("FIELD_TYPE_INVALID", "string_array_required", f"{field} must be an array of nonempty strings", f"/{field}")
    if any(len(item) > 128 for item in value):
        raise _error("POLICY_INVALID", "declaration_too_long", f"{field} entries are too long", f"/{field}")
    return sorted(set(value))


def _permission_name(value: str) -> str:
    """Normalize a permission for policy matching."""
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _validate_permissions(permissions: list[str]) -> list[str]:
    """Reject network, credential, shell and blanket privileged declarations."""
    for permission in permissions:
        normalized = _permission_name(permission)
        if normalized in DANGEROUS_PERMISSIONS or any(part in normalized for part in FORBIDDEN_PERMISSION_PARTS):
            code = "SECRET_FIELD_FORBIDDEN" if any(part in normalized for part in ("secret", "credential", "api_key", "apikey", "token")) else "POLICY_INVALID"
            raise _error(code, "permission_forbidden", "network, secrets, shell and blanket privileges cannot be granted by this registry", "/permissions", permission=permission)
    return permissions


def _dependency_name(value: str) -> str:
    """Extract the import/package name from a simple dependency declaration."""
    return re.split(r"[<>=!~;\[\s]", value, maxsplit=1)[0]


def _validate_dependencies(dependencies: list[str]) -> list[str]:
    """Reject network/secret packages and malformed dependency names."""
    names = []
    for dependency in dependencies:
        name = _dependency_name(dependency)
        if not name or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            raise _error("POLICY_INVALID", "dependency_invalid", "dependency declaration has an unsupported name", "/dependencies", dependency=dependency)
        root = name.split(".", 1)[0].lower()
        if root in FORBIDDEN_IMPORT_ROOTS or any(part in name.lower() for part in FORBIDDEN_DEPENDENCY_PARTS):
            raise _error("POLICY_INVALID", "dependency_forbidden", "network and secret-access dependencies are forbidden", "/dependencies", dependency=dependency)
        names.append(name)
    return dependencies


def _import_roots(tree: ast.AST) -> set[str]:
    """Collect statically visible absolute imports without executing code."""
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise _error("SOURCE_INVALID", "relative_import_forbidden", "logic source must use absolute declared imports", "/source")
            if node.module:
                modules.add(node.module)
        elif isinstance(node, ast.Call):
            function = node.func
            if isinstance(function, ast.Name) and function.id in DYNAMIC_CALLS:
                raise _error("POLICY_INVALID", "dynamic_execution_forbidden", "eval, exec, compile and dynamic imports are not allowed", "/source")
            if isinstance(function, ast.Attribute) and function.attr == "import_module":
                raise _error("POLICY_INVALID", "dynamic_execution_forbidden", "dynamic imports are not allowed", "/source")
    return modules


def _check_source(raw: bytes, dependencies: list[str]) -> ast.Module:
    """Parse and statically check source while it is still inert bytes."""
    if len(raw) > MAX_SOURCE_BYTES:
        raise _error("LIMIT_EXCEEDED", "source_too_large", "logic source exceeds the configured limit", "/source_sha256", max_bytes=MAX_SOURCE_BYTES)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise _error("SOURCE_INVALID", "source_utf8_required", "logic source must be UTF-8", "/source_path") from None
    try:
        tree = ast.parse(text, filename="<registered-logic>")
    except SyntaxError:
        raise _error("SOURCE_INVALID", "source_syntax_invalid", "logic source is not valid Python", "/source_path") from None
    declared = {_dependency_name(item) for item in dependencies}
    for module in sorted(_import_roots(tree)):
        root = module.split(".", 1)[0]
        if root == "__future__":
            continue
        if root.lower() in FORBIDDEN_IMPORT_ROOTS:
            raise _error("POLICY_INVALID", "import_forbidden", "network, environment, process and dynamic-loading imports are forbidden", "/source", module=root)
        allowed = any(module == name or module.startswith(name + ".") or root == name or root == name.split(".", 1)[0] for name in declared)
        if not allowed:
            raise _error("POLICY_INVALID", "dependency_undeclared", "source import was not declared in dependencies", "/dependencies", module=module)
    return tree


def _validate_runtime(runtime: Any) -> str:
    """Accept the current Python runtime family and reject other runtimes."""
    if not isinstance(runtime, str) or not re.fullmatch(r"python(?:3(?:\.\d+)?)?", runtime):
        raise _error("OPERATION_UNKNOWN", "runtime_unsupported", "only the Python runtime is accepted by this registry", "/runtime", runtime=str(runtime))
    return runtime


def _validate_entrypoint_at(entrypoint: Any, path: str = "/entrypoint") -> str:
    """Require a dotted attribute path at an explicit JSON Pointer."""
    text = require_string(entrypoint, path, allow_empty=False)
    if any(not ENTRYPOINT_PART.fullmatch(part) for part in text.split(".")):
        raise _error("FIELD_TYPE_INVALID", "entrypoint_invalid", "entrypoint must be a dotted Python attribute name", path)
    return text


def _validate_entrypoint(entrypoint: Any) -> str:
    """Require a dotted attribute path within the loaded module."""
    return _validate_entrypoint_at(entrypoint)


def _inside(path: Path, root: Path) -> bool:
    """Return whether a resolved path is below a resolved root."""
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolved(path: Path) -> Path:
    """Resolve symlinks and ``..`` without environment or HOME lookup."""
    return path.resolve(strict=False)


def _trusted_root_values(value: Any) -> list[Path]:
    """Validate and resolve caller-supplied trusted execution roots."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or not all(isinstance(item, (str, Path)) and str(item) for item in value):
        raise _error("PATH_POLICY_INVALID", "trusted_roots_invalid", "trusted_roots must be an array of filesystem paths", "/trusted_roots")
    return [_resolved(Path(item)) for item in value]


class LogicRegistry:
    """A file-backed registry of immutable logic versions and call audits.

    Args:
        root: Caller-owned registry directory.  It contains version snapshots,
            manifests, an active-version pointer and JSONL audit records.
        trusted_roots: Directories from which code may be loaded.  Empty means
            no execution is trusted.  Registration remains metadata-only and
            never implies trust.
        policy_path: Optional explicit policy JSON path; defaults to the
            repository-shared policy.  Policy declarations cannot loosen the
            built-in network/secret prohibitions.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        *,
        trusted_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
        source_roots: list[str | Path] | tuple[str | Path, ...] | None = None,
        source_root: str | Path | None = None,
        policy_path: str | Path | None = None,
    ) -> None:
        """Initialize paths and load the non-secret execution policy."""
        self.root = _resolved(Path(root)) if root is not None else _resolved(LOGIC_ROOT / "store")
        self.versions_root = self.root / "versions"
        self.audit_path = self.root / "calls.jsonl"
        self.events_path = self.root / "events.jsonl"
        self.active_path = self.root / "active.json"
        selected_policy = Path(policy_path) if policy_path is not None else POLICY_PATH
        self.policy = self._load_policy(selected_policy)
        configured = trusted_roots if trusted_roots is not None else self.policy.get("trusted_roots", [])
        self.trusted_roots = _trusted_root_values(configured)
        allowed_sources = source_roots
        if source_root is not None:
            if allowed_sources is not None:
                raise _error("PATH_POLICY_INVALID", "source_roots_conflict", "provide source_root or source_roots, not both", "/source_root")
            allowed_sources = [source_root]
        # An empty source allowlist means registration may read any explicitly
        # named regular file.  It never grants execution trust.  When supplied,
        # source_roots is a strict read boundary (including symlink targets).
        self.source_roots = _trusted_root_values(allowed_sources)
        self._modules: dict[tuple[str, str, str], Any] = {}

    @staticmethod
    def _load_policy(path: Path) -> dict[str, Any]:
        """Read policy JSON without environment or credential access."""
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            return {}
        except OSError:
            raise _error("REQUEST_READ_FAILED", "policy_read_failed", "logic policy could not be read", "/policy_path") from None
        try:
            value = parse_json(raw.decode("utf-8"))
        except (UnicodeDecodeError, StableError):
            raise _error("JSON_INVALID", "policy_invalid", "logic policy must be strict UTF-8 JSON", "/policy_path") from None
        if not isinstance(value, dict):
            raise _error("JSON_INVALID", "policy_invalid", "logic policy must be an object", "/policy_path")
        return value

    @contextmanager
    def _lock(self) -> Iterator[Any]:
        """Hold the registry lock and always release and close its handle."""
        with exclusive_file_lock(self.root / ".write.lock") as handle:
            yield handle

    def _paths(self, logic_id: str, version: str) -> tuple[Path, Path, Path]:
        """Return source, manifest and logic-directory paths safely."""
        logic_dir = _resolved(self.versions_root / logic_id)
        if not _inside(logic_dir, _resolved(self.versions_root)):
            raise _error("PATH_POLICY_INVALID", "path_escape", "logic version path escapes the registry versions directory", "/logic_id")
        source = _resolved(logic_dir / f"{version}.py")
        manifest = _resolved(logic_dir / f"{version}.json")
        if not _inside(source, logic_dir) or not _inside(manifest, logic_dir):
            raise _error("PATH_POLICY_INVALID", "path_escape", "logic version path escapes its logic directory", "/version")
        return logic_dir, source, manifest

    @staticmethod
    def _record_hash(record: dict[str, Any]) -> str:
        """Authenticate accidental manifest edits with a canonical digest."""
        core = {key: value for key, value in record.items() if key != "record_hash"}
        return content_hash(core)

    def _read_manifest(self, logic_id: str, version: str) -> dict[str, Any]:
        """Read and verify one version identity and its manifest digest."""
        logic_id = _safe_component(logic_id, "logic_id")
        version = _safe_component(version, "version")
        _, _, path = self._paths(logic_id, version)
        try:
            raw = path.read_bytes()
        except FileNotFoundError:
            raise _error("RECORD_NOT_FOUND", "logic_version_not_found", "logic_id + version is not registered", "/version", logic_id=logic_id, version=version) from None
        except OSError:
            raise _error("REQUEST_READ_FAILED", "manifest_read_failed", "logic manifest could not be read", "/version") from None
        try:
            record = parse_json(raw.decode("utf-8"))
        except (UnicodeDecodeError, StableError):
            raise _error("JSON_INVALID", "manifest_invalid", "logic manifest is not valid strict JSON", "/version") from None
        if not isinstance(record, dict):
            raise _error("JSON_INVALID", "manifest_invalid", "logic manifest must be an object", "/version")
        if record.get("logic_id") != logic_id or record.get("version") != version:
            raise _error("RECORD_HASH_MISMATCH", "manifest_identity_mismatch", "manifest identity does not match its requested path", "/version")
        if record.get("record_hash") != self._record_hash(record):
            raise _error("RECORD_HASH_MISMATCH", "manifest_hash_mismatch", "logic manifest was modified after registration", "/version")
        if record.get("hash_algorithm") != HASH_ALGORITHM or not isinstance(record.get("source_sha256"), str):
            raise _error("RECORD_HASH_MISMATCH", "source_hash_invalid", "logic source hash metadata is invalid", "/source_sha256")
        return record

    def verify(self, logic_id: str, version: str) -> dict[str, Any]:
        """Verify a manifest and the exact bytes of its immutable source."""
        record = self._read_manifest(logic_id, version)
        source_path = self._paths(logic_id, version)[1]
        try:
            raw = source_path.read_bytes()
        except FileNotFoundError:
            raise _error("FILE_NOT_FOUND", "source_snapshot_missing", "registered source snapshot is missing", "/version") from None
        except OSError:
            raise _error("REQUEST_READ_FAILED", "source_read_failed", "registered source snapshot could not be read", "/version") from None
        actual = _sha256(raw)
        if actual != record["source_sha256"]:
            raise _error("RECORD_HASH_MISMATCH", "source_hash_mismatch", "registered source bytes do not match their SHA-256", "/source_sha256", expected=record["source_sha256"], actual=actual)
        return {**record, "verified": True, "source_bytes": len(raw)}

    @staticmethod
    def _request(record: dict[str, Any], kwargs: dict[str, Any]) -> dict[str, Any]:
        """Merge an optional positional request object with keyword fields."""
        if record is None:
            return dict(kwargs)
        if not isinstance(record, dict):
            raise _error("OBJECT_INVALID", "registration_request_invalid", "registration request must be an object", "/payload")
        return {**record, **kwargs}

    def register(self, logic_id: str | dict[str, Any] | None = None, version: str | None = None, source_path: str | Path | None = None, **kwargs: Any) -> dict[str, Any]:
        """Register one explicit source file as an immutable logic version.

        Accepted aliases include ``declared_permissions`` and
        ``allowed_dependencies``.  ``source_sha256``/``expected_sha256`` pin
        the expected bytes.  Repeating the exact same registration is
        idempotent; changing any definition for an existing ID+version is
        rejected rather than overwriting it.
        """
        if isinstance(logic_id, dict):
            request = self._request(logic_id, {**kwargs})
        else:
            request = {**kwargs}
            if logic_id is not None:
                request["logic_id"] = logic_id
        if version is not None:
            request["version"] = version
        if source_path is not None:
            request["source_path"] = source_path
        if "source" in request or "source_code" in request or "code" in request:
            raise _error("SOURCE_INVALID", "inline_source_forbidden", "logic source must be read from an explicit source_path, never from data fields", "/source_path")
        logic_id = _safe_component(request.get("logic_id"), "logic_id")
        requested_version = request.get("version", request.get("logic_version", "1.0.0"))
        version = _safe_component(requested_version, "version")
        if request.get("source_path") is None:
            raise _error("FIELD_REQUIRED", "source_path_required", "an explicit source_path is required", "/source_path")
        raw_source_path = request["source_path"]
        if not isinstance(raw_source_path, (str, Path)) or not str(raw_source_path):
            raise _error("FIELD_TYPE_INVALID", "source_path_invalid", "source_path must be a filesystem path string", "/source_path")
        try:
            source_path = _resolved(Path(raw_source_path))
        except (OSError, RuntimeError, ValueError):
            raise _error("PATH_POLICY_INVALID", "source_path_invalid", "source_path cannot be resolved safely", "/source_path") from None
        if self.source_roots and not any(_inside(source_path, root) for root in self.source_roots):
            raise _error("PATH_POLICY_INVALID", "source_path_outside_root", "source_path escapes the configured source roots", "/source_path")
        if not source_path.is_file():
            raise _error("FILE_NOT_FOUND", "source_path_not_file", "source_path must identify a regular file", "/source_path")
        expected = request.get("source_sha256", request.get("expected_sha256", request.get("expected_hash", request.get("source_hash", request.get("code_sha256", request.get("sha256"))))))
        if expected is not None and (not isinstance(expected, str) or not SHA256.fullmatch(expected)):
            raise _error("RECORD_HASH_MISMATCH", "source_hash_invalid", "expected source hash must be a SHA-256 hex digest", "/source_sha256")
        try:
            raw = source_path.read_bytes()
        except OSError:
            raise _error("REQUEST_READ_FAILED", "source_read_failed", "caller-supplied source file could not be read", "/source_path") from None
        actual_hash = _sha256(raw)
        if expected is not None and actual_hash != expected.lower():
            raise _error("RECORD_HASH_MISMATCH", "source_hash_mismatch", "source bytes do not match the supplied SHA-256", "/source_sha256", expected=expected.lower(), actual=actual_hash)
        runtime = _validate_runtime(request.get("runtime", "python"))
        entrypoint = _validate_entrypoint(request.get("entrypoint", "main"))
        algorithm = request.get("source_hash_algorithm", HASH_ALGORITHM)
        if algorithm != HASH_ALGORITHM:
            raise _error("RECORD_HASH_MISMATCH", "hash_algorithm_unsupported", "only sha256 source hashes are accepted", "/source_hash_algorithm")
        permissions = _validate_permissions(_string_array(request.get("permissions", request.get("declared_permissions", request.get("allowed_permissions", []))), "permissions"))
        dependencies = _validate_dependencies(_string_array(request.get("dependencies", request.get("allowed_dependencies", [])), "dependencies"))
        _check_source(raw, dependencies)
        logic_dir, snapshot, manifest_path = self._paths(logic_id, version)
        definition = {
            "schema_version": "1.0.0",
            "logic_id": logic_id,
            "version": version,
            "runtime": runtime,
            "entrypoint": entrypoint,
            "permissions": permissions,
            "dependencies": dependencies,
            "source_sha256": actual_hash,
            "hash_algorithm": HASH_ALGORITHM,
            "source_bytes": len(raw),
            "source_path": str(source_path),
            "snapshot_path": snapshot.name,
            "trust_required": True,
        }
        definition["record_hash"] = self._record_hash(definition)
        encoded_manifest = (canonical_json(definition) + "\n").encode("utf-8")
        with self._lock() as lock_handle:
            if manifest_path.exists():
                existing = self._read_manifest(logic_id, version)
                comparable = {key: value for key, value in definition.items() if key not in {"source_path", "record_hash"}}
                existing_comparable = {key: value for key, value in existing.items() if key not in {"source_path", "record_hash"}}
                if comparable != existing_comparable:
                    raise _error("IDEMPOTENCY_CONFLICT", "version_immutable", "logic_id + version already exists with different source or metadata", "/version", logic_id=logic_id, version=version)
                self.verify(logic_id, version)
                self._append_jsonl(self.events_path, {
                    "event_type": "registered_duplicate",
                    "logic_id": logic_id,
                    "version": version,
                    "source_sha256": actual_hash,
                    "entrypoint": entrypoint,
                    "duplicate": True,
                }, lock_handle=lock_handle)
                return {"logic": existing, "duplicate": True, "registered": False, "execution_loaded": False}
            logic_dir.mkdir(parents=True, exist_ok=True)
            if snapshot.exists():
                if _sha256(snapshot.read_bytes()) != actual_hash:
                    raise _error("IDEMPOTENCY_CONFLICT", "snapshot_conflict", "an unregistered snapshot for this version contains different bytes", "/version")
            else:
                try:
                    with snapshot.open("xb") as handle:
                        handle.write(raw)
                        handle.flush()
                except FileExistsError:
                    raise _error("IDEMPOTENCY_CONFLICT", "snapshot_exists", "version snapshot already exists", "/version") from None
            try:
                with manifest_path.open("xb") as handle:
                    handle.write(encoded_manifest)
                    handle.flush()
            except FileExistsError:
                raise _error("IDEMPOTENCY_CONFLICT", "version_immutable", "manifest appeared concurrently; retry idempotent registration", "/version") from None
            first_version = not any(path.is_file() for path in logic_dir.glob("*.json") if path != manifest_path)
            if first_version:
                self._set_active_locked(logic_id, version, None, event_type="active_initialized", lock_handle=lock_handle)
            self._append_jsonl(self.events_path, {
                "event_type": "registered",
                "logic_id": logic_id,
                "version": version,
                "source_sha256": actual_hash,
                "entrypoint": entrypoint,
                "duplicate": False,
            }, lock_handle=lock_handle)
        return {"logic": definition, "duplicate": False, "registered": True, "execution_loaded": False}

    register_logic = register

    def list_versions(self, logic_id: str) -> list[dict[str, Any]]:
        """List verified metadata for every registered version of one logic."""
        logic_id = _safe_component(logic_id, "logic_id")
        logic_dir = _resolved(self.versions_root / logic_id)
        if not logic_dir.is_dir():
            return []
        versions = []
        for path in sorted(logic_dir.glob("*.json"), key=lambda item: item.name):
            version = path.stem
            try:
                versions.append(self.verify(logic_id, version))
            except StableError:
                raise
        return versions

    def get(self, logic_id: str, version: str) -> dict[str, Any]:
        """Return one verified version manifest without loading its code."""
        return self.verify(logic_id, version)

    def verify_binding(self, binding: Any, *, path: str = "/logic_ref") -> dict[str, Any]:
        """Validate an explicit five-field task binding without loading code.

        Unlike :meth:`invoke`, a binding never omits the version or falls back
        to the active pointer.  The registry root, entrypoint and expected
        source digest are all pinned and must equal the registered manifest.
        """
        ref = require_object(binding, path)
        missing = [field for field in sorted(LOGIC_REF_FIELDS) if field not in ref]
        if missing:
            raise _error("FIELD_REQUIRED", "logic_binding_incomplete", "logic binding is incomplete", f"{path}/{missing[0]}", missing=missing)
        # Additional audit-only members are ignored; execution uses exactly
        # the five normalized pins below and never trusts a runtime/root
        # override embedded in an extra field.
        raw_root = ref["registry_root"]
        if not isinstance(raw_root, (str, Path)) or not str(raw_root):
            raise _error("FIELD_TYPE_INVALID", "registry_root_invalid", "registry_root must be a nonempty filesystem path", f"{path}/registry_root")
        try:
            root = _resolved(Path(raw_root))
        except (OSError, RuntimeError, ValueError):
            raise _error("PATH_POLICY_INVALID", "registry_root_invalid", "registry_root cannot be resolved safely", f"{path}/registry_root") from None
        if root != _resolved(self.root):
            raise _error("PATH_POLICY_INVALID", "registry_root_mismatch", "logic binding names a different registry root", f"{path}/registry_root", registry_root=str(root))
        logic_id = _safe_component(ref["name"], f"{path}/name")
        version = _safe_component(ref["version"], f"{path}/version")
        entrypoint = _validate_entrypoint_at(ref["entrypoint"], f"{path}/entrypoint")
        expected = ref["expected_sha256"]
        if not isinstance(expected, str) or not SHA256.fullmatch(expected):
            raise _error("RECORD_HASH_MISMATCH", "source_hash_invalid", "binding expected_sha256 must be a SHA-256 hex digest", f"{path}/expected_sha256")
        record = self.verify(logic_id, version)
        if entrypoint != record["entrypoint"]:
            raise _error(
                "RECORD_HASH_MISMATCH", "entrypoint_mismatch", "binding entrypoint does not match the registered version",
                f"{path}/entrypoint", expected=record["entrypoint"], actual=entrypoint,
            )
        if expected.lower() != record["source_sha256"]:
            raise _error(
                "RECORD_HASH_MISMATCH", "source_hash_mismatch", "binding source hash does not match the registered version",
                f"{path}/expected_sha256", expected=expected.lower(), actual=record["source_sha256"],
            )
        normalized = {
            "registry_root": str(root),
            "name": logic_id,
            "version": version,
            "entrypoint": entrypoint,
            "expected_sha256": expected.lower(),
        }
        return {"binding": normalized, "logic": record, "verified": True}

    def invoke_binding(self, binding: Any, context: Any = None, *, trusted_roots: list[str | Path] | None = None, **kwargs: Any) -> dict[str, Any]:
        """Invoke only the exact registered version selected by ``binding``.

        A complete binding is itself an explicit execution decision.  If the
        receiving registry has no separately configured trust roots, the
        verified source's parent directory is trusted for this call only.
        This does not relax :meth:`load` or ordinary :meth:`invoke`.
        """
        verified = self.verify_binding(binding)
        ref = verified["binding"]
        if trusted_roots is None and not self.trusted_roots:
            trusted_roots = [Path(verified["logic"]["source_path"]).parent]
        return self.invoke(
            ref["name"], ref["version"], context,
            entrypoint=ref["entrypoint"], expected_sha256=ref["expected_sha256"],
            trusted_roots=trusted_roots, **kwargs,
        )

    def registry(self) -> dict[str, Any]:
        """Return all registered logic metadata, never source bodies."""
        entries = []
        if self.versions_root.is_dir():
            for logic_dir in sorted(self.versions_root.iterdir(), key=lambda item: item.name):
                if logic_dir.is_dir():
                    entries.extend(self.list_versions(logic_dir.name))
        active = self._read_active()
        return {"count": len(entries), "logic": entries, "active": active, "default_execute": False}

    def _read_active(self) -> dict[str, str]:
        """Read the non-immutable default-version pointer map."""
        if not self.active_path.is_file():
            return {}
        try:
            value = parse_json(self.active_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, StableError):
            raise _error("JSON_INVALID", "active_pointer_invalid", "active version pointer is invalid JSON", "/active") from None
        if not isinstance(value, dict) or not all(isinstance(key, str) and isinstance(item, str) for key, item in value.items()):
            raise _error("JSON_INVALID", "active_pointer_invalid", "active version pointer must map logic IDs to versions", "/active")
        return dict(value)

    def _set_active_locked(
        self,
        logic_id: str,
        version: str,
        checkpoint_id: str | None,
        *,
        event_type: str,
        affected_steps: list[str] | None = None,
        impact_scope: dict[str, Any] | None = None,
        lock_handle: Any | None = None,
        event_extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically update the default pointer and append a switch event."""
        active = self._read_active() if self.active_path.exists() else {}
        previous = active.get(logic_id)
        event = {
            "event_type": event_type,
            "logic_id": logic_id,
            "previous_version": previous,
            "version": version,
            "checkpoint_id": checkpoint_id,
            "affected_steps": affected_steps or [],
            "impact_scope": impact_scope or {},
            **(event_extra or {}),
        }
        if previous == version and event_type == "switched":
            return {**event, "changed": False}
        active[logic_id] = version
        temporary = self.root / "active.json.tmp"
        temporary.write_text(canonical_json(active) + "\n", encoding="utf-8")
        temporary.replace(self.active_path)
        self._append_jsonl(self.events_path, event, lock_handle=lock_handle)
        return {**event, "changed": previous != version}

    def activate(
        self,
        logic_id: str,
        version: str,
        *,
        checkpoint_id: str | None = None,
        affected_steps: list[str] | None = None,
        impact_scope: dict[str, Any] | None = None,
        task_id: str | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """Select a verified version for subsequent default invocations.

        Switch metadata records the checkpoint, affected steps and impact
        scope supplied by the caller.  Existing loaded modules and execution
        contexts are never modified.
        """
        record = self.verify(logic_id, version)
        if affected_steps is not None and (not isinstance(affected_steps, list) or not all(isinstance(item, str) for item in affected_steps)):
            raise _error("FIELD_TYPE_INVALID", "affected_steps_invalid", "affected_steps must be a string array", "/affected_steps")
        if impact_scope is not None:
            require_object(impact_scope, "/impact_scope")
        with self._lock() as lock_handle:
            event = self._set_active_locked(
                logic_id,
                version,
                checkpoint_id,
                event_type="switched",
                affected_steps=affected_steps,
                impact_scope=impact_scope,
                lock_handle=lock_handle,
                event_extra={
                    "source_sha256": record["source_sha256"],
                    "entrypoint": record["entrypoint"],
                    "task_id": task_id,
                    "run_id": run_id,
                },
            )
        return event

    switch = activate

    def _trusted(self, record: dict[str, Any], trusted_roots: list[str | Path] | None) -> None:
        """Require the recorded source path to be below an explicit root."""
        roots = self.trusted_roots if trusted_roots is None else _trusted_root_values(trusted_roots)
        source_path = _resolved(Path(record["source_path"]))
        if not roots or not any(_inside(source_path, root) for root in roots):
            raise _error("PATH_POLICY_INVALID", "trusted_root_required", "code load is denied unless its source path is below an explicitly trusted root", "/trusted_roots")

    def _load_module(
        self,
        logic_id: str,
        version: str,
        trusted_roots: list[str | Path] | None = None,
        *,
        expected_sha256: str | None = None,
        expected_entrypoint: str | None = None,
    ) -> tuple[dict[str, Any], Any]:
        """Verify identity pins before any module top-level code executes."""
        record = self.verify(logic_id, version)
        if expected_sha256 is not None and expected_sha256.lower() != record["source_sha256"]:
            raise _error(
                "RECORD_HASH_MISMATCH", "invocation source hash pin does not match the registered version",
                "/expected_sha256", expected=expected_sha256.lower(), actual=record["source_sha256"],
            )
        if expected_entrypoint is not None and expected_entrypoint != record["entrypoint"]:
            raise _error(
                "RECORD_HASH_MISMATCH", "invocation entrypoint pin does not match the registered version",
                "/entrypoint", expected=expected_entrypoint, actual=record["entrypoint"],
            )
        self._trusted(record, trusted_roots)
        key = (logic_id, version, record["source_sha256"])
        if key in self._modules:
            return record, self._modules[key]
        source_path = self._paths(logic_id, version)[1]
        try:
            raw = source_path.read_bytes()
        except OSError:
            raise _error("REQUEST_READ_FAILED", "source_read_failed", "registered source snapshot could not be read", "/version") from None
        if _sha256(raw) != record["source_sha256"]:
            raise _error("RECORD_HASH_MISMATCH", "source_hash_mismatch", "source bytes changed between verification and load", "/source_sha256")
        identity_digest = content_hash({"logic_id": logic_id, "version": version, "source_sha256": record["source_sha256"]})
        module_name = f"_si_logic_{identity_digest[:24]}"
        tree = _check_source(raw, record["dependencies"])
        module = type(sys)(module_name)
        module.__file__ = str(source_path)
        code = compile(tree, str(source_path), "exec")
        try:
            sys.modules[module_name] = module
            exec(code, module.__dict__)  # noqa: S102 - explicit trusted load only
        except Exception:
            sys.modules.pop(module_name, None)
            raise _error("TASK_EXECUTION_FAILED", "logic_import_failed", "trusted logic module failed during explicit load", "/entrypoint", logic_id=logic_id, version=version) from None
        self._modules[key] = module
        return record, module

    def load(self, logic_id: str, version: str, *, trusted_roots: list[str | Path] | None = None) -> dict[str, Any]:
        """Explicitly load and return one verified, trusted module.

        The returned ``module`` is executable Python and must only be exposed
        to a host sandbox.  Metadata reads and registration never call this
        method implicitly.
        """
        record, module = self._load_module(logic_id, version, trusted_roots)
        function = self._entrypoint_function(module, record["entrypoint"])
        return {
            "logic_id": logic_id,
            "version": version,
            "source_sha256": record["source_sha256"],
            "runtime": record["runtime"],
            "entrypoint": record["entrypoint"],
            "permissions": list(record["permissions"]),
            "dependencies": list(record["dependencies"]),
            "loaded": True,
            "module": module,
            "callable": callable(function),
            "sandbox_enforced": False,
        }

    load_version = load

    @staticmethod
    def _entrypoint_function(module: Any, entrypoint: str) -> Callable[..., Any]:
        """Resolve the declared dotted entrypoint without calling it."""
        current: Any = module
        for part in entrypoint.split("."):
            current = getattr(current, part, None)
        if not callable(current):
            raise _error("TASK_EXECUTION_FAILED", "entrypoint_not_callable", "declared entrypoint does not resolve to a callable", "/entrypoint")
        return current

    def _append_jsonl(self, path: Path, record: dict[str, Any], *, lock_handle: Any | None = None) -> None:
        """Append one canonical audit line while holding the registry lock."""
        if lock_handle is None:
            with self._lock() as handle:
                self._append_jsonl(path, record, lock_handle=handle)
            return
        line = (canonical_json(record) + "\n").encode("utf-8")
        with path.open("ab") as handle:
            handle.write(line)
            handle.flush()

    def _next_call_sequence(self, lock_handle: Any) -> int:
        """Count existing call audit lines under the registry lock."""
        if not self.audit_path.exists():
            return 1
        if self.audit_path.stat().st_size > MAX_CALL_AUDIT_BYTES:
            raise _error("LIMIT_EXCEEDED", "audit_limit", "call audit file exceeds the read limit", "/audit")
        count = 0
        with self.audit_path.open("rb") as handle:
            for _ in handle:
                count += 1
        return count + 1

    def invoke(
        self,
        logic_id: str | dict[str, Any],
        version: str | None = None,
        context: Any = None,
        *,
        trusted_roots: list[str | Path] | None = None,
        call_id: str | None = None,
        task_id: str | None = None,
        run_id: str | None = None,
        step_id: str | None = None,
        checkpoint_id: str | None = None,
        entrypoint: str | None = None,
        expected_sha256: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Invoke an explicit version or the active pointer and audit it.

        ``version`` is never inferred from source contents or a model field.
        Successful and failed executions both record the actual logic version,
        source hash and entrypoint.  Code exceptions become structured error
        results; registration, trust and hash failures remain StableErrors.
        """
        if isinstance(logic_id, dict):
            request = require_object(logic_id, "/payload")
            merged = {**request, **kwargs}
            logic_id = merged.get("logic_id")
            version = merged.get("version", merged.get("logic_version", version))
            context = merged.get("context", merged.get("input", context))
            trusted_roots = merged.get("trusted_roots", trusted_roots)
            call_id = merged.get("call_id", call_id)
            task_id = merged.get("task_id", task_id)
            run_id = merged.get("run_id", run_id)
            step_id = merged.get("step_id", step_id)
            checkpoint_id = merged.get("checkpoint_id", checkpoint_id)
            entrypoint = merged.get("entrypoint", entrypoint)
            expected_sha256 = merged.get("expected_sha256", expected_sha256)
        logic_id = _safe_component(logic_id, "logic_id")
        if version is None:
            active = self._read_active()
            version = active.get(logic_id)
            if version is None:
                raise _error("RECORD_NOT_FOUND", "active_version_missing", "version is required because no active version is selected", "/version")
        version = _safe_component(version, "version")
        context = {} if context is None else context
        context = require_object(context, "/context")
        reject_secret_fields(context, "/context")
        if expected_sha256 is not None and (not isinstance(expected_sha256, str) or not SHA256.fullmatch(expected_sha256)):
            raise _error("RECORD_HASH_MISMATCH", "source_hash_invalid", "expected_sha256 must be a SHA-256 hex digest", "/expected_sha256")
        if entrypoint is not None:
            entrypoint = _validate_entrypoint(entrypoint)
        input_sha256 = content_hash(context)
        module_key = (logic_id, version, self.verify(logic_id, version)["source_sha256"])
        load_result = "cached" if module_key in self._modules else "loaded"
        record, module = self._load_module(
            logic_id, version, trusted_roots,
            expected_sha256=expected_sha256, expected_entrypoint=entrypoint,
        )
        function = self._entrypoint_function(module, record["entrypoint"])
        with self._lock() as lock_handle:
            sequence = self._next_call_sequence(lock_handle)
            actual_call_id = call_id or f"call-{sequence:08d}"
            audit_base = {
                "sequence": sequence,
                "call_id": actual_call_id,
                "logic_id": logic_id,
                "version": version,
                "source_sha256": record["source_sha256"],
                "entrypoint": record["entrypoint"],
                "runtime": record["runtime"],
                "task_id": task_id,
                "run_id": run_id,
                "step_id": step_id,
                "checkpoint_id": checkpoint_id,
                "input_sha256": input_sha256,
                "load_result": load_result,
            }
            try:
                result = function(clone(context))
                canonical_json(result)
                reject_secret_fields(result, "/result")
            except StableError as exc:
                outcome = {"status": "error", "ok": False, "error": exc.as_dict()}
            except Exception:
                outcome = {
                    "status": "error",
                    "ok": False,
                    "error": {
                        "code": "TASK_EXECUTION_FAILED",
                        "message": "logic entrypoint raised an exception",
                        "path": "/entrypoint",
                        "retryable": False,
                    },
                }
            else:
                result_hash = content_hash(result)
                status = "missing" if isinstance(result, dict) and ("missing" in result or result.get("status") == "missing") else "success"
                outcome = {"status": status, "ok": status == "success", "result": result, "result_sha256": result_hash}
            if "result_sha256" not in outcome:
                outcome["result_sha256"] = content_hash(outcome["error"])
            audit = {**audit_base, "status": outcome["status"], "ok": outcome["ok"], "result_sha256": outcome["result_sha256"]}
            self._append_jsonl(self.audit_path, audit, lock_handle=lock_handle)
        return {
            **outcome,
            "call_id": actual_call_id,
            "logic_id": logic_id,
            "logic_version": version,
            "source_sha256": record["source_sha256"],
            "entrypoint": record["entrypoint"],
            "checkpoint_id": checkpoint_id,
            "input_sha256": input_sha256,
            "result_sha256": outcome["result_sha256"],
            "load_result": load_result,
            "audit": audit,
            "model_called": False,
        }

    call = invoke
    execute = invoke

    def calls(self, logic_id: str | None = None, version: str | None = None, *, limit: int = 1000) -> list[dict[str, Any]]:
        """Read deterministic call audit records with optional exact filters."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0 or limit > 10_000:
            raise _error("LIMIT_EXCEEDED", "audit_limit_invalid", "limit must be between 1 and 10000", "/limit")
        if not self.audit_path.is_file():
            return []
        if self.audit_path.stat().st_size > MAX_CALL_AUDIT_BYTES:
            raise _error("LIMIT_EXCEEDED", "audit_limit", "call audit file exceeds the read limit", "/audit")
        records = []
        with self.audit_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = parse_json(line)
                if not isinstance(record, dict):
                    raise _error("JSON_INVALID", "audit_invalid", "call audit contains a non-object record", "/audit")
                if logic_id is not None and record.get("logic_id") != logic_id:
                    continue
                if version is not None and record.get("version") != version:
                    continue
                records.append(record)
        return records[-limit:]

    def events(self, logic_id: str | None = None, *, limit: int = 1000) -> list[dict[str, Any]]:
        """Read registration and version-switch audit events."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0 or limit > 10_000:
            raise _error("LIMIT_EXCEEDED", "audit_limit_invalid", "limit must be between 1 and 10000", "/limit")
        if not self.events_path.is_file():
            return []
        if self.events_path.stat().st_size > MAX_CALL_AUDIT_BYTES:
            raise _error("LIMIT_EXCEEDED", "audit_limit", "event audit file exceeds the read limit", "/events")
        records = []
        with self.events_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = parse_json(line)
                    if logic_id is None or record.get("logic_id") == logic_id:
                        records.append(record)
        return records[-limit:]


def create_registry(root: str | Path | None = None, **kwargs: Any) -> LogicRegistry:
    """Construct an isolated caller-owned logic registry."""
    return LogicRegistry(root, **kwargs)


_REGISTRY_OPTIONS = {"trusted_roots", "source_roots", "source_root", "policy_path"}


def _split_registry_options(kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate constructor options from per-operation keyword arguments."""
    options = {key: kwargs.pop(key) for key in list(kwargs) if key in _REGISTRY_OPTIONS}
    return options, kwargs


def register_logic(
    logic_id: str | dict[str, Any] | None = None,
    version: str | None = None,
    source_path: str | Path | None = None,
    *,
    root: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Functional registration shortcut for callers owning ``root``."""
    options, registration = _split_registry_options(kwargs)
    return LogicRegistry(root, **options).register(logic_id, version, source_path, **registration)


def invoke_logic(
    logic_id: str | dict[str, Any],
    version: str | None = None,
    context: dict[str, Any] | None = None,
    *,
    root: str | Path,
    **kwargs: Any,
) -> dict[str, Any]:
    """Functional invocation shortcut; version may come from active pointer."""
    options, invocation = _split_registry_options(kwargs)
    return LogicRegistry(root, **options).invoke(logic_id, version, context, **invocation)


def load_logic(logic_id: str, version: str, *, root: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Functional explicit trusted-load shortcut."""
    options, load_options = _split_registry_options(kwargs)
    registry = LogicRegistry(root, **options)
    return registry.load(logic_id, version, **load_options)


def verify_logic(logic_id: str, version: str, *, root: str | Path) -> dict[str, Any]:
    """Functional hash/metadata verification shortcut."""
    return LogicRegistry(root).verify(logic_id, version)
