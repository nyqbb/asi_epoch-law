"""Focused tests for release resource roots and the data-clear tool contract.

These tests never execute clear_data against the authoritative data directory.
The clear tool is imported for pure planning/validation only.
"""
from __future__ import annotations

import ast
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "python"))

from superintelligence import paths  # noqa: E402


def load_clear_tool():
    path = REPO_ROOT / "other" / "clear_data.py"
    spec = importlib.util.spec_from_file_location("clear_data_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class ResourcePathsTests(unittest.TestCase):
    def test_env_overrides_and_original_home(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("EL_HOME", None)
            self.assertEqual(paths.home(), REPO_ROOT)
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"EL_HOME": td, "EL_SHARED_ROOT": td + "/s", "EL_DATA_ROOT": td + "/d", "EL_STATE_ROOT": td + "/st"}):
                self.assertEqual(paths.home(), Path(td).resolve())
                self.assertEqual(paths.shared_root(), Path(td, "s").resolve())
                self.assertEqual(paths.data_root(), Path(td, "d").resolve())
                self.assertEqual(paths.state_root(), Path(td, "st").resolve())


class SecretAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = REPO_ROOT / "config" / "audit_secrets.py"
        spec = importlib.util.spec_from_file_location("audit_secrets_under_test", path)
        cls.module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(cls.module)

    def test_provider_token_in_test_path_still_blocks(self):
        token = "sk-proj-" + "A1b2C3d4" * 6
        category = self.module.classify("api_key", token, Path("tests/python/test_fixture.py"))
        self.assertTrue(category.startswith("high_confidence_secret:"), category)
        reference = self.module.classify("api_key_ref", "host-secret-ref", Path("config/x.py"))
        self.assertEqual(reference, "reference_or_placeholder")

    def test_archive_members_and_binary_utf16_are_scanned_without_values(self):
        token = "sk-proj-" + "b" * 48
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nested_buffer = io.BytesIO()
            with zipfile.ZipFile(nested_buffer, "w") as nested:
                nested.writestr("nested.py", 'api_key = "' + token + '"\n')
            with zipfile.ZipFile(root / "release.pyz", "w") as archive:
                archive.writestr("reference.py", 'api_key_ref = "host://secret"\n')
                archive.writestr("direct.py", 'api_key = "' + token + '"\n')
                archive.writestr("nested.zip", nested_buffer.getvalue())
            (root / "app.exe").write_bytes(
                b"MZ\x00\x00" + ('token = "' + token + '"').encode("utf-16-le")
            )
            report = self.module.scan(root, ["."])
        self.assertGreaterEqual(report["archive_members_scanned"], 3)
        locations = {item["file"] for item in report["blockers"]}
        self.assertTrue(any("release.pyz!/direct.py" in item for item in locations), locations)
        self.assertTrue(any("release.pyz!/nested.zip!/nested.py" in item for item in locations), locations)
        self.assertTrue(any(item.endswith("app.exe") for item in locations), locations)
        serialized = json.dumps(report, ensure_ascii=False)
        self.assertNotIn(token, serialized)
        reference = [item for item in report["findings"] if item["file"].endswith("reference.py")]
        self.assertTrue(reference)
        self.assertTrue(all(item["classification"] == "reference_or_placeholder" for item in reference))

    def test_large_extensionless_nested_utf16be_and_broken_archive_block(self):
        token = "sk-proj-" + "c" * 48
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nested_buffer = io.BytesIO()
            with zipfile.ZipFile(nested_buffer, "w", compression=zipfile.ZIP_DEFLATED) as nested:
                # Exceed the old 32MiB skip threshold; incompressible padding
                # keeps this a genuine large-member read path.
                nested.writestr("large.bin", os.urandom(33 * 1024 * 1024))
                nested.writestr("utf16be.dat", ('token="' + token + '"').encode("utf-16-be"))
            with zipfile.ZipFile(root / "outer.pyz", "w") as outer:
                outer.writestr("blob-without-extension", nested_buffer.getvalue())
            # A central directory without readable member data must not pass
            # silently as an ordinary binary file.
            broken = root / "broken.zip"
            with zipfile.ZipFile(broken, "w") as archive:
                archive.writestr("missing.txt", "credential scan required")
            raw = bytearray(broken.read_bytes())
            raw = raw.replace(b"credential scan required", b"x" * 24, 1)
            broken.write_bytes(raw)
            report = self.module.scan(root, ["."])
        locations = {item["file"] for item in report["blockers"]}
        self.assertTrue(any("outer.pyz!/blob-without-extension!/utf16be.dat" in item for item in locations), locations)
        self.assertTrue(any(item["file"].endswith("broken.zip") and item["classification"] == "archive_read_error_blocked" for item in report["blockers"]), locations)
        self.assertNotIn(token, json.dumps(report, ensure_ascii=False))


class ClearDataPlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clear = load_clear_tool()

    def test_plan_default_and_keep_config_without_execution(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "data"
            root.mkdir()
            for stem in self.clear.GROUPS:
                (root / f"{stem}.json").write_text("{}\n", encoding="utf-8")
                (root / f"{stem}.inc").write_bytes(b"")
                (root / f"{stem}.inode").write_bytes(b"index")
            default = self.clear.plan(root, False)
            self.assertEqual(set(default["cleared_groups"]), set(self.clear.GROUPS))
            data_actions = {item["file"]: item["action"] for item in default["actions"]}
            self.assertEqual(data_actions["数据.json"], "keep_only___模板__")
            self.assertEqual(data_actions["规则.json"], "empty_json")
            self.assertEqual(data_actions["数据.inode"], "truncate_atomic_keep_file")
            self.assertNotIn("remove_derived_inode", data_actions.values())
            kept = self.clear.plan(root, True)
            self.assertNotIn("规则", kept["cleared_groups"])
            self.assertNotIn("逻辑", kept["cleared_groups"])
            self.assertNotIn("规则.json", {item["file"] for item in kept["actions"]})
            # Planning does not modify any file.
            self.assertEqual((root / "数据.json").read_text(encoding="utf-8"), "{}\n")

    def test_template_guard_and_atomic_replace_are_source_auditable(self):
        # Per user instruction, do not execute the clear operation even on a
        # temporary data directory.  Verify the guard and replacement strategy
        # statically; real execution remains an explicit user action.
        clear_path = REPO_ROOT / "other" / "clear_data.py"
        tree = ast.parse(clear_path.read_text(encoding="utf-8"))
        functions = {
            node.name: ast.unparse(node) for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        source = functions["clear_main_json"]
        self.assertIn("kept_template_lines", source)
        self.assertIn("ClearSafetyError", source)
        self.assertIn("os.replace(temp_path, path)", source)
        backup = functions["backup_all"]
        self.assertIn("os.link(source, target)", backup)
        self.assertIn("manifest.json", backup)
        execute = functions["execute"]
        self.assertIn("file_retained", execute)
        self.assertNotIn(".unlink()", execute)
        self.assertNotIn("removed_derived_index", execute)


class ClientBoundarySourceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = REPO_ROOT / "config" / "audit_secrets.py"
        spec = importlib.util.spec_from_file_location("audit_boundary_under_test", path)
        cls.module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(cls.module)

    def test_unreadable_file_is_blocked_and_archive_limits_are_explicit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "locked.py").write_text('api_key = "ordinary-value"\n', encoding="utf-8")
            original_read_bytes = Path.read_bytes
            def fail_read(self, *args, **kwargs):
                if self.name == "locked.py":
                    raise PermissionError("simulated unreadable")
                return original_read_bytes(self, *args, **kwargs)
            with unittest.mock.patch.object(Path, "read_bytes", fail_read):
                report = self.module.scan(root, ["."])
        self.assertTrue(any(item["classification"] == "file_read_error_blocked" for item in report["blockers"]))
        self.assertTrue(hasattr(self.module, "MAX_ARCHIVE_TOTAL_BYTES"))
        self.assertGreater(self.module.MAX_ARCHIVE_TOTAL_BYTES, 32 * 1024 * 1024)
        audit_source = (REPO_ROOT / "config" / "audit_secrets.py").read_text(encoding="utf-8")
        self.assertIn("archive resource limit exceeded", audit_source)
        self.assertIn("file_read_error_blocked", audit_source)

    def test_http_origin_is_locked_and_all_methods_have_json_errors(self):
        html = (REPO_ROOT / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn('if(location.protocol!=="file:")return location.origin;', html)
        self.assertIn('$("api-base").readOnly=location.protocol!=="file:";', html)
        self.assertIn('$("apply-api").disabled=location.protocol!=="file:";', html)
        self.assertNotIn('if(saved)return normalizeBase(saved);}\n  return location.protocol==="file:"', html)
        server = (REPO_ROOT / "web" / "server.py").read_text(encoding="utf-8")
        self.assertIn("do_DELETE = _method_not_allowed", server)
        self.assertRegex(server, r"except BodyTooLarge(?:\s+as\s+\w+)?:")
        self.assertIn('"code": "REQUEST_TOO_LARGE"', server)


if __name__ == "__main__":
    unittest.main()
