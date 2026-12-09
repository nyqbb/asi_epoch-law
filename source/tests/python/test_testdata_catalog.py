"""Validate the file-based test catalog.

This test only checks structure, identity and references.  It deliberately does
not execute the algorithms described by the templates; those are exercised by
the domain-specific test modules.
"""
from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = REPO_ROOT / "shared" / "spec"


def read_json(path: Path):
    """Read one UTF-8 JSON document with a stable failure message."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise AssertionError(f"{path}: {error}") from error


class WordsCatalogTests(unittest.TestCase):
    """Check the words catalog is complete and unambiguous."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = read_json(REPO_ROOT / "shared" / "words.json")

    def test_categories_and_items_have_unique_ids(self) -> None:
        self.assertEqual("1.0.0", self.data["schema_version"])
        categories = self.data["categories"]
        self.assertGreaterEqual(len(categories), 8)
        category_ids = [item["id"] for item in categories]
        self.assertEqual(len(category_ids), len(set(category_ids)))
        item_ids: list[str] = []
        for category in categories:
            self.assertTrue(category["name"])
            self.assertTrue(category["purpose"])
            self.assertTrue(category["items"])
            for item in category["items"]:
                self.assertTrue(item["text"] is not None)
                self.assertTrue(item["expected"])
                item_ids.append(item["id"])
        self.assertEqual(len(item_ids), len(set(item_ids)))

    def test_required_categories_are_present(self) -> None:
        names = {category["name"] for category in self.data["categories"]}
        for required in ("词典词", "未登录词与特殊字符", "符号与标点", "数字与单位", "方向与层级", "句子与段落", "边界与异常输入", "步骤与序列"):
            self.assertIn(required, names)


class TemplateCatalogTests(unittest.TestCase):
    """Check every template can be executed by a generic runner."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = read_json(REPO_ROOT / "shared" / "templates.json")
        cls.feature_map = read_json(SPEC_DIR / "feature_source_map.json")
        cls.features = {
            item["requirement"]: item for item in cls.feature_map["features"]
        }

    def test_template_ids_and_requirements(self) -> None:
        self.assertEqual("1.0.0", self.data["schema_version"])
        templates = self.data["templates"]
        ids = [item["id"] for item in templates]
        self.assertEqual(len(ids), len(set(ids)))
        for template in templates:
            requirement = template["requirement"].removeprefix("SUP-")
            self.assertIn(requirement, self.features, template["id"])
            self.assertTrue(template["title"])
            self.assertTrue(template["area"])
            self.assertTrue(template["cases"])
            entrypoint = template["entrypoint"]
            self.assertEqual("python_function", entrypoint["kind"])
            self.assertTrue(entrypoint["module"].startswith("superintelligence."))
            self.assertTrue(entrypoint["function"])

    def test_every_case_has_input_and_one_expectation(self) -> None:
        for template in self.data["templates"]:
            names: list[str] = []
            for case in template["cases"]:
                names.append(case["name"])
                self.assertIn("input", case, f"{template['id']}/{case['name']}")
                has_expect = "expect" in case
                has_error = "expect_error" in case
                self.assertNotEqual(has_expect, has_error, f"{template['id']}/{case['name']}")
                if has_error:
                    self.assertIsInstance(case["expect_error"], str)
                    self.assertEqual(case["expect_error"], case["expect_error"].upper())
            self.assertEqual(len(names), len(set(names)), template["id"])

    def test_requirements_cover_all_supplement_items(self) -> None:
        covered = {
            template["requirement"].removeprefix("SUP-")
            for template in self.data["templates"]
        }
        self.assertEqual(13, len(self.features))
        self.assertTrue(covered <= set(self.features))
        self.assertGreaterEqual(len(covered), 11)


class FeatureSourceMapTests(unittest.TestCase):
    """Check the feature map points at real files and functions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = read_json(SPEC_DIR / "feature_source_map.json")

    def test_feature_files_and_functions_exist(self) -> None:
        self.assertEqual("1.0.0", self.data["schema_version"])
        self.assertEqual(13, len(self.data["features"]))
        for feature in self.data["features"]:
            python = feature["python"]
            path = REPO_ROOT / python["file"]
            self.assertTrue(path.is_file(), python["file"])
            source = path.read_text(encoding="utf-8")
            for function in python["functions"]:
                self.assertIn(f"def {function}(", source, f"{python['file']}:{function}")
            for test_path in feature["tests"]:
                self.assertTrue((REPO_ROOT / test_path).is_file(), test_path)

    def test_language_roots_and_baseline_modules_exist(self) -> None:
        for language in self.data["languages"].values():
            root = language.get("root")
            if root is not None:
                self.assertTrue((REPO_ROOT / root).is_dir(), root)
            if language.get("source"):
                self.assertTrue((REPO_ROOT / language["source"]).is_dir())
        for module in self.data["baseline_modules"]:
            self.assertTrue((REPO_ROOT / module["file"]).is_file(), module["file"])


if __name__ == "__main__":
    unittest.main()
