"""Validation of shared/spec/supplement_rules.json.

The supplement registry supplies versioned definitions for the thirteen
requirements that were previously blocked by missing specifications.  These
tests prove that the definitions are complete, internally unique, linked to
real inventory rows, and that the published byte-level vector is reproducible.
They do not implement the rules and do not change any acceptance evidence.
"""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
SUPPLEMENT_PATH = REPO_ROOT / "shared" / "spec" / "supplement_rules.json"
INVENTORY_PATH = REPO_ROOT / "shared" / "task_inventory.json"
EXPECTED_RULES = {
    "00-05": "SUP-00-05",
    "00-06": "SUP-00-06",
    "20-03": "SUP-20-03",
    "30-06": "SUP-30-06",
    "30-11": "SUP-30-11",
    "30-12": "SUP-30-12",
    "40-06": "SUP-40-06",
    "40-07": "SUP-40-07",
    "40-08": "SUP-40-08",
    "40-09": "SUP-40-09",
    "70-02": "SUP-70-02",
    "70-07": "SUP-70-07",
    "80-07": "SUP-80-07",
}


def walk(value: Any, path: str = "$") -> Iterator[tuple[Any, str]]:
    """Yield every JSON value with a stable location."""
    yield value, path
    if isinstance(value, dict):
        for key in sorted(value):
            yield from walk(value[key], f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from walk(item, f"{path}/{index}")


class SupplementRulesTests(unittest.TestCase):
    """Structural and vector checks for the thirteen supplied definitions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.supplement = json.loads(SUPPLEMENT_PATH.read_text(encoding="utf-8"))
        cls.inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
        cls.rules = {item["id"]: item for item in cls.supplement["rules"]}

    def test_versions_activation_and_thirteen_rules(self):
        self.assertEqual("1.0.0", self.supplement["schema_version"])
        self.assertEqual("1.0.0", self.supplement["registry_version"])
        self.assertEqual("none", self.supplement["activation"]["default_profile"])
        self.assertEqual("sup-v1", self.supplement["activation"]["enable_profile"])
        self.assertEqual(
            sorted(EXPECTED_RULES.values()),
            sorted(self.rules),
        )
        self.assertEqual(13, len(self.rules))

    def test_each_rule_is_normative_and_unique(self):
        expected_fields = (
            "requirement_id",
            "title",
            "source_locator",
            "status",
            "inputs",
            "preconditions",
            "normative_rules",
            "outputs",
            "errors",
            "boundaries",
        )
        for rule_id, rule in self.rules.items():
            with self.subTest(rule=rule_id):
                for field in expected_fields:
                    self.assertIn(field, rule)
                    self.assertTrue(rule[field], f"{rule_id}/{field}")
                self.assertEqual("defined_v1", rule["status"])
                clauses = [item["id"] for item in rule["normative_rules"]]
                self.assertEqual(len(clauses), len(set(clauses)), rule_id)
                for item in rule["normative_rules"]:
                    self.assertTrue(item["id"])
                    self.assertTrue(item["text"].strip())

    def test_no_empty_leaf_strings(self):
        violations = []
        for value, path in walk(self.supplement):
            if isinstance(value, str) and not value.strip():
                violations.append(path)
        self.assertEqual([], violations)

    def test_each_rule_links_to_a_registered_inventory_row(self):
        parents = {item["id"]: item for item in self.inventory["parents"]}
        allowed = {"pending", "implemented_unverified", "tested"}
        for requirement_id, rule_id in EXPECTED_RULES.items():
            with self.subTest(requirement=requirement_id):
                self.assertIn(requirement_id, parents)
                row = parents[requirement_id]
                self.assertIn(row["implementation"], allowed)
                self.assertIn(f"shared/spec/supplement_rules.json#{rule_id}", row["supplement_refs"])
                self.assertEqual(rule_id, self.rules[rule_id]["id"])
                if row["implementation"] != "pending":
                    self.assertTrue(row["tests"], requirement_id)
                    self.assertTrue(row["notes"].strip(), requirement_id)

    def test_index_vector_hashes_are_reproducible(self):
        vector = self.rules["SUP-00-05"]["test_vectors"][0]
        raw_lines = [
            line.replace("\\n", "\n").encode("utf-8")
            for line in vector["lines"]
        ]
        expected = vector["expected"]
        first = expected["record_1"]
        second = expected["record_2"]
        self.assertEqual(first["raw_bytes"], len(raw_lines[0]))
        self.assertEqual(second["raw_bytes"], len(raw_lines[1]))
        self.assertEqual(first["end_offset"], first["offset"] + first["raw_bytes"])
        self.assertEqual(first["end_offset"], second["offset"])
        self.assertEqual(first["raw_sha256"], hashlib.sha256(raw_lines[0]).hexdigest())
        self.assertEqual(second["raw_sha256"], hashlib.sha256(raw_lines[1]).hexdigest())
        self.assertEqual(
            expected["source_sha256"],
            hashlib.sha256(b"".join(raw_lines)).hexdigest(),
        )

    def test_hand_examples_stay_arithmetically_consistent(self):
        spacetime = self.rules["SUP-00-06"]
        examples = {item["id"]: item for item in spacetime["examples"]}
        first = examples["ST-EX1"]
        self.assertEqual(
            first["a"]["time_base"] + first["b"]["time_base"],
            first["expected"]["time_base"],
        )
        self.assertEqual(
            [
                first["a"]["time_range"][0] + first["b"]["time_range"][0],
                first["a"]["time_range"][1] + first["b"]["time_range"][1],
            ],
            first["expected"]["time_range"],
        )
        second = examples["ST-EX2"]
        self.assertEqual(
            sorted(set(second["a_cells"]) & set(second["b_cells"])),
            second["expected"]["intersection"],
        )
        self.assertEqual(
            sorted(set(second["a_cells"]) - set(second["b_cells"])),
            second["expected"]["source_only"],
        )
        self.assertEqual(
            sorted(set(second["b_cells"]) - set(second["a_cells"])),
            second["expected"]["target_only"],
        )


if __name__ == "__main__":
    unittest.main()
