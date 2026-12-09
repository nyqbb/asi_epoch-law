"""Validation of the shared specification registries.

The tests intentionally use only the Python standard library.  They check
identity completeness, cross-references, explicit pending decisions and the
no-empty/no-placeholder rule; they do not execute the planned experiments or
turn command availability into a claim of full requirement coverage.
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
SPEC_DIR = REPO_ROOT / "shared" / "spec"
SHARED_DIR = REPO_ROOT / "shared"
REGISTRY_FILES = (
    "terms.json",
    "logical_scenarios.json",
    "adr.json",
    "validation_plan.json",
    "dependency_boundaries.json",
    "entrypoints.json",
)
PLACEHOLDER_RE = re.compile(
    r"(?i)(?:\bTBD\b|\bTODO\b|\bFIXME\b|<placeholder>|lorem\s+ipsum|待填写|待补充占位|占位空字符串)"
)
ID_KEYS = {
    "terms": "terms",
    "scenarios": "scenarios",
    "adrs": "adrs",
    "responsibilities": "responsibility_index",
    "experiments": "experiments",
    "profiles": "standard_profiles",
    "modules": "modules",
    "forbidden": "forbidden_categories",
    "exceptions": "active_bounded_exceptions",
    "entrypoints": "entrypoints",
    "invocations": "invocation_profiles",
    "policies": "compatibility_policies",
}


def walk(value: Any, path: str = "$") -> Iterator[tuple[Any, str]]:
    """Yield every JSON value with a stable JSON-Pointer-like location."""
    yield value, path
    if isinstance(value, dict):
        for key in sorted(value):
            yield from walk(value[key], f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from walk(item, f"{path}/{index}")


def load_json(path: Path) -> Any:
    """Parse one UTF-8 JSON document and fail with the file name in the error."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise AssertionError(f"cannot parse {path}: {exc}") from exc


class SpecRegistryTests(unittest.TestCase):
    """Parse all registries and verify their structural contracts."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load only the six new registries and immutable reference data."""
        cls.data = {
            name[:-5]: load_json(SPEC_DIR / name)
            for name in REGISTRY_FILES
        }
        cls.error_catalog = load_json(SPEC_DIR / "error_catalog.json")
        cls.inventory = load_json(SHARED_DIR / "task_inventory.json")
        cls.prompt_registry = load_json(SHARED_DIR / "prompts" / "registry.json")

    def ids(self, document: dict[str, Any], collection: str) -> list[str]:
        """Return all IDs from a required nonempty collection."""
        items = document.get(collection)
        self.assertIsInstance(items, list, collection)
        self.assertTrue(items, f"{collection} must not be empty")
        result = []
        for index, item in enumerate(items):
            self.assertIsInstance(item, dict, f"{collection}/{index}")
            value = item.get("id")
            self.assertIsInstance(value, str, f"{collection}/{index}/id")
            self.assertTrue(value.strip(), f"{collection}/{index}/id")
            result.append(value)
        self.assertEqual(len(result), len(set(result)), f"duplicate IDs in {collection}")
        return result

    def test_all_six_files_parse_and_have_versions(self):
        """Each requested file is a nonempty object with a data version."""
        for name in REGISTRY_FILES:
            with self.subTest(file=name):
                document = self.data[name[:-5]]
                self.assertIsInstance(document, dict)
                self.assertEqual("1.0.0", document["schema_version"])
                version_key = next(
                    (key for key in ("registry_version", "plan_version") if key in document),
                    None,
                )
                self.assertIsNotNone(version_key, f"{name} needs registry/plan version")
                self.assertEqual("1.0.0", document[version_key])

    def test_required_id_collections_are_complete_and_unique(self):
        """All primary registers and ADR support registers have unique IDs."""
        expectations = {
            "terms": ("terms",),
            "logical_scenarios": ("scenarios",),
            "adr": ("responsibility_index", "adrs", "compatibility_policies"),
            "validation_plan": ("experiments",),
            "dependency_boundaries": ("standard_profiles", "modules", "forbidden_categories", "active_bounded_exceptions"),
            "entrypoints": ("invocation_profiles", "entrypoints"),
        }
        for stem, collections in expectations.items():
            for collection in collections:
                with self.subTest(file=stem, collection=collection):
                    self.ids(self.data[stem], collection)

        self.assertEqual(30, len(self.ids(self.data["terms"], "terms")))
        self.assertEqual(8, len(self.ids(self.data["logical_scenarios"], "scenarios")))
        self.assertEqual(15, len(self.ids(self.data["adr"], "responsibility_index")))
        decisions = self.ids(self.data["adr"], "adrs")
        self.assertEqual([f"SEG-D{i:02d}" for i in range(1, 19)], decisions)
        self.assertEqual(4, len(self.ids(self.data["validation_plan"], "experiments")))
        self.assertGreaterEqual(len(self.ids(self.data["entrypoints"], "entrypoints")), 50)

    def test_no_empty_strings_or_placeholder_text(self):
        """No leaf string may be empty, whitespace-only or a known placeholder."""
        violations = []
        for stem, document in self.data.items():
            for value, path in walk(document):
                if isinstance(value, str):
                    if not value.strip():
                        violations.append((stem, path, "empty/whitespace"))
                    elif PLACEHOLDER_RE.search(value):
                        violations.append((stem, path, value[:120]))
        self.assertEqual([], violations)

    def test_no_null_required_identity_or_decision_fields(self):
        """Identity/state/conclusion fields cannot be null or missing."""
        required_by_collection = {
            "terms": ("meaning", "module_refs", "inputs", "outputs", "status"),
            "scenarios": ("preconditions", "inputs", "expected_outputs", "effect_sequence", "failure_paths", "example_knowledge"),
            "adrs": ("status", "conclusion", "impact_module_refs", "record_version", "compatibility_refs", "change_log"),
            "experiments": ("hypothesis", "minimal_input", "control", "pass_conditions", "failure_conditions", "step_limit"),
            "modules": ("language", "path", "standard_profile_refs", "internal_module_refs", "io_permission"),
            "entrypoints": ("implementation_language", "module_refs", "neutral_signature", "status", "known_limits"),
        }
        for stem, collection_fields in (
            ("terms", ("terms",)),
            ("logical_scenarios", ("scenarios",)),
            ("adr", ("adrs",)),
            ("validation_plan", ("experiments",)),
            ("dependency_boundaries", ("modules",)),
            ("entrypoints", ("entrypoints",)),
        ):
            for collection in collection_fields:
                fields = required_by_collection[collection]
                for item in self.data[stem][collection]:
                    for field in fields:
                        with self.subTest(file=stem, id=item.get("id"), field=field):
                            self.assertIn(field, item)
                            self.assertIsNotNone(item[field])
                            if isinstance(item[field], str):
                                self.assertTrue(item[field].strip(), f"{item['id']}/{field} must not be empty")
                            elif isinstance(item[field], (list, dict)):
                                optional_empty = collection == "modules" and field in {
                                    "standard_profile_refs", "internal_module_refs",
                                }
                                if not optional_empty:
                                    self.assertTrue(item[field], f"{item['id']}/{field} must not be empty")

    def test_term_meanings_and_io_are_distinct(self):
        """Terms have one meaning, nonempty I/O and no duplicated identity."""
        meanings = {}
        for term in self.data["terms"]["terms"]:
            self.assertNotIn(term["meaning"], meanings, "duplicate term meaning")
            meanings[term["meaning"]] = term["id"]
            self.assertTrue(term["inputs"])
            self.assertTrue(term["outputs"])
            self.assertTrue(term["module_refs"])
            self.assertIsInstance(term["not_synonyms"], list)

    def test_seven_required_scenario_domains_and_sequence(self):
        """Text/image/audio/video/task/external/human all have full paths."""
        scenarios = self.data["logical_scenarios"]["scenarios"]
        categories = {item["category"] for item in scenarios}
        self.assertTrue(
            {"text", "image", "audio", "video", "task", "external_supplement", "human_confirmation"}
            <= categories,
            categories,
        )
        for scenario in scenarios:
            orders = [effect["order"] for effect in scenario["effect_sequence"]]
            self.assertEqual(list(range(1, len(orders) + 1)), orders, scenario["id"])
            self.assertGreaterEqual(len(scenario["failure_paths"]), 3)
            for knowledge in scenario["example_knowledge"]:
                self.assertTrue(knowledge["kind"])
                self.assertTrue(knowledge["record_id"])
                self.assertTrue(knowledge["record_version"])
                self.assertIsInstance(knowledge["payload"], dict)

    def test_four_experiments_have_concrete_limits_and_controls(self):
        """Every experiment can stop and has both pass and fail criteria."""
        expected = {"EXP-INDEX-001", "EXP-SEG-001", "EXP-SPACETIME-001", "EXP-SCHED-001"}
        self.assertEqual(expected, {item["id"] for item in self.data["validation_plan"]["experiments"]})
        for experiment in self.data["validation_plan"]["experiments"]:
            limits = experiment["step_limit"]
            numeric_limits = [value for value in limits.values() if isinstance(value, int) and not isinstance(value, bool)]
            self.assertTrue(numeric_limits, experiment["id"])
            self.assertTrue(all(value > 0 for value in numeric_limits), experiment["id"])
            self.assertTrue(experiment["pass_conditions"])
            self.assertTrue(experiment["failure_conditions"])
            self.assertTrue(experiment["negative_conclusion"])
            self.assertTrue(experiment["evidence_to_save"])
            self.assertTrue(experiment["control"]["method"])

    def test_all_cross_references_resolve(self):
        """Term/ADR/module/entrypoint/profile/policy references all exist."""
        terms = {item["id"] for item in self.data["terms"]["terms"]}
        decisions = {item["id"] for item in self.data["adr"]["adrs"]}
        responsibilities = {item["id"] for item in self.data["adr"]["responsibility_index"]}
        policies = {item["id"] for item in self.data["adr"]["compatibility_policies"]}
        modules = {item["id"] for item in self.data["dependency_boundaries"]["modules"]}
        profiles = {item["id"] for item in self.data["dependency_boundaries"]["standard_profiles"]}
        entrypoints = {item["id"] for item in self.data["entrypoints"]["entrypoints"]}
        invocations = {item["id"] for item in self.data["entrypoints"]["invocation_profiles"]}
        experiments = {item["id"] for item in self.data["validation_plan"]["experiments"]}

        def check(values: Any, allowed: set[str], field: str, owner: str) -> None:
            self.assertIsInstance(values, list, f"{owner}/{field}")
            for value in values:
                self.assertIsInstance(value, str, f"{owner}/{field}")
                self.assertIn(value, allowed, f"{owner}/{field}: unresolved {value}")

        for term in self.data["terms"]["terms"]:
            check(term["module_refs"], modules, "module_refs", term["id"])
            check(term.get("decision_refs", []), decisions, "decision_refs", term["id"])
        for scenario in self.data["logical_scenarios"]["scenarios"]:
            check(scenario["term_refs"], terms, "term_refs", scenario["id"])
            check(scenario["entrypoint_refs"], entrypoints, "entrypoint_refs", scenario["id"])
        for adr in self.data["adr"]["adrs"]:
            check(adr["impact_module_refs"], modules, "impact_module_refs", adr["id"])
            check(adr["compatibility_refs"], policies, "compatibility_refs", adr["id"])
        for responsibility in self.data["adr"]["responsibility_index"]:
            check(responsibility["impact_module_refs"], modules, "impact_module_refs", responsibility["id"])
            check(responsibility["compatibility_refs"], policies, "compatibility_refs", responsibility["id"])
            check(responsibility.get("decision_refs", []), decisions, "decision_refs", responsibility["id"])
        for module in self.data["dependency_boundaries"]["modules"]:
            check(module["standard_profile_refs"], profiles, "standard_profile_refs", module["id"])
            check(module["internal_module_refs"], modules, "internal_module_refs", module["id"])
        for profile in self.data["dependency_boundaries"]["standard_profiles"]:
            if "extends" in profile:
                check([profile["extends"]], profiles, "extends", profile["id"])
        for exception in self.data["dependency_boundaries"]["active_bounded_exceptions"]:
            check(exception["module_refs"], modules, "module_refs", exception["id"])
        for entrypoint in self.data["entrypoints"]["entrypoints"]:
            check(entrypoint["module_refs"], modules, "module_refs", entrypoint["id"])
            check(entrypoint.get("decision_refs", []), decisions, "decision_refs", entrypoint["id"])
        for declaration in self.data["entrypoints"]["capability_declaration"]["rule_and_policy_versions"]:
            check(declaration.get("adr_refs", []), decisions | responsibilities, "adr_refs", declaration["id"])
        for limitation in self.data["entrypoints"]["known_limitations"]:
            check(limitation.get("decision_refs", []), decisions, "decision_refs", limitation["id"])

        # Keep these variables explicit so future register kinds are easy to add.
        self.assertTrue(invocations and experiments)

    def test_requirement_and_error_references_exist(self):
        """Parent/special requirement IDs and error codes are not invented."""
        parents = {item["id"] for item in self.inventory["parents"]}
        specials = {
            item["id"]
            for items in self.inventory["special"].values()
            for item in items
        }
        prompts = {item["id"] for item in self.prompt_registry["prompts"]}
        known_requirements = parents | specials | prompts
        known_requirements |= {f"E2E-{i:02d}" for i in range(1, 25)}
        known_requirements |= {f"T{i:02d}" for i in range(1, 31)}
        known_errors = set(self.error_catalog["codes"])

        requirement_fields = {"requirement_id", "requirement_ids", "requirement_refs"}
        for stem, document in self.data.items():
            for key, path in walk(document):
                if not isinstance(key, dict):
                    continue
                for field in requirement_fields:
                    if field not in key:
                        continue
                    values = key[field] if isinstance(key[field], list) else [key[field]]
                    for value in values:
                        self.assertIn(value, known_requirements, f"{stem}{path}/{field}")
                for field in ("error_codes",):
                    for value in key.get(field, []):
                        self.assertIn(value, known_errors, f"{stem}{path}/{field}")
                if "error_code" in key:
                    self.assertIn(key["error_code"], known_errors, f"{stem}{path}/error_code")
                if "behavior" in key:
                    self.assertTrue(key["behavior"])
        for scenario in self.data["logical_scenarios"]["scenarios"]:
            for failure in scenario["failure_paths"]:
                self.assertTrue(failure["condition"])
                self.assertTrue(failure["error_code"])
                self.assertTrue(failure["behavior"])

    def test_adr_statuses_preserve_pending_decisions(self):
        """Undecided work cannot be silently marked determined."""
        by_id = {item["id"]: item for item in self.data["adr"]["adrs"]}
        self.assertEqual("determined", by_id["SEG-D04"]["status"])
        self.assertEqual("determined", by_id["SEG-D10"]["status"])
        for decision_id in ("SEG-D02", "SEG-D07", "SEG-D08", "SEG-D11", "SEG-D12", "SEG-D15", "SEG-D18"):
            self.assertEqual("partially_determined", by_id[decision_id]["status"], decision_id)
            self.assertTrue(by_id[decision_id]["open_items"], decision_id)
        self.assertEqual("pending", by_id["SEG-D17"]["status"])
        self.assertTrue(by_id["SEG-D17"]["open_items"])
        for adr in by_id.values():
            self.assertTrue(adr["source_status"])
            self.assertTrue(adr["migration"])
            self.assertTrue(adr["record_version"])
            self.assertTrue(adr["change_log"])

    def test_public_command_names_match_declaration_and_dispatch(self):
        """Every registered public command is declared and implemented where claimed."""
        declaration = self.data["entrypoints"]["capability_declaration"]
        python_names = set(declaration["python_command_names"])
        python_api_names = set(declaration["python_api_names"])
        zig_names = set(declaration["zig_command_names"])
        for entrypoint in self.data["entrypoints"]["entrypoints"]:
            command = entrypoint["command"]
            aliases = set(entrypoint.get("aliases", []))
            expected = python_names | python_api_names if entrypoint["implementation_language"] == "python" else zig_names
            self.assertIn(command, expected, entrypoint["id"])
            self.assertTrue(aliases <= expected, entrypoint["id"])
            self.assertIn(entrypoint["implementation_language"], {"python", "zig"})
            self.assertIn("neutral_signature", entrypoint)
            signature = entrypoint["neutral_signature"]
            self.assertIsInstance(signature["produces_effects"], bool)
            self.assertTrue(signature["input"])
            self.assertTrue(signature["output"])
            self.assertTrue(signature["effect_description"])

        sys.path.insert(0, str(REPO_ROOT / "python"))
        from superintelligence.cli import SUPPORTED_COMMANDS  # noqa: PLC0415

        unlisted_aliases = set(declaration["python_unlisted_dispatch_aliases"])
        self.assertEqual(set(SUPPORTED_COMMANDS), python_names - unlisted_aliases)
        registered_names = {item["command"] for item in self.data["entrypoints"]["entrypoints"] if item["implementation_language"] == "python"}
        registered_names |= {
            alias
            for item in self.data["entrypoints"]["entrypoints"]
            if item["implementation_language"] == "python"
            for alias in item.get("aliases", [])
        }
        self.assertEqual(python_names | python_api_names, registered_names)
        zig_commands = (REPO_ROOT / "zig" / "src" / "commands.zig").read_text(encoding="utf-8")
        for command in zig_names:
            self.assertIn(f'"{command}"', zig_commands, command)

    def test_dependency_profiles_cover_required_boundaries(self):
        """No third-party/network exception is hidden in module declarations."""
        boundaries = self.data["dependency_boundaries"]
        forbidden_ids = {item["id"] for item in boundaries["forbidden_categories"]}
        self.assertTrue({"FORBID-NETWORK", "FORBID-CLOCK-RANDOM", "FORBID-THIRD-PARTY", "FORBID-ARBITRARY-EXEC"} <= forbidden_ids)
        for module in boundaries["modules"]:
            self.assertFalse(module["third_party"], module["id"])
            self.assertTrue(module["notes"])
        trusted = next(module for module in boundaries["modules"] if module["id"] == "MOD-PY-LOGIC")
        self.assertIn("不是沙箱", trusted["notes"])
        for exception in boundaries["active_bounded_exceptions"]:
            self.assertTrue(exception["limits"])

    def test_research_review_does_not_invent_benchmark_results(self):
        """The four experiments remain unverified until evidence is supplied."""
        plan = self.data["validation_plan"]
        self.assertEqual("planned_not_benchmarked", plan["execution_status"])
        review = self.data["entrypoints"]["research_review"]
        classes = review["conclusion_classes"]
        self.assertEqual({"verified", "partially_verified", "unverified", "falsified"}, set(classes))
        conclusions = {item["id"]: item for item in review["conclusions"]}
        self.assertEqual("unverified", conclusions["REVIEW-C03"]["class"])
        self.assertEqual("partially_verified", conclusions["REVIEW-C02"]["class"])
        limitations = self.data["entrypoints"]["known_limitations"]
        self.assertTrue(any("不是完整存储" in item["statement"] for item in limitations))


if __name__ == "__main__":
    unittest.main()
