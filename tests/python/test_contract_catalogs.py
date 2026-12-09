"""Executable checks for versioned object/command/effect contracts and dependencies.

These tests validate shared data only.  They deliberately do not claim that the
runtime has wired every command or host effect to the catalog.
"""
from __future__ import annotations

import ast
import json
import sys
import unittest
from pathlib import Path
from typing import Any, Iterator

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
sys.path.insert(0, str(PYTHON_ROOT))

from superintelligence.validation import (  # noqa: E402
    SCHEMA_DIR,
    SUPPORTED_KEYWORDS,
    load_schema,
    validate,
    validate_named,
)

SPEC_DIR = REPO_ROOT / "shared" / "spec"
PY_PACKAGE = PYTHON_ROOT / "superintelligence"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def walk(value: Any, path: str = "$") -> Iterator[tuple[Any, str]]:
    yield value, path
    if isinstance(value, dict):
        for key in sorted(value):
            yield from walk(value[key], f"{path}/{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from walk(item, f"{path}/{index}")


class SchemaAndExampleTests(unittest.TestCase):
    """Every named schema has positive and negative examples in the old format."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.examples = read_json(SCHEMA_DIR / "contract_examples.json")
        cls.by_schema = {group["schema"]: group for group in cls.examples["cases"]}
        cls.schema_paths = sorted(SCHEMA_DIR.glob("*.schema.json"))
        cls.schema_names = {path.name.removesuffix(".schema.json") for path in cls.schema_paths}

    def test_every_schema_has_positive_and_negative_examples(self) -> None:
        self.assertEqual(self.schema_names, set(self.by_schema))
        for name in sorted(self.schema_names):
            with self.subTest(schema=name):
                group = self.by_schema[name]
                self.assertTrue(group["valid"], name)
                self.assertTrue(group["invalid"], name)
                for case in group["valid"]:
                    report = validate_named(case["value"], name)
                    self.assertTrue(report.valid, (name, case["name"], report.errors))
                for case in group["invalid"]:
                    report = validate_named(case["value"], name)
                    self.assertFalse(report.valid, (name, case["name"]))
                    self.assertEqual(case["code"], report[0]["code"], (name, case["name"], report.errors))
                    self.assertEqual(case["path"], report[0]["path"], (name, case["name"], report.errors))

    def test_schemas_use_only_supported_subset_and_no_refs(self) -> None:
        def check_node(node: Any, location: str, path_name: str) -> None:
            if not isinstance(node, dict):
                return
            unsupported = set(node) - SUPPORTED_KEYWORDS
            self.assertEqual(set(), unsupported, (path_name, location, unsupported))
            for name, child in node.get("properties", {}).items():
                check_node(child, f"{location}/properties/{name}", path_name)
            if isinstance(node.get("items"), dict):
                check_node(node["items"], f"{location}/items", path_name)
            if isinstance(node.get("additionalProperties"), dict):
                check_node(node["additionalProperties"], f"{location}/additionalProperties", path_name)
            for combinator in ("oneOf", "anyOf"):
                for index, child in enumerate(node.get(combinator, [])):
                    check_node(child, f"{location}/{combinator}/{index}", path_name)

        for path in self.schema_paths:
            schema = read_json(path)
            self.assertNotIn("$ref", path.read_text(encoding="utf-8"), path.name)
            check_node(schema, "$", path.name)

    def test_required_object_families_are_present(self) -> None:
        expected = {
            "knowledge-record", "rule-record", "logic-record", "memory-record",
            "commit-log", "event-record", "spacetime-event", "spacetime-checkpoint",
            "command-request", "effect-request", "effect-receipt", "envelope", "task",
        }
        self.assertTrue(expected <= self.schema_names, expected - self.schema_names)


class CommandEventCatalogTests(unittest.TestCase):
    """Command/event tables cover entrypoints and all mappings resolve."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = read_json(SPEC_DIR / "command_events.json")
        cls.entrypoints = read_json(SPEC_DIR / "entrypoints.json")["entrypoints"]
        cls.errors = set(read_json(SPEC_DIR / "error_catalog.json")["codes"])
        cls.commands = cls.catalog["commands"]
        cls.events = cls.catalog["events"]
        cls.kind_map = cls.catalog["kind_payload_map"]

    def test_command_coverage_includes_every_python_name_and_alias(self) -> None:
        expected: dict[str, str] = {}
        for entrypoint in self.entrypoints:
            if entrypoint["implementation_language"] != "python":
                continue
            expected[entrypoint["command"]] = entrypoint["id"]
            for alias in entrypoint.get("aliases", []):
                expected[alias] = entrypoint["id"]
        actual = {item["command"]: item for item in self.commands}
        self.assertEqual(set(expected), set(actual))
        self.assertEqual(len(actual), len(self.commands), "duplicate command rows")
        for name, entrypoint_id in expected.items():
            self.assertEqual(entrypoint_id, actual[name]["entrypoint_id"], name)

    def test_command_fields_examples_and_error_codes_are_executable(self) -> None:
        for command in self.commands:
            name = command["command"]
            with self.subTest(command=name):
                self.assertEqual("1.0.0", command["schema_version"])
                field_names = [field["name"] for field in command["fields"]]
                self.assertEqual(len(field_names), len(set(field_names)))
                self.assertEqual(set(field_names), set(command["payload_schema"]["properties"]))
                self.assertEqual(set(command["required"]), set(command["payload_schema"]["required"]))
                self.assertTrue(set(command["required"]) <= set(field_names))
                for group in command["one_of_groups"]:
                    self.assertTrue(group)
                    self.assertTrue(set(group) <= set(field_names))
                self.assertTrue(command["examples"]["valid"])
                self.assertTrue(command["examples"]["invalid"])
                for code in command["error_codes"]:
                    self.assertIn(code, self.errors, (name, code))
                self.assertEqual(
                    {"success", "waiting", "failure", "cancelled", "duplicate", "late"},
                    set(command["outcome_matrix"]), name,
                )
                for outcome_name, outcome in command["outcome_matrix"].items():
                    self.assertIn("applicable", outcome, (name, outcome_name))
                    self.assertTrue(outcome["expected"], (name, outcome_name))
                for case in command["examples"]["valid"]:
                    report = validate(case["value"], command["payload_schema"])
                    self.assertTrue(report.valid, (name, case["name"], report.errors))
                for case in command["examples"]["invalid"]:
                    report = validate(case["value"], command["payload_schema"])
                    self.assertFalse(report.valid, (name, case["name"]))
                    matching = [
                        issue for issue in report.errors
                        if issue["code"] == case["code"] and issue["path"] == case["path"]
                    ]
                    self.assertTrue(matching, (name, case["name"], case, report.errors))

    def test_event_payloads_and_delivery_matrix_cover_every_event(self) -> None:
        by_name = {item["event_type"]: item for item in self.events}
        self.assertEqual(len(by_name), len(self.events))
        matrix = self.catalog["event_delivery_matrix"]
        self.assertEqual(set(by_name), {item["event_type"] for item in matrix})
        for event_type, event in by_name.items():
            with self.subTest(event=event_type):
                self.assertTrue(event["fields"])
                self.assertTrue(event["examples"]["valid"])
                self.assertTrue(event["examples"]["invalid"])
                semantics = event["delivery_semantics"]
                for key in ("success", "waiting", "failure", "cancelled", "duplicate", "late", "ordering"):
                    self.assertTrue(semantics[key], (event_type, key))
                for case in event["examples"]["valid"]:
                    self.assertTrue(validate(case["value"], event["payload_schema"]).valid)
                for case in event["examples"]["invalid"]:
                    report = validate(case["value"], event["payload_schema"])
                    self.assertFalse(report.valid)
                    self.assertTrue(any(
                        issue["code"] == case["code"] and issue["path"] == case["path"]
                        for issue in report.errors
                    ), report.errors)

    def test_requirement_and_decision_references_resolve(self) -> None:
        inventory = read_json(REPO_ROOT / "shared" / "task_inventory.json")
        requirements = {item["id"] for item in inventory["parents"]}
        requirements |= {
            item["id"]
            for items in inventory["special"].values()
            for item in items
        }
        for command in self.commands:
            for requirement_id in command.get("requirement_refs", []):
                self.assertIn(requirement_id, requirements, command["command"])
        effect_catalog = read_json(SPEC_DIR / "effect_catalog.json")
        self.assertIn(effect_catalog["requirement_id"], requirements)
        for value, location in walk(self.catalog):
            if isinstance(value, str) and location.endswith("/decision_refs"):
                self.fail(f"unexpected scalar decision reference at {location}")

    def test_no_empty_leaf_strings_or_remote_schema_refs(self) -> None:
        for document_name, document in (
            ("command_events", self.catalog),
            ("effect_catalog", read_json(SPEC_DIR / "effect_catalog.json")),
        ):
            for value, location in walk(document):
                if isinstance(value, str):
                    if value == "" and location.endswith("/path"):
                        continue  # "" is the RFC 6901 root pointer.
                    self.assertTrue(value.strip(), (document_name, location))
                if isinstance(value, dict):
                    self.assertNotIn("$ref", value, (document_name, location))

    def test_kind_payload_ids_and_schema_references_are_complete(self) -> None:
        entrypoint_ids = {item["id"] for item in self.entrypoints}
        kinds = set()
        for mapping in self.kind_map:
            kind = mapping["kind"]
            self.assertNotIn(kind, kinds, f"duplicate kind mapping {kind}")
            kinds.add(kind)
            self.assertIn(mapping["schema_version"], {"1.0.0"})
            if "entrypoint_id" in mapping:
                self.assertIn(mapping["entrypoint_id"], entrypoint_ids)
                self.assertTrue(mapping["command"])
            if "schema_name" in mapping:
                load_schema(mapping["schema_name"])
                self.assertIn(mapping["validation_pointer"], {"/", "/payload"})
            else:
                self.assertEqual("/payload", mapping["validation_pointer"])
                self.assertIsInstance(mapping["payload_schema"], dict)
                self.assertNotIn("$ref", json.dumps(mapping["payload_schema"]))
        for mapping in self.kind_map:
            reference = mapping["example_ref"]
            if reference.startswith("command:"):
                name = reference.split(":", 1)[1].removesuffix(":valid")
                command = next(item for item in self.commands if item["command"] == name)
                self.assertTrue(any(case["name"] == f"{name}-valid" for case in command["examples"]["valid"]))
            elif reference.startswith("event:"):
                name = reference.split(":", 1)[1].removesuffix(":valid")
                event = next(item for item in self.events if item["event_type"] == name)
                self.assertTrue(any(case["name"] == f"{name}-valid" for case in event["examples"]["valid"]))
            elif reference.startswith("schema:"):
                name = reference.split(":", 1)[1].removesuffix(":valid")
                example_groups = {group["schema"] for group in read_json(SCHEMA_DIR / "contract_examples.json")["cases"]}
                self.assertIn(name, example_groups)
            else:
                self.fail(f"unresolved example_ref {reference}")
        expected_command_kinds = {item["command"] for item in self.commands}
        expected_event_kinds = {item["event_type"] for item in self.events}
        self.assertTrue(expected_command_kinds <= kinds)
        self.assertTrue(expected_event_kinds <= kinds)
        for family in (
            "knowledge.record", "rule.record", "logic.record", "memory.record",
            "task.submission_fact", "event.record", "spacetime.event",
            "spacetime.checkpoint", "effect.request", "effect.receipt",
        ):
            self.assertIn(family, kinds)

    def test_six_outcome_examples_validate(self) -> None:
        outcomes = self.catalog["outcome_examples"]
        self.assertEqual(
            {"success", "waiting", "failure", "cancelled", "duplicate", "late"},
            {item["scenario"] for item in outcomes},
        )
        for outcome in outcomes:
            if "schema_name" in outcome:
                report = validate_named(outcome["instance"], outcome["schema_name"])
            else:
                report = validate(outcome["instance"], outcome["schema"])
            self.assertTrue(report.valid, (outcome["name"], report.errors))

    def test_migration_vectors_produce_valid_targets_and_old_shape_is_not_accepted(self) -> None:
        vectors = self.catalog["migration_vectors"]
        self.assertGreaterEqual(len(vectors), 3)
        ids = set()
        for vector in vectors:
            self.assertNotIn(vector["id"], ids)
            ids.add(vector["id"])
            schema = load_schema(vector["to_schema"])
            self.assertTrue(validate(vector["projection"], schema).valid, vector["id"])
            self.assertFalse(validate(vector["input"], schema).valid, vector["id"])
            self.assertTrue(vector["rules"])
            self.assertTrue(vector["defaults_applied"])
        conventions = self.catalog["conventions"]
        for key in ("unknown_fields", "defaults", "versions", "migration", "id_references"):
            self.assertIn(key, conventions)
        self.assertIn("default", conventions["defaults"]["validation_behavior"])


class EffectCatalogTests(unittest.TestCase):
    """Each host effect has stable identity, I/O, outcomes and error codes."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = read_json(SPEC_DIR / "effect_catalog.json")
        cls.effects = cls.catalog["effects"]
        cls.errors = set(read_json(SPEC_DIR / "error_catalog.json")["codes"])

    def test_required_effect_types_and_aliases(self) -> None:
        types = {item["effect_type"] for item in self.effects}
        required = {
            "read_block", "append", "commit", "external_understand", "search",
            "request_decision", "record_event", "knowledge_supplement",
        }
        self.assertTrue(required <= types, required - types)
        aliases: dict[str, str] = {}
        for effect in self.effects:
            self.assertNotIn(effect["effect_type"], aliases)
            aliases[effect["effect_type"]] = effect["id"]
            for alias in effect["aliases"]:
                self.assertNotIn(alias, aliases, f"duplicate effect alias {alias}")
                aliases[alias] = effect["id"]

    def test_effect_io_requests_and_outcomes_are_valid(self) -> None:
        for effect in self.effects:
            with self.subTest(effect=effect["effect_type"]):
                for side in ("input", "output"):
                    contract = effect[side]
                    names = [field["name"] for field in contract["fields"]]
                    self.assertEqual(len(names), len(set(names)))
                    self.assertEqual(set(names), set(contract["schema"]["properties"]))
                    self.assertTrue(validate(contract["example"], contract["schema"]).valid, side)
                request = effect["request_example"]
                self.assertTrue(validate_named(request, "effect-request").valid)
                self.assertEqual(effect["effect_type"], request["effect_type"])
                self.assertTrue(request["idempotency_key"])
                self.assertEqual(request["details"], effect["input"]["example"])
                identity = effect["idempotency"]
                for key in ("scope", "request_fingerprint", "same_key_same_content", "same_key_different_content", "unknown_recovery"):
                    self.assertTrue(identity[key])
                self.assertEqual(
                    {"success", "failure", "unknown", "cancelled"}, set(effect["outcomes"])
                )
                for outcome in effect["outcomes"].values():
                    self.assertTrue(outcome["core_behavior"])
                    self.assertTrue(outcome["duplicate"])
                    self.assertTrue(outcome["late"])
                    self.assertTrue(outcome["status_query"])
                    for code in outcome["stable_error_codes"]:
                        self.assertIn(code, self.errors)
                for code in effect["stable_error_codes"]:
                    self.assertIn(code, self.errors)


class DependencyAuditTests(unittest.TestCase):
    """Machine-executable Python module/import registry and bounded exceptions."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = read_json(SPEC_DIR / "dependency_boundaries.json")
        cls.profiles = {item["id"]: item for item in cls.data["standard_profiles"]}
        cls.modules = [item for item in cls.data["modules"] if item["language"] in {"python", "python_test"}]
        cls.production_count = sum(item["language"] == "python" for item in cls.modules)
        cls.by_path = {item["path"]: item for item in cls.modules}
        cls.by_id = {item["id"]: item for item in cls.data["modules"]}
        cls.rules = cls.data["static_audit_rules"]["python"]

    def allowed_roots(self, profile_id: str) -> set[str]:
        profile = self.profiles[profile_id]
        roots = set(profile["allowed_import_roots"])
        if profile.get("extends"):
            roots |= self.allowed_roots(profile["extends"])
        return roots

    @staticmethod
    def module_name(path: Path) -> str:
        return f"python/superintelligence/{path.name}"

    def actual_imports(self, path: Path) -> tuple[set[str], set[str]]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        roots: set[str] = set()
        internal: set[str] = set()
        stems = {candidate.stem for candidate in PY_PACKAGE.glob("*.py")}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith("superintelligence."):
                        internal.add(alias.name.split(".")[1])
                    elif alias.name == "superintelligence":
                        internal.add("__init__")
                    else:
                        roots.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    if node.module:
                        internal.add(node.module.split(".")[0])
                    else:
                        internal.update(alias.name for alias in node.names if alias.name in stems)
                elif node.module and node.module.startswith("superintelligence"):
                    parts = node.module.split(".")
                    if len(parts) > 1:
                        internal.add(parts[1])
                    else:
                        internal.update(alias.name for alias in node.names if alias.name in stems)
                elif node.module:
                    roots.add(node.module.split(".")[0])
        return roots, internal

    def test_all_python_modules_are_registered_once(self) -> None:
        expected = {
            f"python/superintelligence/{path.name}"
            for path in PY_PACKAGE.glob("*.py")
        }
        expected |= {
            f"tests/python/{path.name}"
            for path in (REPO_ROOT / "tests" / "python").glob("test_*.py")
        }
        self.assertEqual(expected, set(self.by_path))
        self.assertEqual(len(self.by_path), len(self.modules), "duplicate Python module path")
        for module in self.modules:
            self.assertTrue((REPO_ROOT / module["path"]).is_file(), module["path"])
            self.assertFalse(module["third_party"])
            self.assertTrue(module["io_permission"])
            self.assertTrue(module["notes"])

    def test_actual_imports_match_profiles_and_declared_internal_edges(self) -> None:
        forbidden = set(self.rules["forbidden_import_roots"])
        for relative in sorted(self.by_path):
            path = REPO_ROOT / relative
            module = self.by_path[relative]
            roots, internal = self.actual_imports(path)
            allowed = set(module.get("allowed_import_roots", []))
            allowed_forbidden = set(module.get("allowed_forbidden_import_roots", []))
            allowed |= allowed_forbidden
            for profile_id in module["standard_profile_refs"]:
                allowed |= self.allowed_roots(profile_id)
            self.assertEqual(set(), roots - allowed, (relative, sorted(roots - allowed)))
            if module["language"] == "python":
                exception_id = module.get("forbidden_import_exception")
                if allowed_forbidden:
                    exception = next(
                        item for item in self.data["active_bounded_exceptions"]
                        if item["id"] == exception_id
                    )
                    self.assertIn(module["id"], exception["module_refs"])
                self.assertEqual(set(), (roots & forbidden) - allowed_forbidden, (relative, sorted(roots & forbidden)))
            expected_internal = {
                self.by_id[ref]["path"].rsplit("/", 1)[-1].removesuffix(".py")
                for ref in module["internal_module_refs"]
                if self.by_id[ref]["language"] == "python"
            }
            if module["language"] == "python":
                self.assertEqual(expected_internal, internal, relative)
            else:
                self.assertTrue(expected_internal <= internal, relative)
            self.assertEqual(sorted(roots), module["observed_import_roots"], relative)

    def test_forbidden_ast_calls_are_covered_by_bounded_module_exceptions(self) -> None:
        exceptions = {item["id"]: item for item in self.data["active_bounded_exceptions"]}
        for rule in self.rules["forbidden_ast_calls"]:
            allowed_modules: set[str] = set()
            for exception_id in rule["exception_refs"]:
                exception = exceptions[exception_id]
                allowed_modules.update(exception["module_refs"])
            for path in sorted(PY_PACKAGE.glob("*.py")):
                module_id = self.by_path[f"python/superintelligence/{path.name}"]["id"]
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    if not isinstance(node, ast.Call):
                        continue
                    function = node.func
                    if isinstance(function, ast.Name):
                        name = function.id
                    elif isinstance(function, ast.Attribute):
                        parts = []
                        current: ast.AST | None = function
                        while isinstance(current, ast.Attribute):
                            parts.append(current.attr)
                            current = current.value
                        if isinstance(current, ast.Name):
                            parts.append(current.id)
                        name = ".".join(reversed(parts))
                    else:
                        continue
                    if name in rule["names"] and rule["policy"] == "deny":
                        self.fail(f"{rule['rule_id']} forbidden {name} in {path.name}")
                    if name in rule["names"] and module_id not in allowed_modules:
                        self.fail(f"{rule['rule_id']} unapproved {name} in {path.name}")

    def test_exception_and_adr_references_resolve_without_erasing_violations(self) -> None:
        decisions = {item["id"] for item in read_json(SPEC_DIR / "adr.json")["adrs"]}
        responsibilities = {item["id"] for item in read_json(SPEC_DIR / "adr.json")["responsibility_index"]}
        local_decisions = {item["id"] for item in self.data.get("local_dependency_decisions", [])}
        known_decisions = decisions | responsibilities | local_decisions
        for exception in self.data["active_bounded_exceptions"]:
            self.assertTrue(exception["limits"])
            self.assertTrue(exception["reason"])
            self.assertTrue(set(exception["module_refs"]) <= set(self.by_id))
            self.assertTrue(set(exception.get("decision_refs", [])) <= known_decisions, exception["id"])
        for decision in self.data.get("local_dependency_decisions", []):
            self.assertTrue(decision["reason"])
            self.assertTrue(decision["review_condition"])
            self.assertTrue(set(decision["scope"]) <= set(self.by_id) if isinstance(decision["scope"], list) else decision["scope"] in self.by_id)
            self.assertTrue(set(decision["decision_refs"]) <= known_decisions)
        self.assertIn("static_audit_rules", self.data)
        self.assertTrue(self.rules["fail_on_unregistered_module"])
        self.assertTrue(self.rules["fail_on_unapproved_import_root"])


if __name__ == "__main__":
    unittest.main()
