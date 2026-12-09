"""SUP-30-06: rule layers 4-7 (phrase, POS, sentence, intent).

The fixtures are local and only describe the declarative extension layers.
They do not claim a production lexicon or execute any intent mapping.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from superintelligence.contracts import StableError  # noqa: E402
from superintelligence.segmentation import (  # noqa: E402
    compare_degree,
    compare_emotion,
    compare_range,
    compare_space_hierarchy,
    compare_value,
    segment,
    segment_stream,
)


def rule(rule_id, conditions, actions, *, layer=4, priority=100, version="2.0.0", **extra):
    """Build one enabled layer 4-7 rule with its versioned evidence."""
    return {
        "rule_id": rule_id,
        "conditions": conditions,
        "actions": actions,
        "priority": priority,
        "rule_version": version,
        **extra,
    }


def layer(number, rules, *, enabled=True, priority=0):
    """Wrap rules in one extended layer declaration."""
    return {"layer": number, "enabled": enabled, "priority": priority, "rules": list(rules)}


def document(*layers, version="2.0.0", source="sup-30-06-test"):
    """Build a version 2 rule document with the supplied layers."""
    return {"rules_version": version, "source": source, "layers": list(layers)}


def phrase_rule(rule_id, text="人工", span=(0, 4), **extra):
    """Build a layer 4 phrase mark rule."""
    return rule(
        rule_id, [{"op": "text_in", "values": [text]}],
        [{"op": "mark", "mark_type": "phrase", "span": list(span)}], **extra,
    )


class ExtendedRuleLayerTests(unittest.TestCase):
    """Cover layer gating, actions, ordering, idempotency and conflicts."""

    def assert_code(self, code, payload):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            segment(payload)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    def test_extended_layers_require_version_and_enabled_gate(self):
        no_version = {"layers": [layer(4, [])]}
        self.assert_code("SPEC_REQUIRED", {"text": "甲", "rules": no_version})
        old_version = document(layer(4, []), version="1.9.9")
        self.assert_code("SPEC_REQUIRED", {"text": "甲", "rules": old_version})
        missing_enabled = {"rules_version": "2.0.0", "layers": [{"layer": 4, "rules": []}]}
        self.assert_code("SPEC_REQUIRED", {"text": "甲", "rules": missing_enabled})
        bad_version = document(layer(4, []), version="two")
        self.assert_code("RULE_SET_INVALID", {"text": "甲", "rules": bad_version})
        unknown_layer = {"rules_version": "2.0.0", "layers": [layer(8, [], enabled=True)]}
        self.assert_code("RULE_SET_INVALID", {"text": "甲", "rules": unknown_layer})

    def test_layer4_phrase_annotation_does_not_change_tokens(self):
        text = "人工智能"
        baseline = segment({"text": text})
        result = segment({"text": text, "rules": document(layer(4, [phrase_rule("phrase.ai")]))})
        self.assertEqual(
            [(token["text"], token["start"], token["end"]) for token in baseline["tokens"]],
            [(token["text"], token["start"], token["end"]) for token in result["tokens"]],
        )
        phrase = result["phrases"][0]
        self.assertEqual({"start": 0, "end": 4}, phrase["span"])
        self.assertEqual("人工智能", phrase["text"])
        self.assertEqual(4, phrase["layer"])
        self.assertEqual("phrase.ai", phrase["rule_id"])
        self.assertEqual("mark", phrase["action"])
        self.assertEqual("2.0.0", phrase["rule_version"])
        self.assertEqual("sup-30-06-test", phrase["source"])

    def test_layer4_phrase_requires_rule_version(self):
        broken = document(layer(4, [{
            "rule_id": "phrase.no.version",
            "conditions": [{"op": "text_in", "values": ["人工"]}],
            "actions": [{"op": "mark", "mark_type": "phrase", "span": [0, 4]}],
        }]))
        self.assert_code("RULE_SET_INVALID", {"text": "人工智能", "rules": broken})

    def test_layer5_multi_label_pos_sorted_by_priority_then_label(self):
        rules = document(layer(5, [
            rule("pos.low", [{"op": "at_start"}], [{"op": "mark", "pos": ["动词", "名词"], "span": [0, 2]}], priority=10),
            rule("pos.high", [{"op": "at_start"}], [{"op": "mark", "pos": ["代词"], "span": [0, 2]}], priority=100),
        ]))
        result = segment({"text": "人工智能", "rules": rules})
        self.assertEqual(["pos.high", "pos.low"], [item["rule_id"] for item in result["pos_tags"]])
        self.assertEqual(["代词"], result["pos_tags"][0]["pos"])
        self.assertEqual(["动词", "名词"], result["pos_tags"][1]["pos"])

    def test_layer6_sentence_boundary_and_hit_evidence(self):
        rules = document(layer(6, [
            rule("sentence.one", [{"op": "at_start"}], [{"op": "boundary", "length": 2, "boundary_type": "sentence"}]),
        ]))
        result = segment({"text": "甲乙丙", "rules": rules})
        boundary = result["sentence_boundaries"][0]
        self.assertEqual({"start": 0, "end": 2}, boundary["span"])
        self.assertEqual("boundary", boundary["action"])
        self.assertEqual(6, boundary["layer"])
        hit = result["rule_hits"][0]
        self.assertEqual({"start": 0, "end": 2}, hit["span"])
        self.assertEqual("boundary", hit["action"])
        self.assertEqual(100, hit["priority"])
        self.assertEqual("2.0.0", hit["rule_version"])
        self.assertEqual("sup-30-06-test", hit["source"])

    def test_layer7_intent_is_candidate_only(self):
        text = "查询天气"
        rules = document(layer(7, [
            rule("intent.query", [{"op": "text_in", "values": ["查询"]}], [{
                "op": "mark", "mark_type": "intent", "mark": "query", "span": [0, 2],
                "mapping": {"kind": "readonly_projection"},
            }]),
        ]))
        result = segment({"text": text, "rules": rules})
        intent = result["intent_candidates"][0]
        self.assertEqual("query", intent["mark"])
        self.assertEqual("intent", intent["mark_type"])
        self.assertEqual({"kind": "readonly_projection"}, intent["mapping"])
        # Read-only: the intent layer does not rewrite tokens or add marks.
        baseline = segment({"text": text})
        self.assertEqual([token["text"] for token in baseline["tokens"]], [token["text"] for token in result["tokens"]])
        self.assertNotIn("marks", result["tokens"][0])

    def test_rule_application_order_is_layer_then_priority_then_rule_id(self):
        rules = document(
            layer(4, [
                rule("b4", [{"op": "at_start"}], [{"op": "mark", "mark_type": "phrase", "span": [0, 1]}], priority=1),
                rule("a4", [{"op": "at_start"}], [{"op": "mark", "mark_type": "phrase", "span": [0, 1]}], priority=1),
            ]),
            layer(5, [
                rule("low5", [{"op": "at_start"}], [{"op": "mark", "pos": ["名词"], "span": [0, 1]}], priority=10),
                rule("high5", [{"op": "at_start"}], [{"op": "mark", "pos": ["动词"], "span": [0, 1]}], priority=100),
            ]),
        )
        result = segment({"text": "甲", "rules": rules})
        self.assertEqual(["a4", "b4", "high5", "low5"], [hit["rule_id"] for hit in result["rule_hits"]])

    def test_stop_on_match_suppresses_later_extended_rules(self):
        rules = document(
            layer(4, [rule("first", [{"op": "at_start"}], [{"op": "mark", "mark_type": "phrase", "span": [0, 1]}], stop_on_match=True)]),
            layer(5, [rule("second", [{"op": "at_start"}], [{"op": "mark", "pos": ["名词"], "span": [0, 1]}])]),
        )
        result = segment({"text": "甲", "rules": rules})
        self.assertEqual(["first"], [hit["rule_id"] for hit in result["rule_hits"]])
        self.assertEqual([], result["pos_tags"])

    def test_duplicate_extended_hit_is_idempotent(self):
        duplicate = phrase_rule("phrase.same", text="甲乙", span=(0, 2))
        rules = document(layer(4, [duplicate, dict(duplicate)]))
        result = segment({"text": "甲乙", "rules": rules})
        self.assertEqual(1, len(result["phrases"]))
        self.assertEqual(1, len(result["rule_hits"]))

    def test_conflicting_sentence_boundary_lower_layer_wins(self):
        rules = document(
            layer(6, [rule("sentence.low", [{"op": "at_start"}], [{"op": "boundary", "length": 2, "boundary_type": "sentence"}])]),
            layer(7, [rule("sentence.high", [{"op": "at_start"}], [{"op": "boundary", "length": 3, "boundary_type": "sentence"}])]),
        )
        result = segment({"text": "甲乙丙", "rules": rules})
        self.assertEqual(["sentence.low"], [item["rule_id"] for item in result["sentence_boundaries"]])
        self.assertEqual("lower_layer_boundary_wins", result["suppressed_rules"][0]["reason"])
        self.assertEqual("sentence.high", result["suppressed_rules"][0]["rule_id"])
        self.assertEqual("sentence.low", result["suppressed_rules"][0]["winner_rule_id"])

    def test_disabled_extended_layer_is_skipped(self):
        rules = document(layer(4, [phrase_rule("phrase.disabled")], enabled=False))
        result = segment({"text": "人工智能", "rules": rules})
        self.assertEqual([], result["phrases"])
        self.assertEqual([], result["rule_hits"])

    def test_extended_span_out_of_bounds_rejected(self):
        rules = document(layer(4, [phrase_rule("phrase.bad", span=(0, 99))]))
        self.assert_code("RULE_BOUNDARY_OUT_OF_BOUNDS", {"text": "人工智能", "rules": rules})

    def test_extended_mark_span_is_relative_to_match_position(self):
        rules = document(layer(4, [phrase_rule("phrase.weather", text="天气", span=(0, 2))]))
        result = segment({"text": "查询天气", "rules": rules})
        self.assertEqual({"start": 2, "end": 4}, result["phrases"][0]["span"])
        self.assertEqual("天气", result["phrases"][0]["text"])

    def test_streaming_extended_annotations_use_global_offsets(self):
        rules = document(layer(4, [phrase_rule("phrase.ai")]))
        streamed = segment_stream({"text": "", "rules": rules}, ["人工", "智能"])
        self.assertEqual([{"start": 0, "end": 4}], [item["span"] for item in streamed["phrases"]])
        self.assertEqual("人工智能", streamed["phrases"][0]["text"])
        self.assertEqual({"start": 0, "end": 4}, streamed["rule_hits"][0]["span"])

    def test_legacy_layers_keep_their_original_behavior(self):
        legacy = {"layers": [{
            "layer": 1, "enabled": True,
            "rules": [{
                "rule_id": "legacy.mark", "priority": 100,
                "conditions": [{"op": "at_start"}],
                "actions": [{"op": "mark", "mark": "directive"}],
            }],
        }]}
        result = segment({"text": "甲", "rules": legacy})
        self.assertEqual(["directive"], result["tokens"][0]["marks"])
        self.assertNotIn("phrases", result)
        self.assertNotIn("pos_tags", result)


class UnitLinkTests(unittest.TestCase):
    """Cover SUP-30-11 prev/current/next links for declared containers."""

    def assert_code(self, code, payload):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            segment(payload)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    def test_token_links_cover_chain_and_do_not_assert_causality(self):
        result = segment({
            "text": "甲乙丙",
            "return_options": {"unit_links": {"level": "token"}},
        })
        unit_links = result["unit_links"]
        self.assertEqual("token", unit_links["level"])
        self.assertEqual(3, unit_links["unit_count"])
        self.assertEqual([None, "tok-0-1", "tok-1-2"], [link["prev"] for link in unit_links["links"]])
        self.assertEqual(["tok-1-2", "tok-2-3", None], [link["next"] for link in unit_links["links"]])
        for index, link in enumerate(unit_links["links"]):
            self.assertEqual(index, link["index"])
            self.assertEqual("adjacent", link["link_type"])
            self.assertTrue(link["directed"])
            self.assertFalse(link["causal"])
            self.assertEqual(link["unit_id"], link["current"])
            self.assertEqual({"start": link["text_span"]["start"], "end": link["text_span"]["end"]}, link["evidence"]["input_span"])

    def test_sentence_links_follow_confirmed_sentence_boundaries(self):
        result = segment({
            "text": "甲。乙。",
            "return_options": {"unit_links": {"level": "sentence"}},
        })
        unit_links = result["unit_links"]
        self.assertEqual(2, unit_links["unit_count"])
        self.assertEqual(["s1", "s2"], [link["unit_id"] for link in unit_links["links"]])
        self.assertEqual([None, "s1"], [link["prev"] for link in unit_links["links"]])
        self.assertEqual(["s2", None], [link["next"] for link in unit_links["links"]])

    def test_phrase_links_use_layer_four_spans(self):
        rules = document(layer(4, [
            rule("phrase.ren", [{"op": "text_in", "values": ["人工"]}], [{"op": "mark", "mark_type": "phrase", "span": [0, 4]}]),
            rule("phrase.weather", [{"op": "text_in", "values": ["天气"]}], [{"op": "mark", "mark_type": "phrase", "span": [0, 2]}]),
        ]))
        result = segment({
            "text": "人工智能天气", "rules": rules,
            "return_options": {"unit_links": {"level": "phrase"}},
        })
        unit_links = result["unit_links"]
        self.assertEqual(2, unit_links["unit_count"])
        self.assertEqual([{"start": 0, "end": 4}, {"start": 4, "end": 6}], [link["text_span"] for link in unit_links["links"]])
        self.assertEqual("phrase.ren", unit_links["links"][0]["evidence"]["rule_id"])
        self.assertEqual("phrase.weather", unit_links["links"][1]["evidence"]["rule_id"])

    def test_step_links_use_explicit_task_step_evidence(self):
        result = segment({
            "text": "甲乙",
            "return_options": {"unit_links": {"level": "step", "steps": [
                {"step_id": "s1", "text_span": [0, 1]},
                {"step_id": "s2", "text_span": [1, 2]},
            ]}},
        })
        unit_links = result["unit_links"]
        self.assertEqual(["s1", "s2"], [link["unit_id"] for link in unit_links["links"]])
        self.assertEqual(["s1", "s2"], [link["evidence"]["task_step_id"] for link in unit_links["links"]])
        self.assertEqual([None, "s1"], [link["prev"] for link in unit_links["links"]])

    def test_step_level_requires_a_declared_container(self):
        self.assert_code("TARGET_NOT_FOUND", {
            "text": "甲", "return_options": {"unit_links": {"level": "step"}},
        })

    def test_ambiguous_nearest_neighbour_is_null_with_warning(self):
        result = segment({
            "text": "甲乙丙",
            "return_options": {"unit_links": {"level": "step", "steps": [
                {"step_id": "s1", "text_span": [0, 1]},
                {"step_id": "s2", "text_span": [1, 2]},
                {"step_id": "s3", "text_span": [1, 2]},
            ]}},
        })
        unit_links = result["unit_links"]
        self.assertIsNone(unit_links["links"][0]["next"])
        self.assertEqual("TARGET_AMBIGUOUS", unit_links["warnings"][0]["code"])
        self.assertIn("TARGET_AMBIGUOUS", [warning["code"] for warning in result["warnings"]])

    def test_links_have_no_cycles_or_dangling_references(self):
        result = segment({
            "text": "甲乙丙",
            "return_options": {"unit_links": {"level": "token"}},
        })
        links = result["unit_links"]["links"]
        identifiers = {link["unit_id"] for link in links}
        for index, link in enumerate(links):
            self.assertNotEqual(link["current"], link["prev"])
            self.assertNotEqual(link["current"], link["next"])
            for reference in (link["prev"], link["next"]):
                if reference is not None:
                    self.assertIn(reference, identifiers)
                    expected = links[index - 1]["unit_id"] if reference == link["prev"] else links[index + 1]["unit_id"]
                    self.assertEqual(expected, reference)


class SpaceHierarchyTests(unittest.TestCase):
    """Cover SUP-30-12 hierarchy, degree, range, value and emotion rules."""

    def assert_code(self, code, function, *args, **kwargs):
        """Assert a stable business error code."""
        with self.assertRaises(StableError) as caught:
            function(*args, **kwargs)
        self.assertEqual(code, caught.exception.code)
        return caught.exception

    def test_mu_lin_sen_relations(self):
        hierarchy = {"nodes": {"木": {"parent": "林"}, "林": {"parent": "森"}, "森": {}}}
        self.assertEqual("smaller", compare_space_hierarchy("木", "森", hierarchy)["relation"])
        self.assertEqual("larger", compare_space_hierarchy("森", "林", hierarchy)["relation"])
        self.assertEqual("smaller", compare_space_hierarchy("木", "林", hierarchy)["relation"])
        self.assertEqual("same", compare_space_hierarchy("林", "林", hierarchy)["relation"])

    def test_unrelated_nodes_are_incomparable(self):
        result = compare_space_hierarchy("木", "石", {"nodes": {"木": {}, "石": {}}})
        self.assertEqual("incomparable", result["relation"])
        self.assertEqual([], result["conflicts"])

    def test_missing_node_reports_partial_hierarchy(self):
        result = compare_space_hierarchy("木", "未知", {"nodes": {"木": {"parent": "林"}, "林": {}}})
        self.assertEqual("incomparable", result["relation"])
        self.assertTrue(result["partial"])
        self.assertEqual("HIERARCHY_PARTIAL", result["warnings"][0]["code"])

    def test_hierarchy_cycle_is_invalid(self):
        hierarchy = {"nodes": {"木": {"parent": "林"}, "林": {"parent": "木"}}}
        self.assert_code("HIERARCHY_INVALID", compare_space_hierarchy, "木", "林", hierarchy)

    def test_multi_parent_chains_must_agree(self):
        hierarchy = {"nodes": {
            "木": {"parents": ["林", "草"]},
            "林": {"parent": "森"},
            "草": {"parent": "森"},
            "森": {},
        }}
        result = compare_space_hierarchy("木", "林", hierarchy)
        self.assertEqual("incomparable", result["relation"])
        self.assertGreaterEqual(len(result["conflicts"]), 1)

    def test_cross_axis_is_incomparable(self):
        hierarchy = {"nodes": {"木": {"axis": "x"}, "森": {"axis": "y"}}}
        result = compare_space_hierarchy("木", "森", hierarchy)
        self.assertEqual("incomparable", result["relation"])
        self.assertEqual("cross_axis", result["reason"])

    def test_degree_buckets_are_ordered_not_multiplied(self):
        result = compare_degree("有点", "很")
        self.assertEqual(1, result["left"]["bucket"])
        self.assertEqual(3, result["right"]["bucket"])
        self.assertEqual("smaller", result["relation"])
        self.assertIsNone(result["multiplier"])
        self.assert_code("SPEC_REQUIRED", compare_degree, "有点", "没声明")

    def test_range_containment_and_partial_overlap(self):
        smaller = compare_range([1, 3], [0, 5])
        self.assertEqual("smaller", smaller["relation"])
        larger = compare_range([0, 5], [1, 3])
        self.assertEqual("larger", larger["relation"])
        partial = compare_range([0, 3], [2, 5])
        self.assertEqual("incomparable", partial["relation"])
        self.assertEqual({"start": 2, "end": 3}, partial["overlap"])
        self.assertEqual("same", compare_range([1, 2], [1, 2])["relation"])

    def test_value_mapping_uses_integer_sign(self):
        self.assertEqual("larger", compare_value("好", "坏")["relation"])
        self.assertEqual("smaller", compare_value("未知", "好")["relation"])
        self.assert_code("SPEC_REQUIRED", compare_value, "好", "没声明")

    def test_emotion_keeps_valence_and_intensity_separate(self):
        result = compare_emotion({"valence": 2, "intensity": 1}, {"valence": 1, "intensity": 3})
        self.assertEqual("larger", result["components"]["valence"]["relation"])
        self.assertEqual("smaller", result["components"]["intensity"]["relation"])
        self.assertIsNone(result["combined_score"])


if __name__ == "__main__":
    unittest.main()
