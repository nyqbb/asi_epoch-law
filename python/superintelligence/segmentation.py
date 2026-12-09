"""Deterministic baseline segmentation (SEG-D01 through SEG-D18 subset).

The implementation retains every dictionary candidate at a position.  It
does not enable global path scoring, undeclared rule layers, implicit POS
selection or automatic new-word activation.  Those cases produce warnings,
``SPEC_REQUIRED`` or a stable validation error instead of invented behavior.
"""
from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from .contracts import (
    UINT64_MAX,
    StableError,
    canonical_json,
    checked_add,
    codepoint_offsets,
    content_hash,
    integer,
)
from .business_store import open_store
from .util import int_or_string, positive_int, require_array, require_object, require_string

DEFAULT_SYMBOLS = set(
    "。，、；：？！.,;:!?/＼\\｜|（）【】〔〕［］｛｝《》〈〉()[]{}<>“”‘’「」『』\"'«»‹›…—–～~·・•※§¶†‡"
)
COMMON_VARIABLES = {
    "schema_version", "kind", "prompt_id", "prompt_version", "task_id", "run_id",
    "step_id", "attempt", "user_input", "context_json", "feedback_json", "output_schema",
}
ALLOWED_CONDITION_OPS = {"char_in", "text_in", "at_start", "at_end", "match_range"}
ALLOWED_ACTION_OPS = {"add_candidate", "cut", "boundary", "mark", "stop", "stop_on_match"}
ACTIVE_RECORD_STATUSES = {"valid", "active"}
# EX-SEG-020.S04 fixes exactly these nine POS labels.  The two legacy labels
# below remain readable for older fixtures but are reported as invalid rather
# than silently accepted as one of the nine.
NINE_POS = ("名词", "动词", "数词", "量词", "代词", "助词", "连词", "语气词", "标点")
NINE_POS_SET = frozenset(NINE_POS)
# SUP-30-06 extends the confirmed first three layers with four read-only
# annotation layers.  They become available only for a rules document whose
# semantic version major is >= 2.
EXTENDED_RULE_LAYERS = frozenset({4, 5, 6, 7})
EXTENDED_MARK_TYPES = frozenset({"phrase", "tag", "intent", "sentence_boundary"})
EXTENDED_ACTION_OPS = frozenset({"mark", "boundary", "stop", "stop_on_match"})
FREQUENCY_UPDATE_STATUSES = {"suggested_not_applied", "unchanged"}
DEFAULT_PROFILE = {
    "normalization": "none",
    "query_key_normalization": "none",
    "unknown_mode": "char",
    "path_failure_policy": "unknown_fallback",
    "ambiguity_mode": "frequency_after_longest",
    "cross_bucket_policy": "degrade_stable",
    "trace_level": "decision",
    "max_text_chars": 1_000_000,
    "max_steps": 10_000_000,
    "max_backtracks": 10_000,
    "max_candidates_per_position": 128,
    "max_entries_per_first_char": 10_000,
    "max_dictionary_key_chars": 128,
    "max_pending_chars": 4_096,
    "max_rules": 10_000,
    "max_rule_matches": 1_000_000,
    "max_new_word_candidates": 10_000,
    "first_char_filter": True,
    "candidate_cache": True,
}


@dataclass
class Candidate:
    """A legal word or symbol occurrence at one code-point position."""

    text: str
    start: int
    end: int
    length: int
    frequency: int | None
    rank_frequency: int
    missing_frequency: bool
    priority: int
    rule_id: str
    entry_index: int
    origin: str = "dictionary"
    language: str | None = None
    word_type: str | None = None
    corpus_id: str | None = None
    pos: str | None = None
    pos_candidates: list[str] = field(default_factory=list)
    invalid_pos_candidates: list[str] = field(default_factory=list)
    record_id: str | None = None
    record_version: str | None = None
    validation_status: str | None = None
    selected: bool = False
    cut: bool = False
    category: str | None = None
    rule_layer: int | None = None
    rule_ids: list[str] = field(default_factory=list)
    marks: list[str] = field(default_factory=list)
    # Query-key data is derived per request and deliberately kept separate
    # from ``text``, which always remains the exact source occurrence.
    query_key: str | None = None
    dictionary_key: str | None = None
    source: str | None = None

    @property
    def bucket(self) -> tuple[str, str, str]:
        """Return the declared comparability bucket, defaulting to unknown."""
        return (self.language or "unknown", self.word_type or "unknown", self.corpus_id or "unknown")

    def identity(self) -> tuple[Any, ...]:
        """Return the stable record identity used for exact-edge dedup."""
        return (
            self.start, self.end, self.text, self.frequency,
            self.rank_frequency, self.missing_frequency, self.priority,
            self.origin, self.language, self.word_type, self.corpus_id,
            tuple(self.pos_candidates), tuple(self.invalid_pos_candidates),
            self.record_id, self.record_version, self.validation_status, self.source,
            self.rule_id, self.rule_layer, tuple(self.rule_ids), tuple(self.marks),
            self.cut, self.category,
        )

    def sort_key(self, compare_frequency: bool) -> tuple[Any, ...]:
        """Build a total, input-permutation-independent ordering key.

        The historical primary order is retained.  Metadata/record identity is
        explicit; declaration/hash order is deliberately not a tie-breaker.
        Fully identical records collapse before path search.
        """
        frequency = -self.rank_frequency if compare_frequency else 0
        return (
            frequency,
            -self.priority,
            -self.length,
            tuple(self.query_key if self.query_key is not None else self.text),
            tuple(self.text),
            self.rule_layer if self.rule_layer is not None else 10**9,
            self.rule_id,
            self.origin,
            self.language or "",
            self.word_type or "",
            self.corpus_id or "",
            self.record_id or "",
            self.record_version or "",
            self.validation_status or "",
            self.source or "",
            self.frequency if self.frequency is not None else -1,
            self.missing_frequency,
            self.cut,
            self.dictionary_key or "",
            tuple(self.pos_candidates),
            tuple(self.invalid_pos_candidates),
            tuple(self.rule_ids),
            tuple(self.marks),
            self.category or "",
        )


def text_offsets(
    text: str,
    start: int = 0,
    end: int | None = None,
    *,
    normalization: Any = None,
    query_key_normalization: Any = None,
) -> dict[str, Any]:
    """Return exact code-point/UTF-8 boundaries and optional query mapping.

    ``normalization`` is accepted only as an alias for the independent query
    key policy; it never rewrites ``text`` or the original ``start/end``.
    Mapping a partial normalization group returns its enclosing source group,
    so callers must treat that mapping as conservative rather than invertible.
    """
    if not isinstance(text, str):
        raise StableError("TEXT_INVALID", "text must be a decoded Unicode string", "/text")
    if normalization is not None and query_key_normalization is not None and normalization != query_key_normalization:
        raise StableError("NORMALIZATION_UNSUPPORTED", "conflicting normalization aliases", "/query_key_normalization")
    policy_value = query_key_normalization if query_key_normalization is not None else normalization
    length = len(text)
    left = integer(start, name="start", path="/start", minimum=0, maximum=length)
    right = length if end is None else integer(end, name="end", path="/end", minimum=0, maximum=length)
    if right < left:
        raise StableError("SPAN_INVALID", "end must be greater than or equal to start", "/span")
    table = codepoint_offsets(text)
    result: dict[str, Any] = {
        "text_length": length,
        "utf8_length": table[-1],
        "start": left,
        "end": right,
        "span": {
            "text": text[left:right],
            "start": left,
            "end": right,
            "length": right - left,
            "utf8_start": table[left],
            "utf8_end": table[right],
        },
        "offsets": table,
    }
    if policy_value is not None:
        result["text"] = text
        result["offset_unit"] = "unicode_codepoint_half_open"
        result["grapheme_cluster_boundaries"] = False
        query_map = build_query_map(text, policy_value)
        qstart, qend = query_map.query_span(left, right)
        source_start, source_end = query_map.source_span(qstart, qend) if qend > qstart else (left, left)
        result["query_key"] = {
            **query_map.as_dict(include_source=False),
            "span": {
                "source_start": left,
                "source_end": right,
                "query_start": qstart,
                "query_end": qend,
                "normalized_text": query_map.normalized_text[qstart:qend],
                "mapped_source_start": source_start,
                "mapped_source_end": source_end,
                "source_group_enclosing": (source_start, source_end) != (left, right),
                "byte_offsets_unchanged": True,
            },
        }
    return result


_QUERY_FORMS = {"NONE", "NFC", "NFD", "NFKC", "NFKD"}
_QUERY_CONFIG_FIELDS = {
    "version", "enabled", "form", "unicode_form", "normalization", "casefold",
    "lowercase", "case_sensitive", "width", "fullwidth",
    "full_width_to_half_width", "whitespace", "whitespace_mode",
    "collapse_whitespace", "normalize_whitespace", "trim", "strip",
}


@dataclass(frozen=True)
class QueryKeyPolicy:
    """Versioned query-key policy; never describes source-text rewriting."""

    form: str = "NONE"
    casefold: bool = False
    width: bool = False
    whitespace: str = "preserve"
    trim: bool = False

    @property
    def active(self) -> bool:
        return self.form != "NONE" or self.casefold or self.width or self.whitespace != "preserve" or self.trim

    def as_dict(self) -> dict[str, Any]:
        return {
            "form": self.form,
            "casefold": self.casefold,
            "width_fold": self.width,
            "whitespace": self.whitespace,
            "trim": self.trim,
            "pipeline": "width_fold,casefold,unicode_form,whitespace_collapse,trim",
        }


@dataclass(frozen=True)
class QueryKeyMap:
    """Conservative many-to-one map between query and source code points.

    Every query code point carries the whole source normalization group that
    produced it.  Consequently composed characters, case-fold expansions and
    collapsed whitespace can be mapped back to the original half-open span
    without claiming one-to-one reversibility.  Internal source positions in a
    many-to-one group share that group's query interval.
    """

    source_text: str
    normalized_text: str
    policy: QueryKeyPolicy
    query_to_source: tuple[tuple[int, int], ...]
    source_to_query: tuple[tuple[int, int], ...]
    source_groups: tuple[int, ...]
    group_spans: tuple[tuple[int, int], ...]
    group_query_spans: tuple[tuple[int, int], ...]

    def normalize_value(self, value: str) -> str:
        """Apply exactly the same pipeline as source query-key construction."""
        return build_query_map(value, self.policy).normalized_text

    def _is_atomic_query_end(self, query_end: int) -> bool:
        """Reject ends inside a case-fold expansion or normalization group."""
        if query_end <= 0:
            return False
        if query_end >= len(self.query_to_source):
            return True
        previous_start, previous_end = self.query_to_source[query_end - 1]
        next_start, _ = self.query_to_source[query_end]
        return next_start >= previous_end and previous_end > previous_start

    def query_span(self, start: int, end: int) -> tuple[int, int]:
        """Return the enclosing query interval for a source code-point span."""
        if not self.policy.active:
            return start, end
        if end <= start:
            position = min(len(self.source_to_query), max(0, start))
            if position < len(self.source_to_query):
                boundary = self.source_to_query[position][0]
            else:
                boundary = len(self.normalized_text)
            return boundary, boundary
        qstart = self.source_to_query[start][0]
        qend = self.source_to_query[end - 1][1]
        return qstart, qend

    def source_span(self, query_start: int, query_end: int) -> tuple[int, int]:
        """Map a query interval to its conservative enclosing source span.

        Empty query groups at either edge (for example whitespace removed by
        ``trim``) are included rather than silently disappearing.  An empty
        query interval has no unique source location and returns ``(0, 0)``;
        callers that know the source position can use ``query_span`` directly.
        """
        if query_end <= query_start:
            return 0, 0
        first_source = self.query_to_source[query_start][0]
        last_source = self.query_to_source[query_end - 1][1]
        first_group = self.source_groups[first_source]
        last_group = self.source_groups[last_source - 1]
        while first_group > 0:
            previous = first_group - 1
            qs, qe = self.group_query_spans[previous]
            if qs != qe or qe != query_start:
                break
            first_group = previous
        while last_group + 1 < len(self.group_spans):
            following = last_group + 1
            qs, qe = self.group_query_spans[following]
            if qs != qe or qs != query_end:
                break
            last_group = following
        return self.group_spans[first_group][0], self.group_spans[last_group][1]

    def match(self, source_start: int, query_key: str) -> tuple[int, int, int, int] | None:
        """Match a normalized dictionary key at a source group boundary.

        Matches beginning inside a composed group are rejected rather than
        silently splitting a normalized character.  The returned source end
        covers the complete final group touched by the query key.
        """
        if not query_key or source_start < 0 or source_start >= len(self.source_text):
            return None
        group = self.source_groups[source_start]
        group_start, _ = self.group_spans[group]
        if group_start != source_start:
            return None
        qstart, group_qend = self.group_query_spans[group]
        if qstart == group_qend or qstart >= len(self.normalized_text):
            return None
        if not self.normalized_text.startswith(query_key, qstart):
            return None
        qend = qstart + len(query_key)
        if qend > len(self.normalized_text) or not self._is_atomic_query_end(qend):
            return None
        source_end = self.query_to_source[qend - 1][1]
        return source_start, source_end, qstart, qend

    def as_dict(self, *, include_source: bool = True) -> dict[str, Any]:
        """Return JSON-serializable, explicit source/query trace evidence."""
        groups = []
        for index, (source_start, source_end) in enumerate(self.group_spans):
            qstart, qend = self.group_query_spans[index]
            groups.append({
                "source_start": source_start,
                "source_end": source_end,
                "query_start": qstart,
                "query_end": qend,
            })
        result: dict[str, Any] = {
            "version": "text-query-key-v1",
            "normalization": self.policy.as_dict(),
            "normalized_text": self.normalized_text,
            "source_unit": "unicode_codepoint_half_open",
            "grapheme_cluster_mode": False,
            "mapping": [
                {
                    "query_start": index,
                    "query_end": index + 1,
                    "source_start": source_start,
                    "source_end": source_end,
                }
                for index, (source_start, source_end) in enumerate(self.query_to_source)
            ],
            "source_groups": groups,
        }
        if include_source:
            result["source_text"] = self.source_text
        return result


def _parse_query_policy(value: Any, path: str = "/payload/profile/query_key_normalization") -> QueryKeyPolicy:
    """Parse the independent query-key normalization configuration.

    String presets and a small explicit object form are accepted.  ``none``
    always means exact code-point keys.  Invalid/conflicting forms use the
    existing stable ``NORMALIZATION_UNSUPPORTED`` error code.
    """
    if value is None:
        value = "none"
    if isinstance(value, bool):
        if value:
            raise StableError("NORMALIZATION_UNSUPPORTED", "query_key_normalization=true has no form; use an object or preset", path)
        value = "none"
    if isinstance(value, str):
        name = value.strip().lower().replace("-", "_")
        presets: dict[str, dict[str, Any]] = {
            "none": {},
            "off": {},
            "nfc": {"form": "NFC"},
            "nfd": {"form": "NFD"},
            "nfkc": {"form": "NFKC"},
            "nfkd": {"form": "NFKD"},
            "casefold": {"casefold": True},
            "lowercase": {"casefold": True},
            "width": {"width": True},
            "whitespace": {"whitespace": "collapse"},
            "nfc_casefold": {"form": "NFC", "casefold": True},
            "nfd_casefold": {"form": "NFD", "casefold": True},
            "nfkc_casefold": {"form": "NFKC", "casefold": True},
            "nfkd_casefold": {"form": "NFKD", "casefold": True},
            "nfkc_casefold_whitespace": {"form": "NFKC", "casefold": True, "whitespace": "collapse"},
            "nfkc_casefold_width_whitespace": {"form": "NFKC", "casefold": True, "width": True, "whitespace": "collapse"},
        }
        if name in presets:
            options = presets[name]
        else:
            options = {}
            tokens = name.replace("+", "_").split("_")
            forms = [token.upper() for token in tokens if token.upper() in _QUERY_FORMS and token != "none"]
            if len(forms) > 1:
                raise StableError("NORMALIZATION_UNSUPPORTED", "conflicting Unicode normalization forms", path)
            if forms:
                options["form"] = forms[0]
            for token in tokens:
                if token in {"casefold", "foldcase", "lower", "lowercase"}:
                    options["casefold"] = True
                elif token in {"width", "fullwidth", "full_width"}:
                    options["width"] = True
                elif token in {"whitespace", "collapse", "collapse_whitespace"}:
                    options["whitespace"] = "collapse"
                elif token == "trim":
                    options["trim"] = True
            if not options or any(token not in {"nfc", "nfd", "nfkc", "nfkd", "casefold", "foldcase", "lower", "lowercase", "width", "fullwidth", "whitespace", "collapse", "trim"} for token in tokens):
                raise StableError("NORMALIZATION_UNSUPPORTED", "unknown query-key normalization preset", path, details={"value": value})
    elif isinstance(value, dict):
        unknown = sorted(set(value) - _QUERY_CONFIG_FIELDS)
        if unknown:
            raise StableError("NORMALIZATION_UNSUPPORTED", "unknown query_key_normalization field", path, details={"unknown_fields": unknown})
        if value.get("enabled") is False:
            return QueryKeyPolicy()
        options = {}
        raw_form = value.get("form", value.get("unicode_form", value.get("normalization", "NONE")))
        if not isinstance(raw_form, str) or raw_form.strip().upper() not in _QUERY_FORMS:
            raise StableError("NORMALIZATION_UNSUPPORTED", "form must be none, NFC, NFD, NFKC or NFKD", f"{path}/form")
        options["form"] = raw_form.strip().upper()
        if "version" in value and value["version"] not in {"text-query-key-v1", "1.0.0", 1}:
            raise StableError("NORMALIZATION_UNSUPPORTED", "unsupported query-key mapping version", f"{path}/version")
        if "casefold" in value and "lowercase" in value and bool(value["casefold"]) != bool(value["lowercase"]):
            raise StableError("NORMALIZATION_UNSUPPORTED", "casefold and lowercase disagree", path)
        casefold = value.get("casefold", value.get("lowercase", False))
        if "case_sensitive" in value:
            if not isinstance(value["case_sensitive"], bool):
                raise StableError("NORMALIZATION_UNSUPPORTED", "case_sensitive must be boolean", f"{path}/case_sensitive")
            casefold = not value["case_sensitive"]
        if not isinstance(casefold, bool):
            raise StableError("NORMALIZATION_UNSUPPORTED", "casefold/lowercase must be boolean", f"{path}/casefold")
        options["casefold"] = casefold
        width = value.get("width", value.get("fullwidth", value.get("full_width_to_half_width", False)))
        if isinstance(width, str):
            if width.lower() in {"none", "preserve", "off"}:
                width = False
            elif width.lower() in {"fold", "fullwidth_to_halfwidth", "full_width_to_half_width", "nfkc"}:
                width = True
            else:
                raise StableError("NORMALIZATION_UNSUPPORTED", "width must be none or fold", f"{path}/width")
        if not isinstance(width, bool):
            raise StableError("NORMALIZATION_UNSUPPORTED", "width must be boolean or fold", f"{path}/width")
        options["width"] = width
        whitespace = value.get("whitespace", value.get("whitespace_mode"))
        if whitespace is None:
            collapse = value.get("collapse_whitespace", value.get("normalize_whitespace", False))
            if not isinstance(collapse, bool):
                raise StableError("NORMALIZATION_UNSUPPORTED", "collapse_whitespace must be boolean", f"{path}/collapse_whitespace")
            whitespace = "collapse" if collapse else "preserve"
        if isinstance(whitespace, bool):
            whitespace = "collapse" if whitespace else "preserve"
        if not isinstance(whitespace, str) or whitespace.lower() not in {"preserve", "none", "collapse", "collapse_and_trim"}:
            raise StableError("NORMALIZATION_UNSUPPORTED", "whitespace must be preserve or collapse", f"{path}/whitespace")
        whitespace = whitespace.lower()
        if whitespace == "none":
            whitespace = "preserve"
        if whitespace == "collapse_and_trim":
            whitespace = "collapse"
            options["trim"] = True
        options["whitespace"] = whitespace
        trim = value.get("trim", value.get("strip", False))
        if not isinstance(trim, bool):
            raise StableError("NORMALIZATION_UNSUPPORTED", "trim/strip must be boolean", f"{path}/trim")
        options.setdefault("trim", trim)
    else:
        raise StableError("NORMALIZATION_UNSUPPORTED", "query_key_normalization must be a preset string or object", path)
    return QueryKeyPolicy(
        form=options.get("form", "NONE"),
        casefold=bool(options.get("casefold", False)),
        width=bool(options.get("width", False)),
        whitespace=options.get("whitespace", "preserve"),
        trim=bool(options.get("trim", False)),
    )


def _fold_width_character(character: str) -> str:
    """Fold common full/half-width forms without general case folding."""
    codepoint = ord(character)
    if 0xFF01 <= codepoint <= 0xFF5E:
        return chr(codepoint - 0xFEE0)
    if codepoint == 0x3000:
        return " "
    if 0xFF61 <= codepoint <= 0xFFDC or 0xFFE8 <= codepoint <= 0xFFEE:
        return unicodedata.normalize("NFKC", character)
    return character


def _joins_previous_normalization_group(text: str, index: int) -> bool:
    """Return whether a code point continues the preceding canonical group.

    Combining class zero starts a new group except for Hangul L/V/T composition.
    This is a normalization mapping detail only; segmentation itself never
    merges these source code points into grapheme clusters.
    """
    character = text[index]
    if unicodedata.combining(character) != 0:
        return True
    previous = text[index - 1]
    current_code = ord(character)
    previous_code = ord(previous)

    def is_l(code: int) -> bool:
        return 0x1100 <= code <= 0x115F or 0xA960 <= code <= 0xA97C

    def is_v(code: int) -> bool:
        return 0x1161 <= code <= 0x1175 or 0xD7B0 <= code <= 0xD7C6

    def is_t(code: int) -> bool:
        return 0x11A8 <= code <= 0x11C2 or 0xD7CB <= code <= 0xD7FB

    return (is_v(current_code) and is_l(previous_code)) or (is_t(current_code) and is_v(previous_code))


def _normalization_groups(text: str) -> list[tuple[int, int]]:
    """Split source into canonical-composition groups without losing positions."""
    if not text:
        return []
    groups: list[tuple[int, int]] = []
    start = 0
    for index in range(1, len(text)):
        if not _joins_previous_normalization_group(text, index):
            groups.append((start, index))
            start = index
    groups.append((start, len(text)))
    return groups


def build_query_map(text: str, normalization: Any = None) -> QueryKeyMap:
    """Build a normalized query key and conservative source mapping."""
    if not isinstance(text, str):
        raise StableError("TEXT_INVALID", "text must be a decoded Unicode string", "/text")
    policy = normalization if isinstance(normalization, QueryKeyPolicy) else _parse_query_policy(normalization)
    if not policy.active:
        return QueryKeyMap(
            source_text=text,
            normalized_text=text,
            policy=policy,
            query_to_source=tuple((index, index + 1) for index in range(len(text))),
            source_to_query=tuple((index, index + 1) for index in range(len(text))),
            source_groups=tuple(range(len(text))),
            group_spans=tuple((index, index + 1) for index in range(len(text))),
            group_query_spans=tuple((index, index + 1) for index in range(len(text))),
        )

    group_spans = _normalization_groups(text)
    source_groups = [0] * len(text)
    raw_units: list[tuple[str, int, int]] = []
    for group_index, (source_start, source_end) in enumerate(group_spans):
        for source_index in range(source_start, source_end):
            source_groups[source_index] = group_index
        value = text[source_start:source_end]
        if policy.width:
            value = "".join(_fold_width_character(character) for character in value)
        if policy.casefold:
            value = value.casefold()
        if policy.form != "NONE":
            value = unicodedata.normalize(policy.form, value)
        for character in value:
            raw_units.append((character, source_start, source_end))

    units: list[tuple[str, int, int]] = []
    index = 0
    while index < len(raw_units):
        character, source_start, source_end = raw_units[index]
        if policy.whitespace == "collapse" and character.isspace():
            end = index + 1
            run_source_end = source_end
            while end < len(raw_units) and raw_units[end][0].isspace():
                run_source_end = raw_units[end][2]
                end += 1
            units.append((" ", source_start, run_source_end))
            index = end
            continue
        units.append((character, source_start, source_end))
        index += 1

    if policy.trim:
        left = 0
        while left < len(units) and units[left][0].isspace():
            left += 1
        right = len(units)
        while right > left and units[right - 1][0].isspace():
            right -= 1
        units = units[left:right]

    query_to_source = tuple((source_start, source_end) for _, source_start, source_end in units)
    group_query: list[list[int | None]] = [[None, None] for _ in group_spans]
    for query_index, (_, source_start, source_end) in enumerate(units):
        first_group = source_groups[source_start]
        last_group = source_groups[source_end - 1]
        for group_index in range(first_group, last_group + 1):
            current = group_query[group_index]
            current[0] = query_index if current[0] is None else min(current[0], query_index)
            current[1] = query_index + 1 if current[1] is None else max(current[1], query_index + 1)

    next_nonempty: list[int | None] = [None] * len(group_spans)
    upcoming: int | None = None
    for group_index in range(len(group_spans) - 1, -1, -1):
        if group_query[group_index][0] is not None:
            upcoming = group_query[group_index][0]
        next_nonempty[group_index] = upcoming
    group_query_spans: list[tuple[int, int]] = []
    previous_end: int | None = None
    for group_index, (source_start, source_end) in enumerate(group_spans):
        qstart, qend = group_query[group_index]
        if qstart is None or qend is None:
            boundary = previous_end if previous_end is not None else next_nonempty[group_index]
            if boundary is None:
                boundary = len(units)
            qstart = qend = boundary
        else:
            previous_end = qend
        group_query_spans.append((qstart, qend))

    source_to_query: list[tuple[int, int]] = [(0, 0)] * len(text)
    for group_index, (source_start, source_end) in enumerate(group_spans):
        interval = group_query_spans[group_index]
        for source_index in range(source_start, source_end):
            source_to_query[source_index] = interval
    return QueryKeyMap(
        source_text=text,
        normalized_text="".join(character for character, _, _ in units),
        policy=policy,
        query_to_source=query_to_source,
        source_to_query=tuple(source_to_query),
        source_groups=tuple(source_groups),
        group_spans=tuple(group_spans),
        group_query_spans=tuple(group_query_spans),
    )


def normalize_query_key(text: str, normalization: Any = None, **options: Any) -> dict[str, Any]:
    """Public helper returning the normalized key and source-span mapping.

    Keyword options may be supplied directly (for example ``form="NFC"`` or
    ``casefold=True``) instead of passing a configuration object.
    """
    if options:
        if normalization is None:
            normalization = options
        elif isinstance(normalization, dict):
            normalization = {**normalization, **options}
        else:
            raise StableError("NORMALIZATION_UNSUPPORTED", "cannot merge keyword options into a preset string", "/normalization")
    query = build_query_map(text, normalization)
    return query.as_dict()


def normalized_string_set(values: Iterable[str], normalization: Any = None) -> list[str]:
    """Return sorted unique normalized keys, independent of hash/input order.

    Exact strings are distinct under ``none``; canonical equivalents collapse
    only when an explicit normalization policy is supplied.  Sorting is by
    Unicode code points, not locale or host hash order.
    """
    policy = _parse_query_policy(normalization, "/normalization")
    query = build_query_map("", policy)
    keys: set[str] = set()
    for value in values:
        if not isinstance(value, str):
            raise StableError("TEXT_INVALID", "set values must be strings", "/values")
        keys.add(query.normalize_value(value))
    return sorted(keys, key=lambda value: tuple(value))


def stable_unique_strings(values: Iterable[str]) -> list[str]:
    """Deduplicate exact strings and return code-point-sorted output."""
    return normalized_string_set(values, "none")


def _parse_profile(payload: dict[str, Any]) -> dict[str, Any]:
    """Validate and freeze the versioned baseline segmentation profile."""
    profile = dict(DEFAULT_PROFILE)
    supplied = payload.get("profile")
    supplied_profile = require_object(supplied, "/payload/profile") if supplied is not None else {}
    profile.update(supplied_profile)
    if "query_key_normalization" in payload:
        if "query_key_normalization" in supplied_profile and supplied_profile["query_key_normalization"] != payload["query_key_normalization"]:
            raise StableError("NORMALIZATION_UNSUPPORTED", "conflicting top-level and profile query_key_normalization", "/payload/query_key_normalization")
        profile["query_key_normalization"] = payload["query_key_normalization"]
    mode = payload.get("mode", "degraded")
    if mode not in {"strict", "degraded"}:
        raise StableError("MODE_INVALID", "mode must be strict or degraded", "/payload/mode")
    if profile["normalization"] not in {"none"}:
        raise StableError("NORMALIZATION_UNSUPPORTED", "source normalization remains none; configure query_key_normalization separately", "/payload/profile/normalization")
    query_policy = _parse_query_policy(profile["query_key_normalization"])
    profile["_query_policy"] = query_policy
    if isinstance(profile["query_key_normalization"], dict):
        profile["query_key_normalization"] = query_policy.as_dict()
    if profile["unknown_mode"] not in {"char", "run"}:
        raise StableError("UNKNOWN_MODE_INVALID", "unknown_mode must be char or run", "/payload/profile/unknown_mode")
    if profile["path_failure_policy"] not in {"strict", "unknown_fallback"}:
        raise StableError("PATH_POLICY_INVALID", "path_failure_policy must be strict or unknown_fallback", "/payload/profile/path_failure_policy")
    if profile["ambiguity_mode"] == "path_score":
        raise StableError(
            "SPEC_REQUIRED",
            "path_score global scoring formula is not defined; use frequency_after_longest",
            "/payload/profile/ambiguity_mode",
            details={"spec": "SEG-D08"},
        )
    if profile["ambiguity_mode"] != "frequency_after_longest":
        raise StableError("AMBIGUITY_MODE_INVALID", "unknown ambiguity_mode", "/payload/profile/ambiguity_mode")
    if profile["cross_bucket_policy"] not in {"degrade_stable", "error"}:
        raise StableError("FREQUENCY_POLICY_INVALID", "cross_bucket_policy must be degrade_stable or error", "/payload/profile/cross_bucket_policy")
    if profile["trace_level"] not in {"off", "summary", "decision", "debug"}:
        raise StableError("POLICY_INVALID", "trace_level must be off, summary, decision or debug", "/payload/profile/trace_level")
    for key in ("max_text_chars", "max_steps", "max_backtracks", "max_candidates_per_position", "max_entries_per_first_char", "max_dictionary_key_chars", "max_rules", "max_rule_matches", "max_new_word_candidates", "max_pending_chars"):
        profile[key] = positive_int(profile.get(key), f"/payload/profile/{key}", DEFAULT_PROFILE[key])
    for key in ("first_char_filter", "candidate_cache"):
        if not isinstance(profile[key], bool):
            raise StableError("POLICY_INVALID", f"{key} must be boolean", f"/payload/profile/{key}")
    frequency_policy = payload.get("frequency_policy")
    profile["frequency_overflow_policy"] = "error"
    profile["frequency_maximum"] = UINT64_MAX
    if frequency_policy is not None:
        policy = require_object(frequency_policy, "/payload/frequency_policy")
        if policy.get("mode", "raw_within_bucket") != "raw_within_bucket":
            raise StableError("SPEC_REQUIRED", "normalized/integer frequency calibration is not defined", "/payload/frequency_policy/mode", details={"spec": "SEG-D17"})
        profile["frequency_overflow_policy"] = policy.get("on_overflow", "error")
        if profile["frequency_overflow_policy"] not in {"error", "saturate"}:
            raise StableError("POLICY_INVALID", "on_overflow must be error or saturate", "/payload/frequency_policy/on_overflow")
        if "maximum" in policy:
            profile["frequency_maximum"] = integer(policy["maximum"], name="maximum", path="/payload/frequency_policy/maximum", minimum=0)
    profile["mode"] = mode
    return profile


def _base_statistics(profile: dict[str, Any]) -> dict[str, int]:
    """Initialize logical work counters shared by whole-text and streaming."""
    return {
        "candidate_count": 0,
        "step_count": 0,
        "backtrack_count": 0,
        "rule_match_count": 0,
        "rule_hit_count": 0,
        "candidate_generated_count": 0,
        "duplicate_candidate_count": 0,
        "candidate_scan_position_count": 0,
        "dictionary_first_char_comparison_count": 0,
        "prefix_bucket_checks": 0,
        "frontier_bucket_checks": 0,
        "candidate_cache_hit_count": 0,
        "candidate_cache_size": 0,
        "dictionary_entry_count": 0,
        "dictionary_first_char_bucket_count": 0,
        "dictionary_first_char_max_bucket": 0,
        "storage_batch_query_count": 0,
        "storage_explicit_record_read_count": 0,
        "storage_requested_key_count": 0,
        "storage_returned_record_count": 0,
        "max_rule_matches": profile["max_rule_matches"],
    }


def _rule_document(rules: Any) -> dict[str, Any] | None:
    """Unwrap a rule-set envelope without changing the supplied object."""
    if rules is None:
        return None
    document = require_object(rules, "/payload/rules")
    if isinstance(document.get("payload"), dict):
        payload = dict(document["payload"])
        if isinstance(document.get("extensions"), dict):
            payload.setdefault("extensions", document["extensions"])
        document = payload
    return document


def _rules_version(document: dict[str, Any] | None) -> tuple[int, int, int] | None:
    """Return the declared rule-document semantic version when present.

    SUP-30-06 makes layers 4-7 available only for a document whose major
    version is at least 2.  Missing versions keep the legacy ``SPEC_REQUIRED``
    behavior; malformed non-empty versions are a stable rule-set error.
    """
    if document is None:
        return None
    raw = document.get("rules_version", document.get("version"))
    if raw is None:
        extensions = document.get("extensions")
        if isinstance(extensions, dict):
            raw = extensions.get("rules_version")
    if raw is None:
        return None
    if isinstance(raw, bool):
        raise StableError("RULE_SET_INVALID", "rules_version must be a semantic version", "/payload/rules/rules_version")
    if isinstance(raw, int):
        return (raw, 0, 0)
    if not isinstance(raw, str):
        raise StableError("RULE_SET_INVALID", "rules_version must be a semantic version", "/payload/rules/rules_version")
    parts = raw.split(".")
    if not 1 <= len(parts) <= 3 or any(not part.isdigit() for part in parts):
        raise StableError(
            "RULE_SET_INVALID", "rules_version must be a semantic version",
            "/payload/rules/rules_version", details={"rules_version": raw},
        )
    numbers = [int(part) for part in parts] + [0] * (3 - len(parts))
    return (numbers[0], numbers[1], numbers[2])


def _extended_layers_available(document: dict[str, Any] | None) -> bool:
    """Return whether layers 4-7 may be used for this rule document."""
    version = _rules_version(document)
    return version is not None and version[0] >= 2


def _rule_op(value: dict[str, Any], path: str, *, action: bool = False) -> str:
    """Read a registered condition/action operator name."""
    op = value.get("op", value.get("operator", value.get("type")))
    allowed = ALLOWED_ACTION_OPS if action else ALLOWED_CONDITION_OPS
    if not isinstance(op, str) or op not in allowed:
        raise StableError(
            "RULE_SET_INVALID",
            "unknown or unregistered rule action" if action else "unknown or unregistered condition operator",
            f"{path}/op",
            details={"op": op, "allowed": sorted(allowed)},
        )
    return op


def _reject_unknown_rule_fields(value: dict[str, Any], allowed: set[str], path: str) -> None:
    """Reject undeclared executable fields instead of silently ignoring them."""
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise StableError(
            "RULE_SET_INVALID", "unknown field for registered rule operator", path,
            details={"unknown_fields": unknown, "allowed_fields": sorted(allowed)},
        )


def _rule_values(value: dict[str, Any], keys: tuple[str, ...], path: str, *, allow_empty: bool = False) -> list[Any]:
    """Read finite literal operator arguments from declared JSON fields."""
    raw: Any = None
    found = False
    for key in keys:
        if key in value and value[key] is not None:
            raw = value[key]
            found = True
            break
    if not found:
        if allow_empty:
            return []
        raise StableError("RULE_SET_INVALID", "operator requires a literal value list", path, details={"fields": list(keys)})
    values = raw if isinstance(raw, list) else [raw]
    if not values and not allow_empty:
        raise StableError("RULE_SET_INVALID", "operator value list must not be empty", path)
    for item in values:
        if not isinstance(item, str) or item == "":
            raise StableError("RULE_SET_INVALID", "operator values must be nonempty strings", path)
    return values


def _rule_actions(rule: dict[str, Any], rule_path: str, layer_number: int = 1) -> list[tuple[dict[str, Any], str]]:
    """Normalize singular/plural action declarations into ordered objects."""
    defaults = {
        key: rule[key]
        for key in (
            "length", "text", "frequency", "pos", "language", "word_type", "corpus_id",
            "category", "cut", "mark", "mark_type", "span", "mapping", "slots",
        )
        if key in rule
    }
    raw_actions: Any = rule.get("actions")
    if raw_actions is None:
        raw_actions = rule.get("action")
    if raw_actions is None and isinstance(rule.get("candidate"), dict):
        raw_actions = {"op": "add_candidate", **rule["candidate"]}
    if raw_actions is None:
        raw_actions = []
    if isinstance(raw_actions, dict):
        raw_actions = [raw_actions]
    elif isinstance(raw_actions, str):
        raw_actions = [{"op": raw_actions}]
    else:
        require_array(raw_actions, f"{rule_path}/actions")
    actions: list[tuple[dict[str, Any], str]] = []
    for index, raw_action in enumerate(raw_actions):
        action_path = f"{rule_path}/actions/{index}"
        if isinstance(raw_action, str):
            raw_action = {"op": raw_action}
        action = {**defaults, **require_object(raw_action, action_path)}
        op = _rule_op(action, action_path, action=True)
        common = {
            "op", "operator", "type", "description", "notes", "enabled", "length", "text",
            "frequency", "pos", "language", "word_type", "corpus_id", "category", "cut",
            "priority", "boundary", "boundary_type", "scope", "sentence_end", "mark",
            "value", "name", "mapping", "layer", "rule_id", "mark_type", "span", "slots",
            "rule_version", "source",
        }
        # ``mapping`` is accepted only as inert declarative metadata.  It is
        # not executed until a mapping semantics is registered and specified.
        _reject_unknown_rule_fields(action, common, action_path)
        if action.get("mapping") is not None:
            require_object(action["mapping"], f"{action_path}/mapping")
        if layer_number in EXTENDED_RULE_LAYERS and op not in EXTENDED_ACTION_OPS:
            raise StableError(
                "RULE_SET_INVALID",
                "layers 4-7 allow only read-only mark/boundary/stop actions",
                action_path, details={"op": op, "layer": layer_number},
            )
        if action.get("pos") is not None:
            raw_pos = action["pos"]
            values = raw_pos if isinstance(raw_pos, list) else [raw_pos]
            if not values:
                raise StableError("RULE_SET_INVALID", "pos must not be empty", f"{action_path}/pos")
            if layer_number < 4 and len(values) != 1:
                raise StableError("RULE_SET_INVALID", "layers 1-3 accept exactly one pos label", f"{action_path}/pos")
            for value in values:
                pos = require_string(value, f"{action_path}/pos")
                if pos not in NINE_POS_SET:
                    raise StableError("RULE_SET_INVALID", "pos must be one of the nine declared labels", f"{action_path}/pos", details={"pos": pos, "allowed": list(NINE_POS)})
        if action.get("mark_type") is not None:
            if layer_number < 4:
                raise StableError("RULE_SET_INVALID", "mark_type is defined only for layers 4-7", f"{action_path}/mark_type")
            mark_type = require_string(action["mark_type"], f"{action_path}/mark_type")
            if mark_type not in EXTENDED_MARK_TYPES:
                raise StableError("RULE_SET_INVALID", "unknown mark_type", f"{action_path}/mark_type", details={"mark_type": mark_type, "allowed": sorted(EXTENDED_MARK_TYPES)})
            if mark_type == "tag" and action.get("pos") is None:
                raise StableError("RULE_SET_INVALID", "tag mark_type requires pos labels", f"{action_path}/pos")
        if action.get("span") is not None:
            if layer_number < 4:
                raise StableError("RULE_SET_INVALID", "span is defined only for layers 4-7", f"{action_path}/span")
            raw_span = require_array(action["span"], f"{action_path}/span")
            if len(raw_span) != 2:
                raise StableError("RULE_SET_INVALID", "span requires exactly [start, end]", f"{action_path}/span")
            start = integer(raw_span[0], name="start", path=f"{action_path}/span/0", minimum=0)
            end = integer(raw_span[1], name="end", path=f"{action_path}/span/1", minimum=0)
            if end < start:
                raise StableError("RULE_SET_INVALID", "span start must not exceed end", f"{action_path}/span")
        if action.get("slots") is not None:
            require_array(action["slots"], f"{action_path}/slots")
        if layer_number in EXTENDED_RULE_LAYERS and op == "mark":
            mark_type = action.get("mark_type")
            if mark_type is None and action.get("pos") is None:
                raise StableError("RULE_SET_INVALID", "layer 4-7 mark requires mark_type or pos", action_path)
            if mark_type == "intent" and not isinstance(action.get("mark"), str):
                raise StableError("RULE_SET_INVALID", "intent mark requires a nonempty mark label", f"{action_path}/mark")
        if layer_number in EXTENDED_RULE_LAYERS and op == "boundary":
            scope = action.get("boundary_type", action.get("boundary", action.get("scope")))
            if action.get("sentence_end") is not True and scope not in {"sentence", "sentence_end"}:
                raise StableError("RULE_SET_INVALID", "layer 4-7 boundary must declare sentence scope", action_path)
        actions.append((action, action_path))
    return actions


def _validate_rule_condition(condition: dict[str, Any], path: str, text_length: int | None) -> None:
    """Validate operator arguments and reject impossible declared ranges."""
    op = _rule_op(condition, path)
    common = {"op", "operator", "type", "description", "notes", "enabled"}
    allowed_by_op = {
        "char_in": {"chars", "char", "values", "value"},
        "text_in": {"texts", "values", "value", "text"},
        "at_start": set(),
        "at_end": {"length"},
        "match_range": {"range", "span", "start", "end", "min", "max"},
    }
    _reject_unknown_rule_fields(condition, common | allowed_by_op[op], path)
    if op in {"char_in", "text_in"}:
        keys = ("chars", "char", "values", "value") if op == "char_in" else ("texts", "values", "value", "text")
        _rule_values(condition, keys, f"{path}/values")
    elif op == "at_end" and condition.get("length") is not None:
        try:
            integer(condition["length"], name="length", path=f"{path}/length", minimum=1, maximum=text_length)
        except StableError as exc:
            if exc.code == "NUMBER_OUT_OF_RANGE":
                raise StableError("RULE_SET_INVALID", "at_end length is outside the input text", f"{path}/length") from None
            raise
    elif op == "match_range":
        raw_range = condition.get("range", condition.get("span"))
        if raw_range is not None:
            require_array(raw_range, f"{path}/range")
            if len(raw_range) != 2:
                raise StableError("RULE_SET_INVALID", "match_range requires exactly [start, end]", f"{path}/range")
            raw_start, raw_end = raw_range
            start_path, end_path = f"{path}/range/0", f"{path}/range/1"
        else:
            raw_start = condition.get("start", condition.get("min"))
            raw_end = condition.get("end", condition.get("max"))
            start_path, end_path = f"{path}/start", f"{path}/end"
            if raw_start is None or raw_end is None:
                raise StableError("RULE_SET_INVALID", "match_range requires start and end", path)
        try:
            start = integer(raw_start, name="start", path=start_path, minimum=0, maximum=text_length)
            end = integer(raw_end, name="end", path=end_path, minimum=0, maximum=text_length)
        except StableError as exc:
            if exc.code == "NUMBER_OUT_OF_RANGE":
                raise StableError("RULE_SET_INVALID", "match_range is outside the input text", path, details={"start": raw_start, "end": raw_end, "text_length": text_length}) from None
            raise
        if start > end:
            raise StableError("RULE_SET_INVALID", "match_range start must not exceed end", path, details={"start": start, "end": end})


def validate_rules(rules: Any, text_length: int | None = None) -> None:
    """Validate the confirmed layers 1-3 and the SUP-30-06 layers 4-7.

    Layers 4-7 remain ``SPEC_REQUIRED`` unless the rule document declares
    ``rules_version`` with a major version of at least 2 and each extended
    layer carries an explicit boolean ``enabled`` flag.  Extended rules are
    read-only annotations and must declare ``rule_version``.
    """
    document = _rule_document(rules)
    if document is None:
        return
    extended_available = _extended_layers_available(document)
    layers = document.get("layers", [])
    require_array(layers, "/payload/rules/layers")
    for index, raw_layer in enumerate(layers):
        path = f"/payload/rules/layers/{index}"
        layer = require_object(raw_layer, path)
        number = integer(layer.get("layer", 0), name="layer", path=f"{path}/layer", minimum=1)
        if number > 7:
            raise StableError("RULE_SET_INVALID", "unknown rule layer", f"{path}/layer", details={"layer": number})
        if number in EXTENDED_RULE_LAYERS:
            if not extended_available:
                raise StableError(
                    "SPEC_REQUIRED", "rule layers 4-7 require rules_version >= 2.0.0",
                    f"{path}/layer",
                    details={"spec": "SEG-D02", "layer": number, "rules_version": document.get("rules_version", document.get("version"))},
                )
            if "enabled" not in layer:
                raise StableError(
                    "SPEC_REQUIRED", "rule layers 4-7 require an explicit enabled flag",
                    f"{path}/enabled", details={"spec": "SEG-D02", "layer": number},
                )
        if "enabled" in layer and not isinstance(layer["enabled"], bool):
            raise StableError("RULE_SET_INVALID", "layer enabled must be boolean", f"{path}/enabled")
        if "priority" in layer:
            integer(layer["priority"], name="priority", path=f"{path}/priority", minimum=0)
        layer_enabled = layer.get("enabled", True)
        raw_rules = layer.get("rules", [])
        require_array(raw_rules, f"{path}/rules")
        for rule_index, raw_rule in enumerate(raw_rules):
            rule_path = f"{path}/rules/{rule_index}"
            rule = require_object(raw_rule, rule_path)
            if "enabled" in rule and not isinstance(rule["enabled"], bool):
                raise StableError("RULE_SET_INVALID", "rule enabled must be boolean", f"{rule_path}/enabled")
            if "stop_on_match" in rule and not isinstance(rule["stop_on_match"], bool):
                raise StableError("RULE_SET_INVALID", "stop_on_match must be boolean", f"{rule_path}/stop_on_match")
            if "rule_id" in rule and (not isinstance(rule["rule_id"], str) or not rule["rule_id"]):
                raise StableError("RULE_SET_INVALID", "rule_id must be a nonempty string", f"{rule_path}/rule_id")
            if number in EXTENDED_RULE_LAYERS and layer_enabled:
                rule_version = rule.get("rule_version")
                if not isinstance(rule_version, str) or not rule_version:
                    raise StableError("RULE_SET_INVALID", "layers 4-7 rules require rule_version", f"{rule_path}/rule_version")
                if "source" in rule:
                    require_string(rule["source"], f"{rule_path}/source", allow_empty=False)
            conditions = rule.get("conditions", [])
            require_array(conditions, f"{rule_path}/conditions")
            for condition_index, raw_condition in enumerate(conditions):
                condition_path = f"{rule_path}/conditions/{condition_index}"
                condition = require_object(raw_condition, condition_path)
                _validate_rule_condition(condition, condition_path, text_length)
            if "priority" in rule:
                integer(rule["priority"], name="priority", path=f"{rule_path}/priority", minimum=0)
            _rule_actions(rule, rule_path, number)


def _validate_snapshot_binding(payload: dict[str, Any], raw_dictionary: Any, rules: Any, entries: list[Candidate]) -> None:
    """Reject explicitly incompatible dictionary/rules snapshots.

    Compatibility data may be supplied as
    ``knowledge_refs.compatibility[dictionary_version] = [rules_version,...]``
    or as ``rules.dictionary_versions``.  Hash pins, when present, cover the
    exact inline dictionary/rules JSON values.  No global compatibility
    preference is inferred when no matrix is supplied.
    """
    refs = payload.get("knowledge_refs", payload.get("data_refs"))
    if refs is None:
        return
    refs = require_object(refs, "/payload/knowledge_refs")
    dictionary_version = refs.get("dictionary_snapshot", refs.get("dictionary_version"))
    rules_version = refs.get("rules_snapshot", refs.get("rules_version"))
    compatibility = refs.get("compatibility")
    if compatibility is not None and dictionary_version is not None and rules_version is not None:
        compatibility = require_object(compatibility, "/payload/knowledge_refs/compatibility")
        allowed = compatibility.get(str(dictionary_version))
        if allowed is not None:
            require_array(allowed, "/payload/knowledge_refs/compatibility/dictionary")
            if str(rules_version) not in {str(value) for value in allowed}:
                raise StableError("KNOWLEDGE_VERSION_INCOMPATIBLE", "dictionary and rules snapshot versions are not compatible", "/payload/knowledge_refs/compatibility", details={"dictionary_version": dictionary_version, "rules_version": rules_version})
    if isinstance(rules, dict):
        rule_payload = rules.get("payload") if isinstance(rules.get("payload"), dict) else rules
        compatible_dictionaries = rule_payload.get("dictionary_versions", rule_payload.get("compatible_dictionary_versions"))
        if compatible_dictionaries is not None and dictionary_version is not None:
            require_array(compatible_dictionaries, "/payload/rules/dictionary_versions")
            if str(dictionary_version) not in {str(value) for value in compatible_dictionaries}:
                raise StableError("KNOWLEDGE_VERSION_INCOMPATIBLE", "rules do not accept this dictionary version", "/payload/rules/dictionary_versions", details={"dictionary_version": dictionary_version})
    expected_rules_hash = refs.get("rules_sha256", refs.get("rules_hash"))
    if expected_rules_hash is not None and rules is not None and content_hash(rules) != expected_rules_hash:
        raise StableError("KNOWLEDGE_HASH_MISMATCH", "rules snapshot hash does not match the pinned version", "/payload/knowledge_refs/rules_sha256")
    expected_dictionary_hash = refs.get("dictionary_sha256", refs.get("dictionary_hash"))
    if expected_dictionary_hash is not None and raw_dictionary is not None and content_hash(raw_dictionary) != expected_dictionary_hash:
        raise StableError("KNOWLEDGE_HASH_MISMATCH", "dictionary snapshot hash does not match the pinned version", "/payload/knowledge_refs/dictionary_sha256")
    selected_versions = sorted({entry.record_version for entry in entries if entry.record_version is not None})
    if refs.get("require_record_versions") is True and len(selected_versions) > 1:
        raise StableError("KNOWLEDGE_VERSION_MIXED", "multiple record versions selected within one frozen segmentation request", "/payload/dictionary", details={"versions": selected_versions})


def _entry_payload(entry: Any) -> dict[str, Any]:
    """Unwrap a knowledge envelope while retaining metadata from both levels."""
    obj = require_object(entry, "/payload/dictionary")
    payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else obj
    merged = dict(payload)
    authoritative = {"record_id", "record_version", "validation_status", "status", "enabled", "flags"}
    for key in ("record_id", "id", "record_version", "version", "validation_status", "status", "source", "logical_key", "enabled", "flags"):
        if key in obj and (key in authoritative or key not in merged):
            # Concrete envelope status/version metadata wins over stale
            # nested values; payload id/rule fields keep their old precedence.
            merged[key] = obj[key]
    return merged


def _record_validation_status(data: dict[str, Any]) -> str | None:
    """Read status from either a record envelope or its nested payload."""
    value = data.get("validation_status", data.get("status"))
    return str(value) if value is not None else None


def _candidate_from_entry(entry: Any, index: int, warnings: list[dict[str, Any]], warned: set[tuple[str, str]], path_prefix: str = "/payload/dictionary", *, explicit: bool = False) -> Candidate:
    """Validate one dictionary record and preserve missing-frequency evidence."""
    data = _entry_payload(entry)
    key = data.get("key", data.get("display_text", data.get("logical_key")))
    if not isinstance(key, str) or key == "":
        raise StableError("DICTIONARY_ENTRY_INVALID", "dictionary entry requires a nonempty key", f"{path_prefix}/{index}/key")
    if data.get("enabled") is False or (isinstance(data.get("flags"), dict) and data["flags"].get("enabled") is False):
        key = ""  # Disabled records are skipped by the caller.
    frequency_value = data.get("frequency")
    missing = "frequency" not in data or frequency_value is None
    if missing:
        frequency = None
        bucket = str(data.get("language") or data.get("word_type") or data.get("corpus_id") or key)
        warning_key = (key, "frequency")
        if warning_key not in warned:
            warned.add(warning_key)
            warnings.append({"code": "FREQUENCY_MISSING_USE_DEFAULT", "path": f"{path_prefix}/{index}/frequency", "message": "missing/null frequency sorted as 0; this is not an observed count", "details": {"key": key}})
    else:
        frequency = integer(frequency_value, name="frequency", path=f"{path_prefix}/{index}/frequency", minimum=0, decimal_strings=True)
    metadata_missing = any(data.get(field) is None for field in ("language", "word_type", "corpus_id"))
    if metadata_missing:
        warning_key = (key, "metadata")
        if warning_key not in warned:
            warned.add(warning_key)
            warnings.append({"code": "FREQUENCY_METADATA_MISSING", "path": f"{path_prefix}/{index}", "message": "language/word_type/corpus missing; candidate assigned to unknown comparability bucket", "details": {"key": key}})
    priority = integer(data.get("priority", data.get("rule_priority", 0)), name="priority", path=f"{path_prefix}/{index}/priority", minimum=0)
    pos_values: list[str] = []
    raw_pos = data.get("pos_candidates")
    if isinstance(raw_pos, list):
        pos_values = [str(value) for value in raw_pos if value is not None]
    if data.get("pos") is not None:
        pos_values.insert(0, str(data["pos"]))
    pos_values = list(dict.fromkeys(pos_values))
    valid_pos = [value for value in pos_values if value in NINE_POS_SET]
    invalid_pos = [value for value in pos_values if value not in NINE_POS_SET]
    return Candidate(
        text=key,
        start=0,
        end=len(key),
        length=len(key),
        frequency=frequency,
        rank_frequency=frequency or 0,
        missing_frequency=missing,
        priority=priority,
        rule_id=str(data.get("rule_id", data.get("id", f"dict:{index}"))),
        entry_index=index,
        origin=str(data.get("origin", "dictionary")),
        language=_optional_text(data.get("language")),
        word_type=_optional_text(data.get("word_type")),
        corpus_id=_optional_text(data.get("corpus_id")),
        pos=valid_pos[0] if len(valid_pos) == 1 and not invalid_pos else None,
        pos_candidates=valid_pos,
        invalid_pos_candidates=invalid_pos,
        record_id=str(data["record_id"]) if data.get("record_id") is not None else (str(data["id"]) if data.get("id") is not None else None),
        record_version=str(data["record_version"]) if data.get("record_version") is not None else (str(data["version"]) if data.get("version") is not None else None),
        validation_status=_record_validation_status(data),
        source=str(data["source"]) if data.get("source") is not None else None,
    )


def _optional_text(value: Any) -> str | None:
    """Convert declared string metadata, rejecting non-string values."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise StableError("DICTIONARY_ENTRY_INVALID", "metadata must be a string or null", "/payload/dictionary")
    return value


def _allow_nondefault_records(payload: dict[str, Any], storage_value: Any = None) -> bool:
    """Read the explicit opt-in for non-active records, never from view=all alone."""
    value: Any = payload.get("allow_nondefault_records", payload.get("include_nondefault_records", False))
    if isinstance(storage_value, dict) and "allow_nondefault_records" in storage_value:
        value = storage_value["allow_nondefault_records"]
    if not isinstance(value, bool):
        raise StableError("POLICY_INVALID", "allow_nondefault_records must be boolean", "/payload/allow_nondefault_records")
    return value


def _nondefault_warning(warnings: list[dict[str, Any]], path: str, status: str | None, record_id: Any = None) -> None:
    """Record use of a non-default/unverified knowledge record once per path."""
    warning = {
        "code": "EXPLICIT_NONDEFAULT_RECORD_USED",
        "path": path,
        "message": "explicit non-default record used only for this request; default pointer unchanged",
        "details": {"record_id": str(record_id) if record_id is not None else None, "status": status},
    }
    if warning not in warnings:
        warnings.append(warning)


def _load_inline(payload: dict[str, Any], warnings: list[dict[str, Any]]) -> list[Candidate]:
    """Load enabled active inline entries unless non-default use is opted in."""
    raw = payload.get("dictionary", payload.get("entries", []))
    if isinstance(raw, dict):
        raw = raw.get("entries", raw.get("records", []))
    require_array(raw, "/payload/dictionary")
    allow_nondefault = _allow_nondefault_records(payload)
    warned: set[tuple[str, str]] = set()
    candidates: list[Candidate] = []
    for index, entry in enumerate(raw):
        data = _entry_payload(entry)
        if data.get("enabled") is False or (isinstance(data.get("flags"), dict) and data["flags"].get("enabled") is False):
            continue
        status = _record_validation_status(data)
        path = f"/payload/dictionary/{index}"
        if status is not None and status not in ACTIVE_RECORD_STATUSES:
            if not allow_nondefault:
                warning = {
                    "code": "NONDEFAULT_RECORD_EXCLUDED",
                    "path": path,
                    "message": "non-active dictionary record excluded from default segmentation; use an explicit record reference to opt in",
                    "details": {"status": status, "record_id": data.get("record_id", data.get("id"))},
                }
                if warning not in warnings:
                    warnings.append(warning)
                continue
            _nondefault_warning(warnings, path, status, data.get("record_id", data.get("id")))
        candidates.append(_candidate_from_entry(entry, index, warnings, warned))
    return candidates


def _load_storage(
    payload: dict[str, Any],
    text: str | None,
    profile: dict[str, Any],
    warnings: list[dict[str, Any]],
    warned: set[tuple[str, str]] | None = None,
    skip_keys: set[str] | None = None,
    window_query: bool = False,
    query_statistics: dict[str, int] | None = None,
) -> list[Candidate]:
    """Batch-read dictionary records for whole text or a bounded stream window."""
    storage_value = payload.get("storage", payload.get("storage_root"))
    explicit_refs = payload.get("dictionary_refs", [])
    if storage_value is None:
        if explicit_refs:
            raise StableError("STORAGE_ROOT_REQUIRED", "explicit dictionary_refs require a storage root", "/payload/storage")
        return []
    if explicit_refs:
        require_array(explicit_refs, "/payload/dictionary_refs")
        root = storage_value if isinstance(storage_value, (str, Path)) else storage_value.get("root") if isinstance(storage_value, dict) else None
        store = open_store(root)
        result = []
        warned: set[tuple[str, str]] = set()
        for index, ref in enumerate(explicit_refs):
            if not isinstance(ref, dict) or not ref.get("record_id"):
                raise StableError("DICTIONARY_REF_INVALID", "each explicit reference needs record_id", f"/dictionary_refs/{index}")
            record = store.get("knowledge", str(ref["record_id"]), ref.get("version"))
            if query_statistics is not None:
                query_statistics["storage_explicit_record_read_count"] += 1
                query_statistics["storage_returned_record_count"] += 1
            expected_hash = ref.get("content_hash")
            actual_hash = record["record"].get("content_hash")
            if expected_hash is not None and actual_hash != expected_hash:
                raise StableError("RECORD_HASH_MISMATCH", "explicit dictionary record content hash does not match", f"/dictionary_refs/{index}/content_hash")
            result.append(_candidate_from_entry(record["record"], index, warnings, warned, f"/dictionary_refs/{index}", explicit=True))
            if record.get("validation_status") not in ACTIVE_RECORD_STATUSES:
                _nondefault_warning(warnings, f"/dictionary_refs/{index}", record.get("validation_status"), record.get("record_id"))
        return result
    if isinstance(storage_value, dict):
        root = storage_value.get("root")
        category = storage_value.get("category", "knowledge")
        view = storage_value.get("view", "default")
    else:
        root = storage_value
        category = "knowledge"
        view = "default"
    if view not in {"default", "all"}:
        raise StableError("STORAGE_VIEW_INVALID", "segmentation storage view must be default or all", "/payload/storage/view")
    allow_nondefault = _allow_nondefault_records(payload, storage_value)
    if view == "all" and not allow_nondefault:
        warning = {
            "code": "NONDEFAULT_RECORD_VIEW_RESTRICTED",
            "path": "/payload/storage/view",
            "message": "view=all does not authorize pending/quarantined records; only default active/valid records were read",
        }
        if warning not in warnings:
            warnings.append(warning)
        view = "default"
    if allow_nondefault and view != "all":
        raise StableError(
            "NONDEFAULT_RECORD_EXPLICIT_REFERENCE_REQUIRED",
            "bulk non-default use requires storage.view=all and an explicit opt-in; prefer dictionary_refs",
            "/payload/allow_nondefault_records",
        )
    store = open_store(root)
    max_key = profile["max_dictionary_key_chars"]
    # Whole-text callers use one occurrence-filtered batch pass.  Streaming
    # callers pass a bounded window and skip keys already materialized into
    # their candidate cache; neither mode reads the entire dictionary.
    if text is None:
        return []
    query_active = profile["_query_policy"].active
    query_all_sentinel = "\x00query-key-all-keys-v1"
    wanted: set[str] = set()
    if window_query and query_active and skip_keys is not None and query_all_sentinel in skip_keys:
        return []
    if window_query and not query_active:
        wanted = {
            text[start:start + length]
            for start in range(len(text))
            for length in range(1, min(max_key, len(text) - start) + 1)
            if skip_keys is None or text[start:start + length] not in skip_keys
        }
        if not wanted:
            return []
        if skip_keys is not None:
            skip_keys.update(wanted)
        found = store.get_many(category, sorted(wanted), view=view)
    elif query_active:
        # The store indexes exact record keys, not derived normalized keys.
        # Read the bounded key universe once; actual occurrence matching and
        # legality still happen at each source position.  This correctness
        # fallback intentionally does not claim exact-substring I/O pruning.
        found = store.get_many(category, None, view=view, predicate=lambda key: len(key) <= max_key)
        if window_query and skip_keys is not None:
            skip_keys.add(query_all_sentinel)
            skip_keys.update(found)
    else:
        found = store.get_many(
            category, None, view=view,
            predicate=lambda key: len(key) <= max_key and key in text,
        )
    if query_statistics is not None:
        query_statistics["storage_batch_query_count"] += 1
        if window_query:
            query_statistics["storage_requested_key_count"] += len(wanted)
        query_statistics["storage_returned_record_count"] += sum(record is not None for record in found.values())
    if warned is None:
        warned = set()
    candidates: list[Candidate] = []
    for index, key in enumerate(sorted(found)):
        record = found[key]
        if record is None:
            continue
        status = record.get("validation_status")
        if status not in ACTIVE_RECORD_STATUSES:
            if not allow_nondefault:
                continue
            _nondefault_warning(warnings, f"/storage/records/{key}", status, record.get("record_id"))
        candidates.append(_candidate_from_entry(record["record"], index, warnings, warned, "/storage/records"))
    return candidates


def _explicit_forced_cuts(payload: dict[str, Any], text_length: int | None = None) -> set[int]:
    """Read literal global code-point cut positions supplied by the request."""
    raw = None
    for key in ("forced_boundaries", "boundaries", "break_positions"):
        if payload.get(key) is not None:
            raw = payload[key]
            break
    if raw is None:
        return set()
    require_array(raw, "/payload/forced_boundaries")
    cuts: set[int] = set()
    for index, item in enumerate(raw):
        path = f"/payload/forced_boundaries/{index}"
        if isinstance(item, dict):
            if "end" in item:
                value = item["end"]
            elif "position" in item:
                value = item["position"]
            else:
                raise StableError("BOUNDARY_INVALID", "boundary object requires end or position", path)
        else:
            value = item
        position = integer(value, name="boundary", path=path, minimum=0, maximum=text_length)
        if 0 < position and (text_length is None or position < text_length):
            cuts.add(position)
    return cuts


def _symbols(payload: dict[str, Any]) -> set[str]:
    """Build the A.0 symbol set, preserving each character as its own unit."""
    symbols = set(DEFAULT_SYMBOLS)
    if payload.get("disable_default_symbols") is True:
        symbols.clear()
    explicit = payload.get("symbols", payload.get("symbol_chars", payload.get("symbol_set")))
    if explicit is not None:
        if isinstance(explicit, dict):
            explicit = explicit.get("chars")
        require_array(explicit, "/payload/symbols")
        for item in explicit:
            if not isinstance(item, str):
                raise StableError("SYMBOL_SET_INVALID", "symbols must be strings", "/payload/symbols")
            symbols.update(item)
    return symbols


def _char_category(character: str, symbols: set[str]) -> str:
    """Classify one code point without inferring semantics for unknown text."""
    if character.isspace():
        return "whitespace"
    unicode_category = unicodedata.category(character)
    if unicode_category == "Cc":
        return "control"
    if unicode_category == "Cf":
        return "format"
    if unicode_category.startswith("Z"):
        return "separator"
    if character in symbols or unicode_category.startswith("P"):
        return "punctuation"
    if unicode_category.startswith("M"):
        return "combining"
    if unicode_category.startswith("S"):
        return "symbol"
    if unicode_category.startswith("C"):
        return "special"
    return "text"


def _is_text_character(character: str, symbols: set[str]) -> bool:
    """Letters/digits/combining marks may occur inside an ordinary word."""
    return _char_category(character, symbols) in {"text", "combining"} and not character.isspace()


def _prepare_entry_query_keys(entries: Iterable[Candidate], query_map: QueryKeyMap) -> None:
    """Attach derived keys without replacing exact dictionary/source text."""
    for entry in entries:
        entry.dictionary_key = entry.text
        entry.query_key = query_map.normalize_value(entry.text) if query_map.policy.active else None


def _entry_match(
    text: str,
    position: int,
    entry: Candidate,
    query_map: QueryKeyMap | None,
    remaining: int | None = None,
) -> int | None:
    """Return the exclusive source end of a legal prefix match.

    Normalized matches use the original source mapping and may have a source
    length different from the dictionary key's code-point length.  Exact
    matching retains the original length and prefix checks.
    """
    if query_map is not None and query_map.policy.active:
        matched = query_map.match(position, entry.query_key if entry.query_key is not None else entry.text)
        if matched is None:
            return None
        end = matched[1]
    else:
        if entry.length <= 0:
            return None
        end = position + entry.length
        if remaining is not None and entry.length > remaining:
            return None
        if not text.startswith(entry.text, position):
            return None
    if end <= position or (remaining is not None and end - position > remaining):
        return None
    return end


def _position_index_character(text: str, position: int, query_map: QueryKeyMap | None) -> str:
    """Select the first-character bucket for exact or normalized lookup."""
    if query_map is not None and query_map.policy.active:
        query_start, _ = query_map.query_span(position, position + 1)
        if query_start < len(query_map.normalized_text):
            return query_map.normalized_text[query_start]
    return text[position]


def _entries_by_first_char(
    entries: list[Candidate],
    profile: dict[str, Any] | None = None,
    query_map: QueryKeyMap | None = None,
) -> dict[str, tuple[Candidate, ...]]:
    """Build the deterministic first-code-point dictionary index.

    Query-key mode indexes the first normalized code point.  Duplicate records
    remain candidates because record version/source may be material to callers.
    The optional per-first-char bound is a memory guard, not silent truncation.
    """
    query_active = (
        (query_map is not None and query_map.policy.active)
        or bool(profile is not None and profile.get("_query_policy") is not None and profile["_query_policy"].active)
    )
    grouped: dict[str, list[Candidate]] = {}
    for entry in entries:
        index_key = entry.query_key if query_active else entry.text
        if not index_key:
            continue
        grouped.setdefault(index_key[0], []).append(entry)
    maximum = (profile or DEFAULT_PROFILE)["max_entries_per_first_char"]
    for first, bucket in grouped.items():
        if len(bucket) > maximum:
            raise StableError(
                "LIMIT_EXCEEDED", "dictionary first-character bucket exceeds the configured maximum",
                "/payload/profile/max_entries_per_first_char",
                details={"first_char": first, "entry_count": len(bucket), "maximum": maximum},
            )
    return {first: tuple(bucket) for first, bucket in grouped.items()}


def _known_word_starts(
    text: str,
    symbols: set[str],
    entries: list[Candidate],
    forced_cuts: set[int] | None = None,
    rule_outcomes: dict[int, dict[str, Any]] | None = None,
    stop: int | None = None,
    first_char_index: dict[str, tuple[Candidate, ...]] | None = None,
    statistics: dict[str, int] | None = None,
    profile: dict[str, Any] | None = None,
    query_map: QueryKeyMap | None = None,
) -> set[int]:
    """Find every legal dictionary/rule prefix for unknown-run stopping.

    ``stop`` limits scanning to the prefix being committed.  The extra position
    is included by the streaming caller when it needs to know whether the
    commit point itself is a real unknown-run boundary.
    """
    starts: set[int] = set()
    limit = len(text) if stop is None else min(len(text), stop)
    index = first_char_index if first_char_index is not None else _entries_by_first_char(entries)
    use_first_char = profile["first_char_filter"] if profile is not None and "first_char_filter" in profile else True
    for start in range(limit):
        if not _is_text_character(text[start], symbols):
            continue
        if rule_outcomes and any(_legal_span(text, start, candidate.end, symbols, forced_cuts) for candidate in rule_outcomes.get(start, {}).get("candidates", [])):
            starts.add(start)
            continue
        index_char = _position_index_character(text, start, query_map)
        bucket = index.get(index_char, ()) if use_first_char else tuple(entries)
        if statistics is not None:
            statistics["prefix_bucket_checks"] += len(bucket)
        for entry in bucket:
            end = _entry_match(text, start, entry, query_map, len(text) - start)
            if end is not None and _legal_span(text, start, end, symbols, forced_cuts):
                starts.add(start)
                break
    return starts


def _legal_span(text: str, start: int, end: int, symbols: set[str], forced_cuts: set[int] | None = None) -> bool:
    """Reject spans crossing forced symbols or declared rule boundaries."""
    if end <= start or end > len(text):
        return False
    if forced_cuts is not None and any(position in forced_cuts for position in range(start + 1, end)):
        return False
    return all(_is_text_character(text[index], symbols) for index in range(start, end))


def _unknown_candidate(text: str, position: int, symbols: set[str], mode: str, boundaries: set[int], end_limit: int | None = None) -> Candidate:
    """Create one unknown single character or a bounded ordinary-text run.

    A streaming search supplies ``end_limit`` at its safe commit frontier so a
    provisional run cannot swallow characters in the unresolved suffix.
    """
    category = _char_category(text[position], symbols)
    end = position + 1
    limit = len(text) if end_limit is None else min(len(text), end_limit)
    origin = "single_char"
    rule_id = f"unknown.{category}"
    if mode == "run" and category in {"text", "combining"}:
        while end < limit and _is_text_character(text[end], symbols) and end not in boundaries:
            end += 1
        if end - position > 1:
            origin = "unknown_run"
            rule_id = "unknown.run"
    return Candidate(
        text=text[position:end],
        start=position,
        end=end,
        length=end - position,
        frequency=None,
        rank_frequency=0,
        missing_frequency=True,
        priority=-1,
        rule_id=rule_id,
        entry_index=10**9,
        origin=origin,
        word_type="unknown" if category in {"text", "combining"} else category,
        category=category,
        cut=category not in {"text", "combining"},
    )


def _validate_rule_action(action: dict[str, Any], path: str, text: str, position: int, symbols: set[str], forced_cuts: set[int] | None = None, *, allow_symbol: bool = False) -> int:
    """Validate a literal candidate length/range before any state changes."""
    op = _rule_op(action, path, action=True)
    if op != "add_candidate":
        return 0
    length_value = action.get("length")
    if length_value is None and action.get("text") is not None:
        literal = require_string(action["text"], f"{path}/text", allow_empty=False)
        length = len(literal)
        if not text.startswith(literal, position):
            raise StableError("RULE_MATCH_INVALID", "rule candidate text does not match current input", f"{path}/text")
    elif length_value is not None:
        length = integer(length_value, name="length", path=f"{path}/length", minimum=1)
    else:
        raise StableError("RULE_SET_INVALID", "add_candidate requires length or literal text", path)
    end = position + length
    legal = end <= len(text) and (_legal_span(text, position, end, symbols, forced_cuts) or (allow_symbol and end == position + 1))
    if not legal:
        raise StableError("RULE_CANDIDATE_OUT_OF_BOUNDS", "rule candidate crosses text, symbol or forced boundary", path, details={"position": position, "end": end, "text_length": len(text)})
    return length


def _condition_matches(
    condition: dict[str, Any],
    text: str,
    position: int,
    end: int,
    position_offset: int = 0,
    global_length: int | None = None,
    final: bool = True,
) -> bool:
    """Evaluate one registered operator against the current code point only.

    Streaming positions are translated to global code-point offsets.  An
    ``at_end`` condition stays false until the final chunk has arrived; a
    temporary chunk tail is not mistaken for the end of the whole input.
    """
    op = _rule_op(condition, "/condition")
    character = text[position:position + 1]
    global_position = position + position_offset
    total_length = len(text) + position_offset if global_length is None else global_length
    if op == "char_in":
        return any(character in value for value in _rule_values(condition, ("chars", "char", "values", "value"), "/condition/values"))
    if op == "text_in":
        return text.startswith(tuple(_rule_values(condition, ("texts", "values", "value", "text"), "/condition/values")), position)
    if op == "at_start":
        return global_position == 0
    if op == "at_end":
        if not final:
            return False
        length = condition.get("length")
        return end + position_offset == total_length if length is None else global_position + integer(length, name="length", path="/condition/length", minimum=1) == total_length
    raw_range = condition.get("range", condition.get("span"))
    if raw_range is not None:
        start, stop = raw_range
    else:
        start, stop = condition.get("start", condition.get("min")), condition.get("end", condition.get("max"))
    start = integer(start, name="start", path="/condition/start", minimum=0)
    stop = integer(stop, name="end", path="/condition/end", minimum=0)
    return start <= global_position < stop


def _rule_candidates_at(
    text: str,
    position: int,
    rules: list[dict[str, Any]],
    symbols: set[str],
    statistics: dict[str, int],
    forced_cuts: set[int] | None = None,
    position_offset: int = 0,
    global_length: int | None = None,
    final: bool = True,
) -> dict[str, Any]:
    """Execute enabled rules once at a position.

    Conditions are ANDed.  Rule order is layer, descending priority, rule id
    and declaration index.  ``stop_on_match`` suppresses later rules at this
    position only.  ``cut`` ends the current code-point unit; ``boundary``
    records and enforces a literal end offset.  Marks are attached to the
    selected token at the same start.
    """
    outcome: dict[str, Any] = {"candidates": [], "hits": [], "marks": [], "boundaries": [], "annotations": []}
    stopped = False
    for rule in rules:
        if stopped:
            break
        rule_path = rule["_path"]
        rule_id = rule["rule_id"]
        layer_number = rule["layer"]
        if not rule.get("enabled", True) or not rule.get("layer_enabled", True):
            continue
        conditions = rule.get("conditions", [])
        if not all(_condition_matches(condition, text, position, position + 1, position_offset, global_length, final) for condition in conditions):
            continue
        matched_literals: list[str] = []
        for condition in conditions:
            condition_op = _rule_op(condition, rule_path)
            if condition_op in {"char_in", "text_in"}:
                value_keys = ("chars", "char", "values", "value") if condition_op == "char_in" else ("texts", "values", "value", "text")
                matched_literals.extend(value for value in _rule_values(condition, value_keys, rule_path) if text.startswith(value, position))
        statistics["rule_match_count"] += 1
        if statistics["rule_match_count"] > statistics["max_rule_matches"]:
            raise StableError("LIMIT_EXCEEDED", "rule match budget exceeded", "/payload/profile/max_rule_matches")
        actions = rule["_actions"]
        produced: list[Candidate] = []
        marks: list[str] = []
        action_names: list[str] = []
        hit_end = position + 1
        for action, action_path in actions:
            op = _rule_op(action, action_path, action=True)
            action_names.append(op)
            if op == "add_candidate" and action.get("length") is None and action.get("text") is None and matched_literals:
                action = {**action, "text": max(matched_literals, key=len)}
            if op in {"add_candidate", "boundary"} and not final:
                remaining = len(text) - position
                raw_length = action.get("length")
                needs_more = False
                if raw_length is not None:
                    declared_length = integer(raw_length, name="length", path=f"{action_path}/length", minimum=1)
                    needs_more = declared_length > remaining
                elif op == "add_candidate" and isinstance(action.get("text"), str):
                    literal = action["text"]
                    needs_more = len(literal) > remaining and literal.startswith(text[position:])
                if needs_more:
                    # The declaration may become valid after the next chunk.
                    # Do not emit a provisional candidate or a false boundary.
                    continue
            if op == "add_candidate":
                length = _validate_rule_action(action, action_path, text, position, symbols, forced_cuts, allow_symbol=layer_number == 3)
                raw_frequency = action.get("frequency")
                frequency = None if raw_frequency is None else integer(raw_frequency, name="frequency", path=f"{action_path}/frequency", minimum=0)
                priority = integer(action.get("priority", rule.get("priority", 0)), name="priority", path=f"{action_path}/priority", minimum=0)
                pos_values: list[str] = []
                for key in ("pos", "category"):
                    if action.get(key) is not None:
                        value = require_string(action[key], f"{action_path}/{key}")
                        if key == "pos" and value not in NINE_POS_SET:
                            # Declarative rules must not silently introduce a
                            # tenth POS or reuse word_type/category as POS.
                            raise StableError("RULE_SET_INVALID", "pos must be one of the nine declared labels", f"{action_path}/pos", details={"pos": value, "allowed": list(NINE_POS)})
                        if key == "pos":
                            pos_values.append(value)
                candidate = Candidate(
                    text=text[position:position + length],
                    start=position,
                    end=position + length,
                    length=length,
                    frequency=frequency,
                    rank_frequency=frequency or 0,
                    missing_frequency=frequency is None,
                    priority=priority,
                    rule_id=rule_id,
                    entry_index=rule["_index"],
                    origin="rule",
                    language=_optional_text(action.get("language")),
                    word_type=_optional_text(action.get("word_type")) or rule.get("word_type"),
                    corpus_id=_optional_text(action.get("corpus_id")),
                    pos=pos_values[0] if len(pos_values) == 1 else None,
                    pos_candidates=pos_values,
                    cut=bool(action.get("cut", False)),
                    category=_optional_text(action.get("category")),
                    rule_layer=layer_number,
                    rule_ids=[rule_id],
                )
                produced.append(candidate)
                outcome["candidates"].append(candidate)
                hit_end = max(hit_end, candidate.end)
            elif op in {"cut", "boundary"}:
                length = 1 if op == "cut" else integer(action.get("length", 1), name="length", path=f"{action_path}/length", minimum=1)
                end = position + length
                if end > len(text):
                    raise StableError("RULE_BOUNDARY_OUT_OF_BOUNDS", "rule boundary exceeds text", action_path, details={"position": position, "end": end, "text_length": len(text)})
                if op == "boundary" and forced_cuts is not None and end < len(text):
                    forced_cuts.add(end)
                boundary_scope = action.get("boundary", action.get("boundary_type", action.get("scope")))
                boundary = {
                    "rule_id": rule_id, "layer": layer_number, "start": position, "end": end,
                    "op": op, "rule_path": rule_path,
                    "sentence_end": action.get("sentence_end") is True or boundary_scope in {"sentence", "sentence_end"},
                    "boundary_scope": boundary_scope,
                }
                outcome["boundaries"].append(boundary)
                if layer_number in EXTENDED_RULE_LAYERS:
                    outcome["annotations"].append(_extended_annotation(
                        kind="sentence_boundary", rule=rule, layer_number=layer_number,
                        start=position, end=end, action=op, mark_type="sentence_boundary",
                        mark=None, pos_values=[], mapping=None, slots=None,
                    ))
                hit_end = max(hit_end, end)
            elif op == "mark":
                if layer_number in EXTENDED_RULE_LAYERS:
                    if not final and _extended_span_exceeds(action, text, position):
                        # The declared phrase/tag/intent span may become valid
                        # after the next chunk; do not emit a truncated fact.
                        continue
                    annotation = _extended_mark_annotation(
                        action, action_path, rule, text, position, matched_literals,
                    )
                    if annotation is not None:
                        outcome["annotations"].append(annotation["annotation"])
                        hit_end = max(hit_end, annotation["end"])
                        if annotation["annotation"]["kind"] == "sentence_boundary":
                            outcome["boundaries"].append({
                                "rule_id": rule_id, "layer": layer_number,
                                "start": position, "end": annotation["end"],
                                "op": "boundary", "rule_path": rule_path,
                                "sentence_end": True, "boundary_scope": "sentence",
                            })
                else:
                    mark = action.get("mark", action.get("value", action.get("name")))
                    if not isinstance(mark, str) or not mark:
                        raise StableError("RULE_SET_INVALID", "mark action requires a nonempty string", f"{action_path}/mark")
                    if mark not in marks:
                        marks.append(mark)
                    if mark not in outcome["marks"]:
                        outcome["marks"].append(mark)
            elif op in {"stop", "stop_on_match"}:
                stopped = True
        for candidate in produced:
            candidate.marks = list(marks)
        if "cut" in action_names:
            cut_end = max((candidate.end for candidate in produced), default=position + 1)
            if forced_cuts is not None and cut_end < len(text):
                forced_cuts.add(cut_end)
            for candidate in produced:
                candidate.cut = True
            outcome["boundaries"].append({"rule_id": rule_id, "layer": layer_number, "start": position, "end": cut_end, "op": "cut", "rule_path": rule_path})
        stop_on_match = bool(rule.get("stop_on_match", False)) or "stop" in action_names or "stop_on_match" in action_names
        if stop_on_match:
            stopped = True
        hit = {
            "rule_id": rule_id,
            "layer": layer_number,
            "rule_path": rule_path,
            "start": position,
            "end": hit_end,
            "candidate_count": len(produced),
            "actions": action_names,
            "marks": list(marks),
            "stop_on_match": stop_on_match,
        }
        if layer_number in EXTENDED_RULE_LAYERS:
            # SUP-30-06 LYR-R6: a repeated identical extended hit is idempotent.
            duplicate = any(
                existing["rule_id"] == rule_id
                and existing["start"] == position
                and existing["end"] == hit_end
                for existing in outcome["hits"]
            )
            if duplicate:
                continue
            # SUP-30-06 LYR-R7 requires every extended hit to carry its
            # versioned evidence: layer, rule id, span, action, priority,
            # rule_version and source.
            hit["span"] = {"start": position, "end": hit_end}
            hit["action"] = action_names[0] if len(action_names) == 1 else None
            hit["priority"] = rule["priority"]
            hit["rule_version"] = rule.get("rule_version")
            hit["source"] = _rule_source(rule)
        outcome["hits"].append(hit)
        statistics["rule_hit_count"] += 1
    return outcome


def _prepare_rule_matches(
    text: str,
    rules: list[dict[str, Any]],
    symbols: set[str],
    statistics: dict[str, int],
    forced_cuts: set[int],
    position_offset: int = 0,
    global_length: int | None = None,
    final: bool = True,
) -> dict[int, dict[str, Any]]:
    """Precompute bounded rule outcomes for every code-point start."""
    outcomes: dict[int, dict[str, Any]] = {}
    for position in range(len(text)):
        outcome = _rule_candidates_at(text, position, rules, symbols, statistics, forced_cuts, position_offset, global_length, final)
        if outcome["hits"] or outcome["candidates"] or outcome["boundaries"] or outcome["annotations"]:
            outcomes[position] = outcome
    return outcomes


def _prepare_rules(rules: Any, profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Flatten validated layers into deterministic execution order."""
    document = _rule_document(rules)
    if document is None:
        return []
    prepared: list[dict[str, Any]] = []
    for layer_index, raw_layer in enumerate(document.get("layers", [])):
        layer = raw_layer
        layer_number = layer["layer"]
        layer_priority = integer(layer.get("priority", 0), name="priority", path=f"/payload/rules/layers/{layer_index}/priority", minimum=0)
        for rule_index, raw_rule in enumerate(layer.get("rules", [])):
            rule = dict(raw_rule)
            rule["layer"] = layer_number
            rule["layer_priority"] = layer_priority
            rule["layer_enabled"] = layer.get("enabled", True)
            rule["_path"] = f"/payload/rules/layers/{layer_index}/rules/{rule_index}"
            rule["_index"] = rule_index
            rule["_document_source"] = document.get("source")
            rule["rule_id"] = str(rule.get("rule_id", rule.get("id", f"layer-{layer_number}.rule-{rule_index}")))
            rule["priority"] = integer(rule.get("priority", layer_priority), name="priority", path=f"{rule['_path']}/priority", minimum=0)
            rule["_actions"] = _rule_actions(rule, rule["_path"], layer_number)
            prepared.append(rule)
    if len(prepared) > profile["max_rules"]:
        raise StableError("LIMIT_EXCEEDED", "rule count exceeds configured maximum", "/payload/profile/max_rules")
    prepared.sort(key=lambda rule: (rule["layer"], -rule["priority"], rule["rule_id"], rule["_index"]))
    return prepared


def _rule_source(rule: dict[str, Any]) -> str:
    """Return the versioned evidence source for one prepared rule."""
    source = rule.get("source") or rule.get("_document_source")
    return source if isinstance(source, str) and source else "rules"


def _extended_annotation(
    *,
    kind: str,
    rule: dict[str, Any],
    layer_number: int,
    start: int,
    end: int,
    action: str,
    mark_type: str | None,
    mark: str | None,
    pos_values: list[str],
    mapping: Any,
    slots: Any,
) -> dict[str, Any]:
    """Build one read-only layer 4-7 annotation record with its evidence."""
    return {
        "kind": kind,
        "layer": layer_number,
        "rule_id": rule["rule_id"],
        "start": start,
        "end": end,
        "action": action,
        "priority": rule["priority"],
        "rule_version": rule.get("rule_version"),
        "source": _rule_source(rule),
        "mark_type": mark_type,
        "mark": mark,
        "pos": pos_values,
        "mapping": mapping,
        "slots": slots,
        "rule_path": rule["_path"],
        "span_basis": "relative_to_match",
    }


def _extended_span_exceeds(action: dict[str, Any], text: str, position: int) -> bool:
    """Return whether a declared annotation span needs a later chunk."""
    raw_span = action.get("span")
    if raw_span is not None:
        try:
            return position + int(raw_span[1]) > len(text)
        except (TypeError, ValueError, IndexError):
            return False
    length = action.get("length")
    if length is None:
        return False
    try:
        return position + int(length) > len(text)
    except (TypeError, ValueError):
        return False


def _extended_span(
    action: dict[str, Any],
    action_path: str,
    text: str,
    position: int,
    matched_literals: list[str],
) -> tuple[int, int]:
    """Resolve a relative annotation span against the current match position."""
    raw_span = action.get("span")
    if raw_span is None:
        default_length = action.get("length")
        if default_length is None and matched_literals:
            default_length = max(len(item) for item in matched_literals)
        length = integer(
            default_length if default_length is not None else 1,
            name="length", path=f"{action_path}/length", minimum=1,
        )
        start, end = position, position + length
    else:
        start = position + integer(raw_span[0], name="start", path=f"{action_path}/span/0", minimum=0)
        end = position + integer(raw_span[1], name="end", path=f"{action_path}/span/1", minimum=0)
    if start < 0 or end > len(text) or end < start:
        raise StableError(
            "RULE_BOUNDARY_OUT_OF_BOUNDS", "rule annotation span exceeds the current text window",
            f"{action_path}/span",
            details={"start": start, "end": end, "text_length": len(text)},
        )
    return start, end


def _extended_mark_annotation(
    action: dict[str, Any],
    action_path: str,
    rule: dict[str, Any],
    text: str,
    position: int,
    matched_literals: list[str],
) -> dict[str, Any] | None:
    """Map a layer 4-7 mark action to a phrase/tag/intent annotation."""
    mark_type = action.get("mark_type")
    raw_pos = action.get("pos")
    if raw_pos is not None and mark_type in {None, "tag"}:
        kind, mark_type = "pos", "tag"
    elif mark_type == "phrase":
        kind = "phrase"
    elif mark_type == "intent":
        kind = "intent"
    elif mark_type == "sentence_boundary":
        kind = "sentence_boundary"
    else:
        return None
    rule_version = rule.get("rule_version")
    if not isinstance(rule_version, str) or not rule_version:
        raise StableError("RULE_SET_INVALID", "layers 4-7 hits require rule_version", f"{rule['_path']}/rule_version")
    start, end = _extended_span(action, action_path, text, position, matched_literals)
    pos_values: list[str] = []
    if raw_pos is not None:
        raw_values = raw_pos if isinstance(raw_pos, list) else [raw_pos]
        pos_values = sorted({require_string(value, f"{action_path}/pos") for value in raw_values})
    mark = action.get("mark", action.get("value", action.get("name")))
    annotation = _extended_annotation(
        kind=kind, rule=rule, layer_number=rule["layer"], start=start, end=end,
        action="mark", mark_type=mark_type,
        mark=mark if isinstance(mark, str) and mark else None,
        pos_values=pos_values, mapping=action.get("mapping"), slots=action.get("slots"),
    )
    return {"annotation": annotation, "end": end}


def _layer_annotations(
    rule_outcomes: dict[int, dict[str, Any]] | None,
    text: str | None,
    position_offset: int = 0,
    sink: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Collect layer 4-7 annotations and translate spans to global offsets."""
    bucket = sink if sink is not None else {
        "phrases": [], "pos_tags": [], "sentence_boundaries": [],
        "intent_candidates": [], "suppressed_rules": [],
    }
    if not rule_outcomes:
        return bucket
    target = {
        "phrase": "phrases",
        "pos": "pos_tags",
        "intent": "intent_candidates",
        "sentence_boundary": "sentence_boundaries",
    }
    for position in sorted(rule_outcomes):
        for annotation in rule_outcomes[position].get("annotations", []):
            item = {
                key: value for key, value in annotation.items()
                if key not in {"kind", "rule_path", "start", "end"}
            }
            item["span"] = {
                "start": annotation["start"] + position_offset,
                "end": annotation["end"] + position_offset,
            }
            if text is not None:
                item["text"] = text[annotation["start"]:annotation["end"]]
            bucket[target[annotation["kind"]]].append(item)
    return bucket


def _annotation_identity(item: dict[str, Any]) -> tuple[Any, ...]:
    """Return the idempotent identity of one annotation or hit."""
    return (
        item.get("layer"), item.get("rule_id"), item.get("action"),
        item["span"]["start"], item["span"]["end"],
        tuple(item.get("pos") or []), item.get("mark_type"), item.get("mark"),
        item.get("rule_version"),
    )


def _finalize_layer_annotations(
    bucket: dict[str, list[dict[str, Any]]],
) -> dict[str, list[dict[str, Any]]]:
    """Deduplicate annotations and resolve conflicting sentence boundaries.

    SUP-30-06 LYR-R6 makes repeated identical hits idempotent.  Conflicting
    boundaries declared by extended layers let the lower layer win; the
    suppressed declaration is retained as explicit evidence.
    """
    result: dict[str, list[dict[str, Any]]] = {}
    for key in ("phrases", "pos_tags", "intent_candidates"):
        seen: set[tuple[Any, ...]] = set()
        items: list[dict[str, Any]] = []
        for item in sorted(
            bucket[key],
            key=lambda entry: (
                entry["span"]["start"], entry["span"]["end"], -entry["priority"],
                entry["layer"], entry["rule_id"], tuple(entry.get("pos") or []),
            ),
        ):
            identity = _annotation_identity(item)
            if identity in seen:
                continue
            seen.add(identity)
            items.append(item)
        result[key] = items
    groups: dict[int, dict[tuple[Any, ...], dict[str, Any]]] = {}
    for item in bucket["sentence_boundaries"]:
        groups.setdefault(item["span"]["start"], {})[_annotation_identity(item)] = item
    kept: list[dict[str, Any]] = []
    suppressed: list[dict[str, Any]] = list(bucket["suppressed_rules"])
    for start in sorted(groups):
        candidates = sorted(
            groups[start].values(),
            key=lambda entry: (entry["layer"], entry["rule_id"], entry["span"]["end"]),
        )
        winner = candidates[0]
        kept.append(winner)
        for loser in candidates[1:]:
            suppressed.append({
                "rule_id": loser["rule_id"],
                "layer": loser["layer"],
                "span": dict(loser["span"]),
                "reason": "lower_layer_boundary_wins",
                "winner_rule_id": winner["rule_id"],
            })
    result["sentence_boundaries"] = kept
    unique: list[dict[str, Any]] = []
    seen_suppressed: set[tuple[Any, ...]] = set()
    for item in suppressed:
        identity = (item["rule_id"], item["layer"], item["span"]["start"], item["span"]["end"], item["reason"], item.get("winner_rule_id"))
        if identity in seen_suppressed:
            continue
        seen_suppressed.add(identity)
        unique.append(item)
    result["suppressed_rules"] = unique
    return result


def _candidates_at(
    text: str,
    position: int,
    entries: list[Candidate],
    symbols: set[str],
    profile: dict[str, Any],
    warnings: list[dict[str, Any]],
    boundaries: set[int],
    forced_cuts: set[int],
    rule_outcomes: dict[int, dict[str, Any]],
    end_limit: int | None = None,
    first_char_index: dict[str, tuple[Candidate, ...]] | None = None,
    statistics: dict[str, int] | None = None,
    candidate_cache: dict[tuple[Any, ...], list[Candidate]] | None = None,
    query_map: QueryKeyMap | None = None,
) -> list[Candidate]:
    """Find, filter and totally sort all legal candidates at one position.

    Repeated visits to the same graph position reuse the sorted declaration
    list within one search.  The cache key includes the visible end frontier
    and forced-boundary snapshot; entries/rules/symbols are fixed by caller.
    """
    limit = len(text) if end_limit is None else min(len(text), end_limit)
    # The cache is private to one _search invocation; forced_cuts and rule
    # outcomes are therefore fixed for every key in its lifetime.
    cache_key = (position, limit)
    if candidate_cache is not None and cache_key in candidate_cache:
        if statistics is not None:
            statistics["candidate_cache_hit_count"] += 1
        return list(candidate_cache[cache_key])
    if statistics is not None:
        statistics["candidate_scan_position_count"] += 1
    if text[position] in symbols:
        outcome = rule_outcomes.get(position, {})
        hit_ids = [hit["rule_id"] for hit in outcome.get("hits", [])]
        symbol = Candidate(
            text[position], position, position + 1, 1, 0, 0, False, 100,
            "symbols.basic", 0, origin="symbol", word_type="symbol", pos="标点",
            cut=True, category="punctuation", rule_ids=hit_ids,
            marks=list(outcome.get("marks", [])),
        )
        if candidate_cache is not None:
            candidate_cache[cache_key] = [symbol]
        if statistics is not None:
            statistics["candidate_generated_count"] += 1
        return list(candidate_cache[cache_key]) if candidate_cache is not None else [symbol]
    remaining = limit - position
    matches: list[Candidate] = []
    index_char = _position_index_character(text, position, query_map)
    bucket = (first_char_index or _entries_by_first_char(entries, query_map=query_map)).get(index_char, ()) if profile["first_char_filter"] else tuple(entries)
    if statistics is not None:
        statistics["dictionary_first_char_comparison_count"] += len(bucket)
    for entry in bucket:
        entry_end = _entry_match(text, position, entry, query_map, remaining)
        if entry_end is not None and _legal_span(text, position, entry_end, symbols, forced_cuts):
            candidate = Candidate(**{**entry.__dict__, "start": position, "end": entry_end, "length": entry_end - position, "selected": False})
            matches.append(candidate)
    outcome = rule_outcomes.get(position, {"candidates": [], "marks": []})
    for rule_candidate in outcome["candidates"]:
        if rule_candidate.end <= limit and _legal_span(text, position, rule_candidate.end, symbols, forced_cuts):
            matches.append(Candidate(**{**rule_candidate.__dict__, "selected": False}))
    if len(matches) > profile["max_candidates_per_position"]:
        raise StableError("LIMIT_EXCEEDED", "candidate count at position exceeds the configured maximum", "/payload/profile/max_candidates_per_position", details={"position": position})
    if query_map is not None and query_map.policy.active:
        for candidate in matches:
            if candidate.query_key is None:
                candidate.query_key = query_map.normalize_value(candidate.text)
    compare_frequency = True
    if len(matches) > 1:
        first_bucket = matches[0].bucket
        if any(candidate.bucket != first_bucket for candidate in matches[1:]):
            if profile["cross_bucket_policy"] == "error":
                raise StableError("INCOMPARABLE_FREQUENCY", "candidates cross language/type/corpus buckets without a calibration rule", "/payload/frequency_policy/bucket_fields")
            compare_frequency = False
            warning = {"code": "FREQUENCY_BUCKET_DEGRADED", "path": "/payload/frequency_policy", "message": "cross-bucket frequencies not compared directly; priority/length/key/rule_id ordering used"}
            if warning not in warnings:
                warnings.append(warning)
    matches.sort(key=lambda candidate: candidate.sort_key(compare_frequency))
    # Collapse only fully identical declarations at the same edge.  Different
    # record/version/POS/frequency metadata remains separately visible.  The
    # set is membership-only; output order comes solely from ``sort_key``.
    distinct: list[Candidate] = []
    seen_candidates: set[tuple[Any, ...]] = set()
    for candidate in matches:
        identity = candidate.identity()
        if identity in seen_candidates:
            if statistics is not None:
                statistics["duplicate_candidate_count"] += 1
            continue
        seen_candidates.add(identity)
        distinct.append(candidate)
    if statistics is not None:
        statistics["candidate_generated_count"] += len(matches)
    if candidate_cache is not None:
        candidate_cache[cache_key] = distinct
    return list(distinct)


def _search(
    text: str,
    entries: list[Candidate],
    symbols: set[str],
    profile: dict[str, Any],
    warnings: list[dict[str, Any]],
    statistics: dict[str, int],
    trace: list[Any] | None,
    boundaries: set[int],
    forced_cuts: set[int],
    rule_outcomes: dict[int, dict[str, Any]],
    end_limit: int | None = None,
    trace_level: str = "decision",
    backtrack_offset: int = 0,
    first_char_index: dict[str, tuple[Candidate, ...]] | None = None,
    candidate_cache: dict[tuple[Any, ...], list[Candidate]] | None = None,
    query_map: QueryKeyMap | None = None,
) -> list[Candidate]:
    """Iterative depth-first candidate search with bounded backtracking."""
    if not profile["candidate_cache"]:
        candidate_cache = None
    n = len(text) if end_limit is None else min(len(text), end_limit)

    def candidates(position: int) -> list[Candidate]:
        found = _candidates_at(
            text, position, entries, symbols, profile, warnings, boundaries,
            forced_cuts, rule_outcomes, end_limit, first_char_index,
            statistics, candidate_cache, query_map,
        )
        if profile["path_failure_policy"] == "unknown_fallback":
            # Keep unknown preservation after every declared candidate.  DFS
            # tries it only after those candidates fail to complete a path.
            found.append(_unknown_candidate(text, position, symbols, profile["unknown_mode"], boundaries, end_limit))
        return found

    root_candidates = candidates(0) if n else []
    frames: list[dict[str, Any]] = [{"position": 0, "candidates": root_candidates, "next": 0}]
    decisions: list[Candidate] = []
    backtracks = 0
    while True:
        statistics["step_count"] += 1
        if statistics["step_count"] > profile["max_steps"]:
            raise StableError("LIMIT_EXCEEDED", "segmentation step budget exceeded", "/payload/profile/max_steps")
        position = frames[-1]["position"]
        if position == n:
            return decisions
        frame = frames[-1]
        if frame["next"] < len(frame["candidates"]):
            candidate = frame["candidates"][frame["next"]]
            frame["next"] += 1
            decisions.append(candidate)
            statistics["candidate_count"] += 1
            if trace is not None and trace_level in {"decision", "debug"}:
                event: dict[str, Any] = {"decision": "select", "stage": "select", "position": position, "start": position, "end": candidate.end, "text": candidate.text, "rank_frequency": int_or_string(candidate.rank_frequency), "rule_id": candidate.rule_id, "candidate_ids": [candidate.rule_id], "rule_ids": candidate.rule_ids, "origin": candidate.origin, "reason": "ordered_candidate_selected", "result": "selected"}
                if trace_level == "debug":
                    event["sort_key"] = [str(value) for value in candidate.sort_key(compare_frequency=True)]
                trace.append(event)
            child_position = candidate.end
            if child_position < n:
                child_candidates = candidates(child_position)
                frames.append({"position": child_position, "candidates": child_candidates, "next": 0})
            else:
                frames.append({"position": child_position, "candidates": [], "next": 0})
            continue
        if len(frames) == 1:
            if profile["path_failure_policy"] == "strict":
                raise StableError("BACKTRACK_EXHAUSTED", "no complete dictionary/rule path exists", "/payload/text", details={"position": position, "backtrack_count": backtracks})
            raise StableError("BACKTRACK_EXHAUSTED", "unknown fallback failed to advance", "/payload/text")
        frames.pop()
        decisions.pop()
        backtracks += 1
        statistics["backtrack_count"] = backtracks + backtrack_offset
        if statistics["backtrack_count"] > profile["max_backtracks"]:
            raise StableError("BACKTRACK_LIMIT_REACHED", "backtrack limit reached; no complete result claimed", "/payload/profile/max_backtracks")
        if trace is not None and trace_level in {"decision", "debug"}:
            trace.append({"decision": "backtrack", "stage": "backtrack", "position": frames[-1]["position"], "backtrack_count": backtracks, "reason": "candidate_path_exhausted", "result": "discarded_path"})


def _hierarchy_for(tokens: list[dict[str, Any]], raw_hierarchy: Any, warnings: list[dict[str, Any]]) -> None:
    """Attach declared small/same/large hierarchy or explicit missing/invalid state."""
    if raw_hierarchy is None:
        for token in tokens:
            token["hierarchy"] = {"status": "missing", "small": [], "same": [], "large": []}
        if tokens:
            warnings.append({"code": "HIERARCHY_PARTIAL", "path": "/payload/hierarchy_snapshot", "message": "no hierarchy snapshot supplied; hierarchy marked missing"})
        return
    document = require_object(raw_hierarchy, "/payload/hierarchy")
    nodes = document.get("nodes", document)
    if not isinstance(nodes, dict):
        raise StableError("HIERARCHY_INVALID", "hierarchy nodes must be an object keyed by word", "/payload/hierarchy")
    invalid_nodes: set[str] = set()

    def parents_of(key: str) -> list[str]:
        """Read one parent or an explicit multi-parent list without expansion."""
        node = nodes.get(key)
        if not isinstance(node, dict):
            return []
        raw_parents = node.get("parents")
        if raw_parents is None:
            raw_parent = node.get("parent")
            raw_parents = [] if raw_parent is None else [raw_parent]
        if not isinstance(raw_parents, list) or any(not isinstance(parent, str) or not parent for parent in raw_parents):
            invalid_nodes.add(key)
            return []
        return list(dict.fromkeys(raw_parents))

    def reaches_cycle(key: str) -> bool:
        """Depth-first cycle check across all parents in a DAG.

        ``visiting`` is path-local: shared ancestors reached from two parents
        are valid and must not be mistaken for a back-edge.  ``finished`` is
        memoized per top-level check.
        """
        finished: set[str] = set()

        def visit(current: str, path: set[str]) -> bool:
            if current in path:
                return True
            if current in finished:
                return False
            if current not in nodes or not isinstance(nodes[current], dict):
                return False
            next_path = path | {current}
            for parent in parents_of(current):
                if visit(parent, next_path):
                    return True
            finished.add(current)
            return False

        return visit(key, set())

    for key, node in nodes.items():
        if not isinstance(node, dict) or reaches_cycle(key):
            invalid_nodes.add(key)
    for token in tokens:
        key = token["text"]
        if key not in nodes:
            token["hierarchy"] = {"status": "missing", "small": [], "same": [], "large": []}
        elif key in invalid_nodes:
            token["hierarchy"] = {"status": "invalid", "reason": "hierarchy_cycle_or_node_invalid", "small": [], "same": [], "large": []}
            warning = {"code": "HIERARCHY_INVALID", "path": f"/payload/hierarchy/nodes/{key}", "message": "cycle or invalid hierarchy node; expansion stopped"}
            if warning not in warnings:
                warnings.append(warning)
        else:
            node = nodes[key]
            parents = parents_of(key)
            token["hierarchy"] = {
                "status": "present",
                "small": list(node.get("small", node.get("children", []))),
                "same": list(node.get("same", [])),
                "large": list(node.get("large", parents)),
                "parents": parents,
                "notes": node.get("notes", node.get("备注")),
                "multi_parent": len(parents) > 1,
                "comparison_scope": "declared_hierarchy_only; degree/value/emotion mapping undefined",
            }


def _pos_by_key(entries: list[Candidate]) -> dict[str, list[str]]:
    """Collect valid nine-label POS candidates by dictionary key in stable order."""
    values_by_key: dict[str, list[str]] = {}
    for entry in entries:
        if entry.pos_candidates:
            values = values_by_key.setdefault(entry.text, [])
            for pos in entry.pos_candidates:
                if pos not in values:
                    values.append(pos)
    pos_order = {label: index for index, label in enumerate(NINE_POS)}
    return {
        key: sorted(set(values), key=lambda label: pos_order[label])
        for key, values in values_by_key.items()
    }


def validate_pos_candidates(values: Any, path: str = "/pos") -> dict[str, Any]:
    """Validate one label or an array against the nine declared POS labels.

    This is a pure knowledge validator: it never guesses a POS from a word and
    does not activate a record.  Invalid labels raise ``DICTIONARY_ENTRY_INVALID``
    so existing stable error-catalog and CLI contracts remain unchanged.
    """
    raw_values = [values] if isinstance(values, str) else values
    require_array(raw_values, path)
    valid: list[str] = []
    invalid: list[dict[str, Any]] = []
    for index, value in enumerate(raw_values):
        if not isinstance(value, str) or not value:
            raise StableError("DICTIONARY_ENTRY_INVALID", "POS must be a nonempty string", f"{path}/{index}")
        if value not in NINE_POS_SET:
            invalid.append({"pos": value, "index": index})
        elif value not in valid:
            valid.append(value)
    if invalid:
        raise StableError(
            "DICTIONARY_ENTRY_INVALID",
            "POS label is outside the declared nine-label vocabulary",
            f"{path}/{invalid[0]['index']}",
            details={"invalid": invalid, "allowed": list(NINE_POS)},
        )
    return {"valid": True, "pos_candidates": valid, "allowed": list(NINE_POS), "count": len(NINE_POS)}


def _render_tokens(
    text: str,
    decisions: list[Candidate],
    *,
    symbols: set[str],
    rule_outcomes: dict[int, dict[str, Any]],
    pos_by_key: dict[str, list[str]],
    include_pos: bool,
    start_offset: int = 0,
    utf8_base: int = 0,
    index_start: int = 0,
    query_map: QueryKeyMap | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Render selected candidates with global code-point and UTF-8 offsets.

    The returned byte count covers exactly ``decisions``.  Streaming callers
    can therefore advance their UTF-8 base without retaining a global offset
    table or the complete source text.
    """
    tokens: list[dict[str, Any]] = []
    cursor = 0
    local_utf8 = 0
    for sequence, candidate in enumerate(decisions):
        if candidate.start != cursor or candidate.end <= candidate.start:
            raise StableError("SEGMENTATION_GAP", "internal invariant failed: selected candidates are not contiguous", "/payload/text")
        cursor = candidate.end
        is_unknown = candidate.origin in {"single_char", "unknown_run"}
        outcome = rule_outcomes.get(candidate.start, {"marks": []})
        marks = list(dict.fromkeys([*candidate.marks, *outcome.get("marks", [])]))
        rule_refs = list(dict.fromkeys([*candidate.rule_ids, *([candidate.rule_id] if candidate.rule_id else [])]))
        category = candidate.category or _char_category(text[candidate.start], symbols)
        token_text = text[candidate.start:candidate.end]
        token_utf8 = len(token_text.encode("utf-8"))
        absolute_start = start_offset + candidate.start
        absolute_end = start_offset + candidate.end
        token: dict[str, Any] = {
            "index": index_start + sequence,
            "token_id": f"tok-{absolute_start}-{absolute_end}",
            "text": token_text,
            "start": absolute_start,
            "end": absolute_end,
            "length": candidate.end - candidate.start,
            "utf8_start": utf8_base + local_utf8,
            "utf8_end": utf8_base + local_utf8 + token_utf8,
            "is_symbol": candidate.origin == "symbol",
            "unknown": is_unknown,
            "origin": candidate.origin,
            "rule_refs": rule_refs,
            "cut": candidate.cut or candidate.origin == "symbol",
            "char_category": category,
        }
        if query_map is not None and query_map.policy.active:
            qstart, qend = query_map.query_span(candidate.start, candidate.end)
            token["query_key"] = query_map.normalize_value(token_text)
            token["query_span"] = {"start": qstart, "end": qend}
            token["dictionary_key"] = candidate.dictionary_key
            token["source_span_exact"] = True
        if marks:
            token["marks"] = marks
        if candidate.origin == "symbol":
            token["pos"] = "标点"
            token["pos_candidates"] = ["标点"]
            token["pos_status"] = "present"
        if is_unknown:
            token.update({"frequency": None, "rank_frequency": None, "frequency_source": "not_available", "frequency_status": "missing", "language": None, "word_type": candidate.word_type, "corpus_id": None})
        else:
            token.update({
                "frequency": int_or_string(candidate.frequency) if candidate.frequency is not None else None,
                "dictionary_frequency": int_or_string(candidate.frequency) if candidate.frequency is not None else None,
                "rank_frequency": int_or_string(candidate.rank_frequency),
                "frequency_source": "default_zero" if candidate.missing_frequency else "dictionary",
                "frequency_status": "defaulted" if candidate.missing_frequency else "uncalibrated" if None in (candidate.language, candidate.word_type, candidate.corpus_id) else "ok",
                "language": candidate.language,
                "word_type": candidate.word_type,
                "corpus_id": candidate.corpus_id,
                "record_id": candidate.record_id,
                "record_version": candidate.record_version,
                "validation_status": candidate.validation_status,
            })
        if include_pos and candidate.origin != "symbol":
            pos_key = candidate.dictionary_key or candidate.text
            possible = list(pos_by_key.get(pos_key, [])) if candidate.origin == "dictionary" else candidate.pos_candidates
            invalid_pos = list(candidate.invalid_pos_candidates)
            token["pos"] = possible[0] if len(possible) == 1 and not invalid_pos else None
            token["pos_candidates"] = possible
            token["pos_status"] = "invalid" if invalid_pos and not possible else "ambiguous" if len(possible) > 1 or invalid_pos else "present" if possible else "missing"
            if invalid_pos:
                token["invalid_pos_candidates"] = invalid_pos
        tokens.append(token)
        local_utf8 += token_utf8
    return tokens, local_utf8


def _token_warnings(tokens: list[dict[str, Any]], warnings: list[dict[str, Any]], include_pos: bool) -> None:
    """Emit unknown/POS warnings once for the final, coalesced token path."""
    unknown_warned: set[tuple[str, str]] = set()
    for token in tokens:
        if token["unknown"]:
            category = token["char_category"]
            warning_code = "UNKNOWN_RUN" if token["origin"] == "unknown_run" else "UNKNOWN_CHARACTER"
            warning_key = (warning_code, category)
            if warning_key not in unknown_warned:
                unknown_warned.add(warning_key)
                warnings.append({"code": warning_code, "path": "/payload/text", "message": "unknown text preserved without invented POS or semantics", "details": {"start": token["start"], "end": token["end"], "char_category": category}})
            continue
        if include_pos and token["origin"] == "dictionary":
            possible = token.get("pos_candidates", [])
            invalid_pos = token.get("invalid_pos_candidates", [])
            if invalid_pos:
                warning = {"code": "POS_AMBIGUOUS", "path": "/payload/pos_snapshot", "message": "POS labels outside the nine-label vocabulary were not selected; valid candidates remain separate", "details": {"text": token["text"], "invalid_pos": invalid_pos, "allowed": list(NINE_POS)}}
                if warning not in warnings:
                    warnings.append(warning)
            if len(possible) > 1:
                warning = {"code": "POS_AMBIGUOUS", "path": "/payload/pos_snapshot", "message": "multiple POS candidates retained; none selected without context", "details": {"text": token["text"]}}
                if warning not in warnings:
                    warnings.append(warning)
            elif not possible and not invalid_pos:
                warning = {"code": "POS_DATA_MISSING", "path": "/payload/pos_snapshot", "message": "selected dictionary token has no POS; basic segmentation continues"}
                if warning not in warnings:
                    warnings.append(warning)


def _new_word_candidates(tokens: list[dict[str, Any]], forced_cuts: set[int] | None, profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Aggregate pending new-word evidence from final ordered tokens only."""
    unknown_occurrences: list[dict[str, Any]] = []
    occurrence: dict[str, Any] | None = None
    for index, token in enumerate(tokens):
        eligible = bool(token["unknown"]) and token["origin"] in {"single_char", "unknown_run"} and token["char_category"] in {"text", "combining"}
        blocked_by_token = token.get("_stream_cut_boundary", False)
        can_extend = eligible and occurrence is not None and occurrence["end"] == token["start"] and not blocked_by_token and (forced_cuts is None or token["start"] not in forced_cuts)
        if not can_extend:
            if occurrence is not None:
                unknown_occurrences.append(occurrence)
            occurrence = {"text": "", "start": token["start"], "end": token["start"], "token_indexes": []} if eligible else None
        if occurrence is not None and eligible:
            occurrence["text"] += token["text"]
            occurrence["end"] = token["end"]
            occurrence["token_indexes"].append(index)
    if occurrence is not None:
        unknown_occurrences.append(occurrence)
    new_word_groups: dict[str, dict[str, Any]] = {}
    for item in unknown_occurrences:
        if item["end"] - item["start"] < 2:
            continue
        key = item["text"]
        if key not in new_word_groups and len(new_word_groups) >= profile["max_new_word_candidates"]:
            raise StableError("LIMIT_EXCEEDED", "new-word candidate count exceeds configured maximum", "/payload/profile/max_new_word_candidates")
        group = new_word_groups.setdefault(key, {
            "text": key,
            "count": 0,
            "first_start": item["start"],
            "first_end": item["end"],
            "last_start": item["start"],
            "last_end": item["end"],
            "occurrences": [],
            "token_indexes": [],
            "source": "unknown_segment",
        })
        group["count"] += 1
        group["last_start"] = item["start"]
        group["last_end"] = item["end"]
        group["token_indexes"].extend(item["token_indexes"])
        group["occurrences"].append({"start": item["start"], "end": item["end"], "token_index": item["token_indexes"][0], "token_indexes": item["token_indexes"]})
    new_words = []
    for key in sorted(new_word_groups):
        group = new_word_groups[key]
        candidate_id = "nw-" + content_hash({"kind": "new_word_candidate", "text": key})[:24]
        group.update({
            "candidate_id": candidate_id,
            "new_word_id": candidate_id,
            "status": "pending_review",
            "validation_status": "pending_validation",
            "effect": "append.candidate",
            "effects": [{"kind": "append.candidate", "candidate_id": candidate_id, "status": "pending_review"}],
            "automatically_activated": False,
        })
        new_words.append(group)
    if len(new_words) > profile["max_new_word_candidates"]:
        raise StableError("LIMIT_EXCEEDED", "new-word candidate count exceeds configured maximum", "/payload/profile/max_new_word_candidates")
    return new_words


# Only unambiguous sentence-final punctuation and hard line/rule boundaries
# are executed.  ASCII period, ellipsis, semicolon and colon intentionally are
# not inferred as sentence ends because abbreviation/number/path context is
# not specified here.
CONTEXT_SENTENCE_END_CHARS = frozenset("。！？!?")
CONTEXT_LINE_BREAK_CHARS = frozenset("\n\r\x0b\x0c\x85\u2028\u2029")
CONTEXT_CLOSING_CHARS = frozenset("」』】〕］｝）〉》”’\"'»‹›)]}")
CONTEXT_OPENING_CHARS = frozenset("「『【〔［｛（〈《“‘«‹([{")
CONTEXT_CONTINUATION_CHARS = CONTEXT_SENTENCE_END_CHARS | CONTEXT_CLOSING_CHARS | frozenset("….,，、；;：:")


def _context_options(payload: dict[str, Any], returns: dict[str, Any]) -> dict[str, bool]:
    """Resolve opt-in context output without changing legacy token fields.

    ``include_context=true`` enables both sentences and adjacent links unless
    either output is explicitly overridden.  ``return_options.sentences`` and
    ``return_options.links`` retain their independent historical switches.
    """
    raw_context = payload.get("include_context", returns.get("include_context", False))
    if not isinstance(raw_context, bool):
        raise StableError("POLICY_INVALID", "include_context must be boolean", "/payload/include_context")
    options: dict[str, bool] = {}
    for name in ("sentences", "links"):
        value = returns.get(name, payload.get(name, raw_context))
        if not isinstance(value, bool):
            raise StableError("POLICY_INVALID", f"{name} option must be boolean", f"/payload/return_options/{name}")
        options[name] = value
    return options


def _rule_sentence_ends(rule_hits: list[dict[str, Any]] | None) -> dict[int, list[str]]:
    """Collect confirmed declarative boundaries by global end offset.

    A ``boundary`` action is an explicitly confirmed context boundary; its
    reason retains whether it was scoped as a sentence end.  Ordinary ``cut``
    actions only end a token/word and do not alone create a sentence.  Hit
    records are an optional output, so callers additionally pass internal
    boundary evidence.
    """
    if not rule_hits:
        return {}
    ends: dict[int, list[str]] = {}
    for hit in rule_hits:
        if not isinstance(hit, dict) or hit.get("op") != "boundary":
            continue
        end = hit.get("end")
        if isinstance(end, int) and not isinstance(end, bool):
            rule_id = str(hit.get("rule_id") or "rule.boundary")
            if rule_id not in ends.setdefault(end, []):
                ends[end].append(rule_id)
    return ends


def _build_context(
    tokens: list[dict[str, Any]],
    *,
    text_length: int,
    utf8_length: int,
    options: dict[str, bool],
    rule_boundaries: list[dict[str, Any]] | None = None,
    explicit_boundaries: Iterable[int] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[int, int]]:
    """Group ordered tokens into deterministic sentence/spans and adjacent links.

    Sentence spans are inclusive start/end code-point offsets and token-index
    ranges use an exclusive end, matching the documented result contract.
    Consecutive sentence terminators and immediately following closing quotes
    stay in the current sentence.  Empty text produces no fabricated sentence.

    Links are strictly ``previous -> next`` adjacent-token facts.  They carry
    ``same_sentence`` and ``before/after`` ordering only; they do not assert
    syntax, dependency, semantic role, list relation or discourse causality.
    """
    if not options["sentences"] and not options["links"]:
        return [], [], {}
    rule_ends = _rule_sentence_ends(rule_boundaries)
    explicit_ends = set(explicit_boundaries or ())
    sentences: list[dict[str, Any]] = []
    token_sentence: dict[int, int] = {}
    if not tokens:
        return [], [], token_sentence
    if tokens[-1]["end"] != text_length or tokens[-1]["utf8_end"] != utf8_length:
        raise StableError("SEGMENTATION_GAP", "context builder received incomplete token coverage", "/payload/text")

    start_index = 0
    current_id = 0

    def close_sentence(end_index_exclusive: int, reason: str) -> None:
        """Append one nonempty sentence and map its token indexes."""
        nonlocal current_id, start_index
        if end_index_exclusive <= start_index:
            return
        sentence_number = current_id + 1
        sentence_tokens = tokens[start_index:end_index_exclusive]
        sentences.append({
            "sentence_id": f"s{sentence_number}",
            "sentence_index": current_id,
            "start_token_index": start_index,
            "end_token_index": end_index_exclusive,
            "token_count": end_index_exclusive - start_index,
            "start": sentence_tokens[0]["start"],
            "end": sentence_tokens[-1]["end"],
            "length": sentence_tokens[-1]["end"] - sentence_tokens[0]["start"],
            "utf8_start": sentence_tokens[0]["utf8_start"],
            "utf8_end": sentence_tokens[-1]["utf8_end"],
            "reason": reason,
            "boundary_start": sentence_tokens[-1]["start"],
            "boundary_end": sentence_tokens[-1]["end"],
            "semantic_scope": "text_span_only",
        })
        for token_index in range(start_index, end_index_exclusive):
            token_sentence[token_index] = current_id
        current_id += 1
        start_index = end_index_exclusive

    def attach_to_previous(index: int, token: dict[str, Any]) -> None:
        """Attach a trailing terminator/quote/newline to the prior sentence."""
        nonlocal start_index
        previous = sentences[-1]
        previous["end_token_index"] = index + 1
        previous["token_count"] = index + 1 - previous["start_token_index"]
        previous["end"] = token["end"]
        previous["length"] = token["end"] - previous["start"]
        previous["utf8_end"] = token["utf8_end"]
        previous["boundary_start"] = token["start"]
        previous["boundary_end"] = token["end"]
        token_sentence[index] = previous["sentence_index"]
        start_index = index + 1

    for index, token in enumerate(tokens):
        end = token["end"]
        text = token["text"]
        category = token.get("char_category")
        is_line_break = category == "whitespace" and any(char in CONTEXT_LINE_BREAK_CHARS for char in text)
        rule_ids = rule_ends.get(end, [])
        explicit_end = end in explicit_ends
        is_sentence_end = any(char in CONTEXT_SENTENCE_END_CHARS for char in text) or bool(rule_ids) or explicit_end
        continuation = (
            start_index == index
            and bool(sentences)
            and token["start"] == sentences[-1]["end"]
            and not any(char in CONTEXT_OPENING_CHARS for char in text)
            and (category == "whitespace" or all(char in CONTEXT_CONTINUATION_CHARS for char in text))
        )
        if continuation:
            # Repeated terminators, closing quotes, ellipses and newlines
            # immediately following a boundary do not create empty sentences.
            attach_to_previous(index, token)
            continue
        if is_sentence_end:
            reason = f"rule:{rule_ids[0]}" if rule_ids else "explicit_boundary" if explicit_end else f"punctuation:{text}"
            close_sentence(index + 1, reason)
        elif is_line_break:
            close_sentence(index + 1, "line_break")

    if start_index < len(tokens):
        close_sentence(len(tokens), "end_of_input")
    for token_index in range(len(tokens)):
        if token_sentence.get(token_index) is None:
            raise StableError("SEGMENTATION_GAP", "context builder left a token outside all sentences", "/payload/text")
    sentence_token_cursor = 0
    for sentence in sentences:
        if sentence["start_token_index"] != sentence_token_cursor or sentence["end_token_index"] <= sentence_token_cursor:
            raise StableError("SEGMENTATION_GAP", "sentence token ranges are not contiguous and nonempty", "/payload/text")
        sentence_token_cursor = sentence["end_token_index"]
    if sentence_token_cursor != len(tokens):
        raise StableError("SEGMENTATION_GAP", "sentence token ranges do not cover all tokens", "/payload/text")

    links: list[dict[str, Any]] = []
    for index in range(1, len(tokens)):
        previous = tokens[index - 1]
        current = tokens[index]
        previous_sentence = token_sentence.get(index - 1)
        current_sentence = token_sentence.get(index)
        same_sentence = previous_sentence is not None and previous_sentence == current_sentence
        relation = "same_sentence_next" if same_sentence else "cross_sentence_next"
        links.append({
            "link_id": f"lnk-{index - 1}-{index}",
            "link_index": index - 1,
            "type": "adjacent",
            "relation": relation,
            "from_token_index": index - 1,
            "to_token_index": index,
            "from_token_id": previous.get("token_id"),
            "to_token_id": current.get("token_id"),
            "from_sentence_id": f"s{previous_sentence + 1}" if options["sentences"] and previous_sentence is not None else None,
            "to_sentence_id": f"s{current_sentence + 1}" if options["sentences"] and current_sentence is not None else None,
            "same_sentence": same_sentence,
            "order": "before_after",
            "directed": True,
            "semantic_dependency": False,
        })
    visible_sentences = sentences if options["sentences"] else []
    visible_links = links if options["links"] else []
    return visible_sentences, visible_links, token_sentence


def _context_rule_boundaries(rule_outcomes: dict[int, dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Flatten internal rule boundary facts without requiring trace output."""
    if not rule_outcomes:
        return []
    return [
        dict(boundary)
        for position in sorted(rule_outcomes)
        for boundary in rule_outcomes[position].get("boundaries", [])
    ]


UNIT_LINK_LEVELS = frozenset({"token", "phrase", "sentence", "step"})


def _unit_link_option(returns: dict[str, Any]) -> dict[str, Any] | None:
    """Read the opt-in SUP-30-11 unit-link request."""
    raw = returns.get("unit_links")
    if raw is None or raw is False:
        return None
    if raw is True:
        return {"level": "token"}
    if isinstance(raw, str):
        return {"level": raw}
    option = require_object(raw, "/payload/return_options/unit_links")
    level = option.get("level", "token")
    require_string(level, "/payload/return_options/unit_links/level", allow_empty=False)
    if level not in UNIT_LINK_LEVELS:
        raise StableError(
            "POLICY_INVALID", "unit_links level must be token, phrase, sentence or step",
            "/payload/return_options/unit_links/level", details={"level": level},
        )
    return option


def _step_units(option: dict[str, Any], path: str) -> list[dict[str, Any]]:
    """Build ordered step units from an explicit task-step declaration."""
    raw_steps = option.get("steps")
    if raw_steps is None:
        raise StableError("TARGET_NOT_FOUND", "step-level links require a steps declaration", f"{path}/steps")
    steps = require_array(raw_steps, f"{path}/steps")
    units: list[dict[str, Any]] = []
    for index, raw_step in enumerate(steps):
        step_path = f"{path}/steps/{index}"
        step = require_object(raw_step, step_path)
        step_id = require_string(step.get("step_id", step.get("id")), f"{step_path}/step_id", allow_empty=False)
        span = step.get("text_span")
        if span is None:
            start = integer(step.get("start"), name="start", path=f"{step_path}/start", minimum=0)
            end = integer(step.get("end"), name="end", path=f"{step_path}/end", minimum=0)
        elif isinstance(span, list):
            if len(span) != 2:
                raise StableError("SPAN_INVALID", "text_span requires [start, end]", f"{step_path}/text_span")
            start = integer(span[0], name="start", path=f"{step_path}/text_span/0", minimum=0)
            end = integer(span[1], name="end", path=f"{step_path}/text_span/1", minimum=0)
        else:
            span_object = require_object(span, f"{step_path}/text_span")
            start = integer(span_object.get("start"), name="start", path=f"{step_path}/text_span/start", minimum=0)
            end = integer(span_object.get("end"), name="end", path=f"{step_path}/text_span/end", minimum=0)
        if end < start:
            raise StableError("SPAN_INVALID", "step text_span start must not exceed end", f"{step_path}/text_span")
        units.append({
            "unit_id": step_id,
            "start": start,
            "end": end,
            "text": step.get("text"),
            "evidence": {
                "rule_id": None,
                "task_step_id": step_id,
                "input_span": {"start": start, "end": end},
            },
        })
    return units


def _unit_links_units(
    option: dict[str, Any],
    *,
    tokens: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    sentences: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collect the declared container's ordered units."""
    level = option.get("level", "token")
    if level == "token":
        return [{
            "unit_id": token["token_id"],
            "start": token["start"],
            "end": token["end"],
            "text": token["text"],
            "evidence": {
                "rule_id": (token.get("rule_refs") or [None])[0],
                "task_step_id": None,
                "input_span": {"start": token["start"], "end": token["end"]},
            },
        } for token in tokens]
    if level == "phrase":
        if not phrases:
            raise StableError(
                "TARGET_NOT_FOUND", "phrase-level links require layer-4 phrase annotations",
                "/payload/return_options/unit_links/level",
            )
        units: list[dict[str, Any]] = []
        for index, phrase in enumerate(phrases):
            span = phrase["span"]
            units.append({
                "unit_id": f"phrase-{index}",
                "start": span["start"],
                "end": span["end"],
                "text": phrase.get("text"),
                "evidence": {
                    "rule_id": phrase.get("rule_id"),
                    "task_step_id": None,
                    "input_span": {"start": span["start"], "end": span["end"]},
                },
            })
        return units
    if level == "sentence":
        units = []
        for sentence in sentences:
            reason = str(sentence.get("reason") or "")
            units.append({
                "unit_id": sentence["sentence_id"],
                "start": sentence["start"],
                "end": sentence["end"],
                "text": None,
                "evidence": {
                    "rule_id": reason[5:] if reason.startswith("rule:") else None,
                    "task_step_id": None,
                    "input_span": {"start": sentence["start"], "end": sentence["end"]},
                },
            })
        return units
    return _step_units(option, "/payload/return_options/unit_links")


def _nearest_unit(
    candidates: list[dict[str, Any]],
    *,
    direction: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Choose the nearest non-overlapping unit or report ambiguity."""
    if not candidates:
        return None, None
    if direction == "prev":
        boundary = max(candidate["end"] for candidate in candidates)
        nearest = [candidate for candidate in candidates if candidate["end"] == boundary]
    else:
        boundary = min(candidate["start"] for candidate in candidates)
        nearest = [candidate for candidate in candidates if candidate["start"] == boundary]
    if len(nearest) > 1:
        return None, "TARGET_AMBIGUOUS"
    return nearest[0], None


def _resolve_unit_links(
    option: dict[str, Any],
    *,
    tokens: list[dict[str, Any]],
    phrases: list[dict[str, Any]],
    sentences: list[dict[str, Any]],
    warnings: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build deterministic prev/current/next links for one declared level."""
    level = option.get("level", "token")
    units = _unit_links_units(option, tokens=tokens, phrases=phrases, sentences=sentences)
    ordered = sorted(units, key=lambda unit: (unit["start"], unit["end"], unit["unit_id"]))
    links: list[dict[str, Any]] = []
    link_warnings: list[dict[str, Any]] = []
    for index, unit in enumerate(ordered):
        others = [candidate for candidate in ordered if candidate["unit_id"] != unit["unit_id"]]
        previous, previous_issue = _nearest_unit(
            [candidate for candidate in others if candidate["end"] <= unit["start"]], direction="prev",
        )
        following, following_issue = _nearest_unit(
            [candidate for candidate in others if candidate["start"] >= unit["end"]], direction="next",
        )
        for direction, issue in (("prev", previous_issue), ("next", following_issue)):
            if issue:
                warning = {
                    "code": issue, "path": "/payload/return_options/unit_links",
                    "message": f"multiple nearest {direction} candidates; reference left null",
                    "level": level, "index": index, "direction": direction,
                }
                link_warnings.append(warning)
                if warning not in warnings:
                    warnings.append(warning)
        links.append({
            "link_id": f"lnk-{level}-{index}",
            "link_type": "adjacent",
            "level": level,
            "index": index,
            "unit_id": unit["unit_id"],
            "text_span": {"start": unit["start"], "end": unit["end"]},
            "text": unit.get("text"),
            "evidence": dict(unit["evidence"]),
            "prev": previous["unit_id"] if previous else None,
            "current": unit["unit_id"],
            "next": following["unit_id"] if following else None,
            "directed": True,
            "causal": False,
        })
    return {
        "level": level,
        "container": option.get("container", level),
        "unit_count": len(ordered),
        "links": links,
        "warnings": link_warnings,
    }


def segment(payload: dict[str, Any]) -> dict[str, Any]:
    """Segment decoded text according to the documented deterministic baseline.

    Returns ordered tokens with exact spans, warnings, post-path document
    frequencies and pending-only new-word candidates.  No storage write or
    model call occurs.
    """
    payload = require_object(payload, "/payload")
    text = require_string(payload.get("text"), "/payload/text")
    profile = _parse_profile(payload)
    raw_rules = payload.get("rules", payload.get("rule_set"))
    validate_rules(raw_rules, len(text))
    if len(text) > profile["max_text_chars"]:
        raise StableError("LIMIT_EXCEEDED", "text exceeds max_text_chars", "/payload/profile/max_text_chars")
    has_dictionary = any(payload.get(key) is not None for key in ("dictionary", "entries", "storage", "storage_root", "dictionary_refs"))
    rules = _prepare_rules(raw_rules, profile)
    if profile["mode"] == "strict" and not has_dictionary and not rules:
        raise StableError("KNOWLEDGE_REQUIRED", "strict mode requires a dictionary or rule snapshot", "/payload/dictionary", missing=[{"kind": "dictionary_snapshot"}])
    warnings: list[dict[str, Any]] = []
    statistics = _base_statistics(profile)
    raw_dictionary = payload.get("dictionary", payload.get("entries"))
    query_map = build_query_map(text, profile["_query_policy"])
    entries = _load_inline(payload, warnings)
    entries.extend(_load_storage(payload, text, profile, warnings, query_statistics=statistics))
    _prepare_entry_query_keys(entries, query_map)
    _validate_snapshot_binding(payload, raw_dictionary, raw_rules, entries)
    symbols = _symbols(payload)
    explicit_context_cuts = _explicit_forced_cuts(payload, len(text))
    forced_cuts = set(explicit_context_cuts)
    statistics["dictionary_entry_count"] = len(entries)
    first_char_index = _entries_by_first_char(entries, profile, query_map)
    statistics["dictionary_first_char_bucket_count"] = len(first_char_index)
    statistics["dictionary_first_char_max_bucket"] = max((len(bucket) for bucket in first_char_index.values()), default=0)
    rule_outcomes = _prepare_rule_matches(text, rules, symbols, statistics, forced_cuts)
    annotation_bucket = _layer_annotations(rule_outcomes, text)
    for position, outcome in rule_outcomes.items():
        for boundary in outcome["boundaries"]:
            if boundary["op"] == "cut" and boundary["end"] == position + 1 and not any(candidate.start == position for candidate in outcome["candidates"]):
                outcome["candidates"].append(Candidate(
                    text=text[position:position + 1], start=position, end=position + 1, length=1,
                    frequency=0, rank_frequency=0, missing_frequency=False, priority=100,
                    rule_id=boundary["rule_id"], entry_index=0, origin="rule", cut=True,
                    category=_char_category(text[position], symbols), rule_layer=boundary["layer"],
                    rule_ids=[boundary["rule_id"]],
                ))
    boundaries = _known_word_starts(text, symbols, entries, forced_cuts, rule_outcomes, first_char_index=first_char_index, statistics=statistics, profile=profile, query_map=query_map)
    boundaries.update(forced_cuts)
    rule_hits = [hit for position in sorted(rule_outcomes) for hit in rule_outcomes[position]["hits"]]
    returns = payload.get("return_options", {})
    if returns is not None:
        returns = require_object(returns, "/payload/return_options")
    else:
        returns = {}
    include_trace = bool(returns.get("trace", False)) and profile["trace_level"] != "off"
    include_statistics = bool(returns.get("statistics", True))
    include_new_words = bool(returns.get("new_words", True))
    include_pos = bool(returns.get("pos", True))
    include_hierarchy = bool(returns.get("hierarchy", False))
    include_rule_hits = bool(returns.get("rule_hits", True))
    include_frequency_updates = bool(returns.get("frequency_updates", False))
    unit_link_option = _unit_link_option(returns)
    context_options = _context_options(payload, returns)
    if unit_link_option is not None and unit_link_option.get("level") == "sentence":
        # Sentence units must exist even when the caller only asked for links.
        context_options["sentences"] = True
    trace: list[Any] | None = [] if include_trace else None
    candidate_cache: dict[tuple[Any, ...], list[Candidate]] = {}
    decisions = _search(
        text, entries, symbols, profile, warnings, statistics, trace, boundaries,
        forced_cuts, rule_outcomes, trace_level=profile["trace_level"],
        first_char_index=first_char_index, candidate_cache=candidate_cache,
        query_map=query_map,
    )
    statistics["candidate_cache_size"] = len(candidate_cache)
    offsets = codepoint_offsets(text)
    tokens, _ = _render_tokens(
        text, decisions, symbols=symbols, rule_outcomes=rule_outcomes,
        pos_by_key=_pos_by_key(entries), include_pos=include_pos,
        query_map=query_map,
    )
    _token_warnings(tokens, warnings, include_pos)
    for index, token in enumerate(tokens):
        if index:
            previous = tokens[index - 1]
            if previous["end"] != token["start"]:
                raise StableError("SEGMENTATION_GAP", "internal invariant failed: tokens do not cover input contiguously", "/payload/text")
    if tokens and tokens[-1]["end"] != len(text):
        raise StableError("SEGMENTATION_GAP", "internal invariant failed: final token does not reach text length", "/payload/text")
    if include_hierarchy:
        _hierarchy_for(tokens, payload.get("hierarchy"), warnings)
    document_frequency = Counter(token["text"] for token in tokens if token["char_category"] in {"text", "combining"} and not token["is_symbol"])
    new_words = _new_word_candidates(tokens, forced_cuts, profile)
    known_count = sum(not token["unknown"] for token in tokens)
    sentences, context_links, _ = _build_context(
        tokens,
        text_length=len(text),
        utf8_length=offsets[-1],
        options=context_options,
        rule_boundaries=_context_rule_boundaries(rule_outcomes),
        explicit_boundaries=explicit_context_cuts,
    )
    result: dict[str, Any] = {
        "status": "success",
        "text": text,
        "text_length": len(text),
        "utf8_length": offsets[-1],
        "tokens": tokens,
        "sentences": sentences,
        "links": context_links,
        "new_word_candidates": new_words if include_new_words else [],
        "warnings": warnings,
        "data_versions": payload.get("knowledge_refs", payload.get("data_refs", {})),
        "profile": {
            key: profile[key] for key in DEFAULT_PROFILE
            if key != "query_key_normalization" or profile["_query_policy"].active
        },
        "decision_basis": (
            "rank_frequency_desc,priority_desc,length_desc,query_or_codepoint_key,exact_text,rule_layer,rule_id,source_and_record_identity"
            if query_map.policy.active else
            "rank_frequency_desc,priority_desc,length_desc,codepoint_key,rule_layer,rule_id"
        ),
    }
    if query_map.policy.active:
        result["decision_basis"] = "rank_frequency_desc,priority_desc,length_desc,query_or_codepoint_key,exact_text,rule_layer,rule_id,source_and_record_identity"
        result["query_key_normalization"] = query_map.as_dict()
        result["query_document_frequency"] = dict(sorted(Counter(
            token.get("query_key") or token["text"]
            for token in tokens
            if token["char_category"] in {"text", "combining"} and not token["is_symbol"]
        ).items(), key=lambda item: tuple(item[0])))
    if include_trace:
        if profile["trace_level"] == "summary":
            trace = [{"stage": "summary", "position": len(text), "reason": "segmentation_completed", "result": "success", "token_count": len(tokens)}]
        result["trace"] = trace
    if include_rule_hits and raw_rules is not None:
        result["rule_hits"] = rule_hits
    if _extended_layers_available(_rule_document(raw_rules)):
        annotations = _finalize_layer_annotations(annotation_bucket)
        for annotation_key in (
            "phrases", "pos_tags", "sentence_boundaries",
            "intent_candidates", "suppressed_rules",
        ):
            result[annotation_key] = annotations[annotation_key]
    if unit_link_option is not None:
        result["unit_links"] = _resolve_unit_links(
            unit_link_option, tokens=tokens, phrases=result.get("phrases", []),
            sentences=sentences, warnings=warnings,
        )
    if include_frequency_updates:
        update_report = frequency_update_suggestions(
            tokens, maximum=profile["frequency_maximum"],
            policy=profile["frequency_overflow_policy"],
        )
        result["frequency_update_suggestions"] = update_report
        for warning in update_report["warnings"]:
            if warning not in warnings:
                warnings.append(warning)
    if include_statistics:
        result["statistics"] = {
            "token_count": len(tokens),
            "sentence_count": len(sentences) if context_options["sentences"] else 0,
            "known_count": known_count,
            "unknown_count": len(tokens) - known_count,
            "candidate_count": statistics["candidate_count"],
            "step_count": statistics["step_count"],
            "backtrack_count": statistics["backtrack_count"],
            "rule_match_count": statistics["rule_match_count"],
            "rule_hit_count": statistics["rule_hit_count"],
            "document_frequency": dict(sorted(document_frequency.items())),
            "overlapping_substrings_counted": False,
            "document_frequency_affects_path": False,
            **{key: statistics[key] for key in (
                "candidate_generated_count", "duplicate_candidate_count", "candidate_scan_position_count",
                "dictionary_first_char_comparison_count", "prefix_bucket_checks",
                "candidate_cache_hit_count", "candidate_cache_size",
                "dictionary_entry_count", "dictionary_first_char_bucket_count",
                "dictionary_first_char_max_bucket", "storage_batch_query_count",
                "storage_explicit_record_read_count", "storage_requested_key_count",
                "storage_returned_record_count",
            )},
        }
    return result


def _stream_rule_lookahead(rules: list[dict[str, Any]]) -> int:
    """Return the longest literal/action span that can affect an earlier start."""
    longest = 1
    for rule in rules:
        for condition in rule.get("conditions", []):
            op = condition.get("op", condition.get("operator", condition.get("type")))
            if op == "text_in":
                for key in ("texts", "values", "value", "text"):
                    values = condition.get(key)
                    if isinstance(values, list):
                        longest = max(longest, *(len(value) for value in values if isinstance(value, str)))
                    elif isinstance(values, str):
                        longest = max(longest, len(values))
        for action, _ in rule.get("_actions", []):
            if action.get("length") is not None:
                try:
                    longest = max(longest, int(action["length"]))
                except (TypeError, ValueError):
                    pass
            if isinstance(action.get("text"), str):
                longest = max(longest, len(action["text"]))
            span = action.get("span")
            if isinstance(span, list) and len(span) == 2:
                try:
                    longest = max(longest, int(span[1]))
                except (TypeError, ValueError):
                    pass
    return longest


def _crosses_stream_frontier(
    text: str,
    frontier: int,
    entries: list[Candidate],
    symbols: set[str],
    forced_cuts: set[int],
    rule_outcomes: dict[int, dict[str, Any]],
    lookahead: int,
    first_char_index: dict[str, tuple[Candidate, ...]] | None = None,
    statistics: dict[str, int] | None = None,
    profile: dict[str, Any] | None = None,
    query_map: QueryKeyMap | None = None,
) -> bool:
    """Whether a currently legal known/rule candidate crosses ``frontier``."""
    index = first_char_index if first_char_index is not None else _entries_by_first_char(entries)
    use_first_char = profile["first_char_filter"] if profile is not None and "first_char_filter" in profile else True
    for position in range(max(0, frontier - lookahead), frontier):
        if not _is_text_character(text[position], symbols):
            continue
        remaining = len(text) - position
        index_char = _position_index_character(text, position, query_map)
        bucket = index.get(index_char, ()) if use_first_char else tuple(entries)
        if statistics is not None:
            statistics["frontier_bucket_checks"] += len(bucket)
        for entry in bucket:
            entry_end = _entry_match(text, position, entry, query_map, remaining)
            if entry_end is not None and entry_end > frontier and _legal_span(text, position, entry_end, symbols, forced_cuts):
                return True
        for candidate in rule_outcomes.get(position, {}).get("candidates", []):
            if candidate.end > frontier and candidate.end <= len(text) and _legal_span(text, position, candidate.end, symbols, forced_cuts):
                return True
    return False


def segment_stream(payload: dict[str, Any], chunks: Iterable[str] | None = None) -> dict[str, Any]:
    """Segment an iterator of decoded text chunks without joining the source.

    The returned token fields and ordering match :func:`segment` for the same
    dictionary/rules/profile.  The full source string is intentionally omitted;
    only the unresolved suffix, emitted tokens and compact global counters are
    retained.  ``chunks`` may be any iterable of strings.  When omitted, the
    ``chunks``/``text_chunks`` array from ``payload`` is consumed.

    Trace levels are explicit: ``off`` suppresses events, ``summary`` keeps
    only final summary events, ``decision`` includes select/backtrack events,
    and ``debug`` additionally includes sort keys and chunk flushes.  No trace
    level changes segmentation.
    """
    payload = require_object(payload, "/payload")
    profile = _parse_profile(payload)
    if profile["_query_policy"].active:
        # Normalization can change key length and join source groups across a
        # chunk boundary.  Delegate only this explicit mode to the exact
        # whole-text implementation instead of risking an early safe commit.
        chunks_value = payload.get("chunks", payload.get("text_chunks"))
        selected_chunks = chunks if chunks is not None else chunks_value
        if selected_chunks is None and "text" in payload:
            text_value = payload["text"]
            selected_chunks = text_value if not isinstance(text_value, str) else [text_value]
        if selected_chunks is None:
            raise StableError("FIELD_REQUIRED", "segment.stream requires chunks or text", "/payload/chunks")
        if isinstance(selected_chunks, (str, bytes, bytearray)):
            raise StableError("TEXT_INVALID", "chunks must be an iterable of text blocks, not one raw block", "/payload/chunks")
        else:
            try:
                source_text = "".join(selected_chunks)
            except TypeError:
                raise StableError("TEXT_INVALID", "chunks must be an iterable of decoded strings", "/payload/chunks") from None
            if not isinstance(source_text, str):
                raise StableError("TEXT_INVALID", "chunks must contain decoded Unicode strings", "/payload/chunks")
        delegated_payload = dict(payload)
        delegated_payload["text"] = source_text
        delegated_payload.pop("chunks", None)
        delegated_payload.pop("text_chunks", None)
        result = segment(delegated_payload)
        result["text"] = None
        result["text_omitted"] = True
        result["stream"] = {
            "mode": "query_key_whole_text_barrier",
            "source_text_retained": True,
            "incremental_commit": False,
            "reason": "normalized matches may cross chunk boundaries; exact global mapping is retained until finalization",
        }
        return result
    raw_rules = payload.get("rules", payload.get("rule_set"))
    validate_rules(raw_rules, None)
    rules = _prepare_rules(raw_rules, profile)
    has_dictionary = any(payload.get(key) is not None for key in ("dictionary", "entries", "storage", "storage_root", "dictionary_refs"))
    if profile["mode"] == "strict" and not has_dictionary and not rules:
        raise StableError("KNOWLEDGE_REQUIRED", "strict mode requires a dictionary or rule snapshot", "/payload/dictionary", missing=[{"kind": "dictionary_snapshot"}])
    returns = payload.get("return_options", {})
    returns = require_object(returns, "/payload/return_options") if returns is not None else {}
    include_trace = bool(returns.get("trace", False)) and profile["trace_level"] != "off"
    include_statistics = bool(returns.get("statistics", True))
    include_new_words = bool(returns.get("new_words", True))
    include_pos = bool(returns.get("pos", True))
    include_hierarchy = bool(returns.get("hierarchy", False))
    include_rule_hits = bool(returns.get("rule_hits", True))
    include_frequency_updates = bool(returns.get("frequency_updates", False))
    unit_link_option = _unit_link_option(returns)
    context_options = _context_options(payload, returns)
    if unit_link_option is not None and unit_link_option.get("level") == "sentence":
        context_options["sentences"] = True

    warnings: list[dict[str, Any]] = []
    statistics = _base_statistics(profile)
    raw_dictionary = payload.get("dictionary", payload.get("entries"))
    entries = _load_inline(payload, warnings)
    explicit_storage_refs = payload.get("dictionary_refs", [])
    storage_bulk_enabled = payload.get("storage", payload.get("storage_root")) is not None
    storage_warned: set[tuple[str, str]] = set()
    queried_storage_keys: set[str] = set()
    storage_query_count = len(explicit_storage_refs) if explicit_storage_refs else 0
    if explicit_storage_refs:
        entries.extend(_load_storage(payload, "", profile, warnings, storage_warned, query_statistics=statistics))
    _validate_snapshot_binding(payload, raw_dictionary, raw_rules, entries)
    symbols = _symbols(payload)
    explicit_cuts = _explicit_forced_cuts(payload, None)
    explicit_context_cuts = set(explicit_cuts)
    pos_by_key = _pos_by_key(entries)
    lookahead = max(1, _stream_rule_lookahead(rules), max((entry.length for entry in entries), default=1))
    if storage_bulk_enabled:
        lookahead = max(lookahead, profile["max_dictionary_key_chars"])
    # at_end/match_range conditions are global.  Non-final windows suppress
    # at_end outcomes, so retain the declared suffix referenced by those rules
    # until finalization instead of committing a position prematurely.
    end_rule_lookback = 0
    for rule in rules:
        for condition in rule.get("conditions", []):
            op = condition.get("op", condition.get("operator", condition.get("type")))
            if op == "at_end":
                raw_length = condition.get("length")
                if isinstance(raw_length, int) and not isinstance(raw_length, bool):
                    end_rule_lookback = max(end_rule_lookback, raw_length)
                else:
                    end_rule_lookback = max(end_rule_lookback, 1)
    # Positions in this suffix may still match a future global at_end.
    lookahead = max(lookahead, end_rule_lookback)

    if chunks is None:
        if "chunks" in payload:
            chunks = payload["chunks"]
            chunk_path = "/payload/chunks"
        elif "text_chunks" in payload:
            chunks = payload["text_chunks"]
            chunk_path = "/payload/text_chunks"
        elif "text" in payload:
            text_value = payload["text"]
            chunks = [text_value] if isinstance(text_value, str) else text_value
            chunk_path = "/payload/text"
        else:
            raise StableError("FIELD_REQUIRED", "segment.stream requires chunks or text", "/payload/chunks")
    else:
        chunk_path = "/payload/chunks"
    if isinstance(chunks, (str, bytes, bytearray)):
        raise StableError("TEXT_INVALID", "chunks must be an iterable of text blocks, not one raw block", chunk_path)
    try:
        iterator = iter(chunks)
    except TypeError:
        raise StableError("INPUT_INVALID", "chunks must be an iterable of decoded strings", chunk_path) from None

    first_char_index = _entries_by_first_char(entries, profile)
    statistics["dictionary_entry_count"] = len(entries)
    statistics["dictionary_first_char_bucket_count"] = len(first_char_index)
    statistics["dictionary_first_char_max_bucket"] = max((len(bucket) for bucket in first_char_index.values()), default=0)
    stream_stats: dict[str, Any] = {
        "chunk_count": 0,
        "nonempty_chunk_count": 0,
        "empty_chunk_count": 0,
        "scanned_chars": 0,
        "scanned_utf8": 0,
        "reprocessed_chars": 0,
        "flush_count": 0,
        "pending_peak_chars": 0,
        "lookahead_chars": lookahead,
        "lookup_query_count": storage_query_count,
        "trace_level": profile["trace_level"],
        "source_text_retained": False,
    }
    all_cuts = set(explicit_cuts)
    hit_map: dict[tuple[Any, ...], dict[str, Any]] = {}
    annotation_bucket: dict[str, list[dict[str, Any]]] = {
        "phrases": [], "pos_tags": [], "sentence_boundaries": [],
        "intent_candidates": [], "suppressed_rules": [],
    }
    # Internal sentence-boundary facts are retained even when rule_hits output
    # is disabled; only explicit sentence/boundary actions enter this map.
    context_boundary_map: dict[tuple[int, str, int], dict[str, Any]] = {}
    trace: list[Any] | None = [] if include_trace else None
    tokens: list[dict[str, Any]] = []
    pending = ""
    pending_start = 0
    utf8_base = 0
    total_chars = 0
    total_utf8 = 0
    chunk_index = 0

    def process_window(*, last: bool) -> None:
        """Scan the unresolved window and commit every provably stable token."""
        nonlocal pending, pending_start, utf8_base
        nonlocal tokens, total_chars, total_utf8, entries, storage_query_count, all_cuts
        nonlocal first_char_index
        n = len(pending)
        if not n:
            return
        if storage_bulk_enabled:
            before_keys = len(queried_storage_keys)
            loaded = _load_storage(
                payload, pending, profile, warnings, storage_warned,
                queried_storage_keys, window_query=True,
                query_statistics=statistics,
            )
            entries.extend(loaded)
            if loaded:
                first_char_index = _entries_by_first_char(entries, profile)
                statistics["dictionary_entry_count"] = len(entries)
                statistics["dictionary_first_char_bucket_count"] = len(first_char_index)
                statistics["dictionary_first_char_max_bucket"] = max((len(bucket) for bucket in first_char_index.values()), default=0)
            pos_by_key.clear()
            pos_by_key.update(_pos_by_key(entries))
            if len(queried_storage_keys) > before_keys:
                storage_query_count += 1
                stream_stats["lookup_query_count"] = storage_query_count
        if last:
            validate_rules(raw_rules, total_chars)
            validated_cuts = _explicit_forced_cuts(payload, total_chars)
            all_cuts.update(validated_cuts)

        window_stats = statistics
        local_cuts = {position - pending_start for position in all_cuts if pending_start <= position <= pending_start + n}
        rule_outcomes = _prepare_rule_matches(
            pending, rules, symbols, window_stats, local_cuts,
            pending_start, total_chars if last else None, last,
        )
        for position, outcome in rule_outcomes.items():
            for boundary in outcome["boundaries"]:
                if boundary["op"] == "cut" and boundary["end"] == position + 1 and not any(candidate.start == position for candidate in outcome["candidates"]):
                    outcome["candidates"].append(Candidate(
                        text=pending[position:position + 1], start=position, end=position + 1, length=1,
                        frequency=0, rank_frequency=0, missing_frequency=False, priority=100,
                        rule_id=boundary["rule_id"], entry_index=0, origin="rule", cut=True,
                        category=_char_category(pending[position], symbols), rule_layer=boundary["layer"],
                        rule_ids=[boundary["rule_id"]],
                    ))
                all_cuts.add(pending_start + boundary["end"])
                if boundary.get("op") == "boundary":
                    global_boundary = dict(boundary)
                    global_boundary["start"] = boundary["start"] + pending_start
                    global_boundary["end"] = boundary["end"] + pending_start
                    context_boundary_map[(global_boundary["end"], str(boundary.get("rule_id")), str(boundary.get("op")))] = global_boundary
        # Rule boundaries discovered in this window also constrain dictionary
        # prefixes and candidate legality during the same scan.
        local_cuts = {position - pending_start for position in all_cuts if pending_start <= position <= pending_start + n}
        boundaries = _known_word_starts(
            pending, symbols, entries, local_cuts, rule_outcomes,
            first_char_index=first_char_index, statistics=statistics,
            profile=profile,
        )
        boundaries.update(local_cuts)

        if include_rule_hits and raw_rules is not None:
            for position in sorted(rule_outcomes):
                for hit in rule_outcomes[position]["hits"]:
                    global_hit = dict(hit)
                    global_hit["start"] = hit["start"] + pending_start
                    global_hit["end"] = hit["end"] + pending_start
                    if "span" in hit:
                        global_hit["span"] = {
                            "start": hit["span"]["start"] + pending_start,
                            "end": hit["span"]["end"] + pending_start,
                        }
                    hit_key = (hit["rule_path"], global_hit["start"])
                    hit_map[hit_key] = global_hit
        _layer_annotations(rule_outcomes, pending, pending_start, sink=annotation_bucket)

        if last:
            target = n
        else:
            # A start p has complete dictionary/rule look-ahead when
            # p + lookahead <= n.  q can be committed only when all p < q
            # satisfy that inequality, hence q <= n-lookahead+1.
            reserved_end = end_rule_lookback if end_rule_lookback else 0
            complete_frontier = max(0, n - lookahead + 1 - reserved_end)
            # q is a possible provisional frontier for either unknown mode.
            # In run mode adjacent unknown fragments are coalesced at final
            #ization; known-word and rule boundaries prevent that coalescing.
            hard_frontiers = {
                index + 1 for index in range(min(n, complete_frontier))
                if not _is_text_character(pending[index], symbols)
            }
            possible = {complete_frontier, *hard_frontiers}
            possible.update(q for q in boundaries if 0 < q <= complete_frontier)
            possible.update(q for q in local_cuts if 0 < q <= complete_frontier)
            # A safe q is a graph cut: every candidate starting before q is
            # fully visible and no legal candidate crosses q.  Consequently a
            # later failure cannot backtrack across q, even in strict mode.
            safe_q = [q for q in possible if q > 0 and not _crosses_stream_frontier(
                pending, q, entries, symbols, local_cuts, rule_outcomes, lookahead,
                first_char_index=first_char_index, statistics=statistics,
                profile=profile,
            )]
            target = max(safe_q, default=0)

        if target <= 0:
            return
        before_search = {key: statistics[key] for key in (
            "candidate_count", "step_count", "backtrack_count",
            "candidate_generated_count", "candidate_scan_position_count",
            "dictionary_first_char_comparison_count", "candidate_cache_hit_count",
        )}
        window_trace: list[Any] | None = [] if include_trace else None
        window_cache: dict[tuple[Any, ...], list[Candidate]] = {}
        try:
            decisions = _search(
                pending, entries, symbols, profile, warnings, window_stats,
                window_trace, boundaries, local_cuts, rule_outcomes,
                end_limit=target, trace_level=profile["trace_level"],
                backtrack_offset=before_search["backtrack_count"],
                first_char_index=first_char_index, candidate_cache=window_cache,
            )
            statistics["candidate_cache_size"] += len(window_cache)
        except StableError as exc:
            if not last and profile["path_failure_policy"] == "strict" and exc.code in {"BACKTRACK_EXHAUSTED", "BACKTRACK_LIMIT_REACHED"}:
                # The provisional prefix may become viable with the next
                # chunk.  Restore the pre-search counters so a speculative
                # scan cannot consume the terminal global budget.
                for key, value in before_search.items():
                    statistics[key] = value
                return
            raise
        if window_trace is not None and trace is not None:
            for event in window_trace:
                adjusted = dict(event)
                for key in ("position", "start", "end"):
                    if isinstance(adjusted.get(key), int):
                        adjusted[key] += pending_start
                trace.append(adjusted)

        # Search is bounded by ``target``.  Any unknown token ending at the
        # provisional frontier can be coalesced with its neighbour after all
        # chunks arrive, so no token needs to be retained solely because it is
        # currently the last unknown unit.
        committed = decisions
        commit_count = len(committed)
        if commit_count <= 0:
            return
        commit_end = committed[-1].end
        if commit_end <= 0:
            return
        batch, batch_utf8 = _render_tokens(
            pending, committed, symbols=symbols, rule_outcomes=rule_outcomes,
            pos_by_key=pos_by_key, include_pos=include_pos,
            start_offset=pending_start, utf8_base=utf8_base,
            index_start=len(tokens),
        )
        for token, candidate in zip(batch, committed):
            if candidate.start > 0 and candidate.start in boundaries:
                token["_stream_known_boundary"] = True
            if candidate.start in local_cuts:
                token["_stream_cut_boundary"] = True
        tokens.extend(batch)
        utf8_base += batch_utf8
        if utf8_base != total_utf8 - len(pending[commit_end:].encode("utf-8")):
            raise StableError("SEGMENTATION_GAP", "internal invariant failed: streaming UTF-8 cursor mismatch", "/payload/chunks")
        pending = pending[commit_end:]
        old_start = pending_start
        pending_start += commit_end
        all_cuts = {position for position in all_cuts if position >= pending_start and position > old_start}
        stream_stats["flush_count"] += 1
        if trace is not None and profile["trace_level"] == "debug":
            trace.append({"stage": "flush", "position": pending_start, "committed_chars": commit_end, "token_count": len(batch), "reason": "stable_prefix"})

    for chunk in iterator:
        chunk_index += 1
        if not isinstance(chunk, str):
            raise StableError("TEXT_INVALID", "each text chunk must be a decoded Unicode string", f"{chunk_path}/{chunk_index - 1}", details={"actual_type": type(chunk).__name__})
        try:
            chunk_utf8 = len(chunk.encode("utf-8"))
        except UnicodeEncodeError:
            raise StableError("TEXT_INVALID", "text chunks must contain valid Unicode code points, not lone surrogates", f"{chunk_path}/{chunk_index - 1}") from None
        stream_stats["chunk_count"] += 1
        if chunk:
            stream_stats["nonempty_chunk_count"] += 1
        else:
            stream_stats["empty_chunk_count"] += 1
        if total_chars + len(chunk) > profile["max_text_chars"]:
            raise StableError("LIMIT_EXCEEDED", "text exceeds max_text_chars", "/payload/profile/max_text_chars", details={"text_length": total_chars + len(chunk)})
        stream_stats["reprocessed_chars"] += len(pending)
        pending += chunk
        total_chars += len(chunk)
        total_utf8 += chunk_utf8
        stream_stats["scanned_chars"] = total_chars
        stream_stats["scanned_utf8"] = total_utf8
        stream_stats["pending_peak_chars"] = max(stream_stats["pending_peak_chars"], len(pending))
        process_window(last=False)
        stream_stats["pending_peak_chars"] = max(stream_stats["pending_peak_chars"], len(pending))
        if len(pending) > profile["max_pending_chars"] + lookahead + end_rule_lookback:
            raise StableError("LIMIT_EXCEEDED", "unresolved streaming suffix exceeds max_pending_chars plus declared lookahead", "/payload/profile/max_pending_chars", details={"pending_chars": len(pending), "max_pending_chars": profile["max_pending_chars"], "lookahead_chars": lookahead, "end_rule_lookback": end_rule_lookback})

    process_window(last=True)
    _validate_snapshot_binding(payload, raw_dictionary, raw_rules, entries)
    if pending:
        raise StableError("SEGMENTATION_GAP", "streaming finalization did not consume the unresolved suffix", "/payload/chunks")
    # Provisional flushing can split an unknown_run at a chunk/window frontier.
    # Coalesce only adjacent ordinary unknown units.  A known-word start or a
    # declared cut remains a hard boundary, exactly as in whole-text scanning.
    if profile["unknown_mode"] == "run":
        merged_tokens: list[dict[str, Any]] = []
        for token in tokens:
            can_merge = (
                merged_tokens
                and token["unknown"]
                and token["origin"] in {"single_char", "unknown_run"}
                and token["char_category"] in {"text", "combining"}
                and merged_tokens[-1]["unknown"]
                and merged_tokens[-1]["origin"] in {"single_char", "unknown_run"}
                and merged_tokens[-1]["char_category"] in {"text", "combining"}
                and merged_tokens[-1]["end"] == token["start"]
                and not token.get("_stream_known_boundary", False)
                and not token.get("_stream_cut_boundary", False)
            )
            if can_merge:
                previous = merged_tokens[-1]
                previous["text"] += token["text"]
                previous["end"] = token["end"]
                previous["length"] += token["length"]
                previous["utf8_end"] = token["utf8_end"]
                previous["token_id"] = f"tok-{previous['start']}-{previous['end']}"
                previous["origin"] = "unknown_run"
                previous["rule_refs"] = ["unknown.run"]
            else:
                merged_tokens.append(dict(token))
        tokens = merged_tokens

    # Recompute sequential fields after final coalescing.
    utf8_cursor = 0
    for index, token in enumerate(tokens):
        token["index"] = index
        token["token_id"] = f"tok-{token['start']}-{token['end']}"
        token["utf8_start"] = utf8_cursor
        utf8_cursor += len(token["text"].encode("utf-8"))
        token["utf8_end"] = utf8_cursor
    if tokens:
        cursor = 0
        for expected_index, token in enumerate(tokens):
            if token["index"] != expected_index or token["start"] != cursor or token["end"] <= cursor:
                raise StableError("SEGMENTATION_GAP", "internal invariant failed: streamed tokens are not globally contiguous", "/payload/chunks")
            cursor = token["end"]
        if cursor != total_chars or tokens[-1]["end"] != total_chars or tokens[-1]["utf8_end"] != total_utf8:
            raise StableError("SEGMENTATION_GAP", "internal invariant failed: streamed token coverage does not match input", "/payload/chunks")
    elif total_chars:
        raise StableError("SEGMENTATION_GAP", "internal invariant failed: nonempty input produced no tokens", "/payload/chunks")
    elif utf8_cursor != 0:
        raise StableError("SEGMENTATION_GAP", "internal invariant failed: empty input has nonzero UTF-8 offset", "/payload/chunks")

    new_words = _new_word_candidates(tokens, None, profile) if include_new_words else []
    for token in tokens:
        token.pop("_stream_known_boundary", None)
        token.pop("_stream_cut_boundary", None)
    _token_warnings(tokens, warnings, include_pos)
    if include_hierarchy:
        _hierarchy_for(tokens, payload.get("hierarchy"), warnings)
    document_frequency = Counter(token["text"] for token in tokens if token["char_category"] in {"text", "combining"} and not token["is_symbol"])
    known_count = sum(not token["unknown"] for token in tokens)
    context_boundaries = sorted(
        context_boundary_map.values(),
        key=lambda boundary: (boundary["end"], str(boundary.get("rule_id")), str(boundary.get("op"))),
    )
    sentences, context_links, _ = _build_context(
        tokens,
        text_length=total_chars,
        utf8_length=total_utf8,
        options=context_options,
        rule_boundaries=context_boundaries,
        explicit_boundaries=explicit_context_cuts,
    )
    stream_stats["emitted_token_count"] = len(tokens)
    stream_stats["remaining_pending_chars"] = len(pending)
    stream_stats["global_start"] = 0
    stream_stats["global_end"] = total_chars
    stream_stats["utf8_end"] = total_utf8
    stream_stats["trace_level_effect"] = "explanation_only"

    result: dict[str, Any] = {
        "status": "success",
        "text": None,
        "text_omitted": True,
        "text_length": total_chars,
        "utf8_length": total_utf8,
        "tokens": tokens,
        "sentences": sentences,
        "links": context_links,
        "new_word_candidates": new_words,
        "warnings": warnings,
        "data_versions": payload.get("knowledge_refs", payload.get("data_refs", {})),
        "profile": {
            key: profile[key] for key in DEFAULT_PROFILE
            if key != "query_key_normalization" or profile["_query_policy"].active
        },
        "decision_basis": "rank_frequency_desc,priority_desc,length_desc,codepoint_key,rule_layer,rule_id",
        "stream": dict(stream_stats),
    }
    if include_trace:
        if profile["trace_level"] == "summary":
            trace = [{"stage": "summary", "position": total_chars, "reason": "stream_completed", "result": "success", "token_count": len(tokens), "chunk_count": stream_stats["chunk_count"]}]
        result["trace"] = trace
    if include_rule_hits and raw_rules is not None:
        rule_order = {rule["_path"]: index for index, rule in enumerate(rules)}
        result["rule_hits"] = sorted(
            hit_map.values(),
            key=lambda hit: (hit["start"], rule_order.get(hit["rule_path"], 10**9), hit["rule_id"], hit["end"]),
        )
    if _extended_layers_available(_rule_document(raw_rules)):
        annotations = _finalize_layer_annotations(annotation_bucket)
        for annotation_key in (
            "phrases", "pos_tags", "sentence_boundaries",
            "intent_candidates", "suppressed_rules",
        ):
            result[annotation_key] = annotations[annotation_key]
    if unit_link_option is not None:
        result["unit_links"] = _resolve_unit_links(
            unit_link_option, tokens=tokens, phrases=result.get("phrases", []),
            sentences=sentences, warnings=warnings,
        )
    if include_frequency_updates:
        update_report = frequency_update_suggestions(
            tokens, maximum=profile["frequency_maximum"],
            policy=profile["frequency_overflow_policy"],
        )
        result["frequency_update_suggestions"] = update_report
        for warning in update_report["warnings"]:
            if warning not in warnings:
                warnings.append(warning)
    if include_statistics:
        result["statistics"] = {
            "token_count": len(tokens),
            "sentence_count": len(sentences) if context_options["sentences"] else 0,
            "known_count": known_count,
            "unknown_count": len(tokens) - known_count,
            "candidate_count": statistics["candidate_count"],
            "step_count": statistics["step_count"],
            "backtrack_count": statistics["backtrack_count"],
            "rule_match_count": statistics["rule_match_count"],
            "rule_hit_count": statistics["rule_hit_count"],
            "query_count": stream_stats["lookup_query_count"],
            "document_frequency": dict(sorted(document_frequency.items())),
            "overlapping_substrings_counted": False,
            "document_frequency_affects_path": False,
            **{key: statistics[key] for key in (
                "candidate_generated_count", "duplicate_candidate_count", "candidate_scan_position_count",
                "dictionary_first_char_comparison_count", "prefix_bucket_checks",
                "frontier_bucket_checks", "candidate_cache_hit_count",
                "candidate_cache_size", "dictionary_entry_count",
                "dictionary_first_char_bucket_count", "dictionary_first_char_max_bucket",
                "storage_batch_query_count", "storage_explicit_record_read_count",
                "storage_requested_key_count", "storage_returned_record_count",
            )},
            **{key: stream_stats[key] for key in (
                "chunk_count", "nonempty_chunk_count", "empty_chunk_count", "scanned_chars",
                "scanned_utf8", "reprocessed_chars", "flush_count", "pending_peak_chars",
                "remaining_pending_chars", "lookahead_chars",
            )},
        }
    return result


# Descriptive alias for callers that prefer the command-like name.
stream_segment = segment_stream


def frequency_update_suggestions(
    tokens: list[dict[str, Any]],
    *,
    maximum: Any = UINT64_MAX,
    policy: str = "error",
) -> dict[str, Any]:
    """Build post-path frequency suggestions without mutating dictionary data.

    ``document_frequency`` counts only final non-symbol text/combining units.
    A known token with a real original frequency gets ``current + count``.
    Missing/null frequency is not treated as an observed zero: only the
    suggested increment is returned and ``updated_frequency`` stays ``null``.
    """
    maximum_int = integer(maximum, name="maximum", path="/maximum", minimum=0)
    if policy not in {"error", "saturate"}:
        raise StableError("POLICY_INVALID", "overflow policy must be error or saturate", "/policy")
    counts: Counter[tuple[Any, ...]] = Counter()
    samples: dict[tuple[Any, ...], dict[str, Any]] = {}
    for token in tokens:
        if token.get("is_symbol") or token.get("char_category") not in {"text", "combining"}:
            continue
        key = (
            token.get("text"), token.get("language"), token.get("word_type"),
            token.get("corpus_id"), token.get("record_id"), token.get("record_version"),
            token.get("dictionary_frequency"), token.get("origin"),
        )
        counts[key] += 1
        samples.setdefault(key, token)
    suggestions: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    for key in sorted(counts, key=lambda item: tuple(str(value) for value in item)):
        text, language, word_type, corpus_id, record_id, record_version, _, origin = key
        increment = counts[key]
        sample = samples[key]
        original = sample.get("dictionary_frequency")
        updated: int | None = None
        status = "increment_only_missing_current"
        if original is not None and not sample.get("unknown"):
            updated, new_warnings = checked_add(
                original, increment, maximum=maximum_int, policy=policy,
                path=f"/frequency_update_suggestions/{text}",
            )
            warnings.extend(new_warnings)
            status = "saturated_suggested_not_applied" if new_warnings else "suggested_not_applied"
        suggestion = {
            "text": text,
            "language": language,
            "word_type": word_type,
            "corpus_id": corpus_id,
            "record_id": record_id,
            "record_version": record_version,
            "origin": origin,
            "document_frequency": increment,
            "increment": increment,
            "dictionary_frequency": original,
            "updated_frequency": int_or_string(updated) if updated is not None else None,
            "status": status,
            "applied": False,
            "automatic_dictionary_write": False,
            "requires_review": True,
        }
        suggestions.append(suggestion)
    return {
        "suggestions": suggestions,
        "warnings": warnings,
        "applied": False,
        "write_performed": False,
        "maximum": int_or_string(maximum_int),
        "overflow_policy": policy,
        "counting": "final_tokens_only; excludes symbols and overlapping substrings",
    }


def _annotation_span(item: Any, path: str) -> tuple[int, int]:
    """Read an explicit gold/OOV half-open code-point interval."""
    obj = require_object(item, path)
    if "start" not in obj or "end" not in obj:
        raise StableError("TEST_CASE_INVALID", "explicit span needs both start and end", path)
    start = integer(obj["start"], name="start", path=f"{path}/start", minimum=0)
    end = integer(obj["end"], name="end", path=f"{path}/end", minimum=0)
    if end <= start:
        raise StableError("TEST_CASE_INVALID", "annotated span must be nonempty", path)
    return start, end


def _case_spans(case: dict[str, Any], text: str) -> list[tuple[int, int]]:
    """Resolve expected token text into sequential nonoverlapping spans.

    Human annotations may provide explicit offsets (preferred), or an ordered
    ``expected``/``tokens`` array.  Text-only expected arrays are matched from
    the previous end; ambiguous repeated words therefore cannot silently pick
    an earlier occurrence.
    """
    raw = case.get("expected_spans", case.get("gold_spans"))
    if raw is None:
        expected = case.get("expected_tokens", case.get("expected"))
        if expected is None:
            raise StableError("TEST_CASE_INVALID", "case requires expected_spans or expected_tokens", "/cases")
        require_array(expected, "/cases/expected")
        cursor = 0
        spans: list[tuple[int, int]] = []
        for index, item in enumerate(expected):
            path = f"/cases/expected/{index}"
            if isinstance(item, dict) and ("start" in item or "end" in item):
                start, end = _annotation_span(item, path)
            else:
                token_text = item if isinstance(item, str) else item.get("text") if isinstance(item, dict) else None
                if not isinstance(token_text, str) or not token_text:
                    raise StableError("TEST_CASE_INVALID", "expected token text must be a nonempty string", path)
                start = text.find(token_text, cursor)
                if start < 0:
                    raise StableError("TEST_CASE_INVALID", "expected token does not occur at the sequential annotation cursor", path, details={"text": token_text, "cursor": cursor})
                end = start + len(token_text)
                if isinstance(item, dict) and "start" in item and item["start"] != start:
                    raise StableError("TEST_CASE_INVALID", "expected start does not match sequential text", path)
            if start != cursor or end > len(text):
                raise StableError("TEST_CASE_INVALID", "expected tokens must cover text sequentially without gaps", path, details={"cursor": cursor, "start": start, "end": end})
            spans.append((start, end))
            cursor = end
        if cursor != len(text):
            raise StableError("TEST_CASE_INVALID", "expected tokens do not cover the complete text", "/cases/expected", details={"cursor": cursor, "text_length": len(text)})
        return spans
    require_array(raw, "/cases/expected_spans")
    spans = [_annotation_span(item, f"/cases/expected_spans/{index}") for index, item in enumerate(raw)]
    cursor = 0
    for start, end in spans:
        if start != cursor or end > len(text):
            raise StableError("TEST_CASE_INVALID", "gold spans must be ordered, contiguous and within text", "/cases/expected_spans")
        cursor = end
    if cursor != len(text):
        raise StableError("TEST_CASE_INVALID", "gold spans do not cover the complete text", "/cases/expected_spans")
    return spans


def evaluate_segmentation_quality(
    cases: list[dict[str, Any]],
    *,
    segmenter: Callable[[dict[str, Any]], dict[str, Any]] = segment,
    include_stability: bool = True,
    dataset_kind: str = "independent_gold",
    annotation_source: str = "caller_supplied_independent_annotations",
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Evaluate deterministic segmentation against an independent gold set.

    Precision/recall/F1 use exact ``(start,end)`` units.  Boundary accuracy is
    the proportion of gold units whose two boundaries both occur on a
    predicted unit; it is reported separately from exact-unit F1.  No score is
    calibrated as production/model accuracy, and no external segmenter is
    imported.  Cases may carry ``group``, ``oov_spans`` and ``ambiguous``.
    """
    require_array(cases, "/cases")
    if dataset_kind not in {"independent_gold", "debug"}:
        raise StableError("TEST_SUITE_INVALID", "dataset_kind must be independent_gold or debug", "/dataset_kind")
    if dataset_kind == "independent_gold" and annotation_source == "debug_fixture":
        raise StableError("TEST_SUITE_INVALID", "debug fixtures cannot be reported as independent gold", "/annotation_source")
    if not isinstance(annotation_source, str) or not annotation_source:
        raise StableError("TEST_SUITE_INVALID", "annotation_source must be a nonempty string", "/annotation_source")
    if not cases:
        raise StableError("TEST_SUITE_INVALID", "at least one independently annotated case is required", "/cases")
    totals = Counter()
    groups: dict[str, Counter] = {}
    unknown_origins: Counter[str] = Counter()
    unknown_categories: Counter[str] = Counter()
    pos_confusion: Counter[tuple[str, str]] = Counter()
    case_reports: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    ambiguity_examples: list[dict[str, Any]] = []
    stable = True
    elapsed_seconds = 0.0 if clock is not None else None
    for case_index, raw_case in enumerate(cases):
        case = require_object(raw_case, f"/cases/{case_index}")
        case_id = str(case.get("id", f"case-{case_index + 1:03d}"))
        text = require_string(case.get("text"), f"/cases/{case_index}/text")
        payload = case.get("payload")
        if payload is None:
            payload = {key: value for key, value in case.items() if key in {"dictionary", "entries", "rules", "profile", "symbols", "hierarchy", "knowledge_refs", "frequency_policy"}}
        payload = require_object(payload, f"/cases/{case_index}/payload")
        payload = {**payload, "text": text}
        gold = _case_spans(case, text)
        group = str(case.get("group", "unstratified"))
        counter = groups.setdefault(group, Counter())
        try:
            started = clock() if clock is not None else None
            result = segmenter(payload)
            elapsed = clock() - started if clock is not None and started is not None else None
            if elapsed is not None and elapsed_seconds is not None:
                elapsed_seconds += elapsed
            predicted = [(token["start"], token["end"]) for token in result["tokens"]]
            if include_stability:
                repeated = segmenter(payload)
                if canonical_json(result) != canonical_json(repeated):
                    stable = False
                    errors.append({"case_id": case_id, "code": "SEGMENTATION_GAP", "path": "/repeat"})
        except StableError as exc:
            errors.append({"case_id": case_id, "code": exc.code, "path": exc.path})
            for target in (totals, counter):
                target["case_count"] += 1
                target["error_count"] += 1
            case_reports.append({"id": case_id, "group": group, "status": "error", "error_code": exc.code, "error_path": exc.path})
            continue
        gold_set, predicted_set = set(gold), set(predicted)
        true_positive = len(gold_set & predicted_set)
        false_positive = len(predicted_set - gold_set)
        false_negative = len(gold_set - predicted_set)
        predicted_boundaries = {boundary for start, end in predicted for boundary in (start, end)}
        boundary_correct = sum(start in predicted_boundaries and end in predicted_boundaries for start, end in gold)
        tokens = result["tokens"]
        unknown_tokens = [token for token in tokens if token.get("unknown")]
        symbol_tokens = [token for token in tokens if token.get("is_symbol")]
        unknown_origins.update(token["origin"] for token in unknown_tokens)
        unknown_categories.update(str(token.get("char_category")) for token in unknown_tokens)
        expected_pos = case.get("expected_pos", {})
        if isinstance(expected_pos, dict):
            for token in tokens:
                if token["text"] in expected_pos:
                    expected_label = str(expected_pos[token["text"]])
                    predicted_labels = token.get("pos_candidates", [])
                    if expected_label not in predicted_labels:
                        pos_confusion[(expected_label, token.get("pos_status", "missing"))] += 1
        oov_ranges = case.get("oov_spans", [])
        oov_gold: set[tuple[int, int]] = set()
        if oov_ranges:
            require_array(oov_ranges, f"/cases/{case_index}/oov_spans")
            for item in oov_ranges:
                start, end = _annotation_span(item, f"/cases/{case_index}/oov_spans")
                if (start, end) not in gold_set:
                    raise StableError("TEST_CASE_INVALID", "OOV span must identify one gold token", f"/cases/{case_index}/oov_spans")
                oov_gold.add((start, end))
        oov_predicted = sum(
            any(token["start"] == start and token["end"] == end and token.get("unknown") for token in tokens)
            for start, end in oov_gold
        )
        ambiguous = bool(case.get("ambiguous", False)) or any(token.get("pos_status") == "ambiguous" for token in tokens)
        if ambiguous:
            ambiguity_examples.append({
                "id": case_id, "group": group, "text": text,
                "warnings": sorted({warning["code"] for warning in result.get("warnings", [])}),
                "gold": [[start, end] for start, end in gold],
                "predicted": [[start, end] for start, end in predicted],
                "resolved_without_semantic_claim": True,
            })
        counts = Counter({
            "case_count": 1,
            "gold_unit_count": len(gold),
            "predicted_unit_count": len(predicted),
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "boundary_correct": boundary_correct,
            "unknown_predicted": len(unknown_tokens),
            "symbol_predicted": len(symbol_tokens),
            "oov_gold": len(oov_gold),
            "oov_correct": oov_predicted,
            "ambiguous_case_count": int(ambiguous),
            "error_count": 0,
            "candidate_count": int(result.get("statistics", {}).get("candidate_count", 0)),
            "candidate_generated_count": int(result.get("statistics", {}).get("candidate_generated_count", 0)),
            "scan_position_count": int(result.get("statistics", {}).get("candidate_scan_position_count", 0)),
            "first_char_comparison_count": int(result.get("statistics", {}).get("dictionary_first_char_comparison_count", 0)),
            "step_count": int(result.get("statistics", {}).get("step_count", 0)),
            "backtrack_count": int(result.get("statistics", {}).get("backtrack_count", 0)),
        })
        for target in (totals, counter):
            target.update(counts)
        mismatches = [
            {"kind": "missing", "start": start, "end": end, "text": text[start:end]}
            for start, end in gold if (start, end) not in predicted_set
        ] + [
            {"kind": "extra", "start": start, "end": end, "text": text[start:end]}
            for start, end in predicted if (start, end) not in gold_set
        ]
        case_reports.append({
            "id": case_id, "group": group, "status": "evaluated",
            "text_length": len(text), "gold_units": len(gold), "predicted_units": len(predicted),
            "exact_match": not mismatches, "mismatches": mismatches,
            "unknown_origins": dict(sorted(Counter(token["origin"] for token in unknown_tokens).items())),
            "symbol_count": len(symbol_tokens), "oov_correct": oov_predicted, "oov_gold": len(oov_gold),
            "ambiguous": ambiguous, "statistics": result.get("statistics", {}),
            "elapsed_seconds": elapsed,
        })

    def measures(counter: Counter) -> dict[str, Any]:
        tp, fp, fn = counter["true_positive"], counter["false_positive"], counter["false_negative"]
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / (tp + fn) if tp + fn else None
        f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else None
        return {
            **{key: counter[key] for key in (
                "case_count", "error_count", "gold_unit_count", "predicted_unit_count",
                "true_positive", "false_positive", "false_negative", "boundary_correct",
                "unknown_predicted", "symbol_predicted", "oov_gold", "oov_correct",
                "ambiguous_case_count", "candidate_count", "candidate_generated_count",
                "scan_position_count", "first_char_comparison_count",
                "step_count", "backtrack_count",
            )},
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "boundary_accuracy": counter["boundary_correct"] / counter["gold_unit_count"] if counter["gold_unit_count"] else None,
            "oov_recall": counter["oov_correct"] / counter["oov_gold"] if counter["oov_gold"] else None,
            "ambiguous_case_ratio": counter["ambiguous_case_count"] / (counter["case_count"] - counter["error_count"]) if counter["case_count"] > counter["error_count"] else None,
        }

    mismatch_examples = [case for case in case_reports if case["status"] == "error" or not case.get("exact_match", False)]
    return {
        "schema_version": "segmentation-quality-v1",
        "evaluation_basis": "independent human span annotations in this fixture; not a production model benchmark",
        "dataset_kind": dataset_kind,
        "annotation_source": annotation_source,
        "external_segmenter_used": False,
        "metrics_definition": {
            "precision": "exact predicted (start,end) units intersect gold exact units / predicted units",
            "recall": "exact gold units recovered / gold units",
            "f1": "2PR/(P+R), null when denominator is zero",
            "boundary_accuracy": "gold units whose start and end are both predicted boundaries / gold units; not exact-unit accuracy",
            "oov_recall": "declared OOV gold units predicted as unknown / declared OOV gold units",
            "scan_position_count": "positions that generated/cached declared candidates; excludes rule-only pre-scan and unknown boundary prepass",
            "candidate_generated_count": "legal declared candidates materialized before search-edge selection",
            "candidate_count": "search edges attempted, including repeated visits before backtracking",
            "first_char_comparison_count": "dictionary entries in the selected first-char bucket (or all entries with the filter disabled)",
            "unknown_symbol_and_ambiguity": "observed counts, not inferred semantic quality",
        },
        "overall": measures(totals),
        "strata": {group: measures(counter) for group, counter in sorted(groups.items())},
        "unknown_breakdown": {
            "origins": dict(sorted(unknown_origins.items())),
            "char_categories": dict(sorted(unknown_categories.items())),
        },
        "pos_mismatches": [
            {"expected_pos": expected, "predicted_status": status, "count": count}
            for (expected, status), count in sorted(pos_confusion.items())
        ],
        "timing": {
            "method": "optional caller-injected clock around the first segmentation call; no hidden clock and no effect on scores",
            "elapsed_seconds_total": elapsed_seconds,
            "timing_measured": clock is not None,
            "logical_scan_metrics_available": True,
        },
        "cases": case_reports,
        "stable_repeat": stable,
        "errors": errors,
        "ambiguity_examples": ambiguity_examples,
        "stable_error_examples": errors,
        "mismatch_examples": mismatch_examples[:100],
        "mismatch_example_count": len(mismatch_examples),
    }


def complexity_report(
    payload: dict[str, Any],
    *,
    sizes: Iterable[int] = (32, 64, 128, 256),
    timings_seconds: dict[int, float] | list[float] | None = None,
    clock: Callable[[], float] | None = None,
) -> dict[str, Any]:
    """Measure logical work and scale growth over generated repeated text.

    Generated scale inputs use a caller-supplied base text (default ``甲乙``)
    repeated to approximately each requested code-point size.  This is a
    synthetic complexity probe, not a latency benchmark or quality claim.
    Wall-clock timings are optional caller-supplied observations; the module
    itself stays free of hidden clock/random/network sources.
    """
    require_object(payload, "/payload")
    size_list = list(sizes)
    require_array(size_list, "/sizes")
    rows: list[dict[str, Any]] = []
    base_text = payload.get("text", "甲乙")
    if not isinstance(base_text, str) or not base_text:
        raise StableError("TEXT_INVALID", "complexity base text must be a nonempty string", "/payload/text")
    observed_timings: dict[int, Any] = {}
    if isinstance(timings_seconds, dict):
        observed_timings = {
            integer(key, name="timing size", path="/timings_seconds", minimum=1): value
            for key, value in timings_seconds.items()
        }
    elif timings_seconds is not None:
        require_array(timings_seconds, "/timings_seconds")
        if len(timings_seconds) != len(size_list):
            raise StableError("TEST_SUITE_INVALID", "timings list must align with sizes", "/timings_seconds")
        observed_timings = {
            integer(requested, name="size", path="/sizes", minimum=1): value
            for requested, value in zip(size_list, timings_seconds)
        }
    for requested in size_list:
        size = integer(requested, name="size", path="/sizes", minimum=1)
        text = (base_text * ((size + len(base_text) - 1) // len(base_text)))[:size]
        request = {**payload, "text": text}
        started = clock() if clock is not None else None
        result = segment(request)
        if clock is not None and started is not None:
            observed_timings[size] = clock() - started
        statistics = result["statistics"]
        timing = observed_timings.get(size)
        if timing is not None and (isinstance(timing, bool) or not isinstance(timing, (int, float)) or timing < 0):
            raise StableError("TEST_SUITE_INVALID", "external timing must be a nonnegative number or null", "/timings_seconds")
        rows.append({
            "text_chars": len(text),
            "token_count": statistics["token_count"],
            "candidate_count": statistics["candidate_count"],
            "candidate_generated_count": statistics.get("candidate_generated_count", 0),
            "duplicate_candidate_count": statistics.get("duplicate_candidate_count", 0),
            "candidate_scan_position_count": statistics.get("candidate_scan_position_count", 0),
            "first_char_comparison_count": statistics.get("dictionary_first_char_comparison_count", 0),
            "prefix_bucket_checks": statistics.get("prefix_bucket_checks", 0),
            "candidate_cache_hit_count": statistics.get("candidate_cache_hit_count", 0),
            "step_count": statistics["step_count"],
            "backtrack_count": statistics["backtrack_count"],
            "storage_batch_query_count": statistics.get("storage_batch_query_count", 0),
            "storage_requested_key_count": statistics.get("storage_requested_key_count", 0),
            "storage_returned_record_count": statistics.get("storage_returned_record_count", 0),
            "elapsed_seconds_external": timing,
            "timing_source": "caller_supplied" if timing is not None else "not_measured",
        })
    ratios = []
    for previous, row in zip(rows, rows[1:]):
        ratios.append({
            "from_chars": previous["text_chars"], "to_chars": row["text_chars"],
            "chars_ratio": row["text_chars"] / previous["text_chars"],
            "step_ratio": row["step_count"] / previous["step_count"] if previous["step_count"] else None,
            "candidate_ratio": row["candidate_count"] / previous["candidate_count"] if previous["candidate_count"] else None,
            "first_char_comparison_ratio": row["first_char_comparison_count"] / previous["first_char_comparison_count"] if previous["first_char_comparison_count"] else None,
        })
    return {
        "schema_version": "segmentation-complexity-v1",
        "method": "synthetic repeated base text; logical counters are primary; wall time is optional caller-supplied and never read from a hidden clock",
        "rows": rows,
        "growth_ratios": ratios,
        "storage_n_plus_one": "bulk storage uses batched exact-key/predicate reads; explicit dictionary_refs remain one read per declared version",
        "remaining_bottlenecks": [
            "candidate legality still checks each code point of a matched entry",
            "unknown-run boundary discovery scans text once per whole-text request/window",
            "path backtracking can revisit failed states within the configured budget",
            "no cross-process cache or persistent hot-word cache is claimed",
        ],
        "tokens_unchanged_claim_scope": "verified by the separate before/after differential and full vector commands, not inferred from this report",
    }


def spacetime_template_mapping(
    template: dict[str, Any],
    *,
    side: str | None = None,
) -> dict[str, Any]:
    """Normalize explicit time/space metadata without inferring dimensions.

    Accepted shape::

        {"time": {"dimension": 1, "shape": null, ...},
         "space": {"dimension": 2, "shape": [2, 3], ...}}

    Chinese ``时间``/``空间`` aliases and a single component with an explicit
    ``side`` are accepted.  Six operational values are preserved under
    ``six_values`` and missing slots remain ``None``; no zero is invented.
    Descriptive/linguistic metadata (POS/frequency/hierarchy/previous/current/
    next/description/notes) is copied, never converted into numeric values.
    """
    obj = require_object(template, "/template")
    required_links = obj.get("required_links", False)
    if not isinstance(required_links, bool):
        raise StableError("POLICY_INVALID", "required_links must be boolean", "/template/required_links")
    sides = ("time", "space") if side is None else (side,)
    if side is not None and side not in {"time", "space"}:
        raise StableError("SIDE_INVALID", "side must be time or space", "/side")
    normalized: dict[str, Any] = {}
    for name in sides:
        aliases = (name, "时间" if name == "time" else "空间")
        raw = next((obj[key] for key in aliases if key in obj), None)
        if raw is None:
            normalized[name] = {"status": "missing", "dimension": None, "shape": None}
            continue
        component = require_object(raw, f"/template/{name}")
        dimension = component.get("dimension", component.get("维度"))
        if dimension is None:
            raise StableError("DIMENSION_MISSING", "explicit time/space dimension is required; array nesting cannot infer it", f"/template/{name}/dimension")
        dimension = integer(dimension, name="dimension", path=f"/template/{name}/dimension", minimum=1)
        shape = component.get("shape", component.get("形状"))
        if shape is not None:
            require_array(shape, f"/template/{name}/shape")
            if len(shape) != dimension:
                raise StableError("SHAPE_INCOMPATIBLE", "shape rank must equal explicit dimension", f"/template/{name}/shape", details={"dimension": dimension, "shape_rank": len(shape)})
            for axis, extent in enumerate(shape):
                integer(extent, name="shape extent", path=f"/template/{name}/shape/{axis}", minimum=0)
        six_names = ("time_base", "time_coefficient", "time_range", "space_base", "space_coefficient", "space_range")
        chinese = ("时间基数", "时间系数", "时间范围", "空间基数", "空间系数", "空间范围")
        six_values: dict[str, Any] = {}
        for field_name, chinese_name in zip(six_names, chinese):
            value = component.get(field_name, component.get(chinese_name))
            if value is None and isinstance(component.get("six_values"), dict):
                value = component["six_values"].get(field_name, component["six_values"].get(chinese_name))
            six_values[field_name] = value
        logic = component.get("logic", component.get("逻辑", {}))
        logic = require_object(logic, f"/template/{name}/logic") if logic is not None else {}
        previous = component.get("previous", logic.get("前面", logic.get("previous")))
        current = component.get("current", logic.get("中间", logic.get("current")))
        following = component.get("next", logic.get("后面", logic.get("next")))
        missing_links = [name for name, value in (("previous", previous), ("current", current), ("next", following)) if value is None]
        if required_links and missing_links:
            raise StableError("DIMENSION_MISSING", "required previous/current/next association is missing", f"/template/{name}/links", details={"missing_links": missing_links})
        hierarchy_value = component.get("hierarchy", component.get("层级", []))
        if isinstance(hierarchy_value, dict) and isinstance(hierarchy_value.get("nodes"), dict):
            nodes = hierarchy_value["nodes"]
            for node_name, node in nodes.items():
                if not isinstance(node, dict):
                    raise StableError("HIERARCHY_INVALID", "hierarchy node must be an object", f"/template/{name}/hierarchy/nodes/{node_name}")
                seen = {node_name}
                parent = node.get("parent")
                while parent is not None:
                    if parent in seen:
                        raise StableError("HIERARCHY_INVALID", "template hierarchy contains a parent cycle", f"/template/{name}/hierarchy/nodes/{node_name}", details={"cycle_at": parent})
                    seen.add(parent)
                    parent_node = nodes.get(parent)
                    parent = parent_node.get("parent") if isinstance(parent_node, dict) else None
        normalized[name] = {
            "status": "present",
            "dimension": dimension,
            "shape": list(shape) if shape is not None else None,
            "previous": previous,
            "current": current,
            "next": following,
            "missing_links": missing_links,
            "pos": component.get("pos", component.get("词性", [])),
            "frequency": component.get("frequency", component.get("词频")),
            "hierarchy": component.get("hierarchy", component.get("层级", [])),
            "description": component.get("description", component.get("描述", "")),
            "notes": component.get("notes", component.get("备注", "")),
            "six_values": six_values,
            "missing_six_slots": [key for key, value in six_values.items() if value is None],
            "semantic_scope": "declared_metadata_only; no numeric mapping inferred",
        }
    if side is None and not any(item["status"] == "present" for item in normalized.values()):
        raise StableError("FIELD_REQUIRED", "template requires explicit time and/or space object", "/template")
    return {
        "schema_version": "spacetime-template-v1",
        "dimensions_independent": True,
        "dimension_source": "explicit dimension field only",
        "components": normalized,
        "six_slot_count_per_unit": 6,
        "six_values_complete": all(not item.get("missing_six_slots") for item in normalized.values() if item["status"] == "present"),
        "numeric_values_inferred": False,
    }


def compare_declared_hierarchy(
    left: str,
    right: str,
    hierarchy: dict[str, Any],
) -> dict[str, Any]:
    """Compare only explicitly declared small/same/large hierarchy relations.

    The result is a qualitative range/hierarchy direction, not a degree,
    value, scope, emotion or six-variable score.  Unknown nodes and missing
    relations are reported as incomparable; cycles are rejected.
    """
    document = require_object(hierarchy, "/hierarchy")
    nodes = document.get("nodes", document)
    if not isinstance(nodes, dict):
        raise StableError("HIERARCHY_INVALID", "hierarchy nodes must be an object keyed by word", "/hierarchy/nodes")
    if left not in nodes or right not in nodes:
        return {"comparable": False, "reason": "missing_hierarchy_node", "direction": None, "left": left, "right": right, "mapping_status": "not_defined_for_degree_scope_value_emotion"}

    def ancestors(key: str) -> tuple[list[str], bool]:
        chain: list[str] = []
        finished: set[str] = set()

        def visit(current: str, path: set[str]) -> bool:
            if current in path:
                return False
            if current in finished:
                return True
            node = nodes.get(current)
            if not isinstance(node, dict):
                return current in nodes
            raw_parents = node.get("parents")
            if raw_parents is None:
                parent = node.get("parent")
                raw_parents = [] if parent is None else [parent]
            if not isinstance(raw_parents, list):
                return False
            next_path = path | {current}
            for parent in raw_parents:
                if not isinstance(parent, str) or not visit(parent, next_path):
                    return False
                if parent not in chain:
                    chain.append(parent)
            finished.add(current)
            return True

        return chain, visit(key, set())

    left_ancestors, left_valid = ancestors(left)
    right_ancestors, right_valid = ancestors(right)
    if not left_valid or not right_valid:
        return {"comparable": False, "reason": "hierarchy_cycle_or_invalid_parent", "direction": None, "left": left, "right": right}
    if right in left_ancestors:
        direction = "smaller_to_larger"
    elif left in right_ancestors:
        direction = "larger_to_smaller"
    elif left == right:
        direction = "same"
    else:
        left_node = nodes[left] if isinstance(nodes[left], dict) else {}
        right_node = nodes[right] if isinstance(nodes[right], dict) else {}
        left_same = left_node.get("same", []) if isinstance(left_node, dict) else []
        right_same = right_node.get("same", []) if isinstance(right_node, dict) else []
        same = (isinstance(left_same, list) and right in left_same) or (isinstance(right_same, list) and left in right_same)
        direction = "same" if same else "incomparable"
    return {
        "comparable": direction != "incomparable",
        "reason": "declared_parent_or_same_relation" if direction != "incomparable" else "no_declared_small_same_large_relation",
        "direction": direction if direction != "incomparable" else None,
        "left": left,
        "right": right,
        "left_ancestors": left_ancestors,
        "right_ancestors": right_ancestors,
        "comparison_kind": "declared_hierarchy_only",
        "degree_scope_value_emotion_mapping": "blocked_spec",
        "six_variable_values_inferred": False,
    }


DEGREE_BUCKETS = {
    "有点": 1, "稍微": 1,
    "比较": 2, "较": 2,
    "很": 3, "非常": 3, "十分": 3,
    "极": 4, "极度": 4,
}
VALUE_LABELS = {
    "好": 1, "正确": 1, "成功": 1,
    "中性": 0, "未知": 0,
    "坏": -1, "错误": -1, "失败": -1,
}


def _ordered_relation(left_value: int, right_value: int) -> str:
    """Return the qualitative relation of two ordered integers."""
    if left_value < right_value:
        return "smaller"
    if left_value > right_value:
        return "larger"
    return "same"


def compare_degree(left: str, right: str, buckets: dict[str, int] | None = None) -> dict[str, Any]:
    """Compare degree expressions as ordered buckets, never as multipliers.

    HIE-R3 fixes four buckets (1/2/3/4); a label outside the declared bucket
    table returns ``SPEC_REQUIRED`` rather than an invented number.
    """
    table = DEGREE_BUCKETS if buckets is None else buckets
    if not isinstance(left, str) or not isinstance(right, str):
        raise StableError("HIERARCHY_INVALID", "degree labels must be strings", "/degree")
    for label in (left, right):
        if label not in table:
            raise StableError(
                "SPEC_REQUIRED", "degree label is not in the declared ordered buckets",
                "/degree", details={"label": label, "declared": sorted(table)},
            )
    return {
        "kind": "degree",
        "mapping": "ordered_bucket",
        "left": {"label": left, "bucket": table[left]},
        "right": {"label": right, "bucket": table[right]},
        "relation": _ordered_relation(table[left], table[right]),
        "multiplier": None,
        "six_variable_values_inferred": False,
    }


def compare_value(left: str, right: str, labels: dict[str, int] | None = None) -> dict[str, Any]:
    """Compare positive/neutral/negative value labels by integer sign (HIE-R5)."""
    table = VALUE_LABELS if labels is None else labels
    if not isinstance(left, str) or not isinstance(right, str):
        raise StableError("HIERARCHY_INVALID", "value labels must be strings", "/value")
    for label in (left, right):
        if label not in table:
            raise StableError(
                "SPEC_REQUIRED", "value label is not in the declared mapping",
                "/value", details={"label": label, "declared": sorted(table)},
            )
    return {
        "kind": "value",
        "mapping": "integer_sign",
        "left": {"label": left, "value": table[left]},
        "right": {"label": right, "value": table[right]},
        "relation": _ordered_relation(table[left], table[right]),
        "six_variable_values_inferred": False,
    }


def _range_bounds(value: Any, path: str) -> tuple[int, int]:
    """Read one half-open integer range."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise StableError("SPAN_INVALID", "range requires [start, end]", path)
        start = integer(value[0], name="start", path=f"{path}/0", minimum=0)
        end = integer(value[1], name="end", path=f"{path}/1", minimum=0)
    elif isinstance(value, dict):
        start = integer(value.get("start"), name="start", path=f"{path}/start", minimum=0)
        end = integer(value.get("end"), name="end", path=f"{path}/end", minimum=0)
    else:
        raise StableError("SPAN_INVALID", "range must be [start, end] or an object", path)
    if end < start:
        raise StableError("SPAN_INVALID", "range start must not exceed end", path)
    return start, end


def compare_range(left: Any, right: Any) -> dict[str, Any]:
    """Compare ranges by containment; partial overlap is incomparable (HIE-R4)."""
    left_start, left_end = _range_bounds(left, "/range/left")
    right_start, right_end = _range_bounds(right, "/range/right")
    overlap_start = max(left_start, right_start)
    overlap_end = min(left_end, right_end)
    overlap = {"start": overlap_start, "end": overlap_end} if overlap_start < overlap_end else None
    if (left_start, left_end) == (right_start, right_end):
        relation, reason = "same", "identical_range"
    elif left_start >= right_start and left_end <= right_end:
        relation, reason = "smaller", "left_contained_in_right"
    elif right_start >= left_start and right_end <= left_end:
        relation, reason = "larger", "right_contained_in_left"
    else:
        relation, reason = "incomparable", "partial_overlap_or_disjoint"
    return {
        "kind": "range",
        "left": {"start": left_start, "end": left_end},
        "right": {"start": right_start, "end": right_end},
        "relation": relation,
        "reason": reason,
        "overlap": overlap,
        "six_variable_values_inferred": False,
    }


def _emotion_component(value: Any, path: str) -> tuple[int, int]:
    """Read one emotion valence/intensity pair without merging them."""
    if isinstance(value, (list, tuple)):
        if len(value) != 2:
            raise StableError("HIERARCHY_INVALID", "emotion requires [valence, intensity]", path)
        raw_valence, raw_intensity = value
    elif isinstance(value, dict):
        raw_valence = value.get("valence", value.get("val"))
        raw_intensity = value.get("intensity", value.get("inten"))
    else:
        raise StableError("HIERARCHY_INVALID", "emotion must be a pair or an object", path)
    valence = integer(raw_valence, name="valence", path=f"{path}/valence", minimum=-2, maximum=2)
    intensity = integer(raw_intensity, name="intensity", path=f"{path}/intensity", minimum=0, maximum=4)
    return valence, intensity


def compare_emotion(left: Any, right: Any) -> dict[str, Any]:
    """Compare valence and intensity independently; never produce one score (HIE-R6)."""
    left_valence, left_intensity = _emotion_component(left, "/emotion/left")
    right_valence, right_intensity = _emotion_component(right, "/emotion/right")
    return {
        "kind": "emotion",
        "components": {
            "valence": {
                "left": left_valence, "right": right_valence,
                "relation": _ordered_relation(left_valence, right_valence),
            },
            "intensity": {
                "left": left_intensity, "right": right_intensity,
                "relation": _ordered_relation(left_intensity, right_intensity),
            },
        },
        "combined_score": None,
        "six_variable_values_inferred": False,
    }


def compare_space_hierarchy(
    left: str,
    right: str,
    hierarchy: dict[str, Any],
    *,
    left_axis: str | None = None,
    right_axis: str | None = None,
) -> dict[str, Any]:
    """Compare declared space hierarchy levels (SUP-30-12 HIE-R1/R2/R7).

    ``木 ⊂ 林 ⊂ 森`` therefore yields ``木 vs 森 = smaller``.  Multiple parent
    chains are all evaluated; disagreement is reported as ``incomparable`` with
    the conflicting chains instead of letting the first parent win.
    """
    document = require_object(hierarchy, "/hierarchy")
    nodes = document.get("nodes", document)
    if not isinstance(nodes, dict):
        raise StableError("HIERARCHY_INVALID", "hierarchy nodes must be an object keyed by word", "/hierarchy/nodes")
    if left not in nodes or right not in nodes:
        return {
            "kind": "hierarchy", "left": left, "right": right,
            "relation": "incomparable", "reason": "missing_hierarchy_node",
            "conflicts": [], "chains": {"left": [], "right": []},
            "partial": True,
            "warnings": [{"code": "HIERARCHY_PARTIAL", "message": "one or both nodes are not declared"}],
            "six_variable_values_inferred": False,
        }

    def node_axis(key: str) -> str | None:
        node = nodes.get(key)
        return node.get("axis") if isinstance(node, dict) else None

    declared_left_axis = left_axis if left_axis is not None else node_axis(left)
    declared_right_axis = right_axis if right_axis is not None else node_axis(right)
    if declared_left_axis is not None and declared_right_axis is not None and declared_left_axis != declared_right_axis:
        return {
            "kind": "hierarchy", "left": left, "right": right,
            "relation": "incomparable", "reason": "cross_axis",
            "axis": {"left": declared_left_axis, "right": declared_right_axis},
            "conflicts": [], "chains": {"left": [], "right": []},
            "partial": False, "warnings": [],
            "six_variable_values_inferred": False,
        }

    missing_parents: list[str] = []

    def root_paths(key: str) -> list[list[str]]:
        results: list[list[str]] = []

        def visit(current: str, path: list[str]) -> None:
            if current in path:
                raise StableError("HIERARCHY_INVALID", "hierarchy contains a cycle", f"/hierarchy/nodes/{key}", details={"cycle_at": current})
            node = nodes.get(current)
            raw_parents: Any = None
            if isinstance(node, dict):
                raw_parents = node.get("parents", node.get("parent"))
            if raw_parents is None:
                parents: list[str] = []
            elif isinstance(raw_parents, list):
                parents = [parent for parent in raw_parents if isinstance(parent, str)]
                if len(parents) != len(raw_parents):
                    raise StableError("HIERARCHY_INVALID", "hierarchy parents must be strings", f"/hierarchy/nodes/{current}/parents")
            elif isinstance(raw_parents, str):
                parents = [raw_parents]
            else:
                raise StableError("HIERARCHY_INVALID", "hierarchy parents must be a string or array", f"/hierarchy/nodes/{current}/parents")
            next_path = [*path, current]
            if not parents:
                results.append(next_path)
                return
            for parent in parents:
                if parent not in nodes:
                    # An undeclared parent is a partial hierarchy, not a root.
                    missing_parents.append(parent)
                    results.append([*next_path, parent])
                    continue
                visit(parent, next_path)

        visit(key, [])
        if not results:
            results.append([key])
        return results

    left_paths = root_paths(left)
    right_paths = root_paths(right)
    left_roots = {path[-1] for path in left_paths}
    right_roots = {path[-1] for path in right_paths}
    if left_roots != right_roots:
        return {
            "kind": "hierarchy", "left": left, "right": right,
            "relation": "incomparable", "reason": "different_root",
            "roots": {"left": sorted(left_roots), "right": sorted(right_roots)},
            "conflicts": [], "chains": {"left": left_paths, "right": right_paths},
            "partial": bool(missing_parents), "warnings": [],
            "six_variable_values_inferred": False,
        }

    pair_relations: list[tuple[list[str], list[str], str]] = []
    for left_path in left_paths:
        for right_path in right_paths:
            if left == right:
                relation = "same"
            elif right in left_path:
                relation = "smaller"
            elif left in right_path:
                relation = "larger"
            else:
                relation = "incomparable"
            pair_relations.append((left_path, right_path, relation))
    relations = {relation for _, _, relation in pair_relations}
    conflicts = [
        {"left_chain": left_path, "right_chain": right_path, "relation": relation}
        for left_path, right_path, relation in pair_relations
        if len(relations) > 1
    ]
    relation = pair_relations[0][2] if len(relations) == 1 else "incomparable"
    warnings = []
    if missing_parents:
        warnings.append({
            "code": "HIERARCHY_PARTIAL",
            "message": "some declared parent nodes are missing from the hierarchy",
            "missing_parents": sorted(set(missing_parents)),
        })
    return {
        "kind": "hierarchy",
        "left": left,
        "right": right,
        "relation": relation,
        "reason": (
            "declared_ancestor_or_same" if relation != "incomparable"
            else "multi_parent_chain_conflict" if conflicts
            else "no_declared_ancestor_relation"
        ),
        "chains": {"left": left_paths, "right": right_paths},
        "conflicts": conflicts,
        "partial": bool(missing_parents),
        "warnings": warnings,
        "degree_scope_value_emotion_mapping": "separate_components_only",
        "six_variable_values_inferred": False,
    }


def validate_candidate_envelope(envelope: Any, expected_output_kind: str | None = None) -> dict[str, Any]:
    """Validate an external/model candidate without activating it.

    Candidates must retain ``source`` and ``status``.  Only explicit
    ``valid/active`` source status can be treated as confirmed; model output
    remains ``candidate`` or ``pending_validation``.
    """
    obj = require_object(envelope, "/candidate")
    payload = require_object(obj.get("payload"), "/candidate/payload") if "payload" in obj else obj
    source = obj.get("source", payload.get("source"))
    status = obj.get("status", payload.get("status", "pending_validation"))
    if not isinstance(source, str) or not source:
        raise StableError("CANDIDATE_SOURCE_REQUIRED", "candidate envelope requires source", "/candidate/source")
    if status not in {"candidate", "pending_validation", "valid", "active", "quarantined", "rejected"}:
        raise StableError("CANDIDATE_STATUS_INVALID", "unknown candidate status", "/candidate/status")
    if expected_output_kind and obj.get("kind") not in {None, expected_output_kind}:
        raise StableError("CANDIDATE_KIND_MISMATCH", "candidate kind does not match prompt output_kind", "/candidate/kind")
    return {"valid": True, "source": source, "status": status, "effective": status in {"valid", "active"}, "record": obj}
