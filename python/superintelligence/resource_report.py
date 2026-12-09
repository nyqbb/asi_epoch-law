"""Deterministic resource accounting from observed core results.

The report deliberately separates three different quantities:

* algorithm counters returned by segmentation/search;
* storage/query counters returned by the record store;
* optional host-process usage supplied by the caller or ``resource``.

Canonical JSON byte size of a task view is only a serialization-size estimate.
It is not resident memory, and neither a token array nor a pending-character
buffer is treated as the memory usage of the whole process.  No timestamp,
random value, environment lookup or automatic host measurement is included by
default, so equal inputs produce byte-identical reports.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from .contracts import SCHEMA_VERSION, StableError, canonical_json, content_hash
from .util import clone, require_object

REPORT_VERSION = 1
REPORT_KIND = "resource.report"

_METRIC_PATHS: dict[str, tuple[str, ...]] = {
    "comparison_count": ("comparison_count", "candidate_comparisons"),
    "cache_entries": ("cache_entries",),
    "record_reads": ("record_reads",),
    "scanned_lines": ("scanned_lines",),
    "logical_io": ("logical_io", "io_count", "read_operations", "logical_reads"),
}


def _integer(value: Any, path: str, *, minimum: int = 0) -> int | None:
    """Return a nonnegative integer, rejecting booleans and fractional values."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise StableError(
            "INPUT_INVALID",
            "resource metric must be a nonnegative integer",
            path,
            details={"actual_type": type(value).__name__},
        )
    return value


def _unwrap(value: Any) -> Any:
    """Unwrap a CLI/task envelope without discarding ordinary result objects."""
    current = value
    for _ in range(3):
        if not isinstance(current, dict):
            break
        if isinstance(current.get("payload"), dict) and (
            current.get("kind") is not None or current.get("schema_version") is not None
        ):
            current = current["payload"]
            continue
        if set(current) == {"task"} and isinstance(current["task"], dict):
            current = current["task"]
            continue
        break
    return current


def _first_mapping(source: dict[str, Any], keys: Iterable[str]) -> dict[str, Any]:
    """Return the first nested object among ``keys``."""
    for key in keys:
        value = source.get(key)
        if isinstance(value, dict):
            return value
    return {}


def _first_value(sources: Iterable[dict[str, Any]], names: Iterable[str]) -> Any:
    """Read the first present metric from ordered source mappings."""
    for source in sources:
        for name in names:
            if name in source and source[name] is not None:
                return source[name]
    return None


def _sum_values(values: list[int | None], path: str) -> int | None:
    """Sum complete observations; never hide an unknown term as zero."""
    if not values or any(value is None for value in values):
        return None
    return sum(value for value in values if value is not None)


def _normalize_queries(storage_results: Any) -> list[dict[str, Any]]:
    """Normalize one query result, a query list or a ``queries`` wrapper."""
    if storage_results is None:
        return []
    if isinstance(storage_results, dict):
        storage_results = _unwrap(storage_results)
        if isinstance(storage_results.get("queries"), list):
            raw_queries = storage_results["queries"]
        else:
            raw_queries = [storage_results]
    elif isinstance(storage_results, (list, tuple)):
        raw_queries = list(storage_results)
    else:
        raise StableError("INPUT_INVALID", "storage results must be an object or array", "/storage_results")
    queries: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_queries):
        if not isinstance(raw, dict):
            raise StableError("INPUT_INVALID", "each storage result must be an object", f"/storage_results/{index}")
        query = _unwrap(raw)
        if not isinstance(query, dict):
            raise StableError("INPUT_INVALID", "storage result payload must be an object", f"/storage_results/{index}")
        queries.append(query)
    return queries


def _task_counts(task: dict[str, Any]) -> dict[str, Any]:
    """Read durable task counters from either a full view or counts object."""
    counts = task.get("counts")
    if not isinstance(counts, dict) and any(
        key in task for key in ("total_steps", "recomputed_steps", "correction_attempts")
    ):
        counts = task
    if not isinstance(counts, dict):
        counts = {}
    extensions = task.get("extensions") if isinstance(task.get("extensions"), dict) else {}
    return {
        "total_steps": _integer(counts.get("total_steps"), "/task/counts/total_steps"),
        "recomputed_steps": _integer(counts.get("recomputed_steps"), "/task/counts/recomputed_steps"),
        "correction_attempts": _integer(counts.get("correction_attempts"), "/task/counts/correction_attempts"),
        "effects": _integer(counts.get("effects"), "/task/counts/effects"),
        "extension_operation_events": len(extensions.get("operation_events", [])) if isinstance(extensions.get("operation_events"), list) else None,
    }


def collect_peak_rss() -> dict[str, Any]:
    """Read the current process high-water RSS through the stdlib resource module.

    Linux and most Unix systems report ``ru_maxrss`` in kibibytes; macOS reports
    bytes.  The value is process-wide and includes the interpreter and host, so
    it must not be compared directly with a canonical task-state size.
    """
    try:
        import resource as resource_module
    except ImportError:  # pragma: no cover - non-Unix fallback
        return {
            "peak_rss_bytes": None,
            "available": False,
            "source": "python:resource",
            "reason": "resource module is unavailable on this host",
        }
    raw = resource_module.getrusage(resource_module.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        factor = 1
        raw_unit = "bytes"
    else:
        factor = 1024
        raw_unit = "kibibytes"
    return {
        "peak_rss_bytes": int(raw) * factor,
        "ru_maxrss": int(raw),
        "ru_maxrss_unit": raw_unit,
        "available": True,
        "source": "python:resource.getrusage(RUSAGE_SELF).ru_maxrss",
        "scope": "current_host_process_high_water_rss",
    }


def _usage_bytes(usage: dict[str, Any]) -> tuple[int | None, str | None]:
    """Read explicitly supplied peak RSS without guessing from array sizes."""
    for key in ("peak_rss_bytes", "max_rss_bytes", "rss_peak_bytes"):
        if usage.get(key) is not None:
            return _integer(usage[key], f"/usage/{key}"), f"caller_supplied:{key}"
    for key in ("peak_rss_kib", "max_rss_kib", "ru_maxrss"):
        if usage.get(key) is not None:
            kib = _integer(usage[key], f"/usage/{key}")
            return kib * 1024 if kib is not None else None, f"caller_supplied:{key}(KiB)"
    for key in ("peak_rss_mib", "max_rss_mib"):
        if usage.get(key) is not None:
            mib = _integer(usage[key], f"/usage/{key}")
            return mib * 1024 * 1024 if mib is not None else None, f"caller_supplied:{key}(MiB)"
    return None, None


def _status_size(task: dict[str, Any], usage: dict[str, Any]) -> dict[str, Any]:
    """Estimate serialized task-state size, never host memory from containers."""
    explicit: Any = None
    explicit_source = ""
    for key in ("status_size_bytes", "estimated_status_bytes", "state_size_bytes"):
        if usage.get(key) is not None:
            explicit = usage[key]
            explicit_source = f"caller_supplied:/usage/{key}"
            break
    if explicit is None and isinstance(usage.get("status_size"), dict):
        explicit = usage["status_size"].get("bytes", usage["status_size"].get("estimated_bytes"))
        explicit_source = "caller_supplied:/usage/status_size"
    if explicit is not None:
        size = _integer(explicit, "/usage/status_size_bytes")
        return {
            "bytes": size,
            "estimated_bytes": size,
            "measurement": "caller_supplied_status_size",
            "scope": "reported_status_only",
            "source": explicit_source,
            "is_process_memory": False,
        }
    is_status_snapshot = any(key in task for key in ("state", "task_id", "history", "completed_steps"))
    if task and is_status_snapshot:
        size = len(canonical_json(task).encode("utf-8"))
        return {
            "bytes": size,
            "estimated_bytes": size,
            "measurement": "canonical_json_utf8_byte_length",
            "scope": "supplied_task_view_only",
            "source": "content_hash_input:task",
            "is_process_memory": False,
            "full_persisted_snapshot_included": False,
        }
    return {
        "bytes": None,
        "estimated_bytes": None,
        "measurement": "not_measured",
        "scope": "task_status",
        "source": None,
        "is_process_memory": False,
    }


def _reproduction_parameters(
    request: Any,
    reproduction: Any,
    segment: dict[str, Any],
    task: dict[str, Any],
) -> dict[str, Any]:
    """Build deterministic replay parameters from explicit or returned metadata."""
    if reproduction is not None:
        parameters = require_object(reproduction, "/reproduction")
        if request is not None and request is not reproduction:
            return {"request": clone(request), **clone(parameters)}
        return clone(parameters)
    if request is not None:
        return clone(request) if isinstance(request, dict) else {"request": clone(request)}
    parameters: dict[str, Any] = {}
    if segment:
        for key in ("text_length", "utf8_length", "profile", "data_versions"):
            if key in segment:
                parameters[key] = clone(segment[key])
        stream = segment.get("stream") if isinstance(segment.get("stream"), dict) else {}
        if stream:
            parameters["stream"] = {
                key: clone(stream[key])
                for key in ("chunk_count", "nonempty_chunk_count", "empty_chunk_count", "lookahead_chars")
                if key in stream
            }
    if task:
        parameters["task"] = {
            key: clone(task[key])
            for key in ("task_id", "capability", "step_id", "state")
            if key in task
        }
        budget = task.get("budget")
        if isinstance(budget, dict):
            parameters["task"]["budget"] = clone(budget)
    return parameters


def build_resource_report(
    segment_result: dict[str, Any] | None = None,
    storage_results: Any = None,
    task_result: dict[str, Any] | None = None,
    usage: dict[str, Any] | None = None,
    *,
    request: Any = None,
    reproduction: dict[str, Any] | None = None,
    cache_entries: int | None = None,
    collect_process_usage: bool = False,
    include_rss: bool = False,
    storage_result: Any = None,
    config: dict[str, Any] | None = None,
    segment: dict[str, Any] | None = None,
    storage: Any = None,
    task: dict[str, Any] | None = None,
    resource_usage: dict[str, Any] | None = None,
    reproduce: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate observed segmentation, storage and task statistics.

    Args:
        segment_result: Whole-text or streaming ``segment`` result.
        storage_results: One storage query result or an array of them.
        task_result: Task view/snapshot containing ``counts`` and status.
        usage: Optional host/resource usage.  Recognized RSS fields are
            ``peak_rss_bytes``, ``peak_rss_kib``/``ru_maxrss`` and
            ``peak_rss_mib``; explicit ``logical_io`` and status-size fields
            are also retained as observed caller measurements.
        request: Optional original request used to derive a replay hash.
        reproduction: Explicit reproducible parameters (chunking, versions...).
        cache_entries: Actual current cache occupancy, if independently known.
        collect_process_usage: Explicitly read process-wide peak RSS via
            ``resource``.  Disabled by default to keep reports deterministic.
        config: Optional configuration; only the cache *limit* is reported and
            it is never presented as current cache occupancy.
        segment/storage/task/resource_usage/reproduce: Keyword aliases.

    Returns:
        A JSON-serializable report.  Unobserved values are ``None`` rather than
        fabricated zeros.  ``logical_io`` counts high-level query/read calls;
        ``logical_read_units`` additionally counts payload/JSONL record reads.
        Neither is a syscall or physical disk-I/O measurement.
    """
    if segment_result is None and segment is not None:
        segment_result = segment
    elif segment is not None and segment is not segment_result:
        raise StableError("CONFIG_ALIAS_CONFLICT", "specify only segment_result or segment", "/segment")
    if storage_results is None and storage_result is not None:
        storage_results = storage_result
    elif storage_result is not None and storage_result is not storage_results:
        raise StableError("CONFIG_ALIAS_CONFLICT", "specify only one storage result source", "/storage_result")
    if storage_results is None and storage is not None:
        storage_results = storage
    elif storage is not None and storage is not storage_results:
        raise StableError("CONFIG_ALIAS_CONFLICT", "specify only storage_results or storage", "/storage")
    if task_result is None and task is not None:
        task_result = task
    elif task is not None and task is not task_result:
        raise StableError("CONFIG_ALIAS_CONFLICT", "specify only task_result or task", "/task")
    if usage is None and resource_usage is not None:
        usage = resource_usage
    elif resource_usage is not None and resource_usage is not usage:
        raise StableError("CONFIG_ALIAS_CONFLICT", "specify only usage or resource_usage", "/usage")
    if reproduction is None and reproduce is not None:
        reproduction = reproduce
    elif reproduce is not None and reproduce is not reproduction:
        raise StableError("CONFIG_ALIAS_CONFLICT", "specify only reproduction or reproduce", "/reproduction")
    if usage is not None:
        usage = require_object(usage, "/usage")
    else:
        usage = {}
    if config is not None:
        config = require_object(config, "/config")
    if not isinstance(collect_process_usage, bool) or not isinstance(include_rss, bool):
        raise StableError("INPUT_INVALID", "RSS collection switches must be boolean", "/usage")
    collect_process_usage = collect_process_usage or include_rss

    # Also accept one observation mapping as the first positional argument.
    if (
        isinstance(segment_result, dict)
        and "tokens" not in segment_result
        and "statistics" not in segment_result
        and "stream" not in segment_result
        and any(key in segment_result for key in ("segment", "storage", "task", "usage"))
    ):
        observations = segment_result
        segment_result = observations.get("segment")
        if storage_results is None:
            storage_results = observations.get("storage", observations.get("storage_results"))
        if task_result is None:
            task_result = observations.get("task", observations.get("task_result"))
        if not usage and isinstance(observations.get("usage"), dict):
            usage = observations["usage"]
        if reproduction is None and isinstance(observations.get("reproduction"), dict):
            reproduction = observations["reproduction"]
        if request is None and "request" in observations:
            request = observations["request"]

    segment_obj = _unwrap(segment_result) if segment_result is not None else {}
    task_obj = _unwrap(task_result) if task_result is not None else {}
    if not isinstance(segment_obj, dict):
        raise StableError("INPUT_INVALID", "segment result must be an object", "/segment_result")
    if not isinstance(task_obj, dict):
        raise StableError("INPUT_INVALID", "task result must be an object", "/task_result")
    segment_derived_from_task = False
    if not segment_obj and isinstance(task_obj.get("result"), dict):
        candidate = _unwrap(task_obj["result"])
        if isinstance(candidate, dict) and ("tokens" in candidate or "statistics" in candidate):
            segment_obj = candidate
            segment_derived_from_task = True

    queries = _normalize_queries(storage_results)
    if "statistics" not in segment_obj and any(
        key in segment_obj for key in ("candidate_count", "step_count", "token_count")
    ):
        segment_stats = segment_obj
    else:
        segment_stats = _first_mapping(segment_obj, ("statistics",))
    segment_stream = _first_mapping(segment_obj, ("stream",))
    task_counts = _task_counts(task_obj) if task_obj else {
        key: None for key in ("total_steps", "recomputed_steps", "correction_attempts", "effects", "extension_operation_events")
    }

    query_scanned: list[int | None] = []
    query_record_reads: list[int | None] = []
    query_jsonl: list[int | None] = []
    query_logical_io: list[int | None] = []
    query_index: list[bool | None] = []
    query_summaries: list[dict[str, Any]] = []
    for index, query in enumerate(queries):
        path = f"/storage_results/{index}"
        scanned = _integer(query.get("scanned_lines"), f"{path}/scanned_lines")
        reads = _integer(query.get("record_reads"), f"{path}/record_reads")
        jsonl = _integer(query.get("jsonl_lines_scanned"), f"{path}/jsonl_lines_scanned")
        explicit_io = _first_value([query], _METRIC_PATHS["logical_io"])
        io_value = _integer(explicit_io, f"{path}/logical_io") if explicit_io is not None else 1
        index_value = query.get("index_used")
        if index_value is not None and not isinstance(index_value, bool):
            raise StableError("INPUT_INVALID", "index_used must be boolean or null", f"{path}/index_used")
        query_scanned.append(scanned)
        query_record_reads.append(reads)
        query_jsonl.append(jsonl)
        query_logical_io.append(io_value)
        query_index.append(index_value)
        query_summaries.append({
            "query_index": index,
            "category": query.get("category"),
            "view": query.get("view"),
            "count": _integer(query.get("count"), f"{path}/count"),
            "scanned_lines": scanned,
            "jsonl_lines_scanned": jsonl,
            "record_reads": reads,
            "index_used": index_value,
            "logical_io": io_value,
        })

    segment_query_count = _integer(
        _first_value([segment_stats, segment_stream], ("query_count", "lookup_query_count")),
        "/segment/statistics/query_count",
    )
    segment_logical_io = _integer(
        _first_value([segment_stats, segment_stream], _METRIC_PATHS["logical_io"]),
        "/segment/statistics/logical_io",
    )
    segment_record_reads = _integer(
        _first_value([segment_stats, segment_stream], ("record_reads",)),
        "/segment/statistics/record_reads",
    )
    segment_scanned_lines = _integer(
        _first_value([segment_stats, segment_stream], ("scanned_lines",)),
        "/segment/statistics/scanned_lines",
    )
    segment_cache_entries = _integer(
        _first_value([segment_stats, segment_stream], ("cache_entries",)),
        "/segment/statistics/cache_entries",
    )
    usage_cache_entries = _integer(usage.get("cache_entries"), "/usage/cache_entries") if "cache_entries" in usage else None
    if cache_entries is not None:
        cache_entries = _integer(cache_entries, "/cache_entries")
    elif usage_cache_entries is not None:
        cache_entries = usage_cache_entries
    else:
        cache_entries = segment_cache_entries

    storage_io = _sum_values(query_logical_io, "/storage_results/logical_io") if queries else None
    if segment_logical_io is not None:
        segment_io: int | None = segment_logical_io
    elif segment_query_count is not None:
        segment_io = segment_query_count
    else:
        segment_io = None
    if storage_io is not None and segment_io is not None:
        logical_io: int | None = storage_io + segment_io
    elif storage_io is not None:
        logical_io = storage_io
    elif segment_io is not None:
        logical_io = segment_io
    else:
        logical_io = None
    if usage.get("logical_io") is not None:
        logical_io = _integer(usage["logical_io"], "/usage/logical_io")

    scanned_parts = [_sum_values(query_scanned, "/storage_results/scanned_lines") if queries else None, segment_scanned_lines]
    record_parts = [_sum_values(query_record_reads, "/storage_results/record_reads") if queries else None, segment_record_reads]
    scanned_lines = sum(part for part in scanned_parts if part is not None) if any(part is not None for part in scanned_parts) else None
    record_reads = sum(part for part in record_parts if part is not None) if any(part is not None for part in record_parts) else None
    jsonl_lines_scanned = _sum_values(query_jsonl, "/storage_results/jsonl_lines_scanned") if queries else None

    index_flags = [value for value in query_index if value is not None]
    segment_index = _first_value([segment_stats, segment_stream], ("index_used",))
    if isinstance(segment_index, bool):
        index_flags.append(segment_index)
    index_used = any(index_flags) if index_flags else None
    all_index_used = all(index_flags) if index_flags else None

    candidate_count = _integer(segment_stats.get("candidate_count"), "/segment/statistics/candidate_count")
    step_count = _integer(segment_stats.get("step_count"), "/segment/statistics/step_count")
    backtrack_count = _integer(segment_stats.get("backtrack_count"), "/segment/statistics/backtrack_count")
    comparison_count = _integer(
        _first_value([segment_stats, segment_stream], _METRIC_PATHS["comparison_count"]),
        "/segment/statistics/comparison_count",
    )
    if comparison_count is None and usage.get("comparison_count") is not None:
        comparison_count = _integer(usage["comparison_count"], "/usage/comparison_count")

    logical_read_units: int | None
    if record_reads is not None and jsonl_lines_scanned is not None:
        logical_read_units = record_reads + jsonl_lines_scanned
    elif usage.get("logical_read_units") is not None:
        logical_read_units = _integer(usage["logical_read_units"], "/usage/logical_read_units")
    else:
        logical_read_units = None

    peak_rss_bytes, rss_source = _usage_bytes(usage)
    host_usage: dict[str, Any]
    if collect_process_usage:
        host_usage = collect_peak_rss()
        if peak_rss_bytes is None:
            peak_rss_bytes = host_usage.get("peak_rss_bytes")
        else:
            host_usage["caller_value_overrides_automatic"] = True
    elif peak_rss_bytes is not None:
        host_usage = {
            "available": True,
            "peak_rss_bytes": peak_rss_bytes,
            "source": rss_source,
            "scope": "host_process_or_explicit_usage_as_supplied",
        }
    else:
        host_usage = {
            "available": False,
            "peak_rss_bytes": None,
            "source": None,
            "reason": "not_requested; pass usage.peak_rss_bytes or collect_process_usage=true",
            "scope": "host_process_peak_rss",
        }
    host_usage["is_algorithm_count"] = False
    host_usage["local_container_size_is_process_rss"] = False

    status_size = _status_size(task_obj, usage)
    cache_limit = None
    if config is not None and config.get("page_cache_entries") is not None:
        cache_limit = _integer(config["page_cache_entries"], "/config/page_cache_entries")
    elif usage.get("cache_entry_limit") is not None:
        cache_limit = _integer(usage["cache_entry_limit"], "/usage/cache_entry_limit")

    if request is None and reproduction is not None and set(reproduction) >= {"capability", "input"}:
        request = reproduction
    reproduction_parameters = _reproduction_parameters(request, reproduction, segment_obj, task_obj)
    source_hashes: dict[str, str | None] = {
        "segment": content_hash(segment_obj) if segment_obj else None,
        "storage": content_hash(queries) if queries else None,
        "task": content_hash(task_obj) if task_obj else None,
    }
    limitations = [
        {
            "code": "LOGICAL_IO_IS_NOT_SYSCALL_IO",
            "message": "logical_io 是显式查询/读取调用次数或调用方提供值，不是操作系统 I/O、磁盘字节或物理页读取次数。",
        },
        {
            "code": "SCANNED_LINES_DEPEND_ON_INDEX_PATH",
            "message": "index_used=true 时 scanned_lines 是索引元数据扫描量；jsonl_lines_scanned 才是 JSONL 源行扫描量，二者不能混作磁盘 I/O。",
        },
        {
            "code": "STATUS_SIZE_IS_SERIALIZED_VIEW",
            "message": "status_size.bytes 是所给任务视图的规范 JSON UTF-8 长度或调用方估算，不是完整数据库、进程堆或常驻内存。",
        },
        {
            "code": "RSS_IS_PROCESS_WIDE_AND_OPTIONAL",
            "message": "peak_rss_bytes 仅在显式提供或采集时存在，表示宿主进程高水位 RSS；不能由 tokens、候选数组、pending 文本或缓存条目数推导。",
        },
        {
            "code": "AGGREGATES_COVER_SUPPLIED_RESULTS_ONLY",
            "message": "汇总只覆盖本次显式传入且含真实统计的结果；未知指标为 null。若同一查询同时出现在多个来源，调用方应先去重以避免重复计数。",
        },
        {
            "code": "CACHE_LIMIT_IS_NOT_CACHE_OCCUPANCY",
            "message": "cache_entry_limit 是配置容量上限；cache_entries 只接受实际观测值，不能用容量、词典大小或查询键集合代替。",
        },
        {
            "code": "COMPARISONS_ARE_NOT_INFERRED_FROM_CANDIDATES",
            "message": "当前分词结果未返回真实比较次数，因此 comparison_count 默认为 null；candidate_count 是候选生成/选择计数，不能冒充比较次数。",
        },
    ]

    metrics = {
        "logical_io": logical_io,
        "logical_read_units": logical_read_units,
        "scanned_lines": scanned_lines,
        "jsonl_lines_scanned": jsonl_lines_scanned,
        "record_reads": record_reads,
        "index_used": index_used,
        "all_index_used": all_index_used,
        "candidate_count": candidate_count,
        "comparison_count": comparison_count,
        "step_count": step_count,
        "backtrack_count": backtrack_count,
        "task_total_steps": task_counts["total_steps"],
        "task_recomputed_steps": task_counts["recomputed_steps"],
        "cache_entries": cache_entries,
        "cache_entry_limit": cache_limit,
        "status_size_bytes": status_size["bytes"],
        "peak_rss_bytes": peak_rss_bytes,
    }
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "report_version": REPORT_VERSION,
        "deterministic_without_optional_host_usage": True,
        **metrics,
        "algorithm_counts": {
            "candidate_count": candidate_count,
            "comparison_count": comparison_count,
            "step_count": step_count,
            "backtrack_count": backtrack_count,
            "segment_query_count": segment_query_count,
            "task_counts": task_counts,
        },
        "storage_counts": {
            "query_count": len(queries),
            "scanned_lines": scanned_lines,
            "jsonl_lines_scanned": jsonl_lines_scanned,
            "record_reads": record_reads,
            "index_used": index_used,
            "all_index_used": all_index_used,
            "queries": query_summaries,
        },
        "cache": {
            "entries": cache_entries,
            "entry_limit": cache_limit,
            "occupancy_measured": cache_entries is not None,
        },
        "status_size": status_size,
        "host_memory": host_usage,
        "sources": {
            "segment_present": bool(segment_obj),
            "segment_derived_from_task_result": segment_derived_from_task,
            "storage_query_count": len(queries),
            "task_present": bool(task_obj),
            "source_sha256": source_hashes,
        },
        "reproduction": {
            "parameters": reproduction_parameters,
            "request_sha256": content_hash(request) if request is not None else None,
            "source_sha256": source_hashes,
            "canonicalization": "UTF-8 JSON, sorted object keys, no insignificant whitespace, allow_nan=false",
            "replay_note": "使用相同请求、知识/规则快照、逻辑时钟和任务状态重放；宿主 RSS 与硬件相关，不保证跨机器一致。",
        },
        "limitations": limitations,
    }
    # Validate the complete value and freeze its deterministic JSON contract.
    canonical_json(report)
    return report


def compare_core_vectors(
    vectors: list[dict[str, Any]],
    observations: dict[str, dict[str, Any]],
    *,
    float_tolerance: float = 0.0,
) -> dict[str, Any]:
    """Compare normalized Python/Zig core observations at declared pointers.

    ``observations`` maps vector ID to ``{"python": ..., "zig": ...}`` after
    each implementation's normalizer has selected the common fields.  Only
    declared ``compare_paths`` are compared.  Floats are compared with the
    supplied absolute tolerance; integer/string/bool/null differences remain
    exact.  Differences include the first JSON Pointer and values.
    """
    import math

    if isinstance(float_tolerance, bool) or not isinstance(float_tolerance, (int, float)) or not math.isfinite(float_tolerance) or float_tolerance < 0:
        raise StableError("INPUT_INVALID", "float_tolerance must be a finite nonnegative number", "/float_tolerance")

    def pointer(value: Any, path: str) -> Any:
        current = value
        if path in {"", "/"}:
            return current
        for raw in path[1:].split("/"):
            token = raw.replace("~1", "/").replace("~0", "~")
            if isinstance(current, dict):
                if token not in current:
                    return _MISSING
                current = current[token]
            elif isinstance(current, list):
                if not token.isdigit() or int(token) >= len(current):
                    return _MISSING
                current = current[int(token)]
            else:
                return _MISSING
        return current

    def equal(left: Any, right: Any, path: str, tolerance: float) -> list[dict[str, Any]]:
        if left is _MISSING or right is _MISSING:
            return [{"path": path, "kind": "missing", "python": None if left is _MISSING else left,
                     "zig": None if right is _MISSING else right}]
        if isinstance(left, bool) or isinstance(right, bool):
            if type(left) is not type(right) or left != right:
                return [{"path": path, "kind": "value", "python": left, "zig": right}]
            return []
        if isinstance(left, (int, float)) and isinstance(right, (int, float)) and not isinstance(left, bool) and not isinstance(right, bool):
            if isinstance(left, float) or isinstance(right, float):
                if not math.isfinite(float(left)) or not math.isfinite(float(right)) or abs(float(left) - float(right)) > tolerance:
                    return [{"path": path, "kind": "numeric_tolerance", "python": left, "zig": right, "tolerance": tolerance}]
                return []
        if type(left) is not type(right) and not (isinstance(left, (int, float)) and isinstance(right, (int, float))):
            return [{"path": path, "kind": "type", "python": left, "zig": right}]
        if isinstance(left, dict) and isinstance(right, dict):
            differences = []
            for key in sorted(set(left) | set(right)):
                child = f"{path}/{str(key).replace('~', '~0').replace('/', '~1')}"
                if key not in left or key not in right:
                    differences.append({"path": child, "kind": "missing", "python": left.get(key), "zig": right.get(key)})
                else:
                    differences.extend(equal(left[key], right[key], child, tolerance))
                if len(differences) >= 20:
                    break
            return differences
        if isinstance(left, list) and isinstance(right, list):
            differences = []
            if len(left) != len(right):
                differences.append({"path": path, "kind": "length", "python_length": len(left), "zig_length": len(right)})
            for index, (a, b) in enumerate(zip(left, right)):
                differences.extend(equal(a, b, f"{path}/{index}", tolerance))
                if len(differences) >= 20:
                    break
            return differences
        if left != right:
            return [{"path": path, "kind": "value", "python": left, "zig": right}]
        return []

    results = []
    for vector in vectors:
        vector_id = str(vector.get("id"))
        observed = observations.get(vector_id, {})
        python = observed.get("python", {})
        zig = observed.get("zig", {})
        differences = []
        tolerance = 0.0 if vector.get("tolerance", "exact") == "exact" else float_tolerance
        for compare_path in vector.get("compare_paths", []):
            differences.extend(equal(pointer(python, compare_path), pointer(zig, compare_path), compare_path, tolerance))
            if differences:
                break
        results.append({
            "id": vector_id,
            "compared_paths": list(vector.get("compare_paths", [])),
            "matched": not differences,
            "difference_count": len(differences),
            "first_difference": differences[0] if differences else None,
            "tolerance": "exact" if vector.get("tolerance", "exact") == "exact" else vector.get("tolerance"),
        })
    matched = sum(item["matched"] for item in results)
    return {
        "kind": "resource.core_vector_comparison",
        "vector_count": len(results),
        "matched_count": matched,
        "mismatch_count": len(results) - matched,
        "float_tolerance": float_tolerance,
        "float_policy": "exact vectors use tolerance 0; tolerance-declared vectors use the supplied absolute threshold; integers remain exact",
        "results": results,
        "differences": [item for item in results if not item["matched"]],
        "scope": "declared_common_pointers_only_not_full_json_equality",
    }


_MISSING = object()


def build_report(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Compatibility shorthand for :func:`build_resource_report`."""
    return build_resource_report(*args, **kwargs)


def generate_resource_report(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Alias used by callers that treat report generation as a command."""
    return build_resource_report(*args, **kwargs)


def resource_report(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Short functional name for callers importing the module directly."""
    return build_resource_report(*args, **kwargs)


def generate_report(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """Compatibility shorthand for observation-to-JSON report generation."""
    return build_resource_report(*args, **kwargs)


def render_resource_report(report: dict[str, Any], *, indent: int | None = None) -> str:
    """Serialize a report as deterministic JSON (compact by default)."""
    if indent is None:
        return canonical_json(report)
    return json.dumps(report, ensure_ascii=False, sort_keys=True, indent=indent, allow_nan=False)


def main(argv: list[str] | None = None) -> int:
    """CLI entry: read observation JSON from ``--file`` or stdin."""
    parser = argparse.ArgumentParser(description="Build a deterministic resource report from core result JSON")
    parser.add_argument("--file", help="JSON object containing segment/storage/task/usage arguments")
    parser.add_argument("--collect-process-usage", action="store_true", help="include process-wide peak RSS via Python resource")
    parser.add_argument("--indent", type=int, default=None, help="optional pretty-print indentation")
    args = parser.parse_args(argv)
    if args.file:
        raw = Path(args.file).read_text(encoding="utf-8")
    else:
        raw = sys.stdin.read()
    try:
        observations = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StableError("JSON_INVALID", "resource report input is not valid JSON", "/") from exc
    observations = require_object(observations, "/")
    options = dict(observations)
    if args.collect_process_usage:
        options["collect_process_usage"] = True
    report = build_resource_report(**options)
    sys.stdout.write(render_resource_report(report, indent=args.indent) + "\n")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
