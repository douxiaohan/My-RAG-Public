"""H5 Ingestion 追踪页（摄取进度 / 各阶段耗时）测试。"""

from __future__ import annotations

import builtins

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.dashboard.ingestion_view import ingestion_files, list_ingestion_runs

STAGES = ["load", "split", "enrich", "encode", "upsert"]


def _ts(n: int) -> str:
    return f"2026-09-07T00:00:{n:02d}"


def _span(name, *, trace_id, type_="ingestion", parent_id="", start_ts, elapsed_ms=10.0,
          status="ok", outputs=None, metadata=None):
    return {
        "trace_id": trace_id,
        "span_id": f"{trace_id}-{name}-{start_ts}",
        "parent_id": parent_id,
        "name": name,
        "type": type_,
        "start_ts": start_ts,
        "elapsed_ms": elapsed_ms,
        "inputs": {},
        "outputs": outputs or {},
        "metadata": metadata or {},
        "events": [],
        "status": status,
    }


def _run(trace_id, *, files=2, base=0, failed_file=None):
    """构造一次摄取运行的完整 span 集（start_ts 按执行顺序递增）。"""
    spans = []
    ts = base
    root = _span("ingestion", trace_id=trace_id, start_ts=_ts(ts),
                 elapsed_ms=500.0, metadata={"files": files})
    ts += 1
    spans.append(root)
    for i in range(files):
        name = f"f{i}.md"
        status = "error" if failed_file == i else "ok"
        ingest = _span("ingest", trace_id=trace_id, parent_id=root["span_id"],
                       start_ts=_ts(ts), elapsed_ms=100.0, status=status,
                       metadata={"file": name})
        ts += 1
        spans.append(ingest)
        for stage in STAGES:
            spans.append(_span(stage, trace_id=trace_id, parent_id=ingest["span_id"],
                               start_ts=_ts(ts), elapsed_ms=10.0))
            ts += 1
    return spans


def test_list_ingestion_runs_extracts_files_count():
    spans = _run("t1", files=2)
    runs = list_ingestion_runs(spans)
    assert len(runs) == 1
    assert runs[0].trace_id == "t1"
    assert runs[0].files == 2
    assert runs[0].elapsed_ms == 500.0


def test_list_ingestion_runs_sorted_newest_first():
    spans = _run("older", base=0) + _run("newer", base=100)
    runs = list_ingestion_runs(spans)
    assert [r.trace_id for r in runs] == ["newer", "older"]


def test_list_ingestion_runs_ignores_query_spans():
    spans = _run("t1") + [
        _span("query", trace_id="q1", type_="query", start_ts=_ts(0))
    ]
    assert [r.trace_id for r in list_ingestion_runs(spans)] == ["t1"]


def test_ingestion_files_orders_stages():
    spans = _run("t1", files=1)
    files = ingestion_files(spans, "t1")
    assert len(files) == 1
    assert files[0].file == "f0.md"
    assert [s.name for s in files[0].stages] == STAGES


def test_ingestion_files_marks_failed():
    spans = _run("t1", files=2, failed_file=1)
    files = ingestion_files(spans, "t1")
    assert files[0].status == "ok"
    assert files[1].status == "error"


def test_ingestion_files_empty_for_unknown_trace():
    assert ingestion_files(_run("t1"), "nope") == []


def test_page_main_raises_config_error_when_streamlit_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "streamlit" or name.startswith("streamlit."):
            raise ImportError("no streamlit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from legal_rag.dashboard import nav

    module = nav.load_page_module("ingestion_trace")
    with pytest.raises(ConfigError):
        module.main()
