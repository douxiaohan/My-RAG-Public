"""H2 系统总览页 KPI 计算 测试。"""

from __future__ import annotations

import builtins
from pathlib import Path

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.dashboard.metrics import (
    compute_kpis,
    format_latency_ms,
    format_rate,
    load_spans,
)


def _span(name, *, trace_id, type_="query", elapsed_ms=10.0, status="ok",
          outputs=None, events=None):
    return {
        "trace_id": trace_id,
        "span_id": f"{trace_id}-{name}",
        "parent_id": "",
        "name": name,
        "type": type_,
        "elapsed_ms": elapsed_ms,
        "outputs": outputs or {},
        "events": events or [],
        "status": status,
    }


def _query_trace(trace_id, *, elapsed_ms=100.0, status="ok", fused=1,
                 blocked=0, dense=1, sparse=0):
    """构造一条完整 query trace 的最小 span 集。"""
    spans = [
        _span("query", trace_id=trace_id, elapsed_ms=elapsed_ms, status=status),
        _span("recall", trace_id=trace_id, outputs={"dense_count": dense, "sparse_count": sparse}),
        _span("rrf", trace_id=trace_id, outputs={"fused_count": fused}),
        _span("filter+rerank", trace_id=trace_id,
              events=[{"key": "blocked", "value": blocked, "ts": ""}]),
        _span("generate", trace_id=trace_id, outputs={"citations": 2}),
    ]
    return spans


def test_empty_spans_returns_zero_snapshot():
    snap = compute_kpis([])
    assert snap.query_count == 0
    assert snap.avg_latency_ms is None
    assert snap.recall_hit_rate is None
    assert snap.block_rate is None
    assert snap.failure_rate is None


def test_query_count_and_avg_latency():
    spans = (
        _query_trace("t1", elapsed_ms=100.0)
        + _query_trace("t2", elapsed_ms=300.0)
    )
    snap = compute_kpis(spans)
    assert snap.query_count == 2
    assert snap.avg_latency_ms == 200.0


def test_recall_hit_rate():
    spans = (
        _query_trace("t1", fused=3)
        + _query_trace("t2", fused=0, dense=0, sparse=0)
    )
    snap = compute_kpis(spans)
    assert snap.recall_hit_rate == 0.5


def test_block_rate():
    spans = (
        _query_trace("t1", blocked=2)
        + _query_trace("t2", blocked=0)
    )
    snap = compute_kpis(spans)
    assert snap.block_rate == 0.5


def test_failure_rate():
    spans = (
        _query_trace("t1", status="ok")
        + _query_trace("t2", status="error")
    )
    snap = compute_kpis(spans)
    assert snap.failure_rate == 0.5


def test_hallucination_from_eval_metrics():
    spans = _query_trace("t1")
    snap = compute_kpis(spans, eval_metrics={"hallucination_rate": 0.1})
    assert snap.hallucination_rate == 0.1


def test_hallucination_none_without_eval():
    snap = compute_kpis(_query_trace("t1"))
    assert snap.hallucination_rate is None


def test_ignores_ingestion_spans():
    spans = _query_trace("t1") + [
        _span("ingestion", trace_id="i1", type_="ingestion", elapsed_ms=999.0)
    ]
    snap = compute_kpis(spans)
    assert snap.query_count == 1


def test_format_rate():
    assert format_rate(0.123) == "12.3%"
    assert format_rate(None) == "N/A"
    assert format_rate(0.5, digits=0) == "50%"


def test_format_latency_ms():
    assert format_latency_ms(500) == "500.0 ms"
    assert format_latency_ms(1500) == "1.50 s"
    assert format_latency_ms(None) == "N/A"


def test_load_spans_from_sqlite(tmp_path):
    from legal_rag.observability.store import TraceStore

    db = tmp_path / "sub" / "trace.db"
    with TraceStore(db) as store:
        store.insert_many(_query_trace("t1"))
    spans = load_spans(str(db))
    assert {s["name"] for s in spans} == {"query", "recall", "rrf", "filter+rerank", "generate"}


def test_load_spans_missing_db_returns_empty(tmp_path):
    spans = load_spans(str(tmp_path / "nope" / "trace.db"))
    assert spans == []


def test_page_main_raises_config_error_when_streamlit_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "streamlit" or name.startswith("streamlit."):
            raise ImportError("no streamlit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from legal_rag.dashboard import nav

    module = nav.load_page_module("overview")
    with pytest.raises(ConfigError):
        module.main()
