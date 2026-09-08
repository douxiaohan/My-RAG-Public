"""G3 SQLite trace 持久化（store.py）测试。"""

from __future__ import annotations

import sqlite3

import pytest

from legal_rag.observability.store import TraceStore, sqlite_span_sink
from legal_rag.observability.trace import TraceContext, set_default_sink


def _span(**kw) -> dict:
    s = {
        "trace_id": "T1",
        "span_id": "S1",
        "parent_id": "",
        "name": "recall",
        "type": "query",
        "start_ts": "2026-01-01T00:00:00+00:00",
        "end_ts": "2026-01-01T00:00:01+00:00",
        "elapsed_ms": 1.5,
        "inputs": {"q": "x"},
        "outputs": {"n": 5},
        "metadata": {"user_id": "u1"},
        "events": [{"key": "k", "value": 1}],
        "status": "ok",
        "error": "",
    }
    s.update(kw)
    return s


def test_insert_and_count():
    store = TraceStore()
    store.insert(_span())
    assert store.count() == 1


def test_insert_returns_rowid():
    store = TraceStore()
    assert store.insert(_span()) == 1
    assert store.insert(_span(span_id="S2")) == 2


def test_by_trace_returns_spans_in_order():
    store = TraceStore()
    store.insert(_span(span_id="S2", start_ts="2026-01-01T00:00:02+00:00", name="gen"))
    store.insert(_span(span_id="S1", start_ts="2026-01-01T00:00:00+00:00", name="recall"))
    spans = store.by_trace("T1")
    assert [s["name"] for s in spans] == ["recall", "gen"]


def test_query_filters():
    store = TraceStore()
    store.insert(_span(span_id="A", name="recall", status="ok"))
    store.insert(_span(span_id="B", name="gen", status="error", trace_id="T2"))

    assert [s["name"] for s in store.query(name="recall")] == ["recall"]
    assert [s["name"] for s in store.query(status="error")] == ["gen"]
    assert [s["trace_id"] for s in store.query(trace_id="T2")] == ["T2"]
    assert len(store.query(type="query")) == 2
    assert len(store.query(limit=1)) == 1


def test_insert_many():
    store = TraceStore()
    n = store.insert_many([_span(span_id=f"S{i}") for i in range(3)])
    assert n == 3
    assert store.count() == 3


def test_json_columns_roundtrip():
    store = TraceStore()
    store.insert(_span())
    span = store.by_trace("T1")[0]
    assert span["inputs"] == {"q": "x"}
    assert span["outputs"] == {"n": 5}
    assert span["metadata"] == {"user_id": "u1"}
    assert span["events"] == [{"key": "k", "value": 1}]
    assert span["elapsed_ms"] == 1.5


def test_empty_json_columns_default():
    store = TraceStore()
    store.insert(_span(inputs=None, outputs=None, metadata=None, events=None))
    span = store.by_trace("T1")[0]
    assert span["inputs"] == {}
    assert span["events"] == []


def test_file_persistence(tmp_path):
    path = tmp_path / "runs" / "trace.db"
    store = TraceStore(path)
    store.insert(_span())
    store.close()

    reopened = TraceStore(path)
    assert reopened.count() == 1
    assert reopened.by_trace("T1")[0]["span_id"] == "S1"
    reopened.close()


def test_context_manager_closes():
    store = TraceStore()
    with store:
        store.insert(_span())
    # 退出 with 后连接已关闭
    with pytest.raises(sqlite3.ProgrammingError):
        store.count()


def test_store_as_sink_for_tracecontext():
    store = TraceStore()
    with TraceContext("recall", "query", sink=store.insert):
        pass
    assert store.count() == 1
    spans = store.query(name="recall")
    assert len(spans) == 1
    assert spans[0]["name"] == "recall"
    assert spans[0]["status"] == "ok"


def test_sqlite_span_sink_persists_to_file(tmp_path):
    """sqlite_span_sink 每次短连接写库；跨进程语义：新连接能读回。"""
    db = tmp_path / "trace.db"
    sink = sqlite_span_sink(db)
    sink(_span())
    # sink 内部连接已关闭，重新打开独立连接可读回
    store = TraceStore(db)
    assert store.count() == 1
    assert store.by_trace("T1")[0]["span_id"] == "S1"
    store.close()


def test_sqlite_span_sink_multiple_spans(tmp_path):
    db = tmp_path / "trace.db"
    sink = sqlite_span_sink(db)
    sink(_span(span_id="S1", start_ts="2026-01-01T00:00:00+00:00", name="query"))
    sink(_span(span_id="S2", start_ts="2026-01-01T00:00:01+00:00", name="gen"))
    store = TraceStore(db)
    assert store.count() == 2
    assert [s["name"] for s in store.by_trace("T1")] == ["query", "gen"]
    store.close()


def test_sqlite_span_sink_as_default_sink(tmp_path):
    """TraceContext 走默认 sink：真实入口（Dashboard/ingest.py）的接入方式。"""
    from legal_rag.observability import trace as trace_mod

    db = tmp_path / "trace.db"
    prev = trace_mod._default_sink  # noqa: SLF001
    set_default_sink(sqlite_span_sink(db))
    try:
        with TraceContext("query", "query", trace_id="T-Q"):
            pass
    finally:
        set_default_sink(prev)
    store = TraceStore(db)
    spans = store.query(trace_id="T-Q")
    assert len(spans) == 1
    assert spans[0]["name"] == "query"
    assert spans[0]["type"] == "query"
    store.close()
