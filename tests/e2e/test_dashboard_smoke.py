"""J1 E2E：Dashboard 冒烟（各页面可渲染、trace 可查询）。

streamlit 未安装，注入 fake ``st``（MagicMock + 关键方法返回值）验证五个页面
的 ``render()`` 在真实数据结构下不抛错；同时验证 trace 数据经 SQLite 落库后可被
Query/Ingestion 追踪视图结构化读取。
"""

from __future__ import annotations

from unittest.mock import MagicMock

from legal_rag.core.types import Chunk, ChunkRecord
from legal_rag.dashboard import nav
from legal_rag.dashboard.ingestion_view import ingestion_files, list_ingestion_runs
from legal_rag.dashboard.metrics import KpiSnapshot
from legal_rag.dashboard.trace_view import list_query_traces, trace_chain
from legal_rag.observability.store import TraceStore


def _fake_streamlit() -> MagicMock:
    st = MagicMock()
    # columns(n) 返回可解包列表，每列支持 metric 调用
    st.columns.side_effect = lambda n: [MagicMock() for _ in range(n)]
    # selectbox 返回第一个选项（页面据此取字典键，需真实命中）
    st.selectbox.side_effect = lambda label, options, *a, **k: options[0]
    # 表单控件返回确定值，避免 MagicMock 参与后续逻辑
    st.text_input.return_value = ""
    st.checkbox.return_value = True
    st.number_input.return_value = 3
    return st


def _span(trace_id, span_id, name, type, *, parent_id="", inputs=None, outputs=None,
          metadata=None, events=None, start_ts="2026-01-01T00:00:00", elapsed=1.0, status="ok"):
    return {
        "trace_id": trace_id, "span_id": span_id, "parent_id": parent_id,
        "name": name, "type": type, "start_ts": start_ts, "end_ts": start_ts,
        "elapsed_ms": elapsed, "inputs": inputs or {}, "outputs": outputs or {},
        "metadata": metadata or {}, "events": events or [], "status": status, "error": "",
    }


def _query_spans() -> list[dict]:
    return [
        _span("t1", "s1", "process", "query", parent_id="r", start_ts="2026-01-01T00:00:01"),
        _span("t1", "s2", "recall", "query", parent_id="r", outputs={"dense_count": 2, "sparse_count": 0}, start_ts="2026-01-01T00:00:02"),
        _span("t1", "s3", "rrf", "query", parent_id="r", outputs={"fused_count": 2}, start_ts="2026-01-01T00:00:03"),
        _span("t1", "s4", "filter+rerank", "query", parent_id="r", outputs={"candidates": 2}, events=[{"key": "blocked", "value": 0}], start_ts="2026-01-01T00:00:04"),
        _span("t1", "s5", "generate", "query", parent_id="r", outputs={"citations": 1}, start_ts="2026-01-01T00:00:05"),
        _span("t1", "r", "query", "query", inputs={"query": "试用期解除"}, start_ts="2026-01-01T00:00:00", elapsed=15.0),
    ]


def _ingestion_spans() -> list[dict]:
    return [
        _span("ing1", "root", "ingestion", "ingestion", metadata={"files": 1}, elapsed=20.0),
        _span("ing1", "i1", "ingest", "ingestion", parent_id="root", metadata={"file": "a.pdf"}, elapsed=15.0),
        _span("ing1", "l1", "load", "ingestion", parent_id="i1", outputs={"pages": 3}, elapsed=5.0),
        _span("ing1", "u1", "upsert", "ingestion", parent_id="i1", outputs={"chunks": 2}, elapsed=3.0),
    ]


def _records() -> list[ChunkRecord]:
    return [
        ChunkRecord(
            chunk=Chunk(
                chunk_id="c1", doc_id="d1", content="第二十一条 试用期",
                metadata={"title": "《劳动合同法》", "clause_no": "21", "department": "",
                          "sensitive_level": 0, "version": "2024", "status": "有效"},
            ),
            dense_vector=[1.0, 0.0],
        )
    ]


def _overview_snapshot() -> KpiSnapshot:
    return KpiSnapshot(
        query_count=1, avg_latency_ms=15.0, recall_hit_rate=1.0,
        hallucination_rate=None, block_rate=0.0, failure_rate=0.0,
    )


def _data_for(slug: str):
    return {
        "overview": _overview_snapshot(),
        "data": _records(),
        "query_trace": _query_spans(),
        "ingestion_trace": _ingestion_spans(),
        "eval": None,  # render(st) 无数据参数，内部读 runs/eval（缺文件优雅降级）
        "qa": None,  # render(st, service=None)：仅渲染输入区，不加载模型
    }[slug]


def test_nav_registers_six_loadable_pages():
    pages = nav.get_pages()
    assert [p.slug for p in pages] == ["overview", "data", "query_trace", "ingestion_trace", "eval", "qa"]
    for spec in pages:
        mod = nav.load_page_module(spec.slug)
        assert callable(getattr(mod, "render"))
        assert callable(getattr(mod, "main"))


def test_all_pages_render_without_error():
    for spec in nav.get_pages():
        mod = nav.load_page_module(spec.slug)
        st = _fake_streamlit()
        data = _data_for(spec.slug)
        if data is None:
            mod.render(st)
        else:
            mod.render(st, data)


def test_query_trace_viewable_from_sqlite():
    store = TraceStore(":memory:")
    store.insert_many(_query_spans())
    spans = store.query()

    traces = list_query_traces(spans)
    assert len(traces) == 1
    assert traces[0].query == "试用期解除"
    assert traces[0].trace_id == "t1"

    chain = trace_chain([s for s in spans if s.get("trace_id") == "t1"])
    assert {c.name for c in chain} >= {"query", "process", "recall", "rrf", "filter+rerank", "generate"}


def test_ingestion_trace_viewable_from_sqlite():
    store = TraceStore(":memory:")
    store.insert_many(_ingestion_spans())
    spans = store.query()

    runs = list_ingestion_runs(spans)
    assert len(runs) == 1
    assert runs[0].files == 1

    files = ingestion_files(spans, "ing1")
    assert len(files) == 1
    assert files[0].file == "a.pdf"
    assert {s.name for s in files[0].stages} >= {"load", "upsert"}
