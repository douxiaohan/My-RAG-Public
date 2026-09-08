"""H4 Query 追踪页（单条问答完整链路）测试。"""

from __future__ import annotations

import builtins
from types import SimpleNamespace

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import RetrievalResult
from legal_rag.dashboard.trace_view import list_query_traces, trace_chain
from legal_rag.observability.trace import set_default_sink
from legal_rag.retrieval.hybrid import HybridSearch
from legal_rag.router.rules import RouteDecision
from legal_rag.security.permission import PermissionFilter
from legal_rag.security.service import SecureQueryService
from legal_rag.security.user import User


def _span(name, *, trace_id, type_="query", start_ts="2026-09-07T00:00:00", elapsed_ms=10.0,
          status="ok", inputs=None, outputs=None, events=None):
    return {
        "trace_id": trace_id,
        "span_id": f"{trace_id}-{name}",
        "parent_id": "",
        "name": name,
        "type": type_,
        "start_ts": start_ts,
        "elapsed_ms": elapsed_ms,
        "inputs": inputs or {},
        "outputs": outputs or {},
        "events": events or [],
        "status": status,
    }


def test_list_query_traces_extracts_query_text():
    spans = [
        _span("query", trace_id="t1", inputs={"query": "试用期解除"}),
        _span("process", trace_id="t1"),
    ]
    traces = list_query_traces(spans)
    assert len(traces) == 1
    assert traces[0].trace_id == "t1"
    assert traces[0].query == "试用期解除"


def test_list_query_traces_sorted_newest_first():
    spans = [
        _span("query", trace_id="older", start_ts="2026-09-07T00:00:00"),
        _span("query", trace_id="newer", start_ts="2026-09-07T00:00:10"),
    ]
    traces = list_query_traces(spans)
    assert [t.trace_id for t in traces] == ["newer", "older"]


def test_list_query_traces_ignores_ingestion():
    spans = [
        _span("query", trace_id="t1"),
        _span("ingestion", trace_id="i1", type_="ingestion"),
    ]
    assert [t.trace_id for t in list_query_traces(spans)] == ["t1"]


def test_trace_chain_ordered_by_start_ts():
    spans = [
        _span("generate", trace_id="t1", start_ts="2026-09-07T00:00:05", outputs={"citations": 1}),
        _span("process", trace_id="t1", start_ts="2026-09-07T00:00:01"),
        _span("recall", trace_id="t1", start_ts="2026-09-07T00:00:02", outputs={"dense_count": 1}),
    ]
    chain = trace_chain(spans)
    assert [c.name for c in chain] == ["process", "recall", "generate"]
    assert chain[1].outputs["dense_count"] == 1


def test_trace_chain_empty():
    assert trace_chain([]) == []


def test_service_root_span_carries_query_text():
    retriever = HybridSearch(dense=_Dense(), sparse=_Sparse(), rrf=_RRF(), top_k=5)

    def run():
        SecureQueryService(
            processor=_Processor(),
            retriever=retriever,
            reranker=_Reranker(),
            llm=_LLM(),
            router=_Router(),
            permission=PermissionFilter(),
        ).query(User(user_id="u1", departments=["法务部"], clearance_level=2), "试用期解除", trace_id="T1")

    collector: list[dict] = []
    set_default_sink(collector.append)
    try:
        run()
    finally:
        set_default_sink(None)

    root = next(s for s in collector if s["name"] == "query")
    assert root["inputs"]["query"] == "试用期解除"


def test_page_main_raises_config_error_when_streamlit_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "streamlit" or name.startswith("streamlit."):
            raise ImportError("no streamlit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from legal_rag.dashboard import nav

    module = nav.load_page_module("query_trace")
    with pytest.raises(ConfigError):
        module.main()


# ---- 服务链路 fakes ----

def _cand(cid):
    return RetrievalResult(
        chunk_id=cid, doc_id=f"doc-{cid}", content=f"正文 {cid}", score=0.9,
        metadata={"department": "法务部", "sensitive_level": 1, "title": "《劳动合同法》"},
    )


class _Dense:
    def retrieve(self, query, top_k, filters=None):
        return [_cand("c1")]


class _Sparse:
    def retrieve(self, query, top_k):
        return [_cand("c2")]


class _RRF:
    def fuse(self, result_lists, top_k=None, weights=None, **kwargs):
        return list(result_lists[0])[:top_k]


class _Processor:
    def process(self, query, filter_spec=None):
        return SimpleNamespace(filters={}, keywords=[], tokens=[])


class _Reranker:
    def rerank(self, query, candidates, top_n, **kwargs):
        return list(candidates)[:top_n]


class _LLM:
    def complete(self, messages, **kwargs):
        return "## 结论\n可解除。\n## 依据\n第20条。\n## 证据来源\n[1] 引用\n## 不确定性说明\n待复核。\n"


class _Router:
    def route(self, query, **ctx):
        return RouteDecision(question_type="合同", source="rules")
