"""G4 Query 链路打点（五阶段 trace 注入）测试。"""

from __future__ import annotations

from types import SimpleNamespace

from legal_rag.core.types import RetrievalResult
from legal_rag.observability.trace import set_default_sink
from legal_rag.retrieval.hybrid import HybridSearch
from legal_rag.router.rules import RouteDecision
from legal_rag.security.permission import PermissionFilter
from legal_rag.security.service import SecureQueryService
from legal_rag.security.user import User

RAW_CLEAN = (
    "## 结论\n可解除劳动合同。\n"
    "## 依据\n第20条 试用期解除规定。\n"
    "## 证据来源\n[1] 引用\n"
    "## 不确定性说明\n需法务复核。\n"
)


def _cand(cid):
    return RetrievalResult(
        chunk_id=cid, doc_id=f"doc-{cid}", content=f"正文 {cid} 第20条",
        score=0.9, metadata={
            "department": "法务部", "sensitive_level": 1, "title": "《劳动合同法》",
        },
    )


class FakeDense:
    def retrieve(self, query, top_k, filters=None):
        return [_cand("c1")]


class FakeSparse:
    def retrieve(self, query, top_k):
        return [_cand("c2")]


class FakeRRF:
    def fuse(self, result_lists, top_k=None, weights=None, **kwargs):
        return list(result_lists[0])[:top_k]


class FakeProcessor:
    def process(self, query, filter_spec=None):
        return SimpleNamespace(
            filters={"department": {"$eq": "法务部"}},
            keywords=["试用期"],
            tokens=["试用期"],
        )


class FakeReranker:
    def rerank(self, query, candidates, top_n, **kwargs):
        return list(candidates)[:top_n]


class FakeLLM:
    def complete(self, messages, **kwargs):
        return RAW_CLEAN


class FakeRouter:
    def route(self, query, **ctx):
        return RouteDecision(question_type="合同", source="rules")


def _user():
    return User(user_id="u1", departments=["法务部"], clearance_level=2)


def _service(retriever):
    return SecureQueryService(
        processor=FakeProcessor(),
        retriever=retriever,
        reranker=FakeReranker(),
        llm=FakeLLM(),
        router=FakeRouter(),
        permission=PermissionFilter(),
    )


def _collect(fn):
    collector: list[dict] = []
    set_default_sink(collector.append)
    try:
        fn()
    finally:
        set_default_sink(None)
    return collector


def test_query_emits_six_spans_with_parent_child():
    retriever = HybridSearch(dense=FakeDense(), sparse=FakeSparse(), rrf=FakeRRF(), top_k=5)

    def run():
        _service(retriever).query(_user(), "试用期解除", trace_id="T1")

    collector = _collect(run)
    names = {s["name"] for s in collector}
    assert names == {"query", "process", "recall", "rrf", "filter+rerank", "generate"}

    root = next(s for s in collector if s["name"] == "query")
    stages = [s for s in collector if s["name"] != "query"]
    assert root["parent_id"] == ""
    assert all(s["parent_id"] == root["span_id"] for s in stages)


def test_spans_share_trace_id():
    retriever = HybridSearch(dense=FakeDense(), sparse=FakeSparse(), rrf=FakeRRF(), top_k=5)

    def run():
        _service(retriever).query(_user(), "试用期解除", trace_id="T1")

    collector = _collect(run)
    assert all(s["trace_id"] == "T1" for s in collector)


def test_stage_outputs_populated():
    retriever = HybridSearch(dense=FakeDense(), sparse=FakeSparse(), rrf=FakeRRF(), top_k=5)

    def run():
        _service(retriever).query(_user(), "试用期解除", trace_id="T1")

    collector = _collect(run)
    by_name = {s["name"]: s for s in collector}

    assert by_name["recall"]["outputs"]["dense_count"] == 1
    assert by_name["recall"]["outputs"]["sparse_count"] == 1
    assert by_name["rrf"]["outputs"]["fused_count"] == 1
    assert by_name["filter+rerank"]["outputs"]["candidates"] == 1
    assert by_name["generate"]["outputs"]["citations"] == 1
    assert by_name["process"]["outputs"]["filters"] == {"department": {"$eq": "法务部"}}


def test_every_span_has_timing_and_ok_status():
    retriever = HybridSearch(dense=FakeDense(), sparse=FakeSparse(), rrf=FakeRRF(), top_k=5)

    def run():
        _service(retriever).query(_user(), "试用期解除", trace_id="T1")

    collector = _collect(run)
    for s in collector:
        assert s["status"] == "ok"
        assert s["start_ts"] and s["end_ts"]
        assert s["elapsed_ms"] >= 0


def test_hybrid_search_standalone_emits_recall_and_rrf():
    hs = HybridSearch(dense=FakeDense(), sparse=FakeSparse(), rrf=FakeRRF(), top_k=3)

    def run():
        hs.search("试用期解除", top_k=3)

    collector = _collect(run)
    assert [s["name"] for s in collector] == ["recall", "rrf"]
    assert collector[0]["outputs"]["dense_count"] == 1
    assert collector[1]["outputs"]["fused_count"] == 1
