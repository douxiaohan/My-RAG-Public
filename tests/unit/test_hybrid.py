"""D5 HybridSearch 编排（并行 + 降级）测试。"""

from __future__ import annotations

from legal_rag.core.types import RetrievalResult
from legal_rag.retrieval.hybrid import HybridSearch


def _r(cid: str) -> RetrievalResult:
    return RetrievalResult(chunk_id=cid, doc_id="d", content=cid, score=1.0, metadata={})


class _FakeDense:
    def __init__(self, results=None, error=False):
        self.results = results or []
        self.error = error
        self.last_filters = None

    def retrieve(self, query, top_k, filters=None):
        self.last_filters = filters
        if self.error:
            raise RuntimeError("dense down")
        return self.results


class _FakeSparse:
    def __init__(self, results=None, error=False):
        self.results = results or []
        self.error = error

    def retrieve(self, query, top_k):
        if self.error:
            raise RuntimeError("sparse down")
        return self.results


def test_search_fuses_both_paths():
    h = HybridSearch(dense=_FakeDense([_r("c1")]), sparse=_FakeSparse([_r("c2")]))
    out = h.search("查询")
    assert {r.chunk_id for r in out} == {"c1", "c2"}
    assert all(r.source == "hybrid" for r in out)


def test_search_degrades_when_dense_fails():
    h = HybridSearch(dense=_FakeDense(error=True), sparse=_FakeSparse([_r("c2")]))
    out = h.search("查询")
    assert [r.chunk_id for r in out] == ["c2"]


def test_search_degrades_when_sparse_fails():
    h = HybridSearch(dense=_FakeDense([_r("c1")]), sparse=_FakeSparse(error=True))
    assert [r.chunk_id for r in h.search("查询")] == ["c1"]


def test_search_both_fail_returns_empty():
    h = HybridSearch(dense=_FakeDense(error=True), sparse=_FakeSparse(error=True))
    assert h.search("查询") == []


def test_search_passes_filters_to_dense_only():
    dense = _FakeDense([_r("c1")])
    h = HybridSearch(dense=dense, sparse=_FakeSparse())
    h.search("查询", filters={"department": "法务部"})
    assert dense.last_filters == {"department": "法务部"}


def test_search_top_k_override():
    h = HybridSearch(dense=_FakeDense([_r("c1"), _r("c2")]), sparse=_FakeSparse())
    assert len(h.search("查询", top_k=1)) == 1
