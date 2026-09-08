"""D6 CoreReranker（权限/版本过滤 + 回退）测试。"""

from __future__ import annotations

from legal_rag.core.types import RetrievalResult
from legal_rag.retrieval.rerank import CoreReranker


def _r(cid: str, **meta) -> RetrievalResult:
    return RetrievalResult(chunk_id=cid, doc_id="d", content=cid, score=1.0, metadata=meta)


class _FakeReranker:
    def __init__(self, error=False):
        self.error = error
        self.last = None

    def rerank(self, query, candidates, top_n):
        self.last = (query, [c.chunk_id for c in candidates], top_n)
        if self.error:
            raise RuntimeError("rerank down")
        return list(reversed(candidates[:top_n]))  # 假精排：反序


def test_rerank_applies_filters_then_delegates():
    seen = []

    def perm(cands):
        seen.append("perm")
        return [c for c in cands if c.metadata.get("department") == "法务部"]

    def ver(cands):
        seen.append("ver")
        return [c for c in cands if c.metadata.get("valid") is not False]

    r = CoreReranker(
        reranker=_FakeReranker(), permission_filter=perm, version_filter=ver, top_n=10
    )
    cands = [
        _r("c1", department="法务部"),
        _r("c2", department="财务部"),
        _r("c3", department="法务部", valid=False),
    ]
    out = r.rerank("查询", cands, top_n=5)
    assert seen == ["perm", "ver"]
    assert [c.chunk_id for c in out] == ["c1"]  # 仅 c1 通过两过滤器


def test_rerank_falls_back_to_original_order():
    cands = [_r("c1"), _r("c2"), _r("c3")]
    r = CoreReranker(reranker=_FakeReranker(error=True), top_n=10)
    out = r.rerank("查询", cands, top_n=2)
    assert [c.chunk_id for c in out] == ["c1", "c2"]  # 保持原序截断


def test_rerank_empty_candidates_returns_empty():
    r = CoreReranker(reranker=_FakeReranker())
    assert r.rerank("查询", []) == []


def test_default_construction_uses_none_reranker():
    r = CoreReranker()
    out = r.rerank("查询", [_r("c1"), _r("c2")], top_n=1)
    assert [c.chunk_id for c in out] == ["c1"]
