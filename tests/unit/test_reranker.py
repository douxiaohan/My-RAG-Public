"""B5 Reranker 抽象接口与工厂测试（含 None 回退）。"""

from __future__ import annotations

import pytest

from legal_rag.core.errors import UnknownProviderError
from legal_rag.core.types import RetrievalResult
from legal_rag.libs.reranker import BaseReranker, RerankerFactory


def _candidates(n: int) -> list[RetrievalResult]:
    return [
        RetrievalResult(chunk_id=f"c{i}", doc_id="d", content=f"t{i}", score=float(n - i))
        for i in range(n)
    ]


def test_base_reranker_is_abstract():
    with pytest.raises(TypeError):
        BaseReranker()


def test_factory_creates_none():
    r = RerankerFactory.create({"provider": "none"})
    assert isinstance(r, BaseReranker)


def test_factory_default_provider_is_none():
    r = RerankerFactory.create({})
    assert isinstance(r, BaseReranker)


def test_factory_unknown_provider_raises():
    with pytest.raises(UnknownProviderError) as exc:
        RerankerFactory.create({"provider": "nope"})
    assert "reranker" in str(exc.value)


def test_none_reranker_truncates_and_preserves_order():
    r = RerankerFactory.create({"provider": "none"})
    candidates = _candidates(5)
    out = r.rerank("query", candidates, top_n=3)
    assert [c.chunk_id for c in out] == ["c0", "c1", "c2"]
