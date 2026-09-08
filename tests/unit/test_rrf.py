"""D4 RRF Fusion 测试。"""

from __future__ import annotations

import pytest

from legal_rag.core.types import RetrievalResult
from legal_rag.retrieval.rrf import RRFFusion


def _r(cid: str) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=cid, doc_id="d", content=f"内容{cid}", score=1.0, metadata={}
    )


def test_fuse_boosts_chunks_in_both_lists():
    rrf = RRFFusion(k=60)
    out = rrf.fuse([[_r("c1"), _r("c2")], [_r("c1"), _r("c3")]])
    # c1 出现在两路（boost），应排第一
    assert out[0].chunk_id == "c1"
    assert out[0].source == "hybrid"


def test_fuse_deterministic_tie_break():
    rrf = RRFFusion(k=60)
    out1 = rrf.fuse([[_r("c2"), _r("c3")], [_r("c1")]])
    out2 = rrf.fuse([[_r("c2"), _r("c3")], [_r("c1")]])
    assert [r.chunk_id for r in out1] == [r.chunk_id for r in out2]
    # 同分（各只出现在一路 rank1/rank2）时按 chunk_id 升序
    assert out1[0].chunk_id == "c1"


def test_fuse_top_k_truncates():
    rrf = RRFFusion(k=60)
    out = rrf.fuse([[_r("c1"), _r("c2"), _r("c3")]], top_k=2)
    assert [r.chunk_id for r in out] == ["c1", "c2"]


def test_fuse_preserves_content_and_metadata():
    rrf = RRFFusion(k=60)
    a = RetrievalResult(chunk_id="c1", doc_id="d1", content="内容", score=0.9,
                        metadata={"clause_no": "第一条"})
    out = rrf.fuse([[a]])
    assert out[0].content == "内容"
    assert out[0].doc_id == "d1"
    assert out[0].metadata["clause_no"] == "第一条"


def test_fuse_weights_apply():
    rrf = RRFFusion(k=0)  # k=0 简化：score = w/rank
    a, b = _r("c1"), _r("c2")
    # 权重 10 倍：c2 在 B 路 rank1 应超过 c1 在 A 路 rank1
    out = rrf.fuse([[a], [b]], weights=[1.0, 10.0])
    assert out[0].chunk_id == "c2"


def test_fuse_weights_length_mismatch_raises():
    rrf = RRFFusion()
    with pytest.raises(ValueError):
        rrf.fuse([[_r("c1")]], weights=[1.0, 2.0])


def test_fuse_empty_returns_empty():
    assert RRFFusion().fuse([]) == []
