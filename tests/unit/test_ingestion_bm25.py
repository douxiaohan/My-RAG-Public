"""C9 BM25Indexer（倒排 + IDF + BM25 检索）测试。"""

from __future__ import annotations

from legal_rag.core.types import Chunk
from legal_rag.ingestion.bm25_indexer import BM25Indexer


def _chunk(i: int, content: str) -> Chunk:
    return Chunk(chunk_id=f"d-{i:04d}", doc_id="d", content=content)


def _idx(chunks: list[Chunk]) -> BM25Indexer:
    idx = BM25Indexer(tokenizer=lambda s: s.split())
    idx.index(chunks)
    return idx


def test_search_returns_ranked_chunk_ids():
    idx = _idx([
        _chunk(0, "合同 违约 责任"),
        _chunk(1, "劳动 合同 期限"),
        _chunk(2, "违约 赔偿 条款"),
    ])
    hits = idx.search("违约 责任", top_k=2)
    assert [cid for cid, _ in hits] == ["d-0000", "d-0002"]


def test_search_top_k_truncates():
    idx = _idx([_chunk(i, f"条款 {i} 违约") for i in range(10)])
    assert len(idx.search("违约", top_k=3)) == 3


def test_search_empty_index_returns_empty():
    idx = BM25Indexer(tokenizer=lambda s: s.split())
    assert idx.search("任意", top_k=5) == []


def test_search_unknown_term_returns_empty():
    idx = _idx([_chunk(0, "合同 违约")])
    assert idx.search("不存在词", top_k=5) == []


def test_index_is_idempotent():
    chunks = [_chunk(0, "合同 违约"), _chunk(1, "劳动 期限")]
    idx = BM25Indexer(tokenizer=lambda s: s.split())
    idx.index(chunks)
    idx.index(chunks)  # 重建不累积
    assert len(idx._chunks) == 2
