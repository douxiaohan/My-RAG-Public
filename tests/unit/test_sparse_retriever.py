"""D3 SparseRetriever（BM25 查询）测试。"""

from __future__ import annotations

from legal_rag.core.types import Chunk
from legal_rag.ingestion.bm25_indexer import BM25Indexer
from legal_rag.retrieval.sparse import SparseRetriever


def _index() -> BM25Indexer:
    idx = BM25Indexer(tokenizer=lambda s: s.split())
    idx.index([
        Chunk(chunk_id="c1", doc_id="d1", content="合同 违约 责任", metadata={"clause_no": "第一条"}),
        Chunk(chunk_id="c2", doc_id="d2", content="劳动 合同 期限", metadata={"clause_no": "第二条"}),
    ])
    return idx


def test_retrieve_returns_retrieval_results_with_source_sparse():
    r = SparseRetriever(index=_index())
    out = r.retrieve("违约 责任", top_k=5)
    assert out and all(x.source == "sparse" for x in out)
    assert out[0].chunk_id == "c1"
    assert out[0].content == "合同 违约 责任"
    assert out[0].doc_id == "d1"
    assert out[0].metadata["clause_no"] == "第一条"


def test_retrieve_empty_index():
    r = SparseRetriever()
    assert r.retrieve("任意", top_k=5) == []


def test_retrieve_top_k():
    r = SparseRetriever(index=_index())
    assert len(r.retrieve("合同", top_k=1)) == 1
