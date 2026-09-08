"""D2 DenseRetriever 测试。"""

from __future__ import annotations

from legal_rag.core.types import RetrievalResult
from legal_rag.retrieval.dense import DenseRetriever


class _FakeEmbedding:
    def embed_query(self, text):
        return [0.5, 0.5]


class _FakeStore:
    def __init__(self):
        self.last = None
        self.result = RetrievalResult(
            chunk_id="c1", doc_id="d1", content="内容", score=0.9, metadata={}
        )

    def query(self, query_vector, top_k, filters=None):
        self.last = (query_vector, top_k, filters)
        return [self.result]


def test_retrieve_embeds_and_queries():
    store = _FakeStore()
    r = DenseRetriever(store=store, embedding=_FakeEmbedding())
    out = r.retrieve("合同违约", top_k=5, filters={"department": "法务部"})
    assert out == [store.result]
    assert store.last == ([0.5, 0.5], 5, {"department": "法务部"})


def test_retrieve_no_filters():
    store = _FakeStore()
    r = DenseRetriever(store=store, embedding=_FakeEmbedding())
    r.retrieve("查询", top_k=3)
    assert store.last == ([0.5, 0.5], 3, None)


def test_default_construction():
    # 默认 memory store + mock embedding
    assert DenseRetriever().retrieve("任意", top_k=1) == []
