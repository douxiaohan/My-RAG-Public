"""C8 DenseEncoder（批量 embedding）测试。"""

from __future__ import annotations

from legal_rag.core.types import Chunk
from legal_rag.ingestion.encoder import DenseEncoder


class _FakeEmbedding:
    def __init__(self):
        self.dimension = 4
        self.calls: list[list[str]] = []

    def embed_texts(self, texts):
        self.calls.append(list(texts))
        return [[len(t)] * self.dimension for t in texts]


def _chunk(i: int) -> Chunk:
    return Chunk(chunk_id=f"d-{i:04d}", doc_id="d", content=f"内容{i}")


def test_encode_returns_chunk_records_in_order():
    emb = _FakeEmbedding()
    enc = DenseEncoder(embedding=emb)
    chunks = [_chunk(0), _chunk(1), _chunk(2)]
    records = enc.encode(chunks)
    assert len(records) == 3
    assert [r.chunk.chunk_id for r in records] == ["d-0000", "d-0001", "d-0002"]
    assert all(r.dense_vector == [3] * 4 for r in records)  # "内容N" 长度 3


def test_encode_batches_calls():
    emb = _FakeEmbedding()
    enc = DenseEncoder(embedding=emb, batch_size=2)
    enc.encode([_chunk(i) for i in range(5)])
    assert [len(c) for c in emb.calls] == [2, 2, 1]


def test_dimension_delegates():
    emb = _FakeEmbedding()
    assert DenseEncoder(embedding=emb).dimension == 4


def test_encode_empty_returns_empty():
    emb = _FakeEmbedding()
    assert DenseEncoder(embedding=emb).encode([]) == []


def test_default_embedding_constructs_without_error():
    assert DenseEncoder().encode([]) == []
