"""C1 核心数据契约测试。"""

from __future__ import annotations

from legal_rag.core.types import Chunk, ChunkRecord, Document, RetrievalResult


def test_document_defaults():
    d = Document(doc_id="d1", file_type="pdf", title="t", content="c")
    assert d.metadata == {}
    assert d.page_count is None


def test_chunk_defaults():
    c = Chunk(chunk_id="c1", doc_id="d1", content="x")
    assert c.metadata == {}


def test_chunk_record_defaults():
    cr = ChunkRecord(chunk=Chunk(chunk_id="c1", doc_id="d1", content="x"))
    assert cr.dense_vector is None
    assert cr.sparse_vector is None


def test_retrieval_result_defaults():
    r = RetrievalResult(chunk_id="c1", doc_id="d1", content="x", score=0.5)
    assert r.metadata == {}
    assert r.source == "dense"
