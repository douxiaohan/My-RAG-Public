"""C10 VectorUpserter（幂等写入）测试。"""

from __future__ import annotations

from legal_rag.core.types import Chunk, ChunkRecord
from legal_rag.ingestion.upsert import VectorUpserter
from legal_rag.libs.vectorstore.memory import InMemoryVectorStore


def _record(doc_id: str, seq: int, n: int = 2) -> ChunkRecord:
    chunk = Chunk(
        chunk_id=f"{doc_id}-{seq:04d}",
        doc_id=doc_id,
        content=f"内容{seq}",
        metadata={},
    )
    return ChunkRecord(chunk=chunk, dense_vector=[0.1] * n)


def test_upsert_document_is_idempotent():
    upserter = VectorUpserter(store=InMemoryVectorStore())
    records = [_record("doc1", 0), _record("doc1", 1)]
    upserter.upsert_document("doc1", records)
    assert upserter.count() == 2
    # 重复摄取：先删旧再写新，不残留重复
    upserter.upsert_document("doc1", records)
    assert upserter.count() == 2


def test_upsert_document_replaces_changed_chunk_count():
    upserter = VectorUpserter(store=InMemoryVectorStore())
    upserter.upsert_document("doc1", [_record("doc1", 0), _record("doc1", 1)])
    # 文档内容变化，chunk 数减少为 1
    upserter.upsert_document("doc1", [_record("doc1", 0)])
    assert upserter.count() == 1


def test_upsert_document_scoped_by_doc_id():
    upserter = VectorUpserter(store=InMemoryVectorStore())
    upserter.upsert_document("doc1", [_record("doc1", 0)])
    upserter.upsert_document("doc2", [_record("doc2", 0)])
    upserter.delete("doc1")
    assert upserter.count() == 1  # 只剩 doc2


def test_upsert_delegates_and_default_store_constructs():
    assert VectorUpserter().count() == 0
