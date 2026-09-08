"""B4 VectorStore 抽象接口与工厂测试。"""

from __future__ import annotations

import pytest

from legal_rag.core.errors import UnknownProviderError
from legal_rag.core.types import Chunk, ChunkRecord
from legal_rag.libs.vectorstore import BaseVectorStore, VectorStoreFactory
from legal_rag.libs.vectorstore.memory import InMemoryVectorStore


def _record(chunk_id: str, doc_id: str, text: str, vec: list[float]) -> ChunkRecord:
    return ChunkRecord(
        chunk=Chunk(chunk_id=chunk_id, doc_id=doc_id, content=text, metadata={"department": "legal"}),
        dense_vector=vec,
    )


def test_base_vectorstore_is_abstract():
    with pytest.raises(TypeError):
        BaseVectorStore()


def test_factory_creates_memory():
    store = VectorStoreFactory.create({"provider": "memory"})
    assert isinstance(store, InMemoryVectorStore)


def test_factory_default_provider_is_memory():
    store = VectorStoreFactory.create({})
    assert isinstance(store, InMemoryVectorStore)


def test_factory_unknown_provider_raises():
    with pytest.raises(UnknownProviderError) as exc:
        VectorStoreFactory.create({"provider": "nope"})
    assert "vectorstore" in str(exc.value)


def test_memory_upsert_and_count():
    store = InMemoryVectorStore()
    store.upsert([_record("c1", "d1", "a", [1.0, 0.0])])
    store.upsert([_record("c2", "d1", "b", [0.0, 1.0])])
    assert store.count() == 2


def test_memory_upsert_is_idempotent():
    store = InMemoryVectorStore()
    store.upsert([_record("c1", "d1", "a", [1.0, 0.0])])
    store.upsert([_record("c1", "d1", "a-v2", [1.0, 0.0])])
    assert store.count() == 1
    assert store.get_by_ids(["c1"])[0].chunk.content == "a-v2"


def test_memory_query_orders_by_cosine():
    store = InMemoryVectorStore()
    store.upsert([
        _record("c1", "d1", "same", [1.0, 0.0]),
        _record("c2", "d1", "orthogonal", [0.0, 1.0]),
    ])
    results = store.query([1.0, 0.1], top_k=2)
    assert results[0].chunk_id == "c1"  # 与查询更相似
    assert results[0].score > results[1].score


def test_memory_query_respects_filters():
    store = InMemoryVectorStore()
    store.upsert([
        ChunkRecord(
            chunk=Chunk(chunk_id="c1", doc_id="d1", content="a", metadata={"department": "legal"}),
            dense_vector=[1.0, 0.0],
        ),
        ChunkRecord(
            chunk=Chunk(chunk_id="c2", doc_id="d2", content="b", metadata={"department": "finance"}),
            dense_vector=[1.0, 0.0],
        ),
    ])
    results = store.query([1.0, 0.0], top_k=5, filters={"department": "legal"})
    assert len(results) == 1
    assert results[0].chunk_id == "c1"


def test_memory_delete_by_doc_id():
    store = InMemoryVectorStore()
    store.upsert([
        _record("c1", "d1", "a", [1.0, 0.0]),
        _record("c2", "d2", "b", [0.0, 1.0]),
    ])
    store.delete("d1")
    assert store.count() == 1
    assert store.get_by_ids(["c1"]) == []


def test_memory_list_collections():
    store = InMemoryVectorStore(collection="legal_docs")
    assert store.list_collections() == ["legal_docs"]
