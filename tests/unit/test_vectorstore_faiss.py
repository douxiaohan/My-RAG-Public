"""B7.8 FaissStore 测试（mock faiss + numpy，验证幂等与相似度检索）。"""

from __future__ import annotations

import sys
import types

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import Chunk, ChunkRecord
from legal_rag.libs.vectorstore import VectorStoreFactory
from legal_rag.libs.vectorstore.faiss import FaissStore


class _FakeIndex:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.vectors: dict[int, list[float]] = {}

    def add_with_ids(self, xb, ids) -> None:
        for i, vid in enumerate(ids):
            self.vectors[int(vid)] = list(xb[i])

    def search(self, xq, k):
        q = list(xq[0])
        scored = sorted(
            ((sum(a * b for a, b in zip(q, v)), vid) for vid, v in self.vectors.items()),
            key=lambda t: -t[0],
        )
        top = scored[:k]
        while len(top) < k:
            top.append((-1.0, -1))
        return [[t[0] for t in top]], [[t[1] for t in top]]

    def remove_ids(self, ids) -> None:
        for vid in ids:
            self.vectors.pop(int(vid), None)


class _FakeFaiss:
    def IndexFlatIP(self, d):
        return _FakeIndex(d)

    def IndexFlatL2(self, d):
        return _FakeIndex(d)

    def IndexIDMap2(self, subindex):
        return subindex


class _FakeNumpy:
    float32 = "float32"
    int64 = "int64"

    @staticmethod
    def array(data, dtype=None):
        return list(data)


@pytest.fixture
def fake_faiss(monkeypatch):
    monkeypatch.setitem(sys.modules, "faiss", _FakeFaiss())
    monkeypatch.setitem(sys.modules, "numpy", _FakeNumpy)
    return _FakeFaiss


def _rec(cid: str, doc_id: str, text: str, vec: list[float], meta: dict | None = None) -> ChunkRecord:
    return ChunkRecord(
        chunk=Chunk(chunk_id=cid, doc_id=doc_id, content=text, metadata=meta or {"department": "legal"}),
        dense_vector=vec,
    )


def test_factory_creates_faiss(fake_faiss):
    store = VectorStoreFactory.create({"provider": "faiss", "dimension": 4})
    assert isinstance(store, FaissStore)


def test_upsert_and_count(fake_faiss):
    store = FaissStore()
    store.upsert([_rec("c1", "d1", "a", [1.0, 0.0])])
    store.upsert([_rec("c2", "d1", "b", [0.0, 1.0])])
    assert store.count() == 2


def test_upsert_is_idempotent(fake_faiss):
    store = FaissStore()
    store.upsert([_rec("c1", "d1", "a", [1.0, 0.0])])
    store.upsert([_rec("c1", "d1", "a-v2", [1.0, 0.0])])
    assert store.count() == 1
    assert store.get_by_ids(["c1"])[0].chunk.content == "a-v2"


def test_vectors_are_normalized(fake_faiss):
    store = FaissStore()
    store.upsert([_rec("c1", "d1", "a", [3.0, 4.0])])
    stored = store._index.vectors[0]  # noqa: SLF001
    assert abs(stored[0] - 0.6) < 1e-9
    assert abs(stored[1] - 0.8) < 1e-9


def test_query_orders_by_similarity(fake_faiss):
    store = FaissStore()
    store.upsert([
        _rec("c1", "d1", "same", [1.0, 0.0]),
        _rec("c2", "d1", "orth", [0.0, 1.0]),
    ])
    results = store.query([1.0, 0.1], top_k=2)
    assert results[0].chunk_id == "c1"
    assert results[0].score > results[1].score


def test_query_respects_filters(fake_faiss):
    store = FaissStore()
    store.upsert([
        _rec("c1", "d1", "a", [1.0, 0.0], {"department": "legal"}),
        _rec("c2", "d2", "b", [1.0, 0.0], {"department": "finance"}),
    ])
    results = store.query([1.0, 0.0], top_k=5, filters={"department": "legal"})
    assert [r.chunk_id for r in results] == ["c1"]


def test_query_respects_permission_build_filter_shape(fake_faiss):
    """权限 pre-filter 的 $and/$in/$lte 组合能被正确解释（与内存后端同一契约）。"""
    from legal_rag.security.permission import PermissionFilter
    from legal_rag.security.user import User

    store = FaissStore()
    store.upsert([
        _rec("c1", "d1", "a", [1.0, 0.0], {"department": "legal", "sensitive_level": 1}),
        _rec("c2", "d2", "b", [1.0, 0.0], {"department": "", "sensitive_level": 0}),
        _rec("c3", "d3", "c", [1.0, 0.0], {"department": "finance", "sensitive_level": 0}),
        _rec("c4", "d4", "d", [1.0, 0.0], {"department": "legal", "sensitive_level": 3}),
    ])
    user = User(user_id="u1", departments=["legal"], clearance_level=2)
    f = PermissionFilter().build_filter(user)
    results = store.query([1.0, 0.0], top_k=5, filters=f)
    assert {r.chunk_id for r in results} == {"c1", "c2"}


def test_delete_by_doc_id(fake_faiss):
    store = FaissStore()
    store.upsert([
        _rec("c1", "d1", "a", [1.0, 0.0]),
        _rec("c2", "d2", "b", [0.0, 1.0]),
    ])
    store.delete("d1")
    assert store.count() == 1
    assert store.get_by_ids(["c1"]) == []


def test_list_collections(fake_faiss):
    store = FaissStore(collection="legal_docs")
    assert store.list_collections() == ["legal_docs"]


def test_missing_sdk_raises_config_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "faiss", None)
    with pytest.raises(ConfigError):
        FaissStore()
