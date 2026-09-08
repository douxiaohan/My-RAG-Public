"""B7.7 ChromaStore 测试（mock chromadb，验证 API 映射与 roundtrip）。"""

from __future__ import annotations

import math
import sys
import types

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import Chunk, ChunkRecord
from legal_rag.libs.vectorstore import VectorStoreFactory
from legal_rag.libs.vectorstore.chroma import ChromaStore


class _FakeCollection:
    def __init__(self, name: str) -> None:
        self.name = name
        self.data: dict[str, dict] = {}

    def upsert(self, ids=None, embeddings=None, documents=None, metadatas=None, **kw) -> None:
        for i, cid in enumerate(ids):
            self.data[cid] = {
                "embedding": embeddings[i],
                "document": documents[i],
                "metadata": metadatas[i],
            }

    def query(self, query_embeddings=None, n_results=None, where=None, **kw):
        q = query_embeddings[0]
        scored = []
        for cid, rec in self.data.items():
            if where and not self._match(rec["metadata"], where):
                continue
            dist = 1.0 - self._cosine(q, rec["embedding"])
            scored.append((dist, cid, rec))
        scored.sort(key=lambda x: x[0])  # 距离升序
        top = scored[:n_results]
        return {
            "ids": [[t[1] for t in top]],
            "documents": [[t[2]["document"] for t in top]],
            "metadatas": [[t[2]["metadata"] for t in top]],
            "distances": [[t[0] for t in top]],
        }

    def get(self, ids=None, **kw):
        out = {"ids": [], "documents": [], "metadatas": [], "embeddings": []}
        for cid in ids:
            if cid in self.data:
                r = self.data[cid]
                out["ids"].append(cid)
                out["documents"].append(r["document"])
                out["metadatas"].append(r["metadata"])
                out["embeddings"].append(r["embedding"])
        return out

    def delete(self, where=None, **kw) -> None:
        stale = [cid for cid, rec in self.data.items() if self._match(rec["metadata"], where)]
        for cid in stale:
            del self.data[cid]

    def count(self) -> int:
        return len(self.data)

    @staticmethod
    def _match(meta, where):
        for k, spec in (where or {}).items():
            want = spec.get("$eq") if isinstance(spec, dict) else spec
            if meta.get(k) != want:
                return False
        return True

    @staticmethod
    def _cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)


class _FakeClient:
    last_path: str | None = None

    def __init__(self, path=None, **kw) -> None:
        type(self).last_path = path
        self.collections: dict[str, _FakeCollection] = {}
        self._created: list[tuple[str, dict]] = []

    def get_or_create_collection(self, name, metadata=None, **kw):
        if name not in self.collections:
            self.collections[name] = _FakeCollection(name)
            self._created.append((name, metadata or {}))
        return self.collections[name]

    def list_collections(self):
        return list(self.collections.values())


@pytest.fixture
def fake_chromadb(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", types.SimpleNamespace(PersistentClient=_FakeClient))
    return _FakeClient


def _rec(cid: str, doc_id: str, text: str, vec: list[float], meta: dict | None = None) -> ChunkRecord:
    return ChunkRecord(
        chunk=Chunk(chunk_id=cid, doc_id=doc_id, content=text, metadata=meta or {"department": "legal"}),
        dense_vector=vec,
    )


def test_factory_creates_chroma(fake_chromadb):
    store = VectorStoreFactory.create(
        {"provider": "chromadb", "collection": "legal_docs", "persist_dir": "data/vs"}
    )
    assert isinstance(store, ChromaStore)
    assert _FakeClient.last_path == "data/vs"


def test_upsert_and_count(fake_chromadb):
    store = ChromaStore(collection="c", persist_dir="p")
    store.upsert([_rec("c1", "d1", "a", [1.0, 0.0])])
    store.upsert([_rec("c2", "d1", "b", [0.0, 1.0])])
    assert store.count() == 2


def test_upsert_injects_doc_id_for_delete(fake_chromadb):
    store = ChromaStore(collection="c", persist_dir="p")
    store.upsert([_rec("c1", "d1", "a", [1.0, 0.0])])
    assert store._collection.data["c1"]["metadata"]["doc_id"] == "d1"  # noqa: SLF001


def test_query_orders_by_similarity_and_filters(fake_chromadb):
    store = ChromaStore(collection="c", persist_dir="p")
    store.upsert([
        _rec("c1", "d1", "same", [1.0, 0.0], {"department": "legal"}),
        _rec("c2", "d1", "orth", [0.0, 1.0], {"department": "legal"}),
        _rec("c3", "d2", "other", [1.0, 0.0], {"department": "finance"}),
    ])
    results = store.query([1.0, 0.1], top_k=2, filters={"department": "legal"})
    assert [r.chunk_id for r in results] == ["c1", "c2"]
    assert results[0].score > results[1].score


def test_get_by_ids_roundtrip(fake_chromadb):
    store = ChromaStore(collection="c", persist_dir="p")
    store.upsert([_rec("c1", "d1", "内容", [0.5, 0.5], {"department": "legal"})])
    recs = store.get_by_ids(["c1"])
    assert len(recs) == 1
    assert recs[0].chunk.chunk_id == "c1"
    assert recs[0].chunk.doc_id == "d1"
    assert recs[0].chunk.content == "内容"
    assert recs[0].chunk.metadata["department"] == "legal"


def test_records_from_resp_tolerates_missing_embeddings(fake_chromadb):
    """真实 Chroma 的 get() 未请求 embeddings 时返回 None 而非 []，不应崩溃。"""

    class _NoEmbCollection(_FakeCollection):
        def get(self, ids=None, **kw):
            out = {"ids": [], "documents": [], "metadatas": [], "embeddings": None}
            for cid in ids if ids is not None else list(self.data):
                if cid in self.data:
                    r = self.data[cid]
                    out["ids"].append(cid)
                    out["documents"].append(r["document"])
                    out["metadatas"].append(r["metadata"])
            return out

    store = ChromaStore(collection="c", persist_dir="p")
    store._collection = _NoEmbCollection("c")  # noqa: SLF001
    store.upsert([_rec("c1", "d1", "内容", [0.5, 0.5], {"department": "legal"})])
    recs = store.list_chunks()
    assert len(recs) == 1
    assert recs[0].chunk.chunk_id == "c1"
    assert recs[0].chunk.content == "内容"
    assert recs[0].dense_vector is None  # embeddings 未返回 → 向量置 None，不抛错


def test_delete_by_doc_id(fake_chromadb):
    store = ChromaStore(collection="c", persist_dir="p")
    store.upsert([
        _rec("c1", "d1", "a", [1.0, 0.0]),
        _rec("c2", "d2", "b", [0.0, 1.0]),
    ])
    store.delete("d1")
    assert store.count() == 1
    assert store.get_by_ids(["c1"]) == []


def test_build_where_passes_through_chroma_operator_grammar():
    """权限 pre-filter 的 $and/$in/$lte 已是 Chroma 原生 where，不应被 $eq 包装破坏。"""
    from legal_rag.security.permission import PermissionFilter
    from legal_rag.security.user import User

    user = User(user_id="u1", departments=["法务部"], clearance_level=2)
    f = PermissionFilter().build_filter(user)
    assert f == {
        "$and": [
            {"department": {"$in": ["法务部", ""]}},
            {"sensitive_level": {"$lte": 2}},
        ]
    }
    out = ChromaStore._build_where(f)
    assert out == f  # 透传，而不是 {k: {"$eq": v}} 破坏语义


def test_build_where_wraps_scalar_equality():
    assert ChromaStore._build_where({"doc_id": "d1"}) == {"doc_id": {"$eq": "d1"}}
    assert ChromaStore._build_where({"department": {"$eq": "法务部"}}) == {
        "department": {"$eq": "法务部"}
    }
    assert ChromaStore._build_where(None) is None


def test_sanitize_nested_metadata(fake_chromadb):
    store = ChromaStore(collection="c", persist_dir="p")
    meta = {"related_terms": ["甲", "乙"], "owner": "法务部", "sensitive": True}
    store.upsert([_rec("c1", "d1", "a", [1.0, 0.0], meta)])
    stored = store._collection.data["c1"]["metadata"]  # noqa: SLF001
    assert stored["related_terms"] == '["甲", "乙"]'
    assert stored["sensitive"] is True


def test_list_collections(fake_chromadb):
    store = ChromaStore(collection="legal_docs", persist_dir="p")
    assert store.list_collections() == ["legal_docs"]


def test_missing_sdk_raises_config_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "chromadb", None)
    with pytest.raises(ConfigError):
        ChromaStore()
