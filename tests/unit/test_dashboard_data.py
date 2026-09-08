"""H3 数据浏览页（文档/分块/元数据 + 权限/版本筛选）测试。"""

from __future__ import annotations

import builtins

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import Chunk, ChunkRecord
from legal_rag.dashboard.data import all_versions, filter_records, list_documents
from legal_rag.security.user import User


def _rec(doc_id, chunk_id, *, department="法务部", sensitive_level=0, version="v1",
         status=None, title="合同", valid=True):
    meta = {
        "title": title,
        "version": version,
        "department": department,
        "sensitive_level": sensitive_level,
        "valid": valid,
    }
    if status is not None:
        meta["status"] = status
    return ChunkRecord(chunk=Chunk(chunk_id=chunk_id, doc_id=doc_id, content="正文", metadata=meta))


def test_list_documents_groups_by_doc_id():
    records = [
        _rec("d1", "d1-c1", version="v2"),
        _rec("d1", "d1-c2", version="v2"),
        _rec("d2", "d2-c1", department="", sensitive_level=2),
    ]
    docs = list_documents(records)
    assert [d.doc_id for d in docs] == ["d1", "d2"]
    d1 = docs[0]
    assert d1.chunk_count == 2
    assert d1.version == "v2"
    d2 = docs[1]
    assert d2.sensitive_level == 2
    assert d2.department == ""


def test_list_documents_marks_abandoned():
    records = [
        _rec("d1", "d1-c1", valid=False),
        _rec("d2", "d2-c1", status="废止"),
        _rec("d3", "d3-c1"),
    ]
    docs = {d.doc_id: d.status for d in list_documents(records)}
    assert docs == {"d1": "废止", "d2": "废止", "d3": "有效"}


def test_filter_records_by_permission():
    records = [
        _rec("d1", "d1-c1", department="法务部", sensitive_level=2),
        _rec("d2", "d2-c1", department="财务部", sensitive_level=0),
        _rec("d3", "d3-c1", department="", sensitive_level=3),  # 公开部门但超阈
    ]
    user = User(user_id="u1", departments=["法务部"], clearance_level=2)
    kept = filter_records(records, user=user)
    assert [r.chunk.doc_id for r in kept] == ["d1"]  # 财务部被过滤；公开部门敏感级超阈被过滤


def test_filter_records_public_department_visible():
    records = [
        _rec("d1", "d1-c1", department="", sensitive_level=0),
    ]
    user = User(user_id="u1", departments=["法务部"], clearance_level=0)
    assert len(filter_records(records, user=user)) == 1


def test_filter_records_by_version():
    records = [
        _rec("d1", "d1-c1", version="v1"),
        _rec("d1", "d1-c2", version="v2"),
    ]
    kept = filter_records(records, version="v2")
    assert [r.chunk.chunk_id for r in kept] == ["d1-c2"]


def test_filter_records_exclude_invalid():
    records = [
        _rec("d1", "d1-c1", valid=False),
        _rec("d2", "d2-c1", status="废止"),
        _rec("d3", "d3-c1"),
    ]
    kept = filter_records(records, include_invalid=False)
    assert [r.chunk.doc_id for r in kept] == ["d3"]


def test_all_versions_dedup_sorted():
    records = [
        _rec("d1", "d1-c1", version="v2"),
        _rec("d2", "d2-c1", version="v1"),
        _rec("d3", "d3-c1", version="v2"),
    ]
    assert all_versions(records) == ["v1", "v2"]


def test_inmemory_store_list_chunks_roundtrip():
    from legal_rag.libs.vectorstore.memory import InMemoryVectorStore

    store = InMemoryVectorStore()
    store.upsert([_rec("d1", "d1-c1"), _rec("d1", "d1-c2")])
    chunks = store.list_chunks()
    assert {c.chunk.chunk_id for c in chunks} == {"d1-c1", "d1-c2"}


def test_base_list_chunks_default_raises_not_implemented():
    from legal_rag.libs.vectorstore.base import BaseVectorStore

    class _Minimal(BaseVectorStore):
        def upsert(self, records): ...
        def query(self, qv, top_k, filters=None): ...
        def get_by_ids(self, chunk_ids): ...
        def delete(self, doc_id): ...
        def count(self): ...
        def list_collections(self): ...

    with pytest.raises(NotImplementedError):
        _Minimal().list_chunks()


def test_page_main_raises_config_error_when_streamlit_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "streamlit" or name.startswith("streamlit."):
            raise ImportError("no streamlit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from legal_rag.dashboard import nav

    module = nav.load_page_module("data")
    with pytest.raises(ConfigError):
        module.main()
