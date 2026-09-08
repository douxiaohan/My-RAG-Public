"""InMemoryVectorStore 过滤操作符支持（$and/$or/$in/$eq/$ne/$lt/$lte/$gt/$gte）。"""

from __future__ import annotations

from legal_rag.core.types import Chunk, ChunkRecord
from legal_rag.libs.vectorstore.memory import InMemoryVectorStore


def _rec(cid, **meta):
    return ChunkRecord(
        chunk=Chunk(chunk_id=cid, doc_id="d", content="x", metadata=meta),
        dense_vector=[1.0, 0.0],
    )


def _store(records):
    s = InMemoryVectorStore()
    s.upsert(records)
    return s


def _ids(results):
    return {r.chunk_id for r in results}


def test_simple_equality():
    s = _store([_rec("c1", department="legal"), _rec("c2", department="finance")])
    assert _ids(s.query([1.0, 0.0], 10, {"department": "legal"})) == {"c1"}


def test_and_operator():
    s = _store(
        [
            _rec("c1", department="legal", sensitive_level=1),
            _rec("c2", department="legal", sensitive_level=3),
            _rec("c3", department="finance", sensitive_level=1),
        ]
    )
    f = {"$and": [{"department": "legal"}, {"sensitive_level": {"$lte": 2}}]}
    assert _ids(s.query([1.0, 0.0], 10, f)) == {"c1"}


def test_in_operator():
    s = _store([_rec("c1", department="legal"), _rec("c2", department=""), _rec("c3", department="hr")])
    f = {"department": {"$in": ["legal", ""]}}
    assert _ids(s.query([1.0, 0.0], 10, f)) == {"c1", "c2"}


def test_lte_operator():
    s = _store([_rec("c1", sensitive_level=0), _rec("c2", sensitive_level=2), _rec("c3", sensitive_level=3)])
    assert _ids(s.query([1.0, 0.0], 10, {"sensitive_level": {"$lte": 2}})) == {"c1", "c2"}


def test_ne_operator():
    s = _store([_rec("c1", department="legal"), _rec("c2", department="finance")])
    assert _ids(s.query([1.0, 0.0], 10, {"department": {"$ne": "legal"}})) == {"c2"}


def test_or_operator():
    s = _store([_rec("c1", department="legal"), _rec("c2", department="finance"), _rec("c3", department="hr")])
    f = {"$or": [{"department": "legal"}, {"department": "finance"}]}
    assert _ids(s.query([1.0, 0.0], 10, f)) == {"c1", "c2"}


def test_security_build_filter_shape():
    # 复刻 PermissionFilter.build_filter 产生的 $and/$in/$lte 组合，验证端到端可过滤
    from legal_rag.security.permission import PermissionFilter
    from legal_rag.security.user import User

    s = _store(
        [
            _rec("c1", department="legal", sensitive_level=1),
            _rec("c2", department="", sensitive_level=0),
            _rec("c3", department="finance", sensitive_level=0),
            _rec("c4", department="legal", sensitive_level=3),
        ]
    )
    user = User(user_id="u1", departments=["legal"], clearance_level=2)
    f = PermissionFilter().build_filter(user)
    assert _ids(s.query([1.0, 0.0], 10, f)) == {"c1", "c2"}


def test_unknown_operator_fail_closed():
    s = _store([_rec("c1", department="legal")])
    assert s.query([1.0, 0.0], 10, {"department": {"$regex": "l"}}) == []
