"""F2 PermissionFilter 三层过滤测试（pre-filter / post-filter / pre-generation）。"""

from __future__ import annotations

from legal_rag.core.types import RetrievalResult
from legal_rag.security.permission import PermissionFilter
from legal_rag.security.user import User


def _user(**kw) -> User:
    return User(user_id="u1", **kw)


def _cand(cid: str, department: str, sensitive_level: int) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=cid,
        doc_id="d",
        content=cid,
        score=1.0,
        metadata={"department": department, "sensitive_level": sensitive_level},
    )


# ---- ① 检索前 pre-filter ----


def test_build_filter_shape():
    u = _user(departments=["法务部"], clearance_level=2)
    f = PermissionFilter().build_filter(u)
    assert f == {
        "$and": [
            {"department": {"$in": ["法务部", ""]}},
            {"sensitive_level": {"$lte": 2}},
        ]
    }


def test_build_filter_always_includes_public_department():
    u = _user(departments=[], clearance_level=0)
    f = PermissionFilter().build_filter(u)
    assert {"department": {"$in": [""]}} in f["$and"]


# ---- ②③ post-filter / pre-generation 判定 ----


def test_is_allowed_by_department_and_clearance():
    u = _user(departments=["法务部"], clearance_level=2)
    p = PermissionFilter()
    assert p.is_allowed({"department": "法务部", "sensitive_level": 2}, u) is True
    assert p.is_allowed({"department": "法务部", "sensitive_level": 3}, u) is False  # 越级


def test_is_allowed_public_department():
    u = _user(departments=["法务部"], clearance_level=2)
    assert PermissionFilter().is_allowed({"department": "", "sensitive_level": 1}, u) is True


def test_is_allowed_wrong_department_denied():
    u = _user(departments=["法务部"], clearance_level=2)
    assert PermissionFilter().is_allowed({"department": "财务部", "sensitive_level": 1}, u) is False


def test_is_allowed_fail_closed_on_missing_or_invalid_sensitive_level():
    u = _user(departments=["法务部"], clearance_level=2)
    p = PermissionFilter()
    assert p.is_allowed({"department": "法务部"}, u) is False
    assert p.is_allowed({"department": "法务部", "sensitive_level": True}, u) is False
    assert p.is_allowed({"department": "法务部", "sensitive_level": "2"}, u) is False


def test_filter_keeps_only_allowed_candidates():
    u = _user(departments=["法务部"], clearance_level=2)
    cands = [
        _cand("c1", "法务部", 1),
        _cand("c2", "财务部", 1),
        _cand("c3", "法务部", 3),
        _cand("c4", "", 1),  # 公开
    ]
    kept = PermissionFilter().filter(cands, u)
    assert [c.chunk_id for c in kept] == ["c1", "c4"]


def test_filter_empty_candidates():
    assert PermissionFilter().filter([], _user(departments=["法务部"])) == []
