"""F1 User 上下文模型 + chunk 权限字段校验测试。"""

from __future__ import annotations

from legal_rag.security.permission import (
    PERMISSION_FIELDS,
    REQUIRED_PERMISSION_FIELDS,
    is_valid_chunk_meta,
    validate_chunk_meta,
)
from legal_rag.security.user import User


# ---- User ----


def test_user_valid():
    u = User("u1", roles=["legal"], departments=["法务部"], clearance_level=2)
    assert u.validate() == []
    assert u.is_valid()


def test_user_invalid_user_id():
    assert any("user_id" in i for i in User("").validate())


def test_user_invalid_clearance():
    assert any("clearance_level" in i for i in User("u1", clearance_level=-1).validate())
    assert any("clearance_level" in i for i in User("u1", clearance_level=True).validate())
    assert any("clearance_level" in i for i in User("u1", clearance_level="2").validate())  # type: ignore


def test_user_invalid_roles():
    assert any("roles" in i for i in User("u1", roles=["legal", 1]).validate())  # type: ignore


def test_user_from_dict_and_to_dict():
    d = {"user_id": "u1", "roles": ["legal"], "departments": ["法务部"], "clearance_level": 2}
    u = User.from_dict(d)
    assert u.user_id == "u1"
    assert u.clearance_level == 2
    assert u.to_dict() == {"user_id": "u1", "roles": ["legal"], "departments": ["法务部"], "clearance_level": 2}


def test_user_from_dict_missing_fields_defaults():
    u = User.from_dict({})
    assert u.user_id == ""
    assert u.roles == []
    assert u.clearance_level == 0


# ---- chunk 权限字段校验 ----


def test_valid_chunk_meta():
    meta = {"department": "法务部", "owner": "张三", "access_policy": "internal", "sensitive_level": 2}
    assert validate_chunk_meta(meta) == []
    assert is_valid_chunk_meta(meta)


def test_missing_required_fields():
    issues = validate_chunk_meta({})
    assert any("department" in i for i in issues)
    assert any("sensitive_level" in i for i in issues)


def test_none_meta_is_invalid():
    assert len(validate_chunk_meta(None)) >= 2


def test_sensitive_level_out_of_range():
    for bad in (4, -1, "3", True, 1.5):
        assert any(
            "sensitive_level" in i
            for i in validate_chunk_meta({"department": "法务部", "sensitive_level": bad})
        )


def test_non_string_optional_fields():
    issues = validate_chunk_meta(
        {"department": "法务部", "sensitive_level": 1, "owner": 1, "access_policy": 2}
    )
    assert any("owner" in i for i in issues)
    assert any("access_policy" in i for i in issues)


def test_permission_fields_contract():
    assert PERMISSION_FIELDS == ("department", "owner", "access_policy", "sensitive_level")
    assert set(REQUIRED_PERMISSION_FIELDS) == {"department", "sensitive_level"}
