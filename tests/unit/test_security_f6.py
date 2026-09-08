"""F6 防越权追问（多轮权限持续校验 + 上下文不跨用户缓存）测试。"""

from __future__ import annotations

import json
from types import SimpleNamespace

from legal_rag.core.types import RetrievalResult
from legal_rag.security.permission import PermissionFilter
from legal_rag.security.service import SecureQueryService
from legal_rag.security.session import (
    MultiTurnGuard,
    SessionManager,
    SessionOwnershipError,
)
from legal_rag.security.user import User

RAW_CLEAN = (
    "## 结论\n可解除劳动合同。\n"
    "## 依据\n第20条 试用期解除规定。\n"
    "## 证据来源\n[1] 引用\n"
    "## 不确定性说明\n需法务复核。\n"
)


def _cand(cid, department="法务部", sensitive_level=1):
    return RetrievalResult(
        chunk_id=cid, doc_id=f"doc-{cid}", content=f"正文 {cid} 第20条",
        score=0.9, metadata={
            "department": department, "sensitive_level": sensitive_level,
            "title": "《劳动合同法》",
        },
    )


class FakeProcessor:
    def process(self, query, filter_spec=None):
        return SimpleNamespace(filters={"department": {"$eq": "法务部"}})


class FakeRetriever:
    def search(self, query, top_k=None, filters=None):
        return [_cand("c1")]


class FakeReranker:
    def rerank(self, query, candidates, top_n, **kwargs):
        return list(candidates)[:top_n]


class FakeLLM:
    def complete(self, messages, **kwargs):
        return RAW_CLEAN


class FakeRouter:
    def route(self, query, **ctx):
        return SimpleNamespace(to_dict=lambda: {"question_type": "合同"})


class CountingPermissionFilter(PermissionFilter):
    """统计 ``build_filter`` 调用次数，验证「每轮重新过滤、不缓存」。"""

    def __init__(self):
        super().__init__()
        self.build_calls = 0

    def build_filter(self, user):
        self.build_calls += 1
        return super().build_filter(user)


def _user(uid="u1"):
    return User(user_id=uid, departments=["法务部"], clearance_level=2)


def _guard(permission=None):
    service = SecureQueryService(
        processor=FakeProcessor(),
        retriever=FakeRetriever(),
        reranker=FakeReranker(),
        llm=FakeLLM(),
        router=FakeRouter(),
        permission=permission or PermissionFilter(),
    )
    return MultiTurnGuard(service=service)


# ---- 会话归属与跨用户隔离 ----

def test_create_binds_user():
    mgr = SessionManager()
    sid = mgr.create(_user("a"))
    ctx = mgr.get(sid, _user("a"))
    assert ctx is not None and ctx.user_id == "a"


def test_cross_user_get_returns_none():
    mgr = SessionManager()
    sid = mgr.create(_user("a"))
    assert mgr.get(sid, _user("b")) is None
    assert mgr.is_owner(sid, _user("b")) is False


def test_record_turn_rejects_foreign_user():
    mgr = SessionManager()
    sid = mgr.create(_user("a"))
    try:
        mgr.record_turn(sid, _user("b"), "追问")
    except SessionOwnershipError:
        pass
    else:
        raise AssertionError("跨用户追加轮次应抛 SessionOwnershipError")


def test_record_turn_rejects_missing_session():
    mgr = SessionManager()
    try:
        mgr.record_turn("__nope__", _user("a"), "q")
    except SessionOwnershipError:
        pass
    else:
        raise AssertionError("不存在的会话应抛 SessionOwnershipError")


def test_turns_foreign_user_returns_empty():
    mgr = SessionManager()
    sid = mgr.create(_user("a"))
    mgr.record_turn(sid, _user("a"), "q1")
    assert mgr.turns(sid, _user("a"))[0].query == "q1"
    assert mgr.turns(sid, _user("b")) == []


# ---- 会话只存元信息，不存 chunk 内容 ----

def test_session_stores_meta_only():
    guard = _guard()
    out = guard.ask(_user(), "试用期解除", trace_id="t1")
    sid = out["session_id"]

    ctx = guard.sessions.get(sid, _user())
    # 只存 query/trace_id 等元信息
    assert ctx.turns[0].query == "试用期解除"
    assert ctx.turns[0].trace_id == "t1"
    # 序列化后不含 chunk 正文 / 生成正文
    blob = json.dumps(ctx.to_dict(), ensure_ascii=False, default=str)
    assert "正文 c1" not in blob
    assert "可解除劳动合同" not in blob


# ---- 每轮重新过滤（不缓存上一轮过滤结果） ----

def test_two_turns_rebuild_filter_twice():
    perm = CountingPermissionFilter()
    guard = _guard(permission=perm)
    out1 = guard.ask(_user(), "第一问")
    out2 = guard.ask(_user(), "第二问", session_id=out1["session_id"])
    assert perm.build_calls == 2
    assert out2["turn_no"] == 2


# ---- MultiTurnGuard 会话流转 ----

def test_guard_creates_session_when_absent():
    guard = _guard()
    out = guard.ask(_user(), "试用期解除")
    assert out["session_id"]
    assert out["turn_no"] == 1
    assert out["response"]["query"] == "试用期解除"


def test_guard_reuses_session_across_turns():
    guard = _guard()
    out1 = guard.ask(_user(), "第一问")
    out2 = guard.ask(_user(), "第二问", session_id=out1["session_id"])
    assert out2["session_id"] == out1["session_id"]
    assert out2["turn_no"] == 2
    assert len(guard.sessions) == 1


def test_guard_raises_on_foreign_session():
    guard = _guard()
    sid = guard.sessions.create(_user("a"))
    try:
        guard.ask(_user("b"), "追问", session_id=sid)
    except SessionOwnershipError:
        pass
    else:
        raise AssertionError("跨用户续用会话应抛 SessionOwnershipError")
