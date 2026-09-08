"""F5 SecureQueryService（Query 链路安全接线）测试。

覆盖：三层权限纵深防御（pre-filter / post-filter / pre-generation）、版本过滤、
生成脱敏、审计落点（block/access/redaction/query）与 ``trace_id`` 打通。
"""

from __future__ import annotations

from types import SimpleNamespace

from legal_rag.core.types import RetrievalResult
from legal_rag.router.rules import RouteDecision
from legal_rag.security.audit import AuditLogger
from legal_rag.security.permission import PermissionFilter
from legal_rag.security.service import (
    SecureQueryService,
    default_version_filter,
    merge_filters,
)
from legal_rag.security.user import User

# ---- 测试数据 ----

RAW_CLEAN = (
    "## 结论\n可解除劳动合同。\n"
    "## 依据\n第20条 试用期解除规定。\n"
    "## 证据来源\n[1] 引用\n"
    "## 不确定性说明\n需法务复核。\n"
)

RAW_PII = (
    "## 结论\n可解除，联系 13812345678。\n"
    "## 依据\n第20条 试用期解除规定。\n"
    "## 证据来源\n[1] 引用\n"
    "## 不确定性说明\n需法务复核。\n"
)


def _cand(cid, department, sensitive_level, **extra):
    meta = {"department": department, "sensitive_level": sensitive_level, "title": "《劳动合同法》"}
    meta.update(extra)
    return RetrievalResult(
        chunk_id=cid, doc_id=f"doc-{cid}", content=f"正文 {cid} 第20条",
        score=0.9, metadata=meta,
    )


# ---- fakes（duck-typing，无需继承抽象基类）----

class FakeProcessor:
    def __init__(self, filters=None):
        self._filters = filters or {}

    def process(self, query, filter_spec=None):
        return SimpleNamespace(filters=self._filters)


class FakeRetriever:
    def __init__(self, candidates):
        self._candidates = candidates
        self.captured_filters = None
        self.captured_top_k = None

    def search(self, query, top_k=None, filters=None):
        self.captured_filters = filters
        self.captured_top_k = top_k
        return list(self._candidates)


class FakeReranker:
    def rerank(self, query, candidates, top_n, **kwargs):
        return list(candidates)[:top_n]


class FakeLLM:
    def __init__(self, raw):
        self._raw = raw

    def complete(self, messages, **kwargs):
        return self._raw


class FakeRouter:
    def route(self, query, **ctx):
        return RouteDecision(question_type="合同", collections=["contracts"], source="rules", confidence=0.7)


def _user() -> User:
    return User(user_id="u1", departments=["法务部"], clearance_level=2)


def _build_service(retriever, llm_raw=RAW_CLEAN, **kwargs):
    return SecureQueryService(
        processor=FakeProcessor(filters={"department": {"$eq": "法务部"}}),
        retriever=retriever,
        reranker=FakeReranker(),
        llm=FakeLLM(llm_raw),
        router=FakeRouter(),
        permission=PermissionFilter(),
        **kwargs,
    )


# ---- 三层权限纵深防御 ----

def test_pre_filter_merged_into_search():
    allowed = _cand("c1", "法务部", 1)
    retriever = FakeRetriever([allowed])
    svc = _build_service(retriever)
    svc.query(_user(), "试用期解除")

    merged = retriever.captured_filters
    assert merged["$and"][0] == {"department": {"$eq": "法务部"}}
    # 权限 pre-filter 的两条条件已被拍平合并
    conds = merged["$and"][1:]
    assert {"department": {"$in": ["法务部", ""]}} in conds
    assert {"sensitive_level": {"$lte": 2}} in conds


def test_post_filter_blocks_and_logs():
    allowed = _cand("c1", "法务部", 1)
    cross_dept = _cand("c2", "财务部", 1)          # 越部门
    over_level = _cand("c3", "法务部", 3)          # 超密级
    retriever = FakeRetriever([allowed, cross_dept, over_level])
    svc = _build_service(retriever)

    resp = svc.query(_user(), "试用期解除")

    # 被拦截内容只保留 allowed，引用不含越权 chunk
    cited = {c["chunk_ids"][0] for c in resp["citations"]}
    assert cited == {"c1"}
    # 审计：block（拦截）→ access（检索 c1）→ query
    actions = [r.action for r in svc.audit]
    assert actions == ["block", "access", "query"]
    block = svc.audit.records()[0]
    assert "c2" in block.reason and "c3" in block.reason
    assert svc.audit.records()[1].target == '["c1"]'


def test_pre_generation_check_via_aligner():
    allowed = _cand("c1", "法务部", 1)
    retriever = FakeRetriever([allowed])
    svc = _build_service(retriever)
    resp = svc.query(_user(), "试用期解除")
    # 生成前对齐只产出 c1 一条证据
    assert [c["chunk_ids"] for c in resp["citations"]] == [["c1"]]


def test_no_block_when_all_allowed():
    a = _cand("c1", "法务部", 1)
    b = _cand("c2", "", 0)  # 公开
    retriever = FakeRetriever([a, b])
    svc = _build_service(retriever)
    svc.query(_user(), "试用期解除")
    assert [r.action for r in svc.audit] == ["access", "query"]


# ---- 版本过滤 ----

def test_version_filter_drops_invalid():
    valid = _cand("c1", "法务部", 1)
    invalid = _cand("c2", "法务部", 1, valid=False)
    retriever = FakeRetriever([valid, invalid])
    svc = _build_service(retriever, version_filter=default_version_filter)
    resp = svc.query(_user(), "试用期解除")

    assert [c["chunk_ids"][0] for c in resp["citations"]] == ["c1"]
    assert svc.audit.records()[0].target == '["c1"]'


def test_default_version_filter_units():
    ok = _cand("ok", "法务部", 1)
    bad_valid = _cand("bad1", "法务部", 1, valid=False)
    bad_status = _cand("bad2", "法务部", 1, status="废止")
    kept = default_version_filter([ok, bad_valid, bad_status])
    assert [c.chunk_id for c in kept] == ["ok"]


# ---- 生成脱敏 ----

def test_redacts_answer_and_logs_redaction():
    allowed = _cand("c1", "法务部", 1)
    retriever = FakeRetriever([allowed])
    svc = _build_service(retriever, llm_raw=RAW_PII)
    resp = svc.query(_user(), "试用期解除")

    assert "13812345678" not in resp["conclusion"]
    assert "138****5678" in resp["conclusion"]
    assert any(r.action == "redaction" for r in svc.audit)


# ---- 审计与 trace_id ----

def test_trace_id_propagates_to_audit():
    retriever = FakeRetriever([_cand("c1", "法务部", 1)])
    svc = _build_service(retriever)
    resp = svc.query(_user(), "试用期解除", trace_id="t123")

    assert resp["trace_id"] == "t123"
    assert all(r.trace_id == "t123" for r in svc.audit)


def test_route_reflected_in_response():
    retriever = FakeRetriever([_cand("c1", "法务部", 1)])
    svc = _build_service(retriever)
    resp = svc.query(_user(), "试用期解除")
    assert resp["route"]["question_type"] == "合同"
    assert resp["route"]["collections"] == ["contracts"]


# ---- merge_filters 单元 ----

def test_merge_filters_empty():
    assert merge_filters(None, None) == {}


def test_merge_filters_single():
    assert merge_filters({"a": 1}, None) == {"a": 1}
    assert merge_filters(None, {"$and": [{"b": 2}]}) == {"b": 2}


def test_merge_filters_flattens_nested_and():
    assert merge_filters({"a": 1}, {"$and": [{"b": 2}, {"c": 3}]}) == {
        "$and": [{"a": 1}, {"b": 2}, {"c": 3}]
    }
    assert merge_filters({"$and": [{"a": 1}]}, {"$and": [{"b": 2}]}) == {
        "$and": [{"a": 1}, {"b": 2}]
    }
