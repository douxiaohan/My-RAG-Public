"""J1 E2E：API 问答全链路 + 安全问答（真实组件编排，仅替换外部 LLM / 分词器）。

与单测的区别：这里用**真实**的 QueryProcessor / DenseRetriever / HybridSearch /
RRFFusion / CoreReranker / EvidenceAligner / Router / PermissionFilter / AuditLogger /
Redactor / TraceContext，端到端走完整链路；仅 LLM（离线不可用）与分词器（jieba
未安装）替换为确定性 fake。
"""

from __future__ import annotations

import sys
import types

import pytest

from legal_rag.api import server
from legal_rag.core.settings import Settings
from legal_rag.core.types import Chunk, ChunkRecord
from legal_rag.generation.generator import AnswerGenerator
from legal_rag.libs.embedding.mock import MockEmbedding
from legal_rag.libs.reranker.none import NoneReranker
from legal_rag.libs.vectorstore.memory import InMemoryVectorStore
from legal_rag.observability.trace import set_default_sink
from legal_rag.retrieval.dense import DenseRetriever
from legal_rag.retrieval.hybrid import HybridSearch
from legal_rag.retrieval.query_processor import QueryProcessor
from legal_rag.retrieval.rrf import RRFFusion
from legal_rag.router import Router
from legal_rag.security.audit import AuditLogger
from legal_rag.security.permission import PermissionFilter
from legal_rag.security.service import SecureQueryService
from legal_rag.security.user import User

RAW_FOUR_SECTION = (
    "## 结论\n试用期解除需依法定程序。\n"
    "## 依据\n《劳动合同法》第二十一条 试用期解除规定。\n"
    "## 证据来源\n[1] 《劳动合同法》第21条\n"
    "## 不确定性说明\n具体以最新司法解释为准。\n"
)


class _FourSectionLLM:
    """确定性四段式 fake LLM（仅替换外部 LLM 依赖）。"""

    def complete(self, messages, **kwargs):
        return RAW_FOUR_SECTION


def _tokenize(text: str) -> list[str]:
    # jieba 不可用时的确定性分词：按空白切分（中文整体作为一个词元）
    return [w for w in text.split() if w]


def _chunk(cid, content, **meta):
    base = {"department": "", "sensitive_level": 0, "title": "《劳动合同法》"}
    base.update(meta)
    return Chunk(chunk_id=cid, doc_id=f"doc-{cid}", content=content, metadata=base)


def _build_store():
    """构建内存向量库并写入 3 个 chunk（2 公开 + 1 涉密跨部门）。"""
    emb = MockEmbedding(dimension=8)
    store = InMemoryVectorStore()
    chunks = [
        _chunk("c1", "第二十一条 试用期解除规定。", clause_no="21"),
        _chunk("c2", "第三十九条 用人单位可以解除劳动合同。", clause_no="39"),
        _chunk("c3", "财务部报销制度（涉密）。", department="财务部", sensitive_level=3, clause_no="1"),
    ]
    store.upsert(
        [ChunkRecord(chunk=c, dense_vector=emb.embed_texts([c.content])[0]) for c in chunks]
    )
    return store, emb


def _build_hybrid(store, emb):
    return HybridSearch(
        dense=DenseRetriever(store=store, embedding=emb),
        sparse=None,  # 空 BM25 索引，稀疏路降级为空
        rrf=RRFFusion(),
        top_k=5,
        dense_top_k=10,
        sparse_top_k=10,
    )


def _build_service(store, emb):
    audit = AuditLogger()
    svc = SecureQueryService(
        processor=QueryProcessor(tokenizer=_tokenize),
        retriever=_build_hybrid(store, emb),
        reranker=None,
        llm=_FourSectionLLM(),
        router=Router(),
        permission=PermissionFilter(),
        audit=audit,
        recall_k=10,
        rerank_n=10,
        final_k=5,
    )
    return svc, audit


def _user(clearance=1, departments=("法务部",)) -> User:
    return User(user_id="u1", departments=list(departments), clearance_level=clearance)


# ---- 安全问答全链路（真实组件） ----


def test_secure_query_full_chain_four_sections():
    svc, _ = _build_service(*_build_store())
    resp = svc.query(_user(), "试用期解除")
    assert set(resp) >= {
        "query", "conclusion", "basis", "evidence_sources", "uncertainty",
        "citations", "route", "trace_id",
    }
    assert resp["conclusion"] != ""
    assert resp["basis"] != ""
    assert resp["trace_id"]
    assert resp["route"]["question_type"] == "合同"
    assert resp["route"]["collections"] == ["contracts"]


def test_secure_query_writes_trace_spans():
    svc, _ = _build_service(*_build_store())
    spans: list[dict] = []
    set_default_sink(spans.append)
    try:
        resp = svc.query(_user(), "试用期解除")
    finally:
        set_default_sink(None)
    names = {s["name"] for s in spans}
    assert {"query", "process", "recall", "rrf", "filter+rerank", "generate"} <= names
    assert all(s["trace_id"] == resp["trace_id"] for s in spans)
    assert all(s["type"] == "query" for s in spans)


def test_secure_query_writes_audit_records():
    svc, audit = _build_service(*_build_store())
    resp = svc.query(_user(), "试用期解除")
    actions = [r.action for r in audit]
    assert "access" in actions and "query" in actions
    assert audit.verify_chain()
    assert all(r.trace_id == resp["trace_id"] for r in audit)


def test_permission_blocks_restricted_chunk():
    svc, audit = _build_service(*_build_store())
    # clearance=1 的用户看不到 sensitive_level=3 的财务 chunk（c3）
    resp = svc.query(_user(clearance=1), "试用期解除")
    cited = {c["chunk_ids"][0] for c in resp["citations"]}
    assert "c3" not in cited
    assert cited  # 公开 chunk 仍可召回
    # 高密级 + 财务部门用户可见 c3（证明 c3 本身可检索，是被权限而非相关性挡下）
    svc2, _ = _build_service(*_build_store())
    resp2 = svc2.query(_user(clearance=3, departments=("财务部",)), "报销制度")
    cited2 = {c["chunk_ids"][0] for c in resp2["citations"]}
    assert "c3" in cited2


# ---- API 层全链路（真实组件 + fake HTTP 层） ----


def _api_settings() -> Settings:
    return Settings(
        {"retrieval": {"top_k_recall": 10, "top_k_rerank": 10, "top_k_final": 5, "rrf_k": 60}}
    )


def test_api_answer_full_chain():
    store, emb = _build_store()
    out = server.answer(
        _api_settings(),
        "试用期解除",
        processor=QueryProcessor(tokenizer=_tokenize),
        retriever=_build_hybrid(store, emb),
        reranker=NoneReranker(),
        generator=AnswerGenerator(llm=_FourSectionLLM()),
        router=Router(),
    )
    assert set(out) >= {
        "query", "conclusion", "basis", "evidence_sources", "uncertainty", "citations", "route",
    }
    assert out["conclusion"] != ""
    assert out["route"]["question_type"] == "合同"
    assert len(out["citations"]) >= 1
    assert out["error"] is None


class _FakeFastAPI:
    def __init__(self, **kw):
        self.routes = {}

    def post(self, path):
        def deco(fn):
            self.routes[("POST", path)] = fn
            return fn

        return deco

    def get(self, path):
        def deco(fn):
            self.routes[("GET", path)] = fn
            return fn

        return deco


class _BaseModel:
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)


def test_api_http_endpoint_serves_real_components(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastapi", types.SimpleNamespace(FastAPI=_FakeFastAPI))
    monkeypatch.setitem(sys.modules, "pydantic", types.SimpleNamespace(BaseModel=_BaseModel))

    store, emb = _build_store()
    app = server.create_app(
        _api_settings(),
        processor=QueryProcessor(tokenizer=_tokenize),
        retriever=_build_hybrid(store, emb),
        reranker=NoneReranker(),
        generator=AnswerGenerator(llm=_FourSectionLLM()),
        router=Router(),
    )
    assert ("GET", "/health") in app.routes
    assert ("POST", "/query") in app.routes
    assert app.routes[("GET", "/health")]() == {"status": "ok"}

    resp = app.routes[("POST", "/query")](_BaseModel(query="试用期解除", filter=None, top_k=None))
    assert resp["conclusion"] != ""
    assert resp["route"]["question_type"] == "合同"


# ---- 真实 FastAPI + TestClient（回归：局部 QueryRequest + future annotations 会 422/500） ----


def test_api_live_http_post_query_real_fastapi():
    """真 FastAPI + TestClient POST /query：锁住 body schema 解析回归。

    历史 bug：QueryRequest 定义在 create_app() 内，模块又有 ``from __future__
    import annotations``，FastAPI 把注解字符串化成 ForwardRef('QueryRequest')，
    解析失败 → POST /query 报 422 ``query.req``、openapi 500。这里用真 FastAPI
    走完整 body 校验，确保请求体模型被正确解析。
    """
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    store, emb = _build_store()
    app = server.create_app(
        _api_settings(),
        processor=QueryProcessor(tokenizer=_tokenize),
        retriever=_build_hybrid(store, emb),
        reranker=NoneReranker(),
        generator=AnswerGenerator(llm=_FourSectionLLM()),
        router=Router(),
    )
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    resp = client.post("/query", json={"query": "试用期解除"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["conclusion"] != ""
    assert body["route"]["question_type"] == "合同"
    assert body["error"] is None
