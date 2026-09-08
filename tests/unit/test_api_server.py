"""E5 FastAPI 问答接口（server.py + 四段式返回）测试。

fastapi/pydantic 未安装时，通过 monkeypatch 注入 fake 模块验证路由与四段式返回；
纯函数（build_answer_payload / answer）不依赖 HTTP 层，直接单测。
"""

from __future__ import annotations

import importlib.util
import sys
import types

import pytest

from legal_rag.api import server
from legal_rag.core.errors import ConfigError
from legal_rag.core.settings import Settings
from legal_rag.core.types import RetrievalResult
from legal_rag.generation.generator import Answer
from legal_rag.router.rules import RouteDecision


def _mock_settings() -> Settings:
    return Settings(
        {
            "embedding": {"provider": "mock", "dimension": 8},
            "vectorstore": {"provider": "memory", "collection": "c"},
            "reranker": {"provider": "none"},
            "retrieval": {"top_k_recall": 50, "top_k_rerank": 10, "top_k_final": 5, "rrf_k": 60},
        }
    )


class _Proc:
    def process(self, query, filter_spec=None):
        return types.SimpleNamespace(filters={})


class _Retriever:
    def search(self, query, top_k, filters=None):
        return [RetrievalResult(chunk_id=f"c{i}", doc_id="d", content=str(i), score=1.0) for i in range(top_k)]


class _Reranker:
    def rerank(self, query, candidates, top_n):
        return candidates[:top_n]


class _Gen:
    def generate(self, query, candidates, top_k=None):
        return Answer(
            query=query,
            conclusion="可以解除。",
            basis="第X条 ...",
            evidence_sources="[1] 出处",
            uncertainty="需复核。",
            citations=[],
        )


class _Router:
    def route(self, query, **ctx):
        return RouteDecision(question_type="合同", collections=["contracts"], source="rules", confidence=0.7)


# ---- 纯函数 ----


def test_build_answer_payload_four_sections():
    ans = Answer(query="q", conclusion="c", basis="b", evidence_sources="s", uncertainty="u")
    d = RouteDecision(question_type="合同", collections=["contracts"], source="rules", confidence=0.7)
    payload = server.build_answer_payload(ans, d)
    assert payload["conclusion"] == "c"
    assert payload["basis"] == "b"
    assert payload["evidence_sources"] == "s"
    assert payload["uncertainty"] == "u"
    assert payload["route"]["question_type"] == "合同"
    assert payload["citations"] == []
    assert payload["error"] is None


def test_answer_orchestrates_four_section_response():
    out = server.answer(
        _mock_settings(),
        "合同违约",
        processor=_Proc(),
        retriever=_Retriever(),
        reranker=_Reranker(),
        generator=_Gen(),
        router=_Router(),
    )
    assert out["conclusion"] == "可以解除。"
    assert out["basis"] == "第X条 ..."
    assert out["evidence_sources"] == "[1] 出处"
    assert out["uncertainty"] == "需复核。"
    assert out["route"]["question_type"] == "合同"


# ---- FastAPI 层（fake 注入） ----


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


def test_create_app_registers_routes_and_returns_four_sections(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastapi", types.SimpleNamespace(FastAPI=_FakeFastAPI))
    monkeypatch.setitem(sys.modules, "pydantic", types.SimpleNamespace(BaseModel=_BaseModel))

    app = server.create_app(
        _mock_settings(),
        processor=_Proc(),
        retriever=_Retriever(),
        reranker=_Reranker(),
        generator=_Gen(),
        router=_Router(),
    )
    assert ("GET", "/health") in app.routes
    assert ("POST", "/query") in app.routes

    req = _BaseModel(query="合同违约", filter=None, top_k=None)
    resp = app.routes[("POST", "/query")](req)
    assert resp["conclusion"] == "可以解除。"
    assert resp["route"]["question_type"] == "合同"
    assert set(resp) >= {"query", "conclusion", "basis", "evidence_sources", "uncertainty", "citations", "route"}


def test_create_app_raises_config_error_when_fastapi_missing(monkeypatch):
    if importlib.util.find_spec("fastapi") is not None:
        pytest.skip("fastapi 已安装")
    monkeypatch.delitem(sys.modules, "fastapi", raising=False)
    with pytest.raises(ConfigError):
        server.create_app(_mock_settings())
