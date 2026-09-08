"""app.build_secure_query_service：生产级装配测试（mock providers，不触发真模型）。

验证从配置段能装配出带安全层的完整 ``SecureQueryService``，且 ``query()`` 走通
四段式返回结构。检索召回的真实验证由手动 E2E（真实 chromadb + 模型）承担。
"""

from __future__ import annotations

from legal_rag.app import build_secure_query_service
from legal_rag.core.settings import Settings
from legal_rag.security.service import SecureQueryService
from legal_rag.security.user import User

RAW_FOUR_SECTION = (
    "## 结论\n耕地保护由农业农村主管部门负责。\n"
    "## 依据\n《耕地保护和质量提升法》第二条。\n"
    "## 证据来源\n[1] 第二条\n"
    "## 不确定性说明\n以最新文本为准。\n"
)


class _FourSectionLLM:
    """确定性四段式 fake LLM（仅替换外部 LLM 依赖）。"""

    def complete(self, messages, **kwargs):
        return RAW_FOUR_SECTION


def _cfg() -> Settings:
    """全 mock providers 配置：不下载模型、不联网。"""
    return Settings(
        {
            "llm": {"provider": "mock"},
            "embedding": {"provider": "mock", "dimension": 8},
            "reranker": {"provider": "none"},
            "vectorstore": {"provider": "memory"},
            "retrieval": {"top_k_recall": 10, "top_k_rerank": 10, "top_k_final": 5, "rrf_k": 60},
        }
    )


def _build():
    svc = build_secure_query_service(_cfg())
    svc.llm = _FourSectionLLM()  # mock LLM 只回显、非四段式 → 替换为确定性 fake
    return svc


def test_build_returns_secure_query_service_with_safe_components():
    svc = _build()
    assert isinstance(svc, SecureQueryService)
    assert type(svc.retriever).__name__ == "HybridSearch"
    assert type(svc.reranker).__name__ == "NoneReranker"  # 底层 BaseReranker，非 CoreReranker
    assert svc.permission is not None  # 安全层已接（PermissionFilter 默认实现）
    assert svc.redactor is not None
    assert svc.audit is not None


def test_query_via_builder_returns_four_section_structure():
    svc = _build()
    resp = svc.query(User(user_id="u1", departments=[], clearance_level=3), "耕地保护由哪个部门负责")
    assert set(resp) >= {
        "query", "conclusion", "basis", "evidence_sources", "uncertainty",
        "citations", "route", "trace_id", "error",
    }
    assert resp["conclusion"] != ""
    assert resp["trace_id"]
    assert resp["error"] is None


def test_query_usage_persists_to_query_trace_db(tmp_path):
    """QA 页问答 → default sink 落 SQLite → Query 追踪页可读到（真实 UI 的无网验证）。

    与 src/legal_rag/dashboard/pages/03_query_trace.py::main 的读法完全一致：
    load_spans(db) → list_query_traces(spans)。此前 trace 页恒空，根因是真实入口
    从未把 default sink 接上（只接在 acceptance 脚本）。本测试固定该契约。
    """
    from legal_rag.dashboard.metrics import load_spans
    from legal_rag.dashboard.trace_view import list_query_traces
    from legal_rag.observability import trace as trace_mod
    from legal_rag.observability.store import sqlite_span_sink
    from legal_rag.observability.trace import set_default_sink

    db = tmp_path / "trace.db"
    svc = _build()
    prev = trace_mod._default_sink  # noqa: SLF001
    set_default_sink(sqlite_span_sink(db))
    try:
        resp = svc.query(User(user_id="u1", departments=[], clearance_level=3), "耕地保护由哪个部门负责")
    finally:
        set_default_sink(prev)

    assert resp["error"] is None
    traces = list_query_traces(load_spans(str(db)))
    assert len(traces) == 1
    assert traces[0].trace_id == resp["trace_id"]
    assert traces[0].query == "耕地保护由哪个部门负责"
    assert traces[0].status == "ok"
