"""DEV_SPEC_test.md §6 P0 测试用例集合（TC-P0-01..05 + TC-P1-02）。

与 ``tests/unit`` 的差异：本文件走**真实装配**——真实 FastAPI/httpx 请求、真实摄取
管道解析磁盘样例文件、真实安全服务工厂、真实 Chroma 本地实例。全部离线（mock
embedding/LLM + 内存/临时向量库），无网络、无模型下载。

每条测试以 ``test_p0_XX_...`` 命名，直接映射 DEV_SPEC_test.md 的 TC 编号。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from legal_rag.core.types import RetrievalResult
from legal_rag.router.rules import RouteDecision

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[2]
_SAMPLE_HTML = Path(__file__).resolve().parents[1] / "fixtures" / "files" / "sample.html"

RAW_FOUR_SECTION = (
    "## 结论\n可解除劳动合同。\n"
    "## 依据\n第20条 试用期解除规定。\n"
    "## 证据来源\n[1] 引用\n"
    "## 不确定性说明\n需法务复核。\n"
)


# ---- 注入 HTTP/检索链路的确定性 fake（仅替换外部依赖） ----


class _Proc:
    def process(self, query, filter_spec=None):
        return SimpleNamespace(filters={})


class _Retriever:
    def search(self, query, top_k, filters=None):
        return [
            RetrievalResult(chunk_id=f"c{i}", doc_id="d", content=f"片段{i}",
                            score=0.9, metadata={})
            for i in range(top_k)
        ]


class _Reranker:
    def rerank(self, query, candidates, top_n):
        return candidates[:top_n]


class _Gen:
    def generate(self, query, candidates, top_k=None):
        from legal_rag.generation.generator import Answer

        return Answer(
            query=query, conclusion="可解除。", basis="第X条 ...",
            evidence_sources="[1] 出处", uncertainty="需复核。", citations=[],
        )


class _Router:
    def route(self, query, **ctx):
        return RouteDecision(question_type="合同", collections=["contracts"],
                             source="rules", confidence=0.7)


class _FourSectionLLM:
    def complete(self, messages, **kwargs):
        return RAW_FOUR_SECTION


def _load_script(name: str):
    """按文件名加载 ``scripts/<name>.py``（scripts 非包，用 importlib 独立加载）。"""
    spec = importlib.util.spec_from_file_location(
        f"legal_rag_{name}_p0", _REPO / "scripts" / f"{name}.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- P0 用例 ----


def test_p0_01_query_api_returns_four_section(test_settings):
    """TC-P0-01：真实 FastAPI + httpx ASGI 请求 POST /query，返回四段式结构。"""
    from fastapi.testclient import TestClient

    from legal_rag.api import server

    app = server.create_app(
        test_settings,
        processor=_Proc(),
        retriever=_Retriever(),
        reranker=_Reranker(),
        generator=_Gen(),
        router=_Router(),
    )
    client = TestClient(app)
    resp = client.post("/query", json={"query": "合同 违约"})
    assert resp.status_code == 200
    body = resp.json()
    assert set(body) >= {
        "query", "conclusion", "basis", "evidence_sources", "uncertainty",
        "citations", "route", "error",
    }
    assert body["conclusion"] != ""


def test_p0_02_query_cli_returns_scored_snippets(test_settings):
    """TC-P0-02：scripts/query.query 直接调用，返回带分数与文本片段的结果列表。"""
    query_mod = _load_script("query")
    out = query_mod.query(
        test_settings, "合同违约",
        processor=_Proc(), retriever=_Retriever(), reranker=_Reranker(),
    )
    assert len(out) == 5  # top_k_final = 5
    assert all(r.score > 0 and r.content for r in out)


def test_p0_03_ingest_small_sample_file(test_settings, tmp_path):
    """TC-P0-03：摄取磁盘样例 HTML，管道跑通且无错误、manifest 去重生效。"""
    ingest_mod = _load_script("ingest")
    manifest = tmp_path / "manifest.json"
    pipeline = ingest_mod.build_pipeline(test_settings, manifest_path=str(manifest))
    report = pipeline.run([str(_SAMPLE_HTML)])

    assert report.ingested, "应成功摄取样例文件"
    assert report.errors == []
    assert report.chunks > 0

    # 再次运行：内容寻址去重 → 跳过（manifest 已记录）
    report2 = pipeline.run([str(_SAMPLE_HTML)])
    assert report2.ingested == []
    assert report2.skipped == [str(_SAMPLE_HTML)]


def test_p0_04_secure_service_permission_and_audit(test_settings, trace_db):
    """TC-P0-04：build_secure_query_service 真实装配 + 审计落库（trace_db）。"""
    from legal_rag.app import build_secure_query_service
    from legal_rag.observability.trace import set_default_sink
    from legal_rag.security.user import User

    svc = build_secure_query_service(test_settings)
    svc.llm = _FourSectionLLM()  # mock LLM 只回显，替换为确定性四段式

    # 审计/Trace 落库（与 Dashboard 追踪页读同一契约）
    import legal_rag.observability.trace as trace_mod

    prev = trace_mod._default_sink  # noqa: SLF001
    set_default_sink(trace_db.insert)
    try:
        resp = svc.query(User(user_id="u1", departments=[], clearance_level=3), "耕地保护由谁负责")
    finally:
        set_default_sink(prev)

    assert set(resp) >= {"query", "conclusion", "basis", "evidence_sources", "uncertainty"}
    assert resp["error"] is None
    # 审计：access（检索了哪些 chunk）+ query（问题+答案）至少各一条
    actions = [r.action for r in svc.audit]
    assert "query" in actions and "access" in actions
    # trace 落 SQLite
    assert trace_db.count() > 0


def test_p0_05_health_endpoint(test_settings):
    """TC-P0-05：真实 FastAPI GET /health 返回 {"status":"ok"}。"""
    from fastapi.testclient import TestClient

    from legal_rag.api import server

    client = TestClient(server.create_app(test_settings))
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


# ---- P1 补充：真实 Chroma 持久化 roundtrip（DEV_SPEC_test.md §5 覆盖空白） ----


def test_p1_02_vectorstore_persistence(chromadb_local):
    """TC-P1-02：真实 Chroma 本地实例写入/读回/filter 生效。"""
    from legal_rag.core.types import Chunk, ChunkRecord

    def _rec(cid, doc_id, text, vec, dept):
        return ChunkRecord(
            chunk=Chunk(chunk_id=cid, doc_id=doc_id, content=text,
                        metadata={"department": dept}),
            dense_vector=vec,
        )

    store = chromadb_local
    store.upsert([
        _rec("c1", "d1", "耕地", [1.0, 0.0], "法务部"),
        _rec("c2", "d2", "财务", [0.0, 1.0], "财务部"),
    ])
    assert store.count() == 2

    results = store.query([1.0, 0.1], top_k=2, filters={"department": "法务部"})
    assert [r.chunk_id for r in results] == ["c1"]

    assert [r.chunk.content for r in store.get_by_ids(["c2"])] == ["财务"]
