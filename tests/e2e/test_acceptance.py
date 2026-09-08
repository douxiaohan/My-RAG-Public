"""J3 全链路验收：可运行 / 可配置 / 可替换 / 可观测 / 可审计。

以**真实组件**端到端串起五个验收轴（外部 LLM / 分词器 / embedding 替换为确定性
fake），作为项目收口的自动化验收。

五个验收轴对应五个测试（见 DEV_SPEC 6 阶段 J）：
- 可运行   —— Ingestion → Retrieval → 生成 → 四段式返回 全程可跑
- 可配置   —— Settings 从 YAML 加载、环境变量覆盖、provider/路径可配
- 可替换   —— 六类工厂注册表完整、未知 provider 报错、零依赖后端可实例化
- 可观测   —— Trace span → SQLite → Dashboard 视图；JSONL 桥接 trace_id
- 可审计   —— 查询/访问审计落库、哈希链可验证、越权拦截
"""

from __future__ import annotations

import json
import logging

import pytest

from legal_rag.core.errors import UnknownProviderError
from legal_rag.core.settings import load_settings
from legal_rag.core.types import Document
from legal_rag.dashboard.ingestion_view import list_ingestion_runs
from legal_rag.dashboard.trace_view import list_query_traces, trace_chain
from legal_rag.generation.generator import AnswerGenerator
from legal_rag.ingestion.bm25_indexer import BM25Indexer
from legal_rag.ingestion.chunker import DocumentChunker
from legal_rag.ingestion.cleaner import DocumentCleaner
from legal_rag.ingestion.dedup import FileDeduper
from legal_rag.ingestion.encoder import DenseEncoder, SparseEncoder
from legal_rag.ingestion.metadata import MetadataEnricher
from legal_rag.ingestion.pipeline import IngestionPipeline
from legal_rag.ingestion.upsert import VectorUpserter
from legal_rag.libs.embedding import EmbeddingFactory
from legal_rag.libs.embedding.mock import MockEmbedding
from legal_rag.libs.evaluator import EvaluatorFactory
from legal_rag.libs.llm import LLMFactory
from legal_rag.libs.reranker import RerankerFactory
from legal_rag.libs.splitter import SplitterFactory
from legal_rag.libs.vectorstore import VectorStoreFactory
from legal_rag.libs.vectorstore.memory import InMemoryVectorStore
from legal_rag.observability.logger import get_json_logger, span_sink
from legal_rag.observability.store import TraceStore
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

DOC_CONTENT = (
    "第一章 总则\n\n"
    "第二十一条 试用期解除规定。\n"
    "第二十二条 用人单位可以解除劳动合同。\n"
)


class _FourSectionLLM:
    def complete(self, messages, **kwargs):
        return RAW_FOUR_SECTION


def _tokenize(text: str) -> list[str]:
    # jieba 不可用时的确定性分词（中文整体作为一个词元）
    return [w for w in text.split() if w]


def _ingest(store: InMemoryVectorStore, emb: MockEmbedding) -> list:
    """走完整 Ingestion Pipeline（Load→Clean→Split→Enrich→Encode→Upsert）。"""

    def loader(path: str) -> Document:
        return Document(
            doc_id="doc-1", file_type="md", title="《劳动合同法》",
            content=DOC_CONTENT,
            metadata={"department": "法务部", "sensitive_level": 0},
        )

    pipeline = IngestionPipeline(
        loader=loader,
        cleaner=DocumentCleaner(),
        chunker=DocumentChunker(),
        enricher=MetadataEnricher(defaults={"department": "法务部", "sensitive_level": 0}),
        dense=DenseEncoder(embedding=emb),
        sparse=SparseEncoder(tokenizer=_tokenize),
        bm25=BM25Indexer(),
        upserter=VectorUpserter(store=store),
        deduper=FileDeduper(manifest_path=None),
    )
    _, chunks = pipeline.ingest_file("dummy.md")
    return chunks


def _build_service(store: InMemoryVectorStore, emb: MockEmbedding):
    audit = AuditLogger()
    svc = SecureQueryService(
        processor=QueryProcessor(tokenizer=_tokenize),
        retriever=HybridSearch(
            dense=DenseRetriever(store=store, embedding=emb),
            sparse=None,
            rrf=RRFFusion(),
            top_k=5, dense_top_k=10, sparse_top_k=10,
        ),
        reranker=None,
        llm=_FourSectionLLM(),
        router=Router(),
        permission=PermissionFilter(),
        audit=audit,
        recall_k=10, rerank_n=10, final_k=5,
    )
    return svc, audit


def _user(clearance=1, departments=("法务部",)) -> User:
    return User(user_id="u1", departments=list(departments), clearance_level=clearance)


# ---- 可运行 ----


def test_acceptance_runnable_full_chain():
    emb = MockEmbedding(dimension=8)
    store = InMemoryVectorStore()
    chunks = _ingest(store, emb)
    assert len(chunks) >= 1 and store.count() == len(chunks)

    svc, audit = _build_service(store, emb)
    resp = svc.query(_user(), "试用期解除")

    # 四段式 + 引用 + 路由 + trace_id
    assert set(resp) >= {
        "query", "conclusion", "basis", "evidence_sources", "uncertainty",
        "citations", "route", "trace_id",
    }
    assert resp["conclusion"] and resp["basis"]
    assert resp["route"]["question_type"] == "合同"
    # 引用来自刚摄取的真实 chunk
    assert resp["citations"], "应引用已摄取 chunk"
    cited_ids = {c["chunk_ids"][0] for c in resp["citations"]}
    assert cited_ids <= {c.chunk_id for c in chunks}


# ---- 可配置 ----


def test_acceptance_configurable_loads_yaml_and_env_override(monkeypatch, tmp_path):
    # 真实 config/settings.yaml：六类组件节 + provider
    s = load_settings()
    for sec in ("llm", "embedding", "reranker", "vectorstore", "splitter", "evaluator"):
        assert s.section(sec).get("provider"), f"配置节 {sec} 缺 provider"
    assert s.get("retrieval.top_k_recall")

    # 环境变量 LEGAL_RAG_CONFIG 覆盖配置路径（六类组件节需齐备以通过校验）
    alt = tmp_path / "alt.yaml"
    alt.write_text(
        "app:\n  name: alt\n"
        "llm:\n  provider: mock\n"
        "embedding:\n  provider: mock\n"
        "reranker:\n  provider: none\n"
        "vectorstore:\n  provider: memory\n"
        "splitter:\n  provider: recursive\n"
        "evaluator:\n  provider: legal\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LEGAL_RAG_CONFIG", str(alt))
    s2 = load_settings()
    assert s2.get("app.name") == "alt"
    assert s2.get("llm.provider") == "mock"


# ---- 可替换 ----


def test_acceptance_swappable_registries_complete():
    assert set(LLMFactory._registry) == {"openai_compatible", "azure", "ollama", "mock"}
    assert set(EmbeddingFactory._registry) == {"local_bge", "openai", "azure", "ollama", "mock"}
    assert set(RerankerFactory._registry) == {"cross_encoder", "llm", "none"}
    assert set(VectorStoreFactory._registry) == {"chromadb", "faiss", "memory"}
    assert set(SplitterFactory._registry) == {"structure", "recursive", "table", "fixed", "mock"}
    assert set(EvaluatorFactory._registry) == {"ragas", "legal", "mock"}


def test_acceptance_swappable_zero_dep_providers_instantiate():
    # 零依赖后端可实例化（切 provider = 不同具体类，无需装重依赖）
    assert type(LLMFactory.create({"provider": "mock"})).__name__ == "MockLLM"
    assert type(EmbeddingFactory.create({"provider": "mock", "dimension": 4})).__name__ == "MockEmbedding"
    assert type(RerankerFactory.create({"provider": "none"})).__name__ == "NoneReranker"
    assert type(VectorStoreFactory.create({"provider": "memory"})).__name__ == "InMemoryVectorStore"
    assert type(SplitterFactory.create({"provider": "recursive"})).__name__ != ""
    assert type(EvaluatorFactory.create({"provider": "legal"})).__name__ != ""


def test_acceptance_swappable_unknown_provider_fails_fast():
    with pytest.raises(UnknownProviderError):
        LLMFactory.create({"provider": "not-a-real-provider"})


# ---- 可观测 ----


def test_acceptance_observable_trace_to_dashboard_and_jsonl(tmp_path):
    emb = MockEmbedding(dimension=8)
    store = InMemoryVectorStore()
    _ingest(store, emb)
    svc, _ = _build_service(store, emb)

    spans: list[dict] = []
    set_default_sink(spans.append)
    try:
        resp = svc.query(_user(), "试用期解除")
    finally:
        set_default_sink(None)

    # trace 经 SQLite 落库 → Dashboard 视图结构化读取
    tstore = TraceStore(":memory:")
    tstore.insert_many(spans)
    qspans = tstore.query()
    traces = list_query_traces(qspans)
    assert len(traces) == 1 and traces[0].query == "试用期解除"
    chain = trace_chain([s for s in qspans if s.get("trace_id") == resp["trace_id"]])
    assert {c.name for c in chain} >= {"query", "process", "recall", "rrf", "filter+rerank", "generate"}

    # JSONL 桥接：span → JSON 事件，trace_id 顶置
    logger = get_json_logger("acceptance_json", path=tmp_path / "accept.jsonl")
    span_sink(logger)(spans[0])
    payload = json.loads((tmp_path / "accept.jsonl").read_text(encoding="utf-8").strip())
    assert payload["trace_id"] == resp["trace_id"]
    assert payload["span"]["name"]


# ---- 可审计 ----


def test_acceptance_auditable_query_access_and_block():
    emb = MockEmbedding(dimension=8)
    store = InMemoryVectorStore()
    _ingest(store, emb)
    # 追加一条越权 chunk（财务部 + 机密）
    restricted = _make_chunk_record(emb, "c-secret", "财务部报销制度（涉密）",
                                    department="财务部", sensitive_level=3)
    store.upsert([restricted])

    svc, audit = _build_service(store, emb)
    resp = svc.query(_user(clearance=1), "试用期解除")

    actions = [r.action for r in audit]
    assert "access" in actions and "query" in actions
    assert audit.verify_chain()  # append-only 哈希链不可篡改
    assert all(r.trace_id == resp["trace_id"] for r in audit)
    # 越权 chunk 不进引用
    cited = {c["chunk_ids"][0] for c in resp["citations"]}
    assert "c-secret" not in cited


def _make_chunk_record(emb: MockEmbedding, cid: str, content: str, **meta):
    from legal_rag.core.types import Chunk, ChunkRecord

    meta.setdefault("title", "《劳动合同法》")
    meta.setdefault("clause_no", "1")
    chunk = Chunk(chunk_id=cid, doc_id="doc-1", content=content, metadata=meta)
    return ChunkRecord(chunk=chunk, dense_vector=emb.embed_texts([content])[0])
