"""acceptance.py：全链路验收脚本（J3，离线可跑）。

用真实组件离线跑通五个验收轴并打印清单，任一失败退出码 1：

    python scripts/acceptance.py

五个验收轴（见 DEV_SPEC 6 阶段 J）：
- 可运行   Ingestion → Retrieval → 生成 → 四段式返回
- 可配置   Settings 从 YAML 加载、六类组件节 + provider
- 可替换   六类工厂注册表完整、未知 provider 快速失败
- 可观测   Trace span 打点 + SQLite 落库 + Dashboard 视图可读
- 可审计   查询/访问审计落库、哈希链可验证

仅替换外部依赖（LLM / 分词器 / embedding）为确定性 fake，其余全用真实组件。
"""

from __future__ import annotations

import sys
from pathlib import Path

# 让脚本可独立运行：把 src 加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_rag.core.errors import UnknownProviderError  # noqa: E402
from legal_rag.core.settings import load_settings  # noqa: E402
from legal_rag.core.types import Chunk, ChunkRecord, Document  # noqa: E402
from legal_rag.dashboard.trace_view import list_query_traces  # noqa: E402
from legal_rag.ingestion.bm25_indexer import BM25Indexer  # noqa: E402
from legal_rag.ingestion.chunker import DocumentChunker  # noqa: E402
from legal_rag.ingestion.cleaner import DocumentCleaner  # noqa: E402
from legal_rag.ingestion.dedup import FileDeduper  # noqa: E402
from legal_rag.ingestion.encoder import DenseEncoder, SparseEncoder  # noqa: E402
from legal_rag.ingestion.metadata import MetadataEnricher  # noqa: E402
from legal_rag.ingestion.pipeline import IngestionPipeline  # noqa: E402
from legal_rag.ingestion.upsert import VectorUpserter  # noqa: E402
from legal_rag.libs.embedding import EmbeddingFactory  # noqa: E402
from legal_rag.libs.embedding.mock import MockEmbedding  # noqa: E402
from legal_rag.libs.evaluator import EvaluatorFactory  # noqa: E402
from legal_rag.libs.llm import LLMFactory  # noqa: E402
from legal_rag.libs.reranker import RerankerFactory  # noqa: E402
from legal_rag.libs.splitter import SplitterFactory  # noqa: E402
from legal_rag.libs.vectorstore import VectorStoreFactory  # noqa: E402
from legal_rag.libs.vectorstore.memory import InMemoryVectorStore  # noqa: E402
from legal_rag.observability.store import TraceStore  # noqa: E402
from legal_rag.observability.trace import set_default_sink  # noqa: E402
from legal_rag.retrieval.dense import DenseRetriever  # noqa: E402
from legal_rag.retrieval.hybrid import HybridSearch  # noqa: E402
from legal_rag.retrieval.query_processor import QueryProcessor  # noqa: E402
from legal_rag.retrieval.rrf import RRFFusion  # noqa: E402
from legal_rag.router import Router  # noqa: E402
from legal_rag.security.audit import AuditLogger  # noqa: E402
from legal_rag.security.permission import PermissionFilter  # noqa: E402
from legal_rag.security.service import SecureQueryService  # noqa: E402
from legal_rag.security.user import User  # noqa: E402

RAW_FOUR_SECTION = (
    "## 结论\n试用期解除需依法定程序。\n"
    "## 依据\n《劳动合同法》第二十一条 试用期解除规定。\n"
    "## 证据来源\n[1] 《劳动合同法》第21条\n"
    "## 不确定性说明\n具体以最新司法解释为准。\n"
)


class _FourSectionLLM:
    def complete(self, messages, **kwargs):
        return RAW_FOUR_SECTION


def _tokenize(text: str) -> list[str]:
    return [w for w in text.split() if w]


def _build_chain():
    """构建并返回 (service, audit, store, spans_sink)。"""
    emb = MockEmbedding(dimension=8)
    store = InMemoryVectorStore()

    def loader(path: str) -> Document:
        return Document(
            doc_id="doc-1", file_type="md", title="《劳动合同法》",
            content="第一章 总则\n\n第二十一条 试用期解除规定。\n第二十二条 用人单位可以解除劳动合同。\n",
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
    pipeline.ingest_file("dummy.md")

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
    return svc, audit, store, emb


def _check_swappable_registries() -> None:
    expected = {
        "llm": (LLMFactory, {"openai_compatible", "azure", "ollama", "mock"}),
        "embedding": (EmbeddingFactory, {"local_bge", "openai", "azure", "ollama", "mock"}),
        "reranker": (RerankerFactory, {"cross_encoder", "llm", "none"}),
        "vectorstore": (VectorStoreFactory, {"chromadb", "faiss", "memory"}),
        "splitter": (SplitterFactory, {"structure", "recursive", "table", "fixed", "mock"}),
        "evaluator": (EvaluatorFactory, {"ragas", "legal", "mock"}),
    }
    for name, (factory, providers) in expected.items():
        assert set(factory._registry) == providers, f"{name} 注册表与文档不一致"
    try:
        LLMFactory.create({"provider": "not-a-real-provider"})
        raise AssertionError("未知 provider 应抛出 UnknownProviderError")
    except UnknownProviderError:
        pass


def main() -> int:
    svc, audit, store, emb = _build_chain()
    user = User(user_id="u1", departments=["法务部"], clearance_level=1)

    checks: list[tuple[str, object]] = []

    # 可运行
    checks.append(("可运行", lambda: svc.query(user, "试用期解除")["conclusion"]))

    # 可配置
    def _configurable():
        s = load_settings()
        for sec in ("llm", "embedding", "reranker", "vectorstore", "splitter", "evaluator"):
            assert s.section(sec).get("provider")

    checks.append(("可配置", _configurable))

    # 可替换
    checks.append(("可替换", _check_swappable_registries))

    # 可观测
    def _observable():
        spans: list[dict] = []
        set_default_sink(spans.append)
        try:
            resp = svc.query(user, "试用期解除")
        finally:
            set_default_sink(None)
        assert len(spans) >= 6  # query + 5 阶段
        tstore = TraceStore(":memory:")
        tstore.insert_many(spans)
        assert list_query_traces(tstore.query())[0].query == "试用期解除"
        return resp

    checks.append(("可观测", _observable))

    # 可审计
    def _auditable():
        resp = svc.query(user, "试用期解除")
        mine = [r for r in audit if r.trace_id == resp["trace_id"]]
        actions = [r.action for r in mine]
        assert "access" in actions and "query" in actions
        assert audit.verify_chain()

    checks.append(("可审计", _auditable))

    failed = 0
    for name, fn in checks:
        try:
            fn()
            print(f"[PASS] {name}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"[FAIL] {name} - {e}")

    print(f"\n全链路验收: {'通过' if failed == 0 else f'{failed} 项失败'} "
          f"({'/'.join(n for n, _ in checks)})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
