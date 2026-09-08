"""应用装配：从配置构建生产级组件（面向交互界面 / 服务端）。

目前提供唯一入口 :func:`build_secure_query_service`——从 ``config/settings.yaml``
装配一条**带安全层**的完整问答链路（``SecureQueryService``：检索 + 三层权限 +
版本过滤 + 脱敏 + 审计），供 Streamlit 问答页等交互入口复用。

与 ``scripts/query.py`` / ``api/server.py`` 的区别：后两者只拼「检索 + 生成」纯链路，
不含权限 / 审计 / 脱敏；本模块补上这些生产要素。
"""

from __future__ import annotations

from legal_rag.core.settings import Settings
from legal_rag.security.service import SecureQueryService, default_version_filter


def build_secure_query_service(
    settings: Settings | None = None,
) -> SecureQueryService:
    """从配置装配带安全层的完整问答服务（惰性导入重依赖）。

    重依赖（embedding 模型 / reranker 模型 / LLM SDK / chromadb）均在函数内延迟导入，
    缺依赖时由各 ``Factory.create`` 抛 :class:`ConfigError`；本函数不 import settings
    之外的任何重依赖。
    """
    if settings is None:
        from legal_rag.core.settings import load_settings

        settings = load_settings()

    # 六类可插拔组件：统一经 Factory 从配置段创建（provider 由 settings 决定）
    from legal_rag.libs.embedding import EmbeddingFactory
    from legal_rag.libs.llm import LLMFactory
    from legal_rag.libs.reranker import RerankerFactory
    from legal_rag.libs.vectorstore import VectorStoreFactory

    # 检索链路组件
    from legal_rag.retrieval.dense import DenseRetriever
    from legal_rag.retrieval.hybrid import HybridSearch
    from legal_rag.retrieval.query_processor import QueryProcessor
    from legal_rag.retrieval.rrf import RRFFusion
    from legal_rag.retrieval.sparse import SparseRetriever
    from legal_rag.router import Router

    # 安全层默认实现
    from legal_rag.security.audit import AuditLogger
    from legal_rag.security.permission import PermissionFilter
    from legal_rag.security.redactor import Redactor

    # ---- 超参（与 scripts/query.py 读取键一致，缺省同默认值） ----
    recall_k = int(settings.get("retrieval.top_k_recall", 50))
    rerank_n = int(settings.get("retrieval.top_k_rerank", 10))
    final_k = int(settings.get("retrieval.top_k_final", 5))
    rrf_k = float(settings.get("retrieval.rrf_k", 60))

    embedding = EmbeddingFactory.create(settings.section("embedding"))
    store = VectorStoreFactory.create(settings.section("vectorstore"))
    dense = DenseRetriever(store=store, embedding=embedding)
    # 独立进程未持久化 BM25 索引时稀疏路为空（降级为 dense-only，见 scripts/query.py）
    sparse = SparseRetriever()
    retriever = HybridSearch(
        dense=dense,
        sparse=sparse,
        rrf=RRFFusion(k=rrf_k),
        top_k=final_k,
        dense_top_k=recall_k,
        sparse_top_k=recall_k,
    )

    reranker = RerankerFactory.create(settings.section("reranker"))
    llm = LLMFactory.create(settings.section("llm"))

    return SecureQueryService(
        processor=QueryProcessor(),
        retriever=retriever,
        reranker=reranker,
        llm=llm,
        router=Router(),
        permission=PermissionFilter(),
        version_filter=default_version_filter,  # 丢弃「废止」版本
        redactor=Redactor(),
        audit=AuditLogger(),
        recall_k=recall_k,
        rerank_n=rerank_n,
        final_k=final_k,
    )


__all__ = ["SecureQueryService", "build_secure_query_service"]
