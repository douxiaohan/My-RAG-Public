"""FastAPI 问答接口（四段式返回）。

启动方式：:

    python -m legal_rag.api.server                        # 读取默认配置
    uvicorn legal_rag.api.server:create_app --factory    # 或作为 app 工厂运行

接口：
- ``POST /query``：``{"query": str, "filter": str|None, "top_k": int|None}``
  → 四段式结构 ``{conclusion, basis, evidence_sources, uncertainty}`` + 引用 + 路由。
- ``GET /health``：存活探针。

FastAPI/pydantic 为可选依赖（``pip install -e '.[api]'``），本模块顶层不 import，
仅当调用 :func:`create_app` 时才加载，缺依赖抛 :class:`ConfigError`。
"""

from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import RetrievalResult
from legal_rag.generation.generator import Answer
from legal_rag.router.rules import RouteDecision


def _build_processor():
    from legal_rag.retrieval.query_processor import QueryProcessor

    return QueryProcessor()


def build_retriever(settings: Any):
    """按配置组装两路召回（同 scripts/query.py）。"""
    from legal_rag.libs.embedding import EmbeddingFactory
    from legal_rag.libs.vectorstore import VectorStoreFactory
    from legal_rag.retrieval.dense import DenseRetriever
    from legal_rag.retrieval.hybrid import HybridSearch
    from legal_rag.retrieval.rrf import RRFFusion
    from legal_rag.retrieval.sparse import SparseRetriever

    embedding = EmbeddingFactory.create(settings.section("embedding"))
    store = VectorStoreFactory.create(settings.section("vectorstore"))
    dense = DenseRetriever(store=store, embedding=embedding)
    sparse = SparseRetriever()
    recall_k = int(settings.get("retrieval.top_k_recall", 50))
    final_k = int(settings.get("retrieval.top_k_final", 5))
    return HybridSearch(
        dense=dense,
        sparse=sparse,
        rrf=RRFFusion(k=float(settings.get("retrieval.rrf_k", 60))),
        top_k=final_k,
        dense_top_k=recall_k,
        sparse_top_k=recall_k,
    )


def build_reranker(settings: Any):
    from legal_rag.libs.reranker import RerankerFactory
    from legal_rag.retrieval.rerank import CoreReranker

    reranker = RerankerFactory.create(settings.section("reranker"))
    return CoreReranker(reranker=reranker, top_n=int(settings.get("retrieval.top_k_rerank", 10)))


def build_generator(settings: Any):
    from legal_rag.generation.generator import AnswerGenerator

    return AnswerGenerator.from_settings(settings)


def build_router():
    from legal_rag.router import Router

    return Router()


def build_answer_payload(ans: Answer, decision: RouteDecision) -> dict[str, Any]:
    """把生成结果与路由决策组装为四段式响应 dict。"""
    return {
        "query": ans.query,
        "conclusion": ans.conclusion,
        "basis": ans.basis,
        "evidence_sources": ans.evidence_sources,
        "uncertainty": ans.uncertainty,
        "citations": [c.to_dict() for c in ans.citations],
        "route": decision.to_dict(),
        "error": ans.error,
    }


def answer(
    settings: Any,
    query: str,
    *,
    filter_spec: str | dict | None = None,
    top_k: int | None = None,
    processor: Any = None,
    retriever: Any = None,
    reranker: Any = None,
    generator: Any = None,
    router: Any = None,
) -> dict[str, Any]:
    """纯问答链路：检索 → 路由 → 生成，返回四段式 dict（便于单测，不依赖 HTTP）。"""
    processor = processor or _build_processor()
    retriever = retriever or build_retriever(settings)
    reranker = reranker or build_reranker(settings)
    generator = generator or build_generator(settings)
    router = router or build_router()

    pq = processor.process(query, filter_spec=filter_spec)
    recall_k = int(settings.get("retrieval.top_k_recall", 50))
    rerank_n = int(settings.get("retrieval.top_k_rerank", 10))
    final_k = top_k or int(settings.get("retrieval.top_k_final", 5))

    candidates = retriever.search(query, top_k=recall_k, filters=pq.filters)
    reranked = reranker.rerank(query, candidates, rerank_n)
    final: list[RetrievalResult] = reranked[:final_k]

    decision = router.route(query)
    ans = generator.generate(query, final, top_k=final_k)
    return build_answer_payload(ans, decision)


def create_app(
    settings: Any = None,
    *,
    processor: Any = None,
    retriever: Any = None,
    reranker: Any = None,
    generator: Any = None,
    router: Any = None,
):
    """构建 FastAPI 应用（惰性导入 fastapi/pydantic）。"""
    try:
        from fastapi import FastAPI
        from pydantic import BaseModel
    except ImportError as e:  # noqa: F401
        raise ConfigError("缺少 fastapi/pydantic，请安装 [api] 依赖：pip install -e '.[api]'") from e

    if settings is None:
        from legal_rag.core.settings import load_settings

        settings = load_settings()

    class QueryRequest(BaseModel):
        query: str
        filter: str | None = None
        top_k: int | None = None

    app = FastAPI(title="法务 RAG 问答接口", version="0.1.0")

    @app.post("/query")
    def query_endpoint(req: QueryRequest) -> dict[str, Any]:
        return answer(
            settings,
            req.query,
            filter_spec=req.filter,
            top_k=req.top_k,
            processor=processor,
            retriever=retriever,
            reranker=reranker,
            generator=generator,
            router=router,
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


def main() -> int:
    """``python -m legal_rag.api.server`` 入口：加载配置并启动 uvicorn。"""
    import uvicorn

    from legal_rag.core.settings import load_settings

    settings = load_settings()
    port = int(settings.get("api.port", 8000))
    app = create_app(settings)
    uvicorn.run(app, host="127.0.0.1", port=port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
