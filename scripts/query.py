"""query.py：检索查询脚本入口（CLI + verbose 输出）。

用法示例：:

    python scripts/query.py "合同违约如何处理" --filter "department=法务部" -v
    python scripts/query.py --query "劳动法 试用期" --top-k 5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 让脚本可独立运行：把 src 加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_rag.core.settings import Settings, load_settings  # noqa: E402
from legal_rag.core.types import RetrievalResult  # noqa: E402
from legal_rag.retrieval.dense import DenseRetriever  # noqa: E402
from legal_rag.retrieval.hybrid import HybridSearch  # noqa: E402
from legal_rag.retrieval.query_processor import QueryProcessor  # noqa: E402
from legal_rag.retrieval.rerank import CoreReranker  # noqa: E402
from legal_rag.retrieval.rrf import RRFFusion  # noqa: E402
from legal_rag.retrieval.sparse import SparseRetriever  # noqa: E402


def build_processor() -> QueryProcessor:
    return QueryProcessor()


def build_retriever(settings: Settings) -> HybridSearch:
    """按配置组装两路召回（dense 从 config 建；sparse 独立进程为空，见模块 docstring）。"""
    from legal_rag.libs.embedding import EmbeddingFactory
    from legal_rag.libs.vectorstore import VectorStoreFactory

    embedding = EmbeddingFactory.create(settings.section("embedding"))
    store = VectorStoreFactory.create(settings.section("vectorstore"))
    dense = DenseRetriever(store=store, embedding=embedding)
    sparse = SparseRetriever()  # 独立进程 BM25 索引未持久化，稀疏路为空（降级为 dense-only）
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


def build_reranker(settings: Settings) -> CoreReranker:
    from legal_rag.libs.reranker import RerankerFactory

    reranker = RerankerFactory.create(settings.section("reranker"))
    return CoreReranker(reranker=reranker, top_n=int(settings.get("retrieval.top_k_rerank", 10)))


def query(
    settings: Settings,
    text: str,
    filter_spec: str | dict | None = None,
    top_k: int | None = None,
    processor: QueryProcessor | None = None,
    retriever: HybridSearch | None = None,
    reranker: CoreReranker | None = None,
) -> list[RetrievalResult]:
    """完整检索链：QueryProcessor → HybridSearch → CoreReranker。"""
    processor = processor or build_processor()
    retriever = retriever or build_retriever(settings)
    reranker = reranker or build_reranker(settings)

    pq = processor.process(text, filter_spec=filter_spec)
    recall_k = int(settings.get("retrieval.top_k_recall", 50))
    rerank_n = int(settings.get("retrieval.top_k_rerank", 10))
    final_k = top_k or int(settings.get("retrieval.top_k_final", 5))

    candidates = retriever.search(text, top_k=recall_k, filters=pq.filters)
    reranked = reranker.rerank(text, candidates, rerank_n)
    return reranked[:final_k]


def _print_results(results: list[RetrievalResult], verbose: bool) -> None:
    if not results:
        print("未检索到结果")
        return
    for i, r in enumerate(results, 1):
        line = f"[{i}] {r.chunk_id}  分数={r.score:.4f}"
        if verbose:
            clause = r.metadata.get("clause_no") or r.metadata.get("chapter") or ""
            if clause:
                line += f"  ({clause})"
            line += f"\n    {r.content[:120]}"
        print(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="法务文档检索查询")
    parser.add_argument("query", nargs="*", help="查询文本")
    parser.add_argument("--config", default=None, help="配置文件路径（默认自动定位）")
    parser.add_argument("--filter", default=None, help="metadata filter 语法，如 department=法务部")
    parser.add_argument("--top-k", type=int, default=None, help="返回条数（覆盖配置）")
    parser.add_argument("-v", "--verbose", action="store_true", help="详细输出")
    args = parser.parse_args(argv)

    text = " ".join(args.query).strip()
    if not text:
        parser.error("请提供查询文本")

    settings = load_settings(args.config)
    results = query(settings, text, filter_spec=args.filter, top_k=args.top_k)
    _print_results(results, args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
