"""HybridSearch：Dense + Sparse 两路召回编排（并行 + 优雅降级 + RRF 融合）。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.types import RetrievalResult
from legal_rag.observability.trace import TraceContext
from legal_rag.retrieval.dense import DenseRetriever
from legal_rag.retrieval.rrf import RRFFusion
from legal_rag.retrieval.sparse import SparseRetriever


class HybridSearch:
    """并行召回：Dense（向量）+ Sparse（BM25）各自 Top-k，RRF 融合。

    - **优雅降级**：任一路异常不影响整体——失败路径置空，另一路继续。
    - ``filters`` 仅作用于 dense（BM25 走自有倒排，权限过滤由 D6 兜底）。
    - 各组件可注入，默认轻量实现。
    """

    def __init__(
        self,
        dense: DenseRetriever | None = None,
        sparse: SparseRetriever | None = None,
        rrf: RRFFusion | None = None,
        top_k: int = 10,
        dense_top_k: int = 50,
        sparse_top_k: int = 50,
        weights: list[float] | None = None,
    ) -> None:
        self._dense = dense or DenseRetriever()
        self._sparse = sparse or SparseRetriever()
        self._rrf = rrf or RRFFusion()
        self.top_k = top_k
        self.dense_top_k = dense_top_k
        self.sparse_top_k = sparse_top_k
        self.weights = weights

    def search(
        self,
        query: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        # G4 打点：recall（dense+sparse）→ rrf 融合，各一个 span
        with TraceContext("recall", "query") as rec:
            dense_results = self._safe(self._dense.retrieve, query, self.dense_top_k, filters)
            sparse_results = self._safe(self._sparse.retrieve, query, self.sparse_top_k)
            rec.set_output("dense_count", len(dense_results))
            rec.set_output("sparse_count", len(sparse_results))
        with TraceContext("rrf", "query") as rrf:
            fused = self._rrf.fuse(
                [dense_results, sparse_results],
                top_k=top_k or self.top_k,
                weights=self.weights,
            )
            rrf.set_output("fused_count", len(fused))
        return fused

    @staticmethod
    def _safe(fn: Any, *args: Any) -> list[RetrievalResult]:
        try:
            return fn(*args) or []
        except Exception:  # noqa: BLE001 - 优雅降级：单路失败不中断检索
            return []
