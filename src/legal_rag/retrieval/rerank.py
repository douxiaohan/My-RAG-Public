"""CoreReranker：权限/版本过滤 + rerank 精排 + 失败回退。"""

from __future__ import annotations

from typing import Any, Callable

from legal_rag.core.types import RetrievalResult
from legal_rag.libs.reranker import RerankerFactory
from legal_rag.libs.reranker.base import BaseReranker

# 过滤函数签名：候选列表 → 过滤后候选列表。
FilterFn = Callable[[list[RetrievalResult]], list[RetrievalResult]]


class CoreReranker:
    """RRF 融合后的精排编排层。

    - **过滤**：依次应用 ``permission_filter`` / ``version_filter``（可注入，默认无操作；
      真正权限过滤由阶段 F 的 PermissionFilter 接线）。
    - **精排**：调用可插拔 ``BaseReranker``（cross_encoder/llm/none）。
    - **回退**：reranker 抛异常时保持原始排序并截断 ``top_n``，不中断链路。
    """

    def __init__(
        self,
        reranker: BaseReranker | None = None,
        permission_filter: FilterFn | None = None,
        version_filter: FilterFn | None = None,
        top_n: int = 10,
        **kwargs: Any,
    ) -> None:
        self._reranker = reranker or RerankerFactory.create({})
        self._permission_filter = permission_filter
        self._version_filter = version_filter
        self.top_n = top_n
        self.options = kwargs

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_n: int | None = None,
    ) -> list[RetrievalResult]:
        candidates = self._apply_filters(list(candidates))
        if not candidates:
            return []
        n = top_n or self.top_n
        try:
            return self._reranker.rerank(query, candidates, n)
        except Exception:  # noqa: BLE001 - 精排失败回退，保持原始排序
            return candidates[:n]

    def _apply_filters(self, candidates: list[RetrievalResult]) -> list[RetrievalResult]:
        for f in (self._permission_filter, self._version_filter):
            if f is not None:
                candidates = f(candidates)
        return candidates
