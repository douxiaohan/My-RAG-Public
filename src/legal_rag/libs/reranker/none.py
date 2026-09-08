"""NoneReranker：不重排的回退实现，保持候选原始顺序并截断。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.types import RetrievalResult
from legal_rag.libs.reranker.base import BaseReranker
from legal_rag.libs.reranker.factory import RerankerFactory


@RerankerFactory.register("none")
class NoneReranker(BaseReranker):
    """无重排模型时的安全回退：原样返回前 top_n 条。"""

    def __init__(self, **kwargs: Any) -> None:
        self.options = kwargs

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_n: int,
        **kwargs: Any,
    ) -> list[RetrievalResult]:
        return candidates[:top_n]
