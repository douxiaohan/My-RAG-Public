"""Reranker 抽象基类（可插拔组件）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from legal_rag.core.types import RetrievalResult


class BaseReranker(ABC):
    """Reranker 抽象接口：对候选结果重排序并截断 Top-n。"""

    @abstractmethod
    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_n: int,
        **kwargs: Any,
    ) -> list[RetrievalResult]:
        """返回按重排分数降序、截断到 top_n 的结果。"""
        raise NotImplementedError
