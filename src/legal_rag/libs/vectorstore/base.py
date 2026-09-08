"""VectorStore 抽象基类（可插拔组件）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from legal_rag.core.types import ChunkRecord, RetrievalResult


class BaseVectorStore(ABC):
    """向量库抽象接口。

    子类实现约定：
    - 实现以下 6 个抽象方法。
    - **不得在模块顶层 import 重依赖**（如 ``chromadb``），应延迟导入。
    """

    @abstractmethod
    def upsert(self, records: list[ChunkRecord]) -> None:
        """幂等写入（重复写入同 chunk_id 覆盖而非追加）。"""
        raise NotImplementedError

    @abstractmethod
    def query(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        """按向量检索 Top-k，返回按分数降序的结果。"""
        raise NotImplementedError

    @abstractmethod
    def get_by_ids(self, chunk_ids: list[str]) -> list[ChunkRecord]:
        """按 chunk_id 批量取回。"""
        raise NotImplementedError

    @abstractmethod
    def delete(self, doc_id: str) -> None:
        """删除某文档的全部 chunk。"""
        raise NotImplementedError

    @abstractmethod
    def count(self) -> int:
        """当前记录数。"""
        raise NotImplementedError

    @abstractmethod
    def list_collections(self) -> list[str]:
        """列出集合名。"""
        raise NotImplementedError

    def list_chunks(self) -> list[ChunkRecord]:
        """全量列出 chunk（供 Dashboard 数据浏览，H3）。

        非抽象方法：默认抛 ``NotImplementedError``，不支持全量浏览的后端可继承；
        内存 / Chroma / FAISS 已实现。按权限与版本筛选在 Dashboard 层内存完成。
        """
        raise NotImplementedError(f"{type(self).__name__} 不支持全量浏览")
