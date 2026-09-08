"""VectorUpserter：幂等写入向量库。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.types import ChunkRecord
from legal_rag.libs.vectorstore import VectorStoreFactory
from legal_rag.libs.vectorstore.base import BaseVectorStore


class VectorUpserter:
    """将 ``ChunkRecord`` 写入向量库，文档级幂等。

    - ``upsert_document`` 先按 ``doc_id`` 删除旧 chunk 再写入新 chunk，
      保证重复摄取同一文档不产生残留/重复数据（即使分块数量变化）。
    - store 可注入，默认经 ``VectorStoreFactory`` 按配置创建。
    """

    def __init__(
        self,
        store: BaseVectorStore | None = None,
        **store_kwargs: Any,
    ) -> None:
        self._store = store or VectorStoreFactory.create(store_kwargs or {})

    @property
    def store(self) -> BaseVectorStore:
        return self._store

    def upsert(self, records: list[ChunkRecord]) -> None:
        self._store.upsert(records)

    def upsert_document(self, doc_id: str, records: list[ChunkRecord]) -> None:
        self._store.delete(doc_id)
        self._store.upsert(records)

    def delete(self, doc_id: str) -> None:
        self._store.delete(doc_id)

    def count(self) -> int:
        return self._store.count()
