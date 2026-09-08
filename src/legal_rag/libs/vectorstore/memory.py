"""InMemoryVectorStore：内存向量库默认实现（用于单测与离线冒烟）。"""

from __future__ import annotations

import math
from typing import Any

from legal_rag.core.types import ChunkRecord, RetrievalResult
from legal_rag.libs.vectorstore._filter import match_meta
from legal_rag.libs.vectorstore.base import BaseVectorStore
from legal_rag.libs.vectorstore.factory import VectorStoreFactory


@VectorStoreFactory.register("memory")
class InMemoryVectorStore(BaseVectorStore):
    """基于 dict 的内存向量库，query 用余弦相似度排序。"""

    def __init__(self, collection: str = "default", **kwargs: Any) -> None:
        self.collection = collection
        self.options = kwargs
        self._records: dict[str, ChunkRecord] = {}

    def upsert(self, records: list[ChunkRecord]) -> None:
        for rec in records:
            self._records[rec.chunk.chunk_id] = rec

    def query(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        results: list[RetrievalResult] = []
        for rec in self._records.values():
            if filters and not self._match(rec, filters):
                continue
            score = self._cosine(query_vector, rec.dense_vector) if rec.dense_vector else 0.0
            results.append(
                RetrievalResult(
                    chunk_id=rec.chunk.chunk_id,
                    doc_id=rec.chunk.doc_id,
                    content=rec.chunk.content,
                    score=score,
                    metadata=rec.chunk.metadata,
                    source="dense",
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def get_by_ids(self, chunk_ids: list[str]) -> list[ChunkRecord]:
        return [self._records[cid] for cid in chunk_ids if cid in self._records]

    def delete(self, doc_id: str) -> None:
        stale = [cid for cid, rec in self._records.items() if rec.chunk.doc_id == doc_id]
        for cid in stale:
            del self._records[cid]

    def count(self) -> int:
        return len(self._records)

    def list_collections(self) -> list[str]:
        return [self.collection]

    def list_chunks(self) -> list[ChunkRecord]:
        return list(self._records.values())

    @staticmethod
    def _match(rec: ChunkRecord, filters: dict[str, Any]) -> bool:
        return match_meta(rec.chunk.metadata, filters)

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        if not a or not b or len(a) != len(b):
            return 0.0
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)
