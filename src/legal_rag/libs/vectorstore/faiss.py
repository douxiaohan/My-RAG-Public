"""FaissStore：FAISS 向量库实现（内存高速检索，余弦/内积）。"""

from __future__ import annotations

import math
from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import ChunkRecord, RetrievalResult
from legal_rag.libs.vectorstore._filter import match_meta
from legal_rag.libs.vectorstore.base import BaseVectorStore
from legal_rag.libs.vectorstore.factory import VectorStoreFactory


@VectorStoreFactory.register("faiss")
class FaissStore(BaseVectorStore):
    """FAISS 后端（内存检索）。

    配置键（``config/settings.yaml`` 的 ``vectorstore`` 段）：
    - ``collection``：伪集合名（FAISS 无命名集合，仅用于兼容接口）。
    - ``dimension``：向量维度（可选，缺省时从首条向量推断）。
    - ``index_type``：``IP``（内积，配合归一化向量即余弦，默认）| ``L2``。

    说明：
    - 向量先 L2 归一化再入 ``IndexFlatIP``，故 ``score`` 即余弦相似度，越大越相关。
    - 幂等 upsert：每次变更后整体重建索引（FAISS ``add_with_ids`` 追加语义不幂等）。
    - ``faiss`` / ``numpy`` 均延迟导入。
    """

    def __init__(
        self,
        dimension: int | None = None,
        collection: str = "legal_docs",
        index_type: str = "IP",
        **kwargs: Any,
    ) -> None:
        self.dimension = dimension
        self.collection = collection
        self.index_type = index_type
        self.options = kwargs

        try:
            import faiss  # 延迟导入重依赖
            import numpy as np
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 faiss-cpu，请执行 `uv pip install -e ".[vectorstore]"` 后重试'
            ) from exc

        self._faiss = faiss
        self._np = np
        self._records: dict[str, ChunkRecord] = {}
        self._chunk_to_id: dict[str, int] = {}
        self._id_to_chunk: dict[int, str] = {}
        self._index = None

    # ---- BaseVectorStore 接口 ----

    def upsert(self, records: list[ChunkRecord]) -> None:
        changed = False
        for rec in records:
            if rec.dense_vector is None:
                continue
            self._records[rec.chunk.chunk_id] = rec
            changed = True
        if changed:
            self._rebuild()

    def query(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        if not self._records or self._index is None:
            return []
        q = self._normalize(query_vector)
        distances, labels = self._index.search(
            self._np.array([q], dtype=self._np.float32), top_k
        )
        results: list[RetrievalResult] = []
        for i, int_id in enumerate(labels[0]):
            int_id = int(int_id)
            if int_id < 0 or int_id not in self._id_to_chunk:
                continue
            rec = self._records[self._id_to_chunk[int_id]]
            if filters and not self._match(rec.chunk.metadata, filters):
                continue
            results.append(
                RetrievalResult(
                    chunk_id=rec.chunk.chunk_id,
                    doc_id=rec.chunk.doc_id,
                    content=rec.chunk.content,
                    score=self._to_score(float(distances[0][i])),
                    metadata=dict(rec.chunk.metadata),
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
        if stale:
            self._rebuild()

    def count(self) -> int:
        return len(self._records)

    def list_collections(self) -> list[str]:
        return [self.collection]

    def list_chunks(self) -> list[ChunkRecord]:
        return list(self._records.values())

    # ---- 内部实现 ----

    def _rebuild(self) -> None:
        self._chunk_to_id = {}
        self._id_to_chunk = {}
        if not self._records:
            self._index = None
            return
        dim = self.dimension or len(next(iter(self._records.values())).dense_vector or [])
        self.dimension = dim
        self._index = self._make_index(dim)
        rows: list[list[float]] = []
        ids: list[int] = []
        for int_id, (cid, rec) in enumerate(self._records.items()):
            self._chunk_to_id[cid] = int_id
            self._id_to_chunk[int_id] = cid
            rows.append(self._normalize(rec.dense_vector or []))
            ids.append(int_id)
        self._index.add_with_ids(
            self._np.array(rows, dtype=self._np.float32),
            self._np.array(ids, dtype=self._np.int64),
        )

    def _make_index(self, dim: int):
        if self.index_type == "L2":
            flat = self._faiss.IndexFlatL2(dim)
        else:
            flat = self._faiss.IndexFlatIP(dim)
        return self._faiss.IndexIDMap2(flat)

    def _to_score(self, distance: float) -> float:
        # L2 距离越小越相关；统一成「越大越相关」的分数
        return -distance if self.index_type == "L2" else distance

    @staticmethod
    def _normalize(v: list[float]) -> list[float]:
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    @staticmethod
    def _match(meta: dict[str, Any], filters: dict[str, Any]) -> bool:
        # 与内存后端同一过滤契约（$and/$or/$in/$lte/...，缺字段 fail-closed）
        return match_meta(meta, filters)
