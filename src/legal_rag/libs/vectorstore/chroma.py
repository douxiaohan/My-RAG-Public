"""ChromaStore：ChromaDB 向量库实现（本地持久化，默认后端）。"""

from __future__ import annotations

import json
from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import Chunk, ChunkRecord, RetrievalResult
from legal_rag.libs.vectorstore._filter import FIELD_OPS, LOGICAL_OPS
from legal_rag.libs.vectorstore.base import BaseVectorStore
from legal_rag.libs.vectorstore.factory import VectorStoreFactory


@VectorStoreFactory.register("chromadb")
class ChromaStore(BaseVectorStore):
    """ChromaDB 后端（``chromadb.PersistentClient``，本地持久化）。

    配置键（``config/settings.yaml`` 的 ``vectorstore`` 段）：
    - ``collection``：集合名（默认 ``legal_docs``）。
    - ``persist_dir``：持久化目录（默认 ``data/vectorstore``）。
    - ``distance_metric``：``cosine`` | ``l2`` | ``ip``（默认 ``cosine``）。

    注意：
    - Chroma 仅接受扁平标量 metadata，复杂值（list/dict）会被 JSON 序列化。
    - 写入时额外注入 ``doc_id`` / ``chunk_id`` 到 metadata，供 ``delete(doc_id)`` 与过滤使用。
    - 查询返回的 ``score`` 由余弦距离换算（``score = 1 - distance``，越大越相关）。
    """

    def __init__(
        self,
        collection: str = "legal_docs",
        persist_dir: str = "data/vectorstore",
        distance_metric: str = "cosine",
        **kwargs: Any,
    ) -> None:
        self.collection_name = collection
        self.persist_dir = persist_dir
        self.distance_metric = distance_metric
        self.options = kwargs

        try:
            import chromadb  # 延迟导入重依赖
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 chromadb，请执行 `uv pip install -e ".[vectorstore]"` 后重试'
            ) from exc

        self._client = chromadb.PersistentClient(path=persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": distance_metric}
        )

    def upsert(self, records: list[ChunkRecord]) -> None:
        ids: list[str] = []
        embeddings: list[list[float]] = []
        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        for rec in records:
            if rec.dense_vector is None:
                continue
            ids.append(rec.chunk.chunk_id)
            embeddings.append(rec.dense_vector)
            documents.append(rec.chunk.content)
            meta = self._sanitize(rec.chunk.metadata)
            meta["doc_id"] = rec.chunk.doc_id
            meta["chunk_id"] = rec.chunk.chunk_id
            metadatas.append(meta)
        if ids:
            self._collection.upsert(
                ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas
            )

    def query(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        resp = self._collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            where=self._build_where(filters),
        )
        results: list[RetrievalResult] = []
        ids = resp.get("ids", [[]])[0]
        docs = resp.get("documents", [[]])[0]
        metas = resp.get("metadatas", [[]])[0]
        dists = resp.get("distances", [[]])[0]
        for i, cid in enumerate(ids):
            meta = metas[i] or {}
            results.append(
                RetrievalResult(
                    chunk_id=cid,
                    doc_id=meta.get("doc_id", ""),
                    content=docs[i] if i < len(docs) else "",
                    score=1.0 - (dists[i] if i < len(dists) else 0.0),
                    metadata={k: v for k, v in meta.items() if k not in ("doc_id", "chunk_id")},
                    source="dense",
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def get_by_ids(self, chunk_ids: list[str]) -> list[ChunkRecord]:
        if not chunk_ids:
            return []
        return self._records_from_resp(self._collection.get(ids=chunk_ids))

    def list_chunks(self) -> list[ChunkRecord]:
        """全量列出 chunk（H3 数据浏览）。"""
        return self._records_from_resp(self._collection.get())

    @staticmethod
    def _records_from_resp(resp: dict[str, Any]) -> list[ChunkRecord]:
        ids = resp.get("ids", [])
        docs = resp.get("documents", [])
        metas = resp.get("metadatas", [])
        # Chroma 的 get() 未请求 embeddings 时返回 None 而非 []；此时 dense_vector 置 None。
        embs = resp.get("embeddings") or []
        out: list[ChunkRecord] = []
        for i, cid in enumerate(ids):
            meta = metas[i] or {}
            chunk_meta = {k: v for k, v in meta.items() if k not in ("doc_id", "chunk_id")}
            emb = embs[i] if i < len(embs) and embs[i] is not None else None
            out.append(
                ChunkRecord(
                    chunk=Chunk(
                        chunk_id=cid,
                        doc_id=meta.get("doc_id", ""),
                        content=docs[i] if i < len(docs) else "",
                        metadata=chunk_meta,
                    ),
                    dense_vector=list(emb) if emb is not None else None,
                )
            )
        return out

    def delete(self, doc_id: str) -> None:
        self._collection.delete(where={"doc_id": doc_id})

    def count(self) -> int:
        return self._collection.count()

    def list_collections(self) -> list[str]:
        return [c.name for c in self._client.list_collections()]

    # ---- 内部工具 ----

    @staticmethod
    def _sanitize(meta: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in meta.items():
            if v is None:
                out[k] = ""
            elif isinstance(v, (str, int, float, bool)):
                out[k] = v
            else:
                out[k] = json.dumps(v, ensure_ascii=False, default=str)
        return out

    @staticmethod
    def _build_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
        """把统一过滤表达式翻译成 Chroma 原生 ``where``。

        - 字段操作符（``$in``/``$lte``/...）与顶层逻辑（``$and``/``$or``）已是
          Chroma 语法 → 原样透传（权限 pre-filter 依赖此语义，见 _filter 契约）。
        - 裸标量相等 → 包一层 ``$eq``（兼容 ``{doc_id: x}`` 式简单过滤）。
        """
        if not filters:
            return None
        return ChromaStore._where_clause(filters)

    @staticmethod
    def _where_clause(cond: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in cond.items():
            if k in LOGICAL_OPS:
                out[k] = (
                    [ChromaStore._where_clause(c) for c in v] if isinstance(v, list) else v
                )
            elif isinstance(v, dict) and set(v) <= FIELD_OPS:
                out[k] = v
            else:
                out[k] = {"$eq": v}
        return out
