"""DenseRetriever：dense 召回（embedding 编码查询 + VectorStore.query）。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.types import RetrievalResult
from legal_rag.libs.embedding import EmbeddingFactory
from legal_rag.libs.embedding.base import BaseEmbedding
from legal_rag.libs.vectorstore import VectorStoreFactory
from legal_rag.libs.vectorstore.base import BaseVectorStore


class DenseRetriever:
    """查询文本 → embedding 编码 → ``VectorStore.query`` → 候选列表。

    - store / embedding 均可注入，默认经各自 Factory 按配置创建。
    """

    def __init__(
        self,
        store: BaseVectorStore | None = None,
        embedding: BaseEmbedding | None = None,
    ) -> None:
        self._store = store or VectorStoreFactory.create({})
        self._embedding = embedding or EmbeddingFactory.create({})

    def retrieve(
        self,
        query: str,
        top_k: int,
        filters: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        query_vector = self._embedding.embed_query(query)
        return self._store.query(query_vector, top_k=top_k, filters=filters)
