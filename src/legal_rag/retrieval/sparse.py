"""SparseRetriever：BM25 稀疏召回（将命中映射为 RetrievalResult，source=sparse）。"""

from __future__ import annotations

from legal_rag.core.types import RetrievalResult
from legal_rag.ingestion.bm25_indexer import BM25Indexer


class SparseRetriever:
    """调用 ``BM25Indexer.search`` 召回，并把 ``(chunk_id, score)`` 重建为候选列表。

    - index 可注入，默认新建空 ``BM25Indexer``（由摄取管道先 ``index`` 填充）。
    """

    def __init__(self, index: BM25Indexer | None = None) -> None:
        self._index = index or BM25Indexer()

    def retrieve(self, query: str, top_k: int) -> list[RetrievalResult]:
        results: list[RetrievalResult] = []
        for chunk_id, score in self._index.search(query, top_k):
            chunk = self._index.chunk_by_id(chunk_id)
            results.append(
                RetrievalResult(
                    chunk_id=chunk_id,
                    doc_id=chunk.doc_id if chunk else "",
                    content=chunk.content if chunk else "",
                    score=score,
                    metadata=dict(chunk.metadata) if chunk else {},
                    source="sparse",
                )
            )
        return results
