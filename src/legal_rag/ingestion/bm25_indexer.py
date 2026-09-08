"""BM25Indexer：中文分词 + 倒排索引 + IDF，BM25 稀疏检索。"""

from __future__ import annotations

import math
from typing import Any

from legal_rag.core.types import Chunk
from legal_rag.ingestion.encoder import Tokenizer, jieba_tokenize


class BM25Indexer:
    """构建稀疏检索索引：倒排（posting）+ 文档频率（df）+ 平均文档长度，BM25 打分。

    - tokenizer 可注入，默认 ``jieba_tokenize``。
    - ``index(chunks)`` 重建索引（幂等）；``search(query, top_k)`` 返回 ``(chunk_id, score)``
      按分数降序、截断 top_k。
    - 打分公式：BM25（k1/b 可配），idf 采用 ``ln(1 + (N - df + 0.5) / (df + 0.5))``。
    """

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        k1: float = 1.5,
        b: float = 0.75,
        **kwargs: Any,
    ) -> None:
        self._tokenizer = tokenizer or jieba_tokenize
        self.k1 = k1
        self.b = b
        self.options = kwargs
        self._reset()

    def _reset(self) -> None:
        self._term_to_id: dict[str, int] = {}
        self._df: dict[int, int] = {}  # term_id -> 文档频率
        self._postings: dict[int, list[tuple[int, int]]] = {}  # term_id -> [(doc_idx, tf)]
        self._doc_len: list[int] = []
        self._chunks: list[Chunk] = []
        self._avgdl = 0.0

    def tokenize(self, text: str) -> list[str]:
        return self._tokenizer(text)

    def index(self, chunks: list[Chunk]) -> None:
        self._reset()
        for i, chunk in enumerate(chunks):
            self._chunks.append(chunk)
            tokens = self.tokenize(chunk.content)
            self._doc_len.append(len(tokens))
            tf: dict[int, int] = {}
            for term in tokens:
                tid = self._term_to_id.setdefault(term, len(self._term_to_id))
                tf[tid] = tf.get(tid, 0) + 1
            for tid, freq in tf.items():
                self._df[tid] = self._df.get(tid, 0) + 1
                self._postings.setdefault(tid, []).append((i, freq))
        self._avgdl = sum(self._doc_len) / len(chunks) if chunks else 0.0

    def search(self, query: str, top_k: int) -> list[tuple[str, float]]:
        n = len(self._chunks)
        if n == 0 or self._avgdl <= 0:
            return []
        scores: dict[int, float] = {}
        for term in self.tokenize(query):
            tid = self._term_to_id.get(term)
            if tid is None:
                continue
            df = self._df.get(tid, 0)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_idx, tf in self._postings.get(tid, []):
                dl = self._doc_len[doc_idx]
                denom = tf + self.k1 * (1 - self.b + self.b * dl / self._avgdl)
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * tf * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        return [(self._chunks[i].chunk_id, score) for i, score in ranked[:top_k]]

    def chunk_by_id(self, chunk_id: str) -> Chunk | None:
        """按 chunk_id 取回索引中的 chunk（用于稀疏召回重建 RetrievalResult）。"""
        for chunk in self._chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None
