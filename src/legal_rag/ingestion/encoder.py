"""编码器：DenseEncoder（批量 embedding）+ SparseEncoder（jieba 分词 + 词频）。"""

from __future__ import annotations

from typing import Any, Callable

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import Chunk, ChunkRecord
from legal_rag.libs.embedding import EmbeddingFactory
from legal_rag.libs.embedding.base import BaseEmbedding

# 分词器签名：文本 → 词元列表。
Tokenizer = Callable[[str], list[str]]


def jieba_tokenize(text: str) -> list[str]:
    """默认中文分词器（jieba，懒加载）。"""
    try:
        import jieba
    except ImportError as e:  # pragma: no cover - 依赖缺失分支
        raise ConfigError("稀疏编码需要 jieba：`pip install jieba`") from e
    return [t for t in jieba.lcut(text) if t.strip()]


class DenseEncoder:
    """批量 dense 编码：将 ``Chunk`` 内容编码为 ``ChunkRecord.dense_vector``。

    - 按 ``batch_size`` 分批调用 embedding，控制峰值内存。
    - embedding 可注入，默认经 ``EmbeddingFactory`` 按配置创建。
    """

    def __init__(
        self,
        embedding: BaseEmbedding | None = None,
        batch_size: int = 32,
        **embedding_kwargs: Any,
    ) -> None:
        self._embedding = embedding or EmbeddingFactory.create(embedding_kwargs or {})
        self.batch_size = batch_size

    @property
    def dimension(self) -> int:
        return self._embedding.dimension

    def encode(self, chunks: list[Chunk]) -> list[ChunkRecord]:
        records: list[ChunkRecord] = []
        for i in range(0, len(chunks), self.batch_size):
            batch = chunks[i : i + self.batch_size]
            vectors = self._embedding.embed_texts([c.content for c in batch])
            for chunk, vector in zip(batch, vectors):
                records.append(ChunkRecord(chunk=chunk, dense_vector=vector))
        return records


class SparseEncoder:
    """稀疏编码：jieba 分词 + 词频 → ``ChunkRecord.sparse_vector``（term_id → tf）。

    - 持有自身词表（``term → id``），跨 chunk 共享，term_id 稳定。
    - tokenizer 可注入，默认 ``jieba_tokenize``。
    """

    def __init__(self, tokenizer: Tokenizer | None = None) -> None:
        self._tokenizer = tokenizer or jieba_tokenize
        self._vocab: dict[str, int] = {}

    def tokenize(self, text: str) -> list[str]:
        return self._tokenizer(text)

    def encode(self, chunks: list[Chunk]) -> list[ChunkRecord]:
        records: list[ChunkRecord] = []
        for chunk in chunks:
            vec: dict[int, float] = {}
            for term in self.tokenize(chunk.content):
                tid = self._vocab.setdefault(term, len(self._vocab))
                vec[tid] = vec.get(tid, 0.0) + 1.0
            records.append(ChunkRecord(chunk=chunk, sparse_vector=vec))
        return records
