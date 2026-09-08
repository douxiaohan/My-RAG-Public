"""MockEmbedding：确定性的假实现，用于单测与离线开发。"""

from __future__ import annotations

import hashlib
from typing import Any

from legal_rag.libs.embedding.base import BaseEmbedding
from legal_rag.libs.embedding.factory import EmbeddingFactory


@EmbeddingFactory.register("mock")
class MockEmbedding(BaseEmbedding):
    """基于文本 MD5 生成确定性向量（值域 [-1, 1]），同文本同向量。"""

    def __init__(self, dimension: int = 8, **kwargs: Any) -> None:
        self._dimension = int(dimension)
        self.options = kwargs

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        digest = hashlib.md5(text.encode("utf-8")).digest()
        vec: list[float] = []
        for i in range(self._dimension):
            b = digest[i % len(digest)] / 255.0
            vec.append(b * 2.0 - 1.0)
        return vec
