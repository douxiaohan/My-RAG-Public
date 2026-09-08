"""FixedSplitter：固定长度切分（字符窗口 + 重叠）。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.types import Chunk, Document
from legal_rag.libs.splitter.base import BaseSplitter
from legal_rag.libs.splitter.factory import SplitterFactory


@SplitterFactory.register("fixed")
class FixedSplitter(BaseSplitter):
    """按固定字符窗口切分，末尾 chunk 可能较短，相邻 chunk 重叠 ``chunk_overlap`` 字符。"""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100, **kwargs: Any) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.options = kwargs

    def split(self, document: Document, **kwargs: Any) -> list[Chunk]:
        text = document.content
        if not text:
            return []
        chunks: list[Chunk] = []
        idx = 0
        start = 0
        n = len(text)
        step = max(self.chunk_size - self.chunk_overlap, 1)
        while start < n:
            end = min(start + self.chunk_size, n)
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}-{idx:04d}",
                    doc_id=document.doc_id,
                    content=text[start:end],
                    metadata=dict(document.metadata),
                )
            )
            idx += 1
            if end >= n:
                break
            start += step
        return chunks
