"""MockSplitter：整篇文档作为一个 Chunk 的兜底实现。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.types import Chunk, Document
from legal_rag.libs.splitter.base import BaseSplitter
from legal_rag.libs.splitter.factory import SplitterFactory


@SplitterFactory.register("mock")
class MockSplitter(BaseSplitter):
    """不切分，把整篇文档作为一个知识单元（用于单测与离线冒烟）。"""

    def __init__(self, **kwargs: Any) -> None:
        self.options = kwargs

    def split(self, document: Document, **kwargs: Any) -> list[Chunk]:
        return [
            Chunk(
                chunk_id=f"{document.doc_id}-0",
                doc_id=document.doc_id,
                content=document.content,
                metadata=dict(document.metadata),
            )
        ]
