"""TableSplitter：表格独立成块，非表格文本兜底切分。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.types import Chunk, Document
from legal_rag.libs.splitter.base import BaseSplitter
from legal_rag.libs.splitter.factory import SplitterFactory


@SplitterFactory.register("table")
class TableSplitter(BaseSplitter):
    """识别 Markdown 表格块（``|`` 起止的行）并整体保留为一个 chunk。

    - 表格块以 ``chunk_type=table`` 标记，其余文本以 ``chunk_type=text`` 标记。
    - 非表格文本按段落兜底切分，超长段落按字符窗口硬切。
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100, **kwargs: Any) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.options = kwargs

    def split(self, document: Document, **kwargs: Any) -> list[Chunk]:
        chunks: list[Chunk] = []
        idx = 0
        text_buf: list[str] = []
        table_buf: list[str] = []

        def emit(text: str, is_table: bool) -> None:
            nonlocal idx
            for piece in self._fallback_split(text):
                meta = dict(document.metadata)
                meta["chunk_type"] = "table" if is_table else "text"
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}-{idx:04d}",
                        doc_id=document.doc_id,
                        content=piece,
                        metadata=meta,
                    )
                )
                idx += 1

        def flush_text() -> None:
            nonlocal text_buf
            if not text_buf:
                return
            text = "\n".join(text_buf).strip()
            text_buf = []
            if text:
                emit(text, False)

        def flush_table() -> None:
            nonlocal table_buf
            if not table_buf:
                return
            text = "\n".join(table_buf).strip()
            table_buf = []
            if text:
                emit(text, True)

        for line in document.content.splitlines():
            s = line.strip()
            if s.startswith("|") and s.endswith("|"):
                flush_text()
                table_buf.append(line)
            else:
                flush_table()
                text_buf.append(line)
        flush_table()
        flush_text()
        return chunks

    def _fallback_split(self, text: str) -> list[str]:
        """段落优先，超长段落字符窗口硬切。"""
        if len(text) <= self.chunk_size:
            return [text]
        out: list[str] = []
        for para in text.split("\n\n"):
            para = para.strip()
            if not para:
                continue
            if len(para) <= self.chunk_size:
                out.append(para)
            else:
                out.extend(self._char_split(para))
        return out or [text]

    def _char_split(self, text: str) -> list[str]:
        parts: list[str] = []
        start = 0
        n = len(text)
        step = max(self.chunk_size - self.chunk_overlap, 1)
        while start < n:
            end = min(start + self.chunk_size, n)
            parts.append(text[start:end].strip())
            if end >= n:
                break
            start += step
        return [p for p in parts if p]
