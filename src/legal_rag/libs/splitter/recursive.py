"""RecursiveSplitter：按分隔符优先级递归切分（兜底分块）。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.types import Chunk, Document
from legal_rag.libs.splitter.base import BaseSplitter
from legal_rag.libs.splitter.factory import SplitterFactory

DEFAULT_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "；", "，", "、", " "]


@SplitterFactory.register("recursive")
class RecursiveSplitter(BaseSplitter):
    """按分隔符优先级递归切分，逐级回退到字符，保证每个 chunk ≤ ``chunk_size``。

    分隔符优先级：段落 → 行 → 句号/感叹号/问号 → 分号 → 逗号 → 顿号 → 空格 → 字符。
    ``chunk_overlap`` 控制相邻 chunk 的重叠字符数（上一 chunk 尾部复用为下一前缀）。
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        separators: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = list(separators) if separators else list(DEFAULT_SEPARATORS)
        self.options = kwargs

    def split(self, document: Document, **kwargs: Any) -> list[Chunk]:
        pieces = self._split_text(document.content, self.separators)
        chunks: list[Chunk] = []
        for i, piece in enumerate(pieces):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}-{i:04d}",
                    doc_id=document.doc_id,
                    content=piece,
                    metadata=dict(document.metadata),
                )
            )
        return chunks

    # ---- 内部实现 ----

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        final: list[str] = []
        separator = separators[-1]
        new_separators: list[str] = []
        for i, s in enumerate(separators):
            if s == "":
                separator = s
                break
            if s in text:
                separator = s
                new_separators = separators[i + 1:]
                break

        splits = text.split(separator) if separator else list(text)
        good: list[str] = []
        for s in splits:
            if len(s) <= self.chunk_size:
                good.append(s)
            else:
                if good:
                    final.extend(self._merge_splits(good, separator))
                    good = []
                if new_separators:
                    final.extend(self._split_text(s, new_separators))
                else:
                    final.extend(self._char_split(s))
        if good:
            final.extend(self._merge_splits(good, separator))
        return final

    def _merge_splits(self, splits: list[str], separator: str) -> list[str]:
        sep = separator or ""
        chunks: list[str] = []
        current: list[str] = []
        total = 0
        for d in splits:
            n = len(d)
            if current and total + len(sep) + n > self.chunk_size:
                chunk = sep.join(current)
                chunks.append(chunk)
                current = []
                total = 0
                if self.chunk_overlap > 0:
                    tail = chunk[-self.chunk_overlap:]
                    current = [tail]
                    total = len(tail)
            # 仅当 current 只有重叠前缀时，缩短前缀以容纳 d（保证不超长）
            if len(current) == 1 and self.chunk_overlap > 0:
                tail = current[0]
                if len(tail) + len(sep) + n > self.chunk_size:
                    max_tail = self.chunk_size - len(sep) - n
                    if max_tail > 0:
                        current[0] = tail[-max_tail:]
                        total = len(current[0])
                    else:
                        current = []
                        total = 0
            current.append(d)
            total += n + (len(sep) if len(current) > 1 else 0)
        if current:
            chunks.append(sep.join(current))
        return chunks

    def _char_split(self, text: str) -> list[str]:
        parts: list[str] = []
        start = 0
        n = len(text)
        step = max(self.chunk_size - self.chunk_overlap, 1)
        while start < n:
            end = min(start + self.chunk_size, n)
            parts.append(text[start:end])
            if end >= n:
                break
            start += step
        return parts
