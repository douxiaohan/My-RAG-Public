"""DocumentChunker：Splitter 集成（结构优先 + 回退 + 表格独立）。"""

from __future__ import annotations

import re
from typing import Any

from legal_rag.core.types import Chunk, Document
from legal_rag.libs.splitter import SplitterFactory
from legal_rag.libs.splitter.base import BaseSplitter

# 章/节/条 结构标记（与 StructureSplitter 的判定保持一致）
_STRUCTURE_RE = re.compile(r"^\s*第\s*[一二三四五六七八九十百千万零〇\d]+\s*[章节条]", re.MULTILINE)


def _partition_blocks(content: str) -> list[tuple[str, bool]]:
    """将内容切分为交替的 (文本块, 是否表格) 列表。

    表格块 = 连续且每行都以 ``|`` 起止的 markdown 表格行。
    """
    lines = content.splitlines()
    blocks: list[tuple[str, bool]] = []
    i, n = 0, len(lines)

    def is_table_line(line: str) -> bool:
        s = line.strip()
        return s.startswith("|") and s.endswith("|")

    while i < n:
        is_table = is_table_line(lines[i])
        buf = [lines[i]]
        i += 1
        while i < n and is_table_line(lines[i]) == is_table:
            buf.append(lines[i])
            i += 1
        blocks.append(("\n".join(buf), is_table))
    return blocks


def _sub_document(document: Document, content: str) -> Document:
    return Document(
        doc_id=document.doc_id,
        file_type=document.file_type,
        title=document.title,
        content=content,
        metadata=dict(document.metadata),
        page_count=document.page_count,
    )


class DocumentChunker:
    """把清洗后的 ``Document`` 切分为 ``Chunk``，组合三种 Splitter：

    - 表格块 → ``table``（保留表格结构，标记 ``chunk_type=table``）
    - 含章/节/条结构的文本 → ``structure``（按法条边界切）
    - 无结构文本 → ``recursive``（分隔符优先级兜底）

    最终对 ``chunk_id`` 统一重编号（``{doc_id}-{seq:04d}``），保证全文档唯一且顺序稳定。
    三个 Splitter 可注入覆盖，默认经 ``SplitterFactory`` 按配置创建。
    """

    def __init__(
        self,
        structure_splitter: BaseSplitter | None = None,
        table_splitter: BaseSplitter | None = None,
        fallback_splitter: BaseSplitter | None = None,
        **kwargs: Any,
    ) -> None:
        self._structure = structure_splitter or SplitterFactory.create(
            {"provider": "structure", **kwargs}
        )
        self._table = table_splitter or SplitterFactory.create(
            {"provider": "table", **kwargs}
        )
        self._fallback = fallback_splitter or SplitterFactory.create(
            {"provider": "recursive", **kwargs}
        )
        self.options = kwargs

    def chunk(self, document: Document) -> list[Chunk]:
        chunks: list[Chunk] = []
        for block, is_table in _partition_blocks(document.content):
            sub = _sub_document(document, block)
            if is_table:
                chunks.extend(self._table.split(sub))
            elif _STRUCTURE_RE.search(block):
                chunks.extend(self._structure.split(sub))
            else:
                chunks.extend(self._fallback.split(sub))
        for i, c in enumerate(chunks):
            c.chunk_id = f"{document.doc_id}-{i:04d}"
        return chunks
