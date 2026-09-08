"""StructureSplitter：按章/节/条结构切分（法务文档主方案）。"""

from __future__ import annotations

import re
from typing import Any

from legal_rag.core.types import Chunk, Document
from legal_rag.libs.splitter.base import BaseSplitter
from legal_rag.libs.splitter.factory import SplitterFactory

# 中文法条序号：中文数字（含百/千/万/零/〇）或阿拉伯数字
_NUM = r"[一二三四五六七八九十百千万零〇\d]+"

# HTML/Markdown 标题前缀（如 HtmlLoader 输出 ``### 第一章``），章/节标题需容忍该前缀
_MD_HEADING = r"(?:#{1,6}\s+)?"

_CHAPTER_RE = re.compile(rf"^\s*{_MD_HEADING}第\s*(?P<num>{_NUM})\s*章")
_SECTION_RE = re.compile(rf"^\s*{_MD_HEADING}第\s*(?P<num>{_NUM})\s*节")
_CLAUSE_RE = re.compile(rf"^\s*第\s*(?P<num>{_NUM})\s*条")


def _strip_md_heading(s: str) -> str:
    """去掉章/节标题行前的 ``#`` 前缀，得到干净的「第X章」文本。"""
    return re.sub(r"^#{1,6}\s*", "", s).strip()


@SplitterFactory.register("structure")
class StructureSplitter(BaseSplitter):
    """按「章 → 节 → 条」层级切分法律文本，以「条」为原子知识单元。

    - 命中 ``第X章`` / ``第X节`` / ``第X条`` 的行视为结构边界。
    - 每个 chunk 的 ``metadata`` 注入 ``chapter`` / ``section`` / ``clause_no``
      （与 ``Document.metadata`` 透传合并）。
    - 单条超长（超过 ``chunk_size``）时按段落兜底切分，超长段落再按字符窗口硬切
      （``chunk_overlap`` 控制重叠），确保不产生超长 chunk。
    - ``chunk_id`` 稳定可复现（``doc_id`` + 顺序号）。
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100, **kwargs: Any) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.options = kwargs

    def split(self, document: Document, **kwargs: Any) -> list[Chunk]:
        cur_chapter = ""
        cur_section = ""
        cur_clause = ""
        buf: list[str] = []
        chunks: list[Chunk] = []
        seq = 0

        def flush() -> None:
            nonlocal seq
            if not buf:
                return
            text = "\n".join(buf).strip()
            buf.clear()
            if not text:
                return
            for piece in self._split_by_length(text):
                meta = dict(document.metadata)
                meta["chapter"] = cur_chapter
                meta["section"] = cur_section
                meta["clause_no"] = cur_clause
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.doc_id}-{seq:04d}",
                        doc_id=document.doc_id,
                        content=piece,
                        metadata=meta,
                    )
                )
                seq += 1

        for line in document.content.splitlines():
            s = line.strip()
            if not s:
                if buf:
                    buf.append("")  # 保留条内段落空行
                continue

            m = _CHAPTER_RE.match(s)
            if m:
                flush()
                cur_chapter = _strip_md_heading(s)
                cur_section = ""
                cur_clause = ""
                continue

            m = _SECTION_RE.match(s)
            if m:
                flush()
                cur_section = _strip_md_heading(s)
                cur_clause = ""
                continue

            m = _CLAUSE_RE.match(s)
            if m:
                flush()
                cur_clause = f"第{m.group('num')}条"
                buf = [line]
                continue

            buf.append(line)

        flush()
        return chunks

    def _split_by_length(self, text: str) -> list[str]:
        """超长单元的兜底切分：先按段落，超长段落再按字符窗口。"""
        if len(text) <= self.chunk_size:
            return [text]

        paragraphs = re.split(r"\n\s*\n", text)
        out: list[str] = []
        buf = ""
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            if len(para) > self.chunk_size:
                if buf:
                    out.append(buf.strip())
                    buf = ""
                out.extend(self._hard_split(para))
                continue
            joined = f"{buf}\n{para}" if buf else para
            if len(joined) <= self.chunk_size:
                buf = joined
            else:
                if buf:
                    out.append(buf.strip())
                buf = para
        if buf:
            out.append(buf.strip())
        return out or [text]

    def _hard_split(self, text: str) -> list[str]:
        parts: list[str] = []
        start = 0
        n = len(text)
        while start < n:
            end = min(start + self.chunk_size, n)
            part = text[start:end].strip()
            if part:
                parts.append(part)
            if end >= n:
                break
            start = end - self.chunk_overlap
        return parts
