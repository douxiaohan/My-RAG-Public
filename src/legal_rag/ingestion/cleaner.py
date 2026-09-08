"""文档清洗：去导航栏/页脚/噪声，保留条款号与表格结构。"""

from __future__ import annotations

import re
from typing import Any, Iterable

from legal_rag.core.types import Document

# 默认噪声行（页眉/页脚/导航/版权/水印类），均可通过构造参数覆盖。
DEFAULT_NOISE_PATTERNS: list[str] = [
    r"^\s*(第\s*[0-9一二三四五六七八九十百]+\s*页)(\s*共\s*[0-9一二三四五六七八九十百]+\s*页)?\s*$",
    r"^\s*-?\s*\d{1,4}\s*-?\s*$",  # 纯页码
    r"^\s*(返回目录|回目录|上一页|下一页|首页|末页|上一章|下一章|返回顶部)\s*$",
    r"^\s*版权所有.*$",
    r"^\s*侵权必究.*$",
    r"^\s*©\s*.*$",
    r"^\s*(www\.|https?://)\S*\s*$",  # 导航/水印 URL 行
]


class DocumentCleaner:
    """基于规则的去噪清洗。

    - 逐行处理：去除匹配噪声模式的行，折叠连续空行，统一空白。
    - **保留**：条款号（第 X 条）、markdown 表格行（``|`` 开头）、标题行。
    - 输出新的 ``Document``（``metadata`` 增加 ``cleaner`` 标识）。
    """

    def __init__(
        self,
        noise_patterns: Iterable[str] | None = None,
        collapse_blank: bool = True,
        normalize_whitespace: bool = True,
        **kwargs: Any,
    ) -> None:
        self.noise_patterns = [
            re.compile(p) for p in (noise_patterns or DEFAULT_NOISE_PATTERNS)
        ]
        self.collapse_blank = collapse_blank
        self.normalize_whitespace = normalize_whitespace
        self.options = kwargs

    def clean(self, document: Document) -> Document:
        metadata = dict(document.metadata)
        metadata["cleaner"] = "rule"
        return Document(
            doc_id=document.doc_id,
            file_type=document.file_type,
            title=document.title,
            content=self.clean_text(document.content),
            metadata=metadata,
            page_count=document.page_count,
        )

    def clean_text(self, text: str) -> str:
        lines = text.splitlines()
        out: list[str] = []
        for line in lines:
            s = line.strip()
            if not s:
                if self.collapse_blank and out and out[-1] == "":
                    continue
                out.append("")
                continue
            if s.startswith("|"):  # 保留表格结构
                out.append(line.rstrip())
                continue
            if self._is_noise(s):
                continue
            if self.normalize_whitespace:
                s = re.sub(r"[ \t　]+", " ", s).strip()
            out.append(s)
        return "\n".join(out).strip()

    def _is_noise(self, line: str) -> bool:
        return any(p.match(line) for p in self.noise_patterns)
