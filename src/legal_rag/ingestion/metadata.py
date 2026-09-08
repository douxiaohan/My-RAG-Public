"""元数据增强：注入统一法务元数据（版本/部门/权限/敏感级等）。"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any

from legal_rag.core.types import Chunk

# 统一元数据字段的兜底默认值（配置/文档可覆盖）。
DEFAULT_UNIFIED_META: dict[str, Any] = {
    "version": "",
    "effective_date": "",
    "source_type": "",
    "department": "",
    "owner": "",
    "access_policy": "",
    "sensitive_level": 0,
    "related_terms": [],
}

# 敏感级推断关键词：(级别, 正则)。级别越大越敏感。
_SENSITIVE_PATTERNS: list[tuple[int, str]] = [
    (3, r"绝密|机密|涉密"),
    (2, r"秘密|内部资料|内部文件"),
    (1, r"商业秘密|个人隐私|身份证|手机号|银行账号"),
]


class MetadataEnricher:
    """为 chunk 注入统一法务元数据。

    - 合并优先级：``DEFAULT_UNIFIED_META`` < 构造 ``defaults``（配置） < chunk 已有 ``metadata``。
    - ``doc_id`` 始终回填到 metadata（从 ``chunk.doc_id``）。
    - ``infer_sensitive=True`` 时，若 ``sensitive_level`` 缺省（0），按关键词从内容推断。
    """

    def __init__(
        self,
        defaults: dict[str, Any] | None = None,
        infer_sensitive: bool = False,
        **kwargs: Any,
    ) -> None:
        self.defaults = dict(defaults or {})
        self.infer_sensitive = infer_sensitive
        self.options = kwargs

    def enrich(self, chunk: Chunk) -> Chunk:
        meta: dict[str, Any] = {**DEFAULT_UNIFIED_META, **self.defaults, **chunk.metadata}
        meta.setdefault("doc_id", chunk.doc_id)
        if self.infer_sensitive and meta.get("sensitive_level") in (0, None):
            meta["sensitive_level"] = self._infer_sensitive_level(chunk.content)
        return replace(chunk, metadata=meta)

    def enrich_all(self, chunks: list[Chunk]) -> list[Chunk]:
        return [self.enrich(c) for c in chunks]

    @staticmethod
    def _infer_sensitive_level(text: str) -> int:
        for level, pattern in _SENSITIVE_PATTERNS:
            if re.search(pattern, text):
                return level
        return 0
