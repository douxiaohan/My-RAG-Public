"""Redactor：输出层识别与脱敏（正则 + 关键词 + 可选 NER）。

关键决策（DEV_SPEC 5.8.3）：**脱敏发生在输出层，不在入库前**——存储原文 + 打标
（``sensitive_level``），真正敏感的内容靠权限层拦截；脱敏处理「有权但含 PII/商业秘密」
的展示场景（跨部门共享、导出报告）。

:meth:`Redactor.redact` 返回 ``(脱敏后文本, RedactionRecord 列表)``，记录写入审计，
保证可回溯。可选 NER（人名/机构）作为规则之上的增强。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable

# 正则规则：常见敏感信息
DEFAULT_PATTERNS: dict[str, str] = {
    "phone": r"1[3-9]\d{9}",
    "id_card": r"\d{17}[\dXx]",
    "bank": r"\d{16,19}",
    "email": r"[\w.+-]+@[\w-]+\.[\w.]+",
}

# 商业秘密关键词表（可配置覆盖）
DEFAULT_KEYWORDS: list[str] = [
    "成本价", "底价", "报价", "供应商名单", "薪酬", "保证金", "返点", "回扣",
]

# NER 回调：text -> [(type, start, end, matched)]，可选注入
NerFn = Callable[[str], list[tuple[str, int, int, str]]]


@dataclass
class RedactionRecord:
    """一次脱敏记录（可回溯）。

    - ``type``：命中类型（phone/id_card/bank/email/keyword/name/org 等）。
    - ``start``/``end``：原文中的位置区间（``[start, end)``）。
    - ``matched``：命中的原文片段（供回溯；审计落库时可对其做单向哈希）。
    - ``replacement``：替换后的掩码。
    """

    type: str
    start: int
    end: int
    matched: str
    replacement: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "start": self.start,
            "end": self.end,
            "matched": self.matched,
            "replacement": self.replacement,
        }


class Redactor:
    """识别并脱敏文本中的敏感信息。

    参数：
    - ``patterns``：类型 → 正则，缺省 :data:`DEFAULT_PATTERNS`。
    - ``keywords``：商业秘密关键词表，缺省 :data:`DEFAULT_KEYWORDS`。
    - ``ner``：可选 NER 回调，返回 ``(type, start, end, matched)`` 列表。
    """

    def __init__(
        self,
        patterns: dict[str, str] | None = None,
        keywords: list[str] | None = None,
        ner: NerFn | None = None,
    ) -> None:
        self.patterns = patterns or DEFAULT_PATTERNS
        self.keywords = keywords if keywords is not None else DEFAULT_KEYWORDS
        self._ner = ner

    def detect(self, text: str) -> list[RedactionRecord]:
        """识别所有敏感片段，返回按位置排序、去重叠的记录列表。"""
        raw: list[tuple[int, int, str, str]] = []  # (start, end, type, matched)

        for type_, pattern in self.patterns.items():
            for m in re.finditer(pattern, text or ""):
                raw.append((m.start(), m.end(), type_, m.group(0)))

        for kw in self.keywords:
            start = 0
            while True:
                idx = (text or "").find(kw, start)
                if idx == -1:
                    break
                raw.append((idx, idx + len(kw), "keyword", kw))
                start = idx + len(kw)

        if self._ner is not None:
            for type_, start, end, matched in self._ner(text or ""):
                raw.append((start, end, type_, matched))

        # 同一位置优先保留更长命中；再按起点排序，贪心去重叠
        raw.sort(key=lambda t: (t[0], -(t[1] - t[0])))
        records: list[RedactionRecord] = []
        last_end = -1
        for start, end, type_, matched in raw:
            if start < last_end:
                continue
            records.append(
                RedactionRecord(
                    type=type_, start=start, end=end, matched=matched,
                    replacement=self._mask(type_, matched),
                )
            )
            last_end = end
        return records

    def redact(self, text: str) -> tuple[str, list[RedactionRecord]]:
        """脱敏，返回 ``(脱敏后文本, 记录列表)``。"""
        records = self.detect(text)
        if not records:
            return text, []
        parts: list[str] = []
        cursor = 0
        for r in records:
            parts.append(text[cursor:r.start])
            parts.append(r.replacement)
            cursor = r.end
        parts.append(text[cursor:])
        return "".join(parts), records

    # ---- 内部实现 ----

    @staticmethod
    def _mask(type_: str, matched: str) -> str:
        n = len(matched)
        if type_ == "phone":
            return matched[:3] + "*" * (n - 7) + matched[-4:] if n >= 7 else "*" * n
        if type_ == "id_card":
            return matched[:6] + "*" * (n - 10) + matched[-4:] if n >= 10 else "*" * n
        if type_ == "bank":
            return "*" * (n - 4) + matched[-4:] if n > 4 else "*" * n
        if type_ == "email":
            local, _, domain = matched.partition("@")
            head = local[0] if local else ""
            return head + "***@" + domain if domain else "*" * n
        if type_ == "keyword":
            return "[已脱敏]"
        if type_ == "name":
            return matched[0] + "*" * (n - 1) if n >= 1 else "*"
        if type_ == "org":
            return matched[0] + "**" + matched[-1] if n >= 2 else "*" * n
        return "*" * n
