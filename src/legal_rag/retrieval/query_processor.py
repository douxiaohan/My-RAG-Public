"""QueryProcessor：中文分词 + 关键词提取 + metadata filter 语法解析。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from legal_rag.ingestion.encoder import Tokenizer, jieba_tokenize

# 常见中文停用词（用于关键词提取）
DEFAULT_STOPWORDS = {
    "的", "了", "和", "是", "在", "有", "与", "及", "或", "对", "该", "本",
    "为", "之", "等", "中", "请", "我", "你", "他", "她", "它", "我们",
    "什么", "哪些", "如何", "是否", "关于", "根据", "以及", "这个", "那个",
}

# filter 条件运算符 → 规范操作符（顺序重要：多字符运算符先匹配）
_FILTER_OPS: list[tuple[str, str]] = [
    ("!=", "$ne"),
    ("<=", "$lte"),
    (">=", "$gte"),
    ("==", "$eq"),
    ("=", "$eq"),
    (":", "$eq"),
    ("<", "$lt"),
    (">", "$gt"),
]


@dataclass
class ProcessedQuery:
    """查询处理结果。"""

    original: str
    tokens: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    filters: dict[str, Any] = field(default_factory=dict)


def _coerce(value: str) -> Any:
    """尽量把字符串值转为 int/float，否则保持字符串。"""
    v = value.strip()
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


class QueryProcessor:
    """查询预处理：分词、关键词提取、filter 语法解析。

    - tokenizer 可注入，默认 ``jieba_tokenize``（懒加载 jieba）。
    - filter 语法（字符串）：``key=value`` / ``key!=value`` / ``key<=value`` 等，
      多个条件用 ``,`` / ``;`` / ``&&`` 分隔，AND 关系；dict 原样透传；None → ``{}``。
    """

    def __init__(
        self,
        tokenizer: Tokenizer | None = None,
        stopwords: set[str] | None = None,
        max_keywords: int = 10,
    ) -> None:
        self._tokenizer = tokenizer or jieba_tokenize
        self._stopwords = set(stopwords) if stopwords is not None else set(DEFAULT_STOPWORDS)
        self.max_keywords = max_keywords

    def process(self, query: str, filter_spec: str | dict[str, Any] | None = None) -> ProcessedQuery:
        return ProcessedQuery(
            original=query,
            tokens=self.tokenize(query),
            keywords=self.extract_keywords(query),
            filters=self.parse_filter(filter_spec),
        )

    def tokenize(self, text: str) -> list[str]:
        return self._tokenizer(text)

    def extract_keywords(self, text: str) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for term in self.tokenize(text):
            t = term.strip()
            if not t or t in self._stopwords or t in seen:
                continue
            if t.isdigit() or _is_punct(t):
                continue
            seen.add(t)
            out.append(t)
            if len(out) >= self.max_keywords:
                break
        return out

    def parse_filter(self, spec: str | dict[str, Any] | None) -> dict[str, Any]:
        if spec is None:
            return {}
        if isinstance(spec, dict):
            return spec
        conditions = [c.strip() for c in re.split(r"[,;]|\s*&&\s*", spec.strip()) if c.strip()]
        conds = [p for c in conditions if (p := self._parse_condition(c)) is not None]
        if not conds:
            return {}
        return conds[0] if len(conds) == 1 else {"$and": conds}

    @staticmethod
    def _parse_condition(cond: str) -> dict[str, Any] | None:
        for op, mapped in _FILTER_OPS:
            if op in cond:
                key, _, value = cond.partition(op)
                key = key.strip()
                value = value.strip()
                if not key or value == "":
                    return None
                return {key: {mapped: _coerce(value)}}
        return None


def _is_punct(text: str) -> bool:
    return all(not ch.isalnum() for ch in text)
