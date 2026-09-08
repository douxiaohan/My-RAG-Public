"""EvidenceAligner：证据对齐（chunk → 条款/章节映射）。

在生成前把 rerank 后的命中 chunk 归一化为「证据」（:class:`Evidence`）：

1. **映射**：从 chunk 元数据取 ``clause_no / chapter / section``；缺失时用正则从正文
   反解（如 ``第20条``），保证每条证据都有可追溯出处。
2. **合并**：同一文档同一条款的多个 chunk 合并为一条证据，正文去重拼接、
   ``chunk_ids`` 保留全部来源（供审计/追溯）。
3. **过滤**：可选 ``permission_check`` 对每条来源做生成前最终校验（F5 接线点，
   兜住漏网越权内容）。

输出可直接交给 :func:`legal_rag.generation.prompts.format_evidence` 渲染为引用文本。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from legal_rag.core.types import RetrievalResult

# 中文/阿拉伯数字条款编号（章/节/条）
_NUM = r"[一二三四五六七八九十百千零〇0-9]+"
_CLAUSE_RE = re.compile(rf"第\s*({_NUM})\s*条")
_CHAPTER_RE = re.compile(rf"第\s*({_NUM})\s*章")
_SECTION_RE = re.compile(rf"第\s*({_NUM})\s*节")

# 权限校验回调签名：对每条 RetrievalResult 判定是否允许（True 保留）
PermissionCheck = Callable[[RetrievalResult], bool]


@dataclass
class Evidence:
    """对齐后的单条证据（可追溯引用）。

    - ``ref``：稳定引用出处，如 ``《劳动合同法》第20条 版本2024``。
    - ``content``：合并去重后的正文（同一条款多 chunk 拼接）。
    - ``chunk_ids``：本条证据涉及的全部 chunk_id（审计/追溯用）。
    - ``metadata``：合并后（已解析 clause/chapter/section）的元数据。
    - ``score``：本条证据的最高相关分数。
    """

    ref: str
    content: str
    chunk_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """序列化为 JSON 友好的引用（供接口返回/审计落库）。"""
        return {
            "ref": self.ref,
            "content": self.content,
            "chunk_ids": self.chunk_ids,
            "score": self.score,
        }


class EvidenceAligner:
    """把命中 chunk 映射为条款/章节对齐的证据列表。

    参数：
    - ``permission_check``：可选回调，返回 ``False`` 的来源在生成前被剔除。
    """

    def __init__(self, permission_check: PermissionCheck | None = None) -> None:
        self.permission_check = permission_check

    def align(self, results: list[RetrievalResult]) -> list[Evidence]:
        """对齐入口。输入已按相关度排序的候选，输出去重合并后的证据列表。"""
        if self.permission_check is not None:
            results = [r for r in results if self.permission_check(r)]

        groups: dict[tuple[str, str], list[tuple[RetrievalResult, dict[str, Any]]]] = {}
        first_index: dict[tuple[str, str], int] = {}
        for i, r in enumerate(results):
            meta = self._resolve_meta(r)
            key = self._group_key(meta, r)
            if key not in groups:
                groups[key] = []
                first_index[key] = i
            groups[key].append((r, meta))

        evidence: list[tuple[tuple[str, str], Evidence]] = []
        for key, items in groups.items():
            meta = dict(items[0][1])  # 首条已解析元数据为准
            chunk_ids = [r.chunk_id for r, _ in items]
            # 正文去重（保持出现顺序）
            contents = list(dict.fromkeys(r.content.strip() for r, _ in items if r.content.strip()))
            content = "\n".join(contents)
            score = max(r.score for r, _ in items)
            meta["chunk_ids"] = chunk_ids
            evidence.append(
                (
                    key,
                    Evidence(
                        ref=self._build_ref(meta),
                        content=content,
                        chunk_ids=chunk_ids,
                        metadata=meta,
                        score=score,
                    ),
                )
            )

        # 分数降序，同分按首次出现顺序（稳定、确定性输出）
        evidence.sort(key=lambda kv: (-kv[1].score, first_index[kv[0]]))
        return [e for _, e in evidence]

    # ---- 内部实现 ----

    @staticmethod
    def _resolve_meta(r: RetrievalResult) -> dict[str, Any]:
        """补全元数据：clause_no/chapter/section 缺失时从正文正则反解。"""
        meta = dict(r.metadata or {})
        content = r.content or ""
        if not meta.get("clause_no"):
            m = _CLAUSE_RE.search(content)
            if m:
                meta["clause_no"] = m.group(1)
        if not meta.get("chapter"):
            m = _CHAPTER_RE.search(content)
            if m:
                meta["chapter"] = m.group(1)
        if not meta.get("section"):
            m = _SECTION_RE.search(content)
            if m:
                meta["section"] = m.group(1)
        meta.setdefault("doc_id", r.doc_id)
        return meta

    @staticmethod
    def _group_key(meta: dict[str, Any], r: RetrievalResult | None) -> tuple[str, str]:
        """分组键：同一（文档, 条款）合并；无条款信息的 chunk 各自独立。"""
        doc = str(meta.get("title") or meta.get("doc_id") or "")
        clause = str(meta.get("clause_no") or meta.get("chapter") or meta.get("section") or "")
        if not clause and r is not None:
            clause = f"__chunk__{r.chunk_id}"
        return (doc, clause)

    @staticmethod
    def _build_ref(meta: dict[str, Any]) -> str:
        """构造引用出处，如 ``《劳动合同法》第20条 版本2024``。"""
        parts: list[str] = []
        title = meta.get("title")
        if title:
            parts.append(f"《{title}》")
        clause = meta.get("clause_no") or meta.get("chapter") or meta.get("section")
        if clause:
            parts.append(f"第{clause}")
        version = meta.get("version")
        if version:
            parts.append(f"版本{version}")
        if not parts:
            parts.append(str(meta.get("doc_id") or ""))
        return "".join(parts)
