"""小模型分类兜底：规则未命中时用 LLM 分类问题类型 + 目标库。"""

from __future__ import annotations

import json
import re
from typing import Any

from legal_rag.libs.llm.base import BaseLLM
from legal_rag.router.rules import (
    DEFAULT_TYPE_TO_COLLECTIONS,
    QT_OTHER,
    RouteDecision,
)

ALLOWED_TYPES = ("合同", "制度", "风控", "审批流程", "其他")

CLASSIFIER_PROMPT = (
    "你是法务问答的路由分类器。请判断用户问题的类型，仅输出 JSON，字段：\n"
    '- "question_type": "合同"|"制度"|"风控"|"审批流程"|"其他" 之一\n'
    '- "is_multi_library": 是否需要跨多个知识库检索（true/false）\n'
    '- "is_follow_up": 是否为对上一轮回答的追问（true/false）\n'
    '- "confidence": 0 到 1 之间的置信度\n\n'
    "问题：{query}\n\n仅输出 JSON。"
)

# 抽取 JSON 对象（容忍 code fence 与前后杂文）
_JSON_RE = re.compile(r"\{.*\}", re.DOTALL)


class ClassifierRouter:
    """小模型分类路由器（规则路由的兜底）。

    参数：
    - ``llm``：``BaseLLM`` 实例（可用更便宜的小模型）；为 ``None`` 时返回「其他」兜底。
    - ``type_to_collections``：类型 → 目标库，缺省用规则层的默认映射。
    - ``prompt_template``：分类 prompt，含 ``{query}`` 占位符。
    """

    def __init__(
        self,
        llm: BaseLLM | None = None,
        type_to_collections: dict[str, list[str]] | None = None,
        prompt_template: str | None = None,
    ) -> None:
        self._llm = llm
        self.type_to_collections = type_to_collections or DEFAULT_TYPE_TO_COLLECTIONS
        self.prompt_template = prompt_template or CLASSIFIER_PROMPT

    def classify(self, query: str, **ctx: Any) -> RouteDecision:
        """分类；LLM 缺失或解析失败时安全回退到「其他」。"""
        if self._llm is None:
            return self._default()
        try:
            raw = self._llm.complete(
                [{"role": "user", "content": self.prompt_template.format(query=query)}]
            )
        except Exception:  # noqa: BLE001 - 分类兜底，不中断
            return self._default()
        return self._build(query, raw)

    # ---- 内部实现 ----

    def _build(self, query: str, raw: str) -> RouteDecision:
        data = self._parse(raw)
        if not data:  # 模型输出无法解析 → 视同未分类
            return self._default()
        qtype = data.get("question_type") if data.get("question_type") in ALLOWED_TYPES else QT_OTHER
        collections = data.get("collections") or self.type_to_collections.get(qtype, [])
        if not isinstance(collections, list):
            collections = self.type_to_collections.get(qtype, [])
        try:
            confidence = float(data.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        return RouteDecision(
            question_type=qtype,
            collections=collections,
            is_multi_library=bool(data.get("is_multi_library", len(collections) > 1)),
            is_follow_up=bool(data.get("is_follow_up", False)),
            source="classifier",
            confidence=max(0.0, min(1.0, confidence)),
        )

    def _default(self) -> RouteDecision:
        return RouteDecision(question_type=QT_OTHER, source="classifier", confidence=0.0)

    @staticmethod
    def _parse(raw: str) -> dict[str, Any]:
        m = _JSON_RE.search(raw or "")
        if not m:
            return {}
        try:
            data = json.loads(m.group(0))
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, ValueError):
            return {}
