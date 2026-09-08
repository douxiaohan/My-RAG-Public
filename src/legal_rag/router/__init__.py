"""legal_rag.router 子包：规则优先 + 小模型分类兜底的路由。

组合使用：:class:`Router` 依次尝试规则路由 → 小模型分类 → 默认兜底。
"""

from __future__ import annotations

from typing import Any

from legal_rag.router.classifier import ClassifierRouter
from legal_rag.router.rules import (
    QT_APPROVAL,
    QT_CONTRACT,
    QT_OTHER,
    QT_POLICY,
    QT_RISK,
    RouteDecision,
    RuleRouter,
)

__all__ = [
    "Router",
    "RuleRouter",
    "ClassifierRouter",
    "RouteDecision",
    "QT_CONTRACT",
    "QT_POLICY",
    "QT_RISK",
    "QT_APPROVAL",
    "QT_OTHER",
]


class Router:
    """路由编排：规则 → 分类器 → 默认，返回 :class:`RouteDecision`。

    参数：
    - ``rule_router``：规则路由器，缺省内置。
    - ``classifier``：小模型分类器，缺省内置（无 LLM 时返回「其他」）。
    - ``default_collections``：分类器也判定为「其他」时兜底的目标库列表
      （空列表表示全库）。
    """

    def __init__(
        self,
        rule_router: RuleRouter | None = None,
        classifier: ClassifierRouter | None = None,
        default_collections: list[str] | None = None,
    ) -> None:
        self.rule_router = rule_router or RuleRouter()
        self.classifier = classifier or ClassifierRouter()
        self.default_collections = default_collections or []

    def route(self, query: str, **ctx: Any) -> RouteDecision:
        """路由决策入口。"""
        decision = self.rule_router.route(query, **ctx)
        if decision is not None:
            return decision
        decision = self.classifier.classify(query, **ctx)
        if not decision.collections:
            decision.collections = list(self.default_collections)
        return decision
