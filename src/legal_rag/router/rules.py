"""规则路由：关键词/文件类型/用户角色 → 问题分类 + 目标库。

规则优先、确定性、零依赖。命不中时返回 ``None``，交由小模型分类兜底（见
:mod:`legal_rag.router.classifier`）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# 问题类型词汇表
QT_CONTRACT = "合同"
QT_POLICY = "制度"
QT_RISK = "风控"
QT_APPROVAL = "审批流程"
QT_OTHER = "其他"

# 问题类型 → 目标库（collection 名）。空列表表示「全库/不限定」。
DEFAULT_TYPE_TO_COLLECTIONS: dict[str, list[str]] = {
    QT_CONTRACT: ["contracts"],
    QT_POLICY: ["policies"],
    QT_RISK: ["risk_control"],
    QT_APPROVAL: ["approval"],
    QT_OTHER: [],
}

# 各类型命中关键词（可配置覆盖）
DEFAULT_CATEGORY_KEYWORDS: dict[str, list[str]] = {
    QT_CONTRACT: ["合同", "违约", "解除", "签署", "甲方", "乙方", "竞业限制", "试用期", "保密协议", "付款"],
    QT_POLICY: ["制度", "规定", "规范", "管理办法", "员工手册", "考勤", "休假", "薪酬", "福利", "报销标准"],
    QT_RISK: ["风险", "合规", "风控", "内控", "审计", "反舞弊", "廉洁", "反洗钱"],
    QT_APPROVAL: ["审批", "流程", "报销", "请款", "用印", "授权", "会签", "盖章"],
}


@dataclass
class RouteDecision:
    """路由结果。

    - ``question_type``：问题类型（合同/制度/风控/审批流程/其他）。
    - ``collections``：目标库列表，空列表表示全库。
    - ``is_multi_library``：是否需跨多库检索。
    - ``is_follow_up``：是否是对上一轮的追问。
    - ``source``：决策来源（rules / classifier / default）。
    - ``confidence``：置信度 0~1。
    """

    question_type: str = QT_OTHER
    collections: list[str] = field(default_factory=list)
    is_multi_library: bool = False
    is_follow_up: bool = False
    source: str = "default"
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "question_type": self.question_type,
            "collections": self.collections,
            "is_multi_library": self.is_multi_library,
            "is_follow_up": self.is_follow_up,
            "source": self.source,
            "confidence": self.confidence,
        }


class RuleRouter:
    """基于关键词的规则路由器。

    参数：
    - ``category_keywords``：类型 → 关键词列表，缺省用 :data:`DEFAULT_CATEGORY_KEYWORDS`。
    - ``type_to_collections``：类型 → 目标库，缺省用 :data:`DEFAULT_TYPE_TO_COLLECTIONS`。
    """

    def __init__(
        self,
        category_keywords: dict[str, list[str]] | None = None,
        type_to_collections: dict[str, list[str]] | None = None,
    ) -> None:
        self.category_keywords = category_keywords or DEFAULT_CATEGORY_KEYWORDS
        self.type_to_collections = type_to_collections or DEFAULT_TYPE_TO_COLLECTIONS

    def route(self, query: str, **ctx: Any) -> RouteDecision | None:
        """按关键词命中数分类；无命中返回 ``None``（交由分类器兜底）。"""
        text = (query or "").lower()
        scores: dict[str, int] = {}
        for cat, kws in self.category_keywords.items():
            scores[cat] = sum(1 for kw in kws if kw.lower() in text)

        best_score = max(scores.values())
        if best_score <= 0:
            return None

        top_cats = [c for c, s in scores.items() if s == best_score]
        collections: list[str] = []
        for c in top_cats:
            for coll in self.type_to_collections.get(c, []):
                if coll not in collections:
                    collections.append(coll)

        return RouteDecision(
            question_type=top_cats[0],
            collections=collections,
            is_multi_library=len(top_cats) > 1 or len(collections) > 1,
            is_follow_up=False,
            source="rules",
            confidence=min(0.95, 0.4 + 0.15 * best_score),
        )
