"""E4 Router（规则 + 小模型分类兜底）测试。"""

from __future__ import annotations

from legal_rag.router import Router
from legal_rag.router.classifier import ClassifierRouter
from legal_rag.router.rules import QT_CONTRACT, QT_OTHER, RouteDecision, RuleRouter


class _FakeLLM:
    def __init__(self, raw: str = "", error: bool = False):
        self.raw = raw
        self.error = error

    def complete(self, messages, **kwargs):
        if self.error:
            raise RuntimeError("llm down")
        return self.raw


# ---- 规则路由 ----


def test_rule_router_classifies_contract():
    d = RuleRouter().route("合同违约如何解除？")
    assert d.question_type == QT_CONTRACT
    assert d.collections == ["contracts"]
    assert d.source == "rules"
    assert 0 < d.confidence <= 1


def test_rule_router_no_match_returns_none():
    assert RuleRouter().route("今天天气怎么样") is None


def test_rule_router_multi_library_on_tie():
    d = RuleRouter().route("报销流程")  # 报销(流程) + 流程 → 审批流程
    assert d.question_type == "审批流程"
    assert not d.is_multi_library


def test_rule_router_multi_library_across_categories():
    # 「合同审批」同时命中 合同(1) + 审批流程(1)，打平 → 跨库
    d = RuleRouter().route("合同审批")
    assert d.is_multi_library
    assert "contracts" in d.collections and "approval" in d.collections


def test_rule_router_custom_keywords_and_mapping():
    r = RuleRouter(
        category_keywords={"合同": ["购销"]},
        type_to_collections={"合同": ["sales_contracts"], "制度": ["p"], "风控": ["r"], "审批流程": ["a"], "其他": []},
    )
    d = r.route("购销合同纠纷")
    assert d.question_type == "合同"
    assert d.collections == ["sales_contracts"]


# ---- 分类器 ----


def test_classifier_parses_valid_json():
    c = ClassifierRouter(
        llm=_FakeLLM('{"question_type":"合同","is_multi_library":false,'
                     '"is_follow_up":true,"confidence":0.9}')
    )
    d = c.classify("那份合同的违约责任？")
    assert d.question_type == "合同"
    assert d.collections == ["contracts"]
    assert d.is_follow_up is True
    assert d.source == "classifier"
    assert d.confidence == 0.9


def test_classifier_falls_back_on_invalid_json():
    c = ClassifierRouter(llm=_FakeLLM("这不是 JSON"))
    d = c.classify("问题")
    assert d.question_type == QT_OTHER
    assert d.source == "classifier"
    assert d.confidence == 0.0


def test_classifier_falls_back_on_llm_error():
    c = ClassifierRouter(llm=_FakeLLM(error=True))
    d = c.classify("问题")
    assert d.question_type == QT_OTHER
    assert d.collections == []


def test_classifier_no_llm_returns_other():
    c = ClassifierRouter()
    d = c.classify("问题")
    assert d.question_type == QT_OTHER
    assert d.source == "classifier"


# ---- 编排 ----


def test_router_prefers_rules():
    r = Router()
    d = r.route("合同违约")
    assert d.source == "rules"
    assert d.question_type == "合同"


def test_router_falls_back_to_classifier():
    classifier = ClassifierRouter(
        llm=_FakeLLM('{"question_type":"风控","is_multi_library":false,'
                     '"is_follow_up":false,"confidence":0.8}')
    )
    r = Router(classifier=classifier)
    d = r.route("一个规则没覆盖的问题")
    assert d.source == "classifier"
    assert d.question_type == "风控"


def test_router_default_when_all_miss():
    r = Router(default_collections=["contracts", "policies"])
    d = r.route("完全无关键词也无模型的问题")
    assert d.source == "classifier"  # 分类器无 LLM → 其他
    assert d.question_type == QT_OTHER
    assert d.collections == ["contracts", "policies"]


def test_route_decision_to_dict():
    d = RouteDecision(question_type="合同", collections=["contracts"], source="rules", confidence=0.7)
    assert d.to_dict() == {
        "question_type": "合同",
        "collections": ["contracts"],
        "is_multi_library": False,
        "is_follow_up": False,
        "source": "rules",
        "confidence": 0.7,
    }
