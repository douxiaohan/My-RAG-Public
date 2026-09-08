"""I3 法务扩展指标（引用率/条款命中率/幻觉率）测试。"""

from __future__ import annotations

import pytest

from legal_rag.libs.evaluator.base import EvalSample
from legal_rag.libs.evaluator.legal_evaluator import LegalEvaluator, has_citation, normalize


def test_has_citation_markers():
    assert has_citation("依据《劳动合同法》第十九条。")
    assert has_citation("见 [1] 引用。")
    assert has_citation("第20条 试用期解除规定。")
    assert not has_citation("可以解除劳动合同。")
    assert not has_citation(None)


def test_normalize_strips_whitespace():
    assert normalize(" 六个月 \n") == "六个月"
    assert normalize(None) == ""


def test_evaluate_computes_three_metrics():
    ds = [
        EvalSample(question="q1", answer="依据《劳动合同法》第十九条，试用期不得超过六个月。",
                   contexts=["证据一"], ground_truth="六个月"),
        EvalSample(question="q2", answer="可以解除。", contexts=["证据二"], ground_truth="解除"),
        EvalSample(question="q3", answer="无法确定。", contexts=[], ground_truth=None),
    ]
    result = LegalEvaluator().evaluate(ds)
    assert result.scores["citation_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert result.scores["hallucination_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert result.scores["clause_hit_rate"] == pytest.approx(1.0)  # 2/2
    assert result.details["clause_denom"] == 2


def test_clause_hit_rate_omitted_without_ground_truth():
    ds = [EvalSample(question="q", answer="回答", contexts=[], ground_truth=None)]
    result = LegalEvaluator().evaluate(ds)
    assert "clause_hit_rate" not in result.scores


def test_empty_dataset_returns_empty_scores():
    result = LegalEvaluator().evaluate([])
    assert result.scores == {}
    assert result.details["evaluated"] == 0


def test_hallucination_counts_answer_without_context():
    ds = [
        EvalSample(question="q1", answer="有据可依。", contexts=["c"], ground_truth=None),
        EvalSample(question="q2", answer="无据回答。", contexts=[], ground_truth=None),
    ]
    result = LegalEvaluator().evaluate(ds)
    assert result.scores["hallucination_rate"] == pytest.approx(0.5)


def test_factory_registers_legal():
    from legal_rag.libs.evaluator.factory import EvaluatorFactory

    assert "legal" in EvaluatorFactory._registry
