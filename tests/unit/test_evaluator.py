"""B6 Evaluator 抽象接口与工厂测试。"""

from __future__ import annotations

import pytest

from legal_rag.core.errors import UnknownProviderError
from legal_rag.libs.evaluator import BaseEvaluator, EvalSample, EvaluatorFactory


def test_base_evaluator_is_abstract():
    with pytest.raises(TypeError):
        BaseEvaluator()


def test_factory_creates_mock():
    ev = EvaluatorFactory.create({"provider": "mock"})
    assert isinstance(ev, BaseEvaluator)


def test_factory_default_provider_is_mock():
    ev = EvaluatorFactory.create({})
    assert isinstance(ev, BaseEvaluator)


def test_factory_unknown_provider_raises():
    with pytest.raises(UnknownProviderError) as exc:
        EvaluatorFactory.create({"provider": "nope"})
    assert "evaluator" in str(exc.value)


def test_mock_evaluator_reports_count():
    ev = EvaluatorFactory.create({"provider": "mock"})
    result = ev.evaluate([EvalSample(question="q", answer="a") for _ in range(3)])
    assert result.details["evaluated"] == 3
