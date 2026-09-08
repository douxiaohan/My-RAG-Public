"""MockEvaluator：占位实现，用于工厂接线与离线冒烟。"""

from __future__ import annotations

from typing import Any

from legal_rag.libs.evaluator.base import BaseEvaluator, EvalResult, EvalSample
from legal_rag.libs.evaluator.factory import EvaluatorFactory


@EvaluatorFactory.register("mock")
class MockEvaluator(BaseEvaluator):
    """不做真实打分，仅返回样本数量，供链路接线测试。"""

    def __init__(self, **kwargs: Any) -> None:
        self.options = kwargs

    def evaluate(self, dataset: list[EvalSample]) -> EvalResult:
        return EvalResult(scores={}, details={"evaluated": len(dataset)})
