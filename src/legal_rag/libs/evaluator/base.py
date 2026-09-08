"""Evaluator 抽象基类（可插拔组件）与评测数据契约。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EvalSample:
    """单条评测样本。"""

    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    ground_truth: str | None = None


@dataclass
class EvalResult:
    """评测结果：指标分数 + 明细。"""

    scores: dict[str, float] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)


class BaseEvaluator(ABC):
    """评估器抽象接口。"""

    @abstractmethod
    def evaluate(self, dataset: list[EvalSample]) -> EvalResult:
        """对评测集打分，返回 EvalResult。"""
        raise NotImplementedError
