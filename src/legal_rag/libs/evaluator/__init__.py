"""Evaluator 可插拔组件：抽象基类 + 工厂 + 实现。"""

from legal_rag.libs.evaluator.base import BaseEvaluator, EvalResult, EvalSample
from legal_rag.libs.evaluator.factory import EvaluatorFactory
from legal_rag.libs.evaluator import mock  # noqa: F401  # 触发 "mock" provider 注册
from legal_rag.libs.evaluator import ragas_evaluator  # noqa: F401  # 触发 "ragas" provider 注册
from legal_rag.libs.evaluator import legal_evaluator  # noqa: F401  # 触发 "legal" provider 注册

__all__ = ["BaseEvaluator", "EvaluatorFactory", "EvalResult", "EvalSample"]
