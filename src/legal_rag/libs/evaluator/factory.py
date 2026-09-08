"""Evaluator 工厂：按配置的 provider 名创建 BaseEvaluator 实现。"""

from __future__ import annotations

from typing import Any, Callable

from legal_rag.core.errors import UnknownProviderError
from legal_rag.libs.evaluator.base import BaseEvaluator

DEFAULT_PROVIDER = "mock"


class EvaluatorFactory:
    """按 ``provider`` 名创建 Evaluator 实现。"""

    _registry: dict[str, type[BaseEvaluator]] = {}

    @classmethod
    def register(cls, provider: str) -> Callable[[type[BaseEvaluator]], type[BaseEvaluator]]:
        def decorator(impl: type[BaseEvaluator]) -> type[BaseEvaluator]:
            cls._registry[provider] = impl
            return impl

        return decorator

    @classmethod
    def create(cls, cfg: dict[str, Any] | None = None) -> BaseEvaluator:
        cfg = dict(cfg or {})
        provider = cfg.pop("provider", DEFAULT_PROVIDER)
        if provider not in cls._registry:
            raise UnknownProviderError("evaluator", provider, sorted(cls._registry))
        return cls._registry[provider](**cfg)
