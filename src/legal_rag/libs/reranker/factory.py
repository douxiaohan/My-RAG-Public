"""Reranker 工厂：按配置的 provider 名创建 BaseReranker 实现。"""

from __future__ import annotations

from typing import Any, Callable

from legal_rag.core.errors import UnknownProviderError
from legal_rag.libs.reranker.base import BaseReranker

DEFAULT_PROVIDER = "none"


class RerankerFactory:
    """按 ``provider`` 名创建 Reranker 实现。"""

    _registry: dict[str, type[BaseReranker]] = {}

    @classmethod
    def register(cls, provider: str) -> Callable[[type[BaseReranker]], type[BaseReranker]]:
        def decorator(impl: type[BaseReranker]) -> type[BaseReranker]:
            cls._registry[provider] = impl
            return impl

        return decorator

    @classmethod
    def create(cls, cfg: dict[str, Any] | None = None) -> BaseReranker:
        cfg = dict(cfg or {})
        provider = cfg.pop("provider", DEFAULT_PROVIDER)
        if provider not in cls._registry:
            raise UnknownProviderError("reranker", provider, sorted(cls._registry))
        return cls._registry[provider](**cfg)
