"""Embedding 工厂：按配置的 provider 名创建 BaseEmbedding 实现。"""

from __future__ import annotations

from typing import Any, Callable

from legal_rag.core.errors import UnknownProviderError
from legal_rag.libs.embedding.base import BaseEmbedding

DEFAULT_PROVIDER = "mock"


class EmbeddingFactory:
    """按 ``provider`` 名创建 Embedding 实现。"""

    _registry: dict[str, type[BaseEmbedding]] = {}

    @classmethod
    def register(cls, provider: str) -> Callable[[type[BaseEmbedding]], type[BaseEmbedding]]:
        def decorator(impl: type[BaseEmbedding]) -> type[BaseEmbedding]:
            cls._registry[provider] = impl
            return impl

        return decorator

    @classmethod
    def create(cls, cfg: dict[str, Any] | None = None) -> BaseEmbedding:
        cfg = dict(cfg or {})
        provider = cfg.pop("provider", DEFAULT_PROVIDER)
        if provider not in cls._registry:
            raise UnknownProviderError("embedding", provider, sorted(cls._registry))
        return cls._registry[provider](**cfg)
