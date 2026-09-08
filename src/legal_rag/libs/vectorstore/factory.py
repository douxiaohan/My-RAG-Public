"""VectorStore 工厂：按配置的 provider 名创建 BaseVectorStore 实现。"""

from __future__ import annotations

from typing import Any, Callable

from legal_rag.core.errors import UnknownProviderError
from legal_rag.libs.vectorstore.base import BaseVectorStore

DEFAULT_PROVIDER = "memory"


class VectorStoreFactory:
    """按 ``provider`` 名创建 VectorStore 实现。"""

    _registry: dict[str, type[BaseVectorStore]] = {}

    @classmethod
    def register(cls, provider: str) -> Callable[[type[BaseVectorStore]], type[BaseVectorStore]]:
        def decorator(impl: type[BaseVectorStore]) -> type[BaseVectorStore]:
            cls._registry[provider] = impl
            return impl

        return decorator

    @classmethod
    def create(cls, cfg: dict[str, Any] | None = None) -> BaseVectorStore:
        cfg = dict(cfg or {})
        provider = cfg.pop("provider", DEFAULT_PROVIDER)
        if provider not in cls._registry:
            raise UnknownProviderError("vectorstore", provider, sorted(cls._registry))
        return cls._registry[provider](**cfg)
