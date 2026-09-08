"""Splitter 工厂：按配置的 provider 名创建 BaseSplitter 实现。"""

from __future__ import annotations

from typing import Any, Callable

from legal_rag.core.errors import UnknownProviderError
from legal_rag.libs.splitter.base import BaseSplitter

DEFAULT_PROVIDER = "mock"


class SplitterFactory:
    """按 ``provider`` 名创建 Splitter 实现。"""

    _registry: dict[str, type[BaseSplitter]] = {}

    @classmethod
    def register(cls, provider: str) -> Callable[[type[BaseSplitter]], type[BaseSplitter]]:
        def decorator(impl: type[BaseSplitter]) -> type[BaseSplitter]:
            cls._registry[provider] = impl
            return impl

        return decorator

    @classmethod
    def create(cls, cfg: dict[str, Any] | None = None) -> BaseSplitter:
        cfg = dict(cfg or {})
        provider = cfg.pop("provider", DEFAULT_PROVIDER)
        if provider not in cls._registry:
            raise UnknownProviderError("splitter", provider, sorted(cls._registry))
        return cls._registry[provider](**cfg)
