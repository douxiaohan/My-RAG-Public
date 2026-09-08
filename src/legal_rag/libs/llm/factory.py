"""LLM 工厂：按配置的 provider 名创建 BaseLLM 实现。"""

from __future__ import annotations

from typing import Any, Callable

from legal_rag.core.errors import UnknownProviderError
from legal_rag.libs.llm.base import BaseLLM

DEFAULT_PROVIDER = "mock"


class LLMFactory:
    """按 ``provider`` 名创建 LLM 实现。

    实现类通过 ``@LLMFactory.register("xxx")`` 自注册；``create`` 从配置 dict 中
    取出 ``provider``，将其余键值作为构造参数传入实现类。新增后端只需新增实现文件
    并在其上加一行注册装饰器，无需改动本工厂。
    """

    _registry: dict[str, type[BaseLLM]] = {}

    @classmethod
    def register(cls, provider: str) -> Callable[[type[BaseLLM]], type[BaseLLM]]:
        """装饰器：将实现类注册到 ``provider`` 名下。"""

        def decorator(impl: type[BaseLLM]) -> type[BaseLLM]:
            cls._registry[provider] = impl
            return impl

        return decorator

    @classmethod
    def create(cls, cfg: dict[str, Any] | None = None) -> BaseLLM:
        cfg = dict(cfg or {})
        provider = cfg.pop("provider", DEFAULT_PROVIDER)
        if provider not in cls._registry:
            raise UnknownProviderError("llm", provider, sorted(cls._registry))
        return cls._registry[provider](**cfg)
