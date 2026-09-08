"""统一异常定义。"""

from __future__ import annotations


class LegalRagError(Exception):
    """项目根异常。"""


class ConfigError(LegalRagError):
    """配置加载 / 校验错误。"""


class UnknownProviderError(LegalRagError):
    """未知的 provider 名（用于六类可插拔组件的工厂）。"""

    def __init__(self, component: str, provider: str, known: list[str]) -> None:
        self.component = component
        self.provider = provider
        self.known = known
        super().__init__(
            f"未知的 {component} provider: {provider!r}（可选: {', '.join(known)}）"
        )
