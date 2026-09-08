"""核心层：配置加载、数据契约、统一异常、组件注册表。"""

from legal_rag.core.errors import ConfigError, LegalRagError, UnknownProviderError
from legal_rag.core.settings import Settings, load_settings

__all__ = [
    "ConfigError",
    "LegalRagError",
    "UnknownProviderError",
    "Settings",
    "load_settings",
]
