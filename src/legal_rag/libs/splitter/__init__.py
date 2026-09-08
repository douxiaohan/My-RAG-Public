"""Splitter 可插拔组件：抽象基类 + 工厂 + 实现。"""

from legal_rag.libs.splitter.base import BaseSplitter
from legal_rag.libs.splitter.factory import SplitterFactory
from legal_rag.libs.splitter import mock  # noqa: F401  # 触发 "mock" provider 注册
from legal_rag.libs.splitter import structure  # noqa: F401  # 触发 "structure" provider 注册
from legal_rag.libs.splitter import recursive  # noqa: F401  # 触发 "recursive" provider 注册
from legal_rag.libs.splitter import table  # noqa: F401  # 触发 "table" provider 注册
from legal_rag.libs.splitter import fixed  # noqa: F401  # 触发 "fixed" provider 注册

__all__ = ["BaseSplitter", "SplitterFactory"]
