"""LLM 可插拔组件：抽象基类 + 工厂 + 实现。"""

from legal_rag.libs.llm.base import BaseLLM
from legal_rag.libs.llm.factory import LLMFactory
from legal_rag.libs.llm import mock  # noqa: F401  # 触发 "mock" provider 注册
from legal_rag.libs.llm import openai_compatible  # noqa: F401  # 触发 "openai_compatible" provider 注册
from legal_rag.libs.llm import azure  # noqa: F401  # 触发 "azure" provider 注册
from legal_rag.libs.llm import ollama  # noqa: F401  # 触发 "ollama" provider 注册

__all__ = ["BaseLLM", "LLMFactory"]
