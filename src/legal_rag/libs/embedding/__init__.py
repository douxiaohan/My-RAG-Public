"""Embedding 可插拔组件：抽象基类 + 工厂 + 实现。"""

from legal_rag.libs.embedding.base import BaseEmbedding
from legal_rag.libs.embedding.factory import EmbeddingFactory
from legal_rag.libs.embedding import mock  # noqa: F401  # 触发 "mock" provider 注册
from legal_rag.libs.embedding import local_bge  # noqa: F401  # 触发 "local_bge" provider 注册
from legal_rag.libs.embedding import openai  # noqa: F401  # 触发 "openai" provider 注册
from legal_rag.libs.embedding import azure  # noqa: F401  # 触发 "azure" provider 注册
from legal_rag.libs.embedding import ollama  # noqa: F401  # 触发 "ollama" provider 注册

__all__ = ["BaseEmbedding", "EmbeddingFactory"]
