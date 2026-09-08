"""Reranker 可插拔组件：抽象基类 + 工厂 + 实现。"""

from legal_rag.libs.reranker.base import BaseReranker
from legal_rag.libs.reranker.factory import RerankerFactory
from legal_rag.libs.reranker import none  # noqa: F401  # 触发 "none" provider 注册
from legal_rag.libs.reranker import cross_encoder  # noqa: F401  # 触发 "cross_encoder" provider 注册
from legal_rag.libs.reranker import llm_reranker  # noqa: F401  # 触发 "llm" provider 注册

__all__ = ["BaseReranker", "RerankerFactory"]
