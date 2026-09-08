"""VectorStore 可插拔组件：抽象基类 + 工厂 + 实现。"""

from legal_rag.libs.vectorstore.base import BaseVectorStore
from legal_rag.libs.vectorstore.factory import VectorStoreFactory
from legal_rag.libs.vectorstore import memory  # noqa: F401  # 触发 "memory" provider 注册
from legal_rag.libs.vectorstore import chroma  # noqa: F401  # 触发 "chromadb" provider 注册
from legal_rag.libs.vectorstore import faiss  # noqa: F401  # 触发 "faiss" provider 注册

__all__ = ["BaseVectorStore", "VectorStoreFactory"]
