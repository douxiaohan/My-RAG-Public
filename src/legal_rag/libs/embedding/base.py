"""Embedding 抽象基类（可插拔组件）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseEmbedding(ABC):
    """Embedding 抽象接口。

    子类实现约定：
    - 必须实现 ``dimension``（属性）与 ``embed_texts``。
    - **不得在模块顶层 import 重依赖**（如 ``sentence_transformers``），应在构造或
      方法内延迟导入，以保证包可被轻量导入。
    """

    @property
    @abstractmethod
    def dimension(self) -> int:
        """向量维度。"""
        raise NotImplementedError

    @abstractmethod
    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        """批量编码文本，返回与输入等长的向量列表。"""
        raise NotImplementedError

    def embed_query(self, text: str, **kwargs: Any) -> list[float]:
        """编码单条查询文本（默认取 ``embed_texts`` 的第一条）。"""
        return self.embed_texts([text], **kwargs)[0]
