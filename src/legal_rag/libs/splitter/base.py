"""Splitter 抽象基类（可插拔组件）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from legal_rag.core.types import Chunk, Document


class BaseSplitter(ABC):
    """Splitter 抽象接口：将 Document 切分为若干 Chunk。"""

    @abstractmethod
    def split(self, document: Document, **kwargs: Any) -> list[Chunk]:
        """将文档切分为知识单元列表。"""
        raise NotImplementedError
