"""LLM 抽象基类（可插拔组件）。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseLLM(ABC):
    """LLM 抽象接口。

    子类实现约定：
    - 必须实现 :meth:`complete`。
    - **不得在模块顶层 import 重依赖**（如 ``openai``），应在 ``__init__`` 或方法内
      延迟导入，以保证 ``legal_rag.libs.llm`` 包可被轻量导入（可插拔的关键）。
    """

    @abstractmethod
    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        """生成回复。

        Args:
            messages: 消息列表，元素形如 ``{"role": "system"|"user"|"assistant",
                "content": str}``。
            **kwargs: 后端特定参数（如 temperature、max_tokens）。

        Returns:
            生成的文本。
        """
        raise NotImplementedError
