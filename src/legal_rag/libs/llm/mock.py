"""MockLLM：可预测的假实现，用于单测与离线开发。"""

from __future__ import annotations

from typing import Any

from legal_rag.libs.llm.base import BaseLLM
from legal_rag.libs.llm.factory import LLMFactory


@LLMFactory.register("mock")
class MockLLM(BaseLLM):
    """返回确定性输出的假 LLM：回显最后一条 user 消息，便于测试断言。"""

    def __init__(self, model: str = "mock-model", **kwargs: Any) -> None:
        self.model = model
        self.options = kwargs

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        last_user = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                last_user = m.get("content", "")
                break
        return f"[mock:{self.model}] {last_user}"
