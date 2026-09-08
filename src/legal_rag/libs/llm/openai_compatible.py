"""OpenAICompatibleLLM：OpenAI 兼容协议实现（DeepSeek / Qwen / vLLM / Azure / Ollama）。"""

from __future__ import annotations

import os
from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.libs.llm.base import BaseLLM
from legal_rag.libs.llm.factory import LLMFactory


@LLMFactory.register("openai_compatible")
class OpenAICompatibleLLM(BaseLLM):
    """基于 ``openai`` SDK 的 OpenAI 兼容后端。

    配置键（来自 ``config/settings.yaml`` 的 ``llm`` 段）：
    - ``model``：模型名（如 ``deepseek-chat``）。
    - ``base_url``：兼容服务端点（如 ``https://api.deepseek.com/v1``）。
    - ``api_key_env``：存放 API 密钥的**环境变量名**（密钥本身不入配置、不入库）。
    - ``temperature`` / ``max_tokens``：生成参数，可用 ``complete(**kwargs)`` 覆盖。

    ``openai`` SDK 采用**延迟导入**（在 ``__init__`` 内），保证无该依赖时本包仍可被
    轻量导入；仅在真正实例化此实现时才要求已安装 ``openai``。
    """

    def __init__(
        self,
        model: str = "deepseek-chat",
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.options = kwargs

        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ConfigError(
                f"环境变量 {api_key_env!r} 未设置：请将 API 密钥写入 .env（不入库）"
            )

        try:
            from openai import OpenAI  # 延迟导入重依赖
        except ImportError as exc:  # pragma: no cover - 依赖缺失属运行期环境问题
            raise ConfigError(
                "未安装 openai SDK，请执行 `uv pip install -e \".[llm]\"` 后重试"
            ) from exc

        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        temperature = kwargs.pop("temperature", self.temperature)
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **{**self.options, **kwargs},
        )
        content = resp.choices[0].message.content
        return content or ""
