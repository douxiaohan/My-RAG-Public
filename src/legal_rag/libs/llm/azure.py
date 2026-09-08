"""AzureLLM：Azure OpenAI 实现（基于 openai SDK 的 AzureOpenAI 客户端）。"""

from __future__ import annotations

import os
from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.libs.llm.base import BaseLLM
from legal_rag.libs.llm.factory import LLMFactory


@LLMFactory.register("azure")
class AzureLLM(BaseLLM):
    """Azure OpenAI 后端。

    配置键（``config/settings.yaml`` 的 ``llm`` 段）：
    - ``deployment``（或 ``model``）：Azure 部署名。
    - ``azure_endpoint``：Azure OpenAI 资源端点。
    - ``api_key_env``：存放 Azure 密钥的环境变量名（密钥不入配置）。
    - ``api_version``：Azure API 版本（默认 ``2024-06-01``）。
    - ``temperature`` / ``max_tokens``：生成参数。
    """

    def __init__(
        self,
        deployment: str | None = None,
        model: str | None = None,
        azure_endpoint: str | None = None,
        api_key_env: str = "AZURE_OPENAI_API_KEY",
        api_version: str = "2024-06-01",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> None:
        self.deployment = deployment or model
        if not self.deployment:
            raise ConfigError("AzureLLM 需要 deployment（部署名）配置")
        if not azure_endpoint:
            raise ConfigError("AzureLLM 需要 azure_endpoint 配置")

        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ConfigError(f"环境变量 {api_key_env!r} 未设置：请将密钥写入 .env（不入库）")

        self.api_version = api_version
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.options = kwargs

        try:
            from openai import AzureOpenAI  # 延迟导入重依赖
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 openai SDK，请执行 `uv pip install -e ".[llm]"` 后重试'
            ) from exc

        self._client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        temperature = kwargs.pop("temperature", self.temperature)
        max_tokens = kwargs.pop("max_tokens", self.max_tokens)
        resp = self._client.chat.completions.create(
            model=self.deployment,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            **{**self.options, **kwargs},
        )
        return resp.choices[0].message.content or ""
