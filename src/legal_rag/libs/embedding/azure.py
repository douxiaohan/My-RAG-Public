"""AzureEmbedding：Azure OpenAI Embedding 实现（AzureOpenAI）。"""

from __future__ import annotations

import os
from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.libs.embedding.base import BaseEmbedding
from legal_rag.libs.embedding.factory import EmbeddingFactory


@EmbeddingFactory.register("azure")
class AzureEmbedding(BaseEmbedding):
    """Azure OpenAI Embedding 后端。

    配置键（``config/settings.yaml`` 的 ``embedding`` 段）：
    - ``deployment``（或 ``model``）：Azure 部署名。
    - ``azure_endpoint``：Azure OpenAI 资源端点。
    - ``api_key_env``：存放 Azure 密钥的环境变量名（默认 ``AZURE_OPENAI_API_KEY``）。
    - ``api_version``：API 版本（默认 ``2024-06-01``）。
    - ``dimension``：向量维度（须在配置中显式给出）。
    """

    def __init__(
        self,
        deployment: str | None = None,
        model: str | None = None,
        azure_endpoint: str | None = None,
        api_key_env: str = "AZURE_OPENAI_API_KEY",
        api_version: str = "2024-06-01",
        dimension: int = 1024,
        **kwargs: Any,
    ) -> None:
        self.deployment = deployment or model
        if not self.deployment:
            raise ConfigError("AzureEmbedding 需要 deployment（部署名）配置")
        if not azure_endpoint:
            raise ConfigError("AzureEmbedding 需要 azure_endpoint 配置")

        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ConfigError(f"环境变量 {api_key_env!r} 未设置：请将密钥写入 .env（不入库）")

        self._dimension = dimension
        self.options = kwargs

        try:
            from openai import AzureOpenAI  # 延迟导入重依赖
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 openai SDK，请执行 `uv pip install -e ".[embedding]"` 后重试'
            ) from exc

        self._client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=azure_endpoint,
            api_version=api_version,
        )

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        resp = self._client.embeddings.create(
            model=self.deployment, input=list(texts), **{**self.options, **kwargs}
        )
        return [list(d.embedding) for d in resp.data]
