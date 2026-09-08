"""OpenAIEmbedding：OpenAI 兼容 Embedding 实现（openai SDK）。"""

from __future__ import annotations

import os
from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.libs.embedding.base import BaseEmbedding
from legal_rag.libs.embedding.factory import EmbeddingFactory


@EmbeddingFactory.register("openai")
class OpenAIEmbedding(BaseEmbedding):
    """OpenAI 兼容 Embedding 后端（如 OpenAI / DeepSeek / vLLM）。

    配置键（``config/settings.yaml`` 的 ``embedding`` 段）：
    - ``model``：模型名（默认 ``text-embedding-3-small``）。
    - ``base_url``：兼容服务端点（可选）。
    - ``api_key_env``：存放密钥的环境变量名（默认 ``OPENAI_API_KEY``）。
    - ``dimension``：向量维度（远程模型无法离线确定，须在配置中显式给出）。

    ``openai`` SDK 采用**延迟导入**。
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        base_url: str | None = None,
        api_key_env: str = "OPENAI_API_KEY",
        dimension: int = 1024,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self._dimension = dimension
        self.options = kwargs

        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ConfigError(f"环境变量 {api_key_env!r} 未设置：请将密钥写入 .env（不入库）")

        try:
            from openai import OpenAI  # 延迟导入重依赖
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 openai SDK，请执行 `uv pip install -e ".[embedding]"` 后重试'
            ) from exc

        self._client = OpenAI(api_key=api_key, base_url=base_url)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        resp = self._client.embeddings.create(
            model=self.model, input=list(texts), **{**self.options, **kwargs}
        )
        return [list(d.embedding) for d in resp.data]
