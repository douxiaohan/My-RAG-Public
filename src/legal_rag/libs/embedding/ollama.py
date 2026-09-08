"""OllamaEmbedding：本地 Ollama Embedding 实现（纯离线，无密钥）。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.libs.embedding.base import BaseEmbedding
from legal_rag.libs.embedding.factory import EmbeddingFactory


@EmbeddingFactory.register("ollama")
class OllamaEmbedding(BaseEmbedding):
    """本地 Ollama Embedding 后端（离线，无密钥）。

    配置键（``config/settings.yaml`` 的 ``embedding`` 段）：
    - ``model``：Ollama 嵌入模型名（如 ``bge-m3``、``nomic-embed-text``）。
    - ``host``：Ollama 服务地址（默认 ``http://localhost:11434``）。
    - ``dimension``：向量维度（须在配置中显式给出）。
    """

    def __init__(
        self,
        model: str = "bge-m3",
        host: str = "http://localhost:11434",
        dimension: int = 1024,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.host = host
        self._dimension = dimension
        self.options = kwargs

        try:
            import ollama  # 延迟导入重依赖
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 ollama SDK，请执行 `uv pip install -e ".[embedding]"` 后重试'
            ) from exc

        self._client = ollama.Client(host=host)

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        resp = self._client.embed(model=self.model, input=list(texts), **{**self.options, **kwargs})
        # 兼容 dict 与对象两种返回形态
        embs = resp.get("embeddings") if isinstance(resp, dict) else getattr(resp, "embeddings", None)
        if embs is None:
            return []
        return [list(e) for e in embs]
