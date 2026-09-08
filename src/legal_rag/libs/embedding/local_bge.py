"""LocalBGEEmbedding：本地 BGE 系列模型实现（sentence-transformers，内网离线推理）。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.libs.embedding.base import BaseEmbedding
from legal_rag.libs.embedding.factory import EmbeddingFactory
from legal_rag.libs.hf_offline import ensure_hf_offline, offline_from


@EmbeddingFactory.register("local_bge")
class LocalBGEEmbedding(BaseEmbedding):
    """本地 BGE Embedding（``sentence-transformers`` 推理）。

    配置键（``config/settings.yaml`` 的 ``embedding`` 段）：
    - ``model``：模型名或本地路径（如 ``BAAI/bge-m3``）。
    - ``device``：``cuda`` | ``cpu``（默认 ``cpu``）。
    - ``normalize``：是否归一化向量（默认 ``True``，BGE 检索建议开启）。
    - ``offline``：默认 ``True``（内网离线，见 :mod:`legal_rag.libs.hf_offline`）；
      设 ``false`` 才允许联网下载模型。

    ``sentence_transformers`` 采用**延迟导入**（在 ``__init__`` 内），未安装该依赖时
    本包仍可被轻量导入。
    """

    def __init__(
        self,
        model: str = "BAAI/bge-m3",
        device: str = "cpu",
        normalize: bool = True,
        **kwargs: Any,
    ) -> None:
        self.model_name = model
        self.device = device
        self.normalize = normalize
        self.options = kwargs

        # 内网离线：默认 True（模型须已缓存，快速失败而非卡 huggingface 网络重试）。
        # env 必须在 sentence_transformers import 前设置——huggingface_hub 把
        # HF_HUB_OFFLINE 读成 import 期常量，晚设会导致加载阶段仍发起网络请求。
        offline = offline_from(kwargs.get("offline"), default=True)
        ensure_hf_offline(offline)

        try:
            from sentence_transformers import SentenceTransformer  # 延迟导入重依赖
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 sentence-transformers，请执行 `uv pip install -e ".[embedding]"` 后重试'
            ) from exc

        self._model = SentenceTransformer(model, device=device, local_files_only=offline)

    @property
    def dimension(self) -> int:
        return self._model.get_sentence_embedding_dimension()

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        normalize_embeddings = kwargs.pop("normalize_embeddings", self.normalize)
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=normalize_embeddings,
            **kwargs,
        )
        return [v.tolist() for v in vectors]
