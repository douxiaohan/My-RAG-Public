"""CrossEncoderReranker：基于 sentence-transformers CrossEncoder 的本地精排实现。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import RetrievalResult
from legal_rag.libs.hf_offline import ensure_hf_offline, offline_from
from legal_rag.libs.reranker.base import BaseReranker
from legal_rag.libs.reranker.factory import RerankerFactory


@RerankerFactory.register("cross_encoder")
class CrossEncoderReranker(BaseReranker):
    """本地 Cross-Encoder 精排（``BAAI/bge-reranker-v2-m3``）。

    配置键（``config/settings.yaml`` 的 ``reranker`` 段）：
    - ``model``：重排模型名或本地路径。
    - ``device``：``cuda`` | ``cpu`` | ``None``（自动，默认）。
    - ``max_length``：输入截断长度（可选，缺省用模型默认）。
    - ``offline``：默认 ``True``（内网离线，见 :mod:`legal_rag.libs.hf_offline`）。

    ``sentence_transformers.CrossEncoder`` 延迟导入；``predict`` 输出的相关分数会写回
    每个结果的 ``score``，按分数降序截断到 ``top_n``。
    """

    def __init__(
        self,
        model: str = "BAAI/bge-reranker-v2-m3",
        device: str | None = None,
        max_length: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.model_name = model
        self.device = device
        self.max_length = max_length
        self.options = kwargs

        # 内网离线：默认 True（模型须已缓存，快速失败而非卡 huggingface 网络重试）。
        # env 必须在 sentence_transformers import 前设置——huggingface_hub 把
        # HF_HUB_OFFLINE 读成 import 期常量，晚设会导致加载阶段仍发起网络请求。
        offline = offline_from(kwargs.get("offline"), default=True)
        ensure_hf_offline(offline)

        try:
            from sentence_transformers import CrossEncoder  # 延迟导入重依赖
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 sentence-transformers，请执行 `uv pip install -e ".[reranker]"` 后重试'
            ) from exc

        init_kwargs: dict[str, Any] = {"device": device, "local_files_only": offline}
        if max_length is not None:
            init_kwargs["max_length"] = max_length
        self._model = CrossEncoder(model, **init_kwargs)

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_n: int,
        **kwargs: Any,
    ) -> list[RetrievalResult]:
        if not candidates:
            return []
        pairs = [(query, c.content) for c in candidates]
        scores = self._model.predict(pairs, **kwargs)
        ranked = sorted(zip(candidates, scores), key=lambda t: float(t[1]), reverse=True)
        return [replace(c, score=float(s)) for c, s in ranked[:top_n]]
