"""OllamaLLM：本地 Ollama 实现（纯离线，无 API 密钥）。"""

from __future__ import annotations

from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.libs.llm.base import BaseLLM
from legal_rag.libs.llm.factory import LLMFactory


@LLMFactory.register("ollama")
class OllamaLLM(BaseLLM):
    """本地 Ollama 后端（离线，无密钥）。

    配置键（``config/settings.yaml`` 的 ``llm`` 段）：
    - ``model``：Ollama 模型名（如 ``qwen2.5:7b``）。
    - ``host``：Ollama 服务地址（默认 ``http://localhost:11434``）。
    - ``temperature`` / ``max_tokens``：生成参数（``max_tokens`` 映射为 Ollama 的
      ``num_predict``）。
    """

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        host: str = "http://localhost:11434",
        temperature: float = 0.0,
        max_tokens: int = 2048,
        **kwargs: Any,
    ) -> None:
        self.model = model
        self.host = host
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.options = kwargs

        try:
            import ollama  # 延迟导入重依赖
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 ollama SDK，请执行 `uv pip install -e ".[llm]"` 后重试'
            ) from exc

        self._client = ollama.Client(host=host)

    def complete(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        temperature = kwargs.pop("temperature", self.temperature)
        num_predict = kwargs.pop("max_tokens", self.max_tokens)
        resp = self._client.chat(
            model=self.model,
            messages=messages,
            options={"temperature": temperature, "num_predict": num_predict},
            **{**self.options, **kwargs},
        )
        # 兼容 dict 与对象两种返回形态
        msg = resp.get("message") if isinstance(resp, dict) else getattr(resp, "message", None)
        if msg is None:
            return ""
        if isinstance(msg, dict):
            return msg.get("content", "") or ""
        return getattr(msg, "content", "") or ""
