"""LLMReranker：复用 LLM 对候选精排（无本地重排模型时的方案）。"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any

from legal_rag.core.types import RetrievalResult
from legal_rag.libs.llm.base import BaseLLM
from legal_rag.libs.llm.factory import LLMFactory
from legal_rag.libs.reranker.base import BaseReranker
from legal_rag.libs.reranker.factory import RerankerFactory

DEFAULT_PROMPT = (
    "你是法务文档检索的重排器。给定一个问题与若干候选条款，请为每个候选按与问题的相关性"
    "打一个 0 到 1 之间的分数（保留两位小数，越高越相关）。\n\n"
    "问题：{query}\n\n"
    "候选：\n{candidates}\n\n"
    '请仅输出 JSON：{{"scores": {{"1": 0.95, "2": 0.30}}}}\n'
    "其中键为候选编号，值为相关性分数。"
)


@RerankerFactory.register("llm")
class LLMReranker(BaseReranker):
    """用 LLM 对候选重排（复用已配置的 LLM）。

    构造参数：
    - ``llm``：``BaseLLM`` 实例（直接注入，优先）。
    - ``llm_config``：dict，缺省时经 ``LLMFactory`` 创建（如无则回退 MockLLM）。
    - ``prompt_template``：自定义 prompt 模板（含 ``{query}`` / ``{candidates}`` 占位符）。

    LLM 输出解析失败（非 JSON）时**安全回退**：保持候选原始顺序并截断，不中断链路。
    """

    def __init__(
        self,
        llm: BaseLLM | None = None,
        llm_config: dict[str, Any] | None = None,
        prompt_template: str | None = None,
        **kwargs: Any,
    ) -> None:
        self.options = kwargs
        self.prompt_template = prompt_template or DEFAULT_PROMPT
        self._llm = llm if llm is not None else LLMFactory.create(llm_config or {})

    def rerank(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_n: int,
        **kwargs: Any,
    ) -> list[RetrievalResult]:
        if not candidates:
            return []
        prompt = self._build_prompt(query, candidates)
        response = self._llm.complete([{"role": "user", "content": prompt}])
        scores = self._parse_scores(response, len(candidates))
        if not scores:
            return candidates[:top_n]  # 解析失败回退原顺序

        ranked = sorted(
            enumerate(candidates),
            key=lambda t: scores.get(t[0], 0.0),
            reverse=True,
        )
        return [replace(c, score=scores.get(i, c.score)) for i, c in ranked[:top_n]]

    # ---- 内部实现 ----

    def _build_prompt(self, query: str, candidates: list[RetrievalResult]) -> str:
        lines = [f"[{i + 1}] {c.content}" for i, c in enumerate(candidates)]
        return self.prompt_template.format(
            query=query, candidates="\n".join(lines)
        )

    @staticmethod
    def _parse_scores(response: str, n: int) -> dict[int, float]:
        scores: dict[int, float] = {}
        try:
            data = json.loads(response)
            raw = data.get("scores", data)
            if isinstance(raw, dict):
                for k, v in raw.items():
                    idx = int(k) - 1
                    if 0 <= idx < n:
                        scores[idx] = float(v)
        except (json.JSONDecodeError, ValueError, TypeError, AttributeError):
            pass

        if not scores:
            for m in re.finditer(r"(\d+)\s*[:：]\s*([0-9.]+)", response):
                idx = int(m.group(1)) - 1
                if 0 <= idx < n:
                    scores[idx] = float(m.group(2))
        return scores
