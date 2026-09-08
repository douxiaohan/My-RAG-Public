"""RagasEvaluator：RAGAS 评估器实现（Faithfulness/Relevancy/Recall/Precision）。

把 Golden 测试集转成 RAGAS ``datasets.Dataset``，跑四指标并归一为
:class:`EvalResult.scores`（key 与 dashboard ``METRIC_GROUPS`` 对齐）：

    faithfulness / answer_relevancy / context_recall / context_precision

``ragas`` 与 ``datasets`` 均为重依赖，延迟到 ``evaluate`` 内导入，缺失抛
``ConfigError``（保证包可被轻量导入，单测用 Fake 注入）。
"""

from __future__ import annotations

import os
from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.libs.evaluator.base import BaseEvaluator, EvalResult, EvalSample
from legal_rag.libs.evaluator.factory import EvaluatorFactory

# RAGAS 四指标 → ragas.metrics 属性名（key 与 dashboard/eval_view.METRIC_GROUPS 对齐）
METRIC_ATTRS = {
    "faithfulness": "faithfulness",
    "answer_relevancy": "answer_relevancy",
    "context_recall": "context_recall",
    "context_precision": "context_precision",
}

DEFAULT_METRICS = tuple(METRIC_ATTRS)

# 默认 judge 与 embedding（本地 Ollama，离线无密钥，与 settings.yaml evaluator 段对齐）
DEFAULT_JUDGE_MODEL = "qwen3:8b"
DEFAULT_JUDGE_HOST = "http://localhost:11434"
DEFAULT_EMBEDDING_MODEL = "bge-m3"
DEFAULT_EMBEDDING_HOST = "http://localhost:11434"


@EvaluatorFactory.register("ragas")
class RagasEvaluator(BaseEvaluator):
    """RAGAS 评测：Golden 集 → RAGAS Dataset → 四指标打分。"""

    def __init__(
        self,
        llm_judge: str | None = None,
        metrics: list[str] | None = None,
        **kwargs: Any,
    ) -> None:
        self.llm_judge = llm_judge or kwargs.get("judge_model", DEFAULT_JUDGE_MODEL)
        self.metric_names = list(metrics or DEFAULT_METRICS)
        for name in self.metric_names:
            if name not in METRIC_ATTRS:
                raise ConfigError(f"未知 RAGAS 指标: {name!r}（可选: {list(METRIC_ATTRS)}）")
        self.options = kwargs

    def evaluate(self, dataset: list[EvalSample]) -> EvalResult:
        if not dataset:
            return EvalResult(scores={}, details={"evaluated": 0, "metrics": self.metric_names})

        ragas, evaluate_fn, ragas_metrics = self._load_ragas()
        ds = self._build_dataset(dataset)
        result = evaluate_fn(
            ds,
            metrics=[self._metric(ragas_metrics, n) for n in self.metric_names],
            llm=self._build_judge(),
            embeddings=self._build_embeddings(),
            run_config=self._build_run_config(),
        )
        return EvalResult(
            scores=self._extract_scores(result),
            details={"evaluated": len(dataset), "metrics": self.metric_names},
        )

    # ---- 内部 ----

    def _load_ragas(self) -> tuple[Any, Any, Any]:
        try:
            import ragas
            from ragas import evaluate
            from ragas import metrics as ragas_metrics
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 ragas，请执行 `uv pip install -e ".[eval]"` 后重试'
            ) from exc
        return ragas, evaluate, ragas_metrics

    @staticmethod
    def _build_dataset(dataset: list[EvalSample]) -> Any:
        try:
            from datasets import Dataset, Features, Sequence, Value
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 datasets（ragas 依赖），请执行 `uv pip install -e ".[eval]"` 后重试'
            ) from exc
        # 显式固定 contexts 为 Sequence[string]：datasets 对空 contexts（如「反例」）
        # 会推断成 List[null]，而 ragas 列校验要求 Sequence[string]，否则报错。
        features = Features(
            {
                "question": Value("string"),
                "answer": Value("string"),
                "contexts": Sequence(Value("string")),
                "ground_truth": Value("string"),
            }
        )
        return Dataset.from_dict(
            {
                "question": [s.question for s in dataset],
                "answer": [s.answer for s in dataset],
                "contexts": [list(s.contexts) for s in dataset],
                "ground_truth": [s.ground_truth or "" for s in dataset],
            },
            features=features,
        )

    @staticmethod
    def _metric(ragas_metrics: Any, name: str) -> Any:
        attr = METRIC_ATTRS[name]
        if not hasattr(ragas_metrics, attr):
            raise ConfigError(f"ragas.metrics 缺少指标 {attr}")
        if name == "answer_relevancy":
            # DeepSeek 等 OpenAI 兼容端点仅支持 n=1，而 ragas 默认 strictness=3 会发 n=3 → 400。
            # 用 strictness=1（每个答案只生成 1 个候选问题）兼容远端 judge；其余三指标
            # reproducibility 默认即为 1，无需处理。
            try:
                from ragas.metrics._answer_relevance import AnswerRelevancy

                return AnswerRelevancy(strictness=1)
            except (ImportError, AttributeError):  # 单测 fake ragas 无该子模块，回退默认实例
                pass
        return getattr(ragas_metrics, attr)

    def _build_judge(self) -> Any:
        """构建 ragas judge LLM。

        ``judge_provider=openai_compatible`` 时走远程 OpenAI 兼容端点（如 DeepSeek），
        密钥从 ``judge_api_key_env`` 指定的环境变量读取；否则默认本地 Ollama（离线无密钥）。
        """
        provider = self.options.get("judge_provider", "ollama")
        if provider in ("openai_compatible", "openai", "deepseek"):
            try:
                from langchain_openai import ChatOpenAI
            except ImportError as exc:  # pragma: no cover
                raise ConfigError(
                    '未安装 langchain-openai，请执行 `uv pip install -e ".[eval]"` 后重试'
                ) from exc
            key_env = self.options.get("judge_api_key_env", "DEEPSEEK_API_KEY")
            api_key = os.environ.get(key_env)
            if not api_key:
                raise ConfigError(f"环境变量 {key_env!r} 未设置：请将 API 密钥写入 .env（不入库）")
            base_url = self.options.get("judge_base_url", "https://api.deepseek.com/v1")
            return ChatOpenAI(model=self.llm_judge, base_url=base_url, api_key=api_key, temperature=0.0)

        try:
            from langchain_community.chat_models import ChatOllama
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 langchain-community（ragas 依赖），请执行 `uv pip install -e ".[eval]"` 后重试'
            ) from exc
        host = self.options.get("judge_host", DEFAULT_JUDGE_HOST)
        return ChatOllama(model=self.llm_judge, base_url=host, temperature=0.0)

    def _build_embeddings(self) -> Any:
        """构建 ragas embeddings（默认本地 Ollama bge-m3，离线）。"""
        try:
            from langchain_community.embeddings import OllamaEmbeddings
        except ImportError as exc:  # pragma: no cover
            raise ConfigError(
                '未安装 langchain-community（ragas 依赖），请执行 `uv pip install -e ".[eval]"` 后重试'
            ) from exc
        model = self.options.get("embedding_model", DEFAULT_EMBEDDING_MODEL)
        host = self.options.get("embedding_host", DEFAULT_EMBEDDING_HOST)
        return OllamaEmbeddings(model=model, base_url=host)

    def _build_run_config(self) -> Any:
        """ragas 运行配置：低并发 + 长超时，适配慢速本地 Ollama judge。"""
        try:
            from ragas.run_config import RunConfig
        except ImportError as exc:  # pragma: no cover
            raise ConfigError('ragas.run_config 不可用，请重装 ragas 后重试') from exc
        return RunConfig(
            timeout=int(self.options.get("timeout", 600)),
            max_retries=int(self.options.get("max_retries", 3)),
            max_workers=int(self.options.get("max_workers", 4)),
        )

    def _extract_scores(self, result: Any) -> dict[str, float]:
        scores: dict[str, float] = {}
        if isinstance(result, dict):
            for k, v in result.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    scores[str(k)] = float(v)
            return scores

        raw = getattr(result, "scores", None)
        if raw is not None:
            for sc in raw:
                name = getattr(sc, "name", None)
                val = getattr(sc, "value", None)
                if name and isinstance(val, (int, float)) and not isinstance(val, bool):
                    scores[str(name)] = float(val)
            return scores

        # 兼容 result[metric_name] 下标访问
        for name in self.metric_names:
            try:
                val = result[name]
            except Exception:  # noqa: BLE001 - 下标形态差异
                continue
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                scores[str(name)] = float(val)
        return scores
