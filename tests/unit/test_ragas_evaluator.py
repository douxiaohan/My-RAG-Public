"""I2 RagasEvaluator 接线（Faithfulness/Relevancy/Recall/Precision）测试。"""

from __future__ import annotations

import builtins
import sys
import types

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.libs.evaluator.base import EvalSample
from legal_rag.libs.evaluator.ragas_evaluator import RagasEvaluator

FAKE_SCORES = {
    "faithfulness": 0.9,
    "answer_relevancy": 0.8,
    "context_recall": 0.7,
    "context_precision": 0.6,
}


def _install_fake_ragas(monkeypatch, scores=None):
    scores = scores or FAKE_SCORES

    class _Dummy:
        def __init__(self, *args, **kwargs):
            pass

    metrics = types.SimpleNamespace(
        faithfulness="F",
        answer_relevancy="AR",
        context_recall="CR",
        context_precision="CP",
    )

    def evaluate(ds, metrics=None, **kwargs):
        return dict(scores)  # dict 形态，触发 _extract_scores 分支一

    ragas = types.ModuleType("ragas")
    ragas.evaluate = evaluate
    ragas.metrics = metrics
    run_config = types.ModuleType("ragas.run_config")
    run_config.RunConfig = _Dummy
    ragas.run_config = run_config

    class _Dataset:
        @staticmethod
        def from_dict(rows, **kwargs):
            return {"__dataset__": rows}

    datasets = types.ModuleType("datasets")
    datasets.Dataset = _Dataset
    datasets.Features = _Dummy
    datasets.Sequence = _Dummy
    datasets.Value = _Dummy

    # ragas judge/embedding 默认走 langchain_community（Ollama），延迟导入发生在
    # evaluate 内，需一并注入 fake，否则缺依赖抛 ConfigError。
    chat_models = types.ModuleType("langchain_community.chat_models")
    chat_models.ChatOllama = _Dummy
    embeddings = types.ModuleType("langchain_community.embeddings")
    embeddings.OllamaEmbeddings = _Dummy
    langchain_community = types.ModuleType("langchain_community")
    langchain_community.chat_models = chat_models
    langchain_community.embeddings = embeddings

    monkeypatch.setitem(sys.modules, "ragas", ragas)
    monkeypatch.setitem(sys.modules, "ragas.run_config", run_config)
    monkeypatch.setitem(sys.modules, "datasets", datasets)
    monkeypatch.setitem(sys.modules, "langchain_community", langchain_community)
    monkeypatch.setitem(sys.modules, "langchain_community.chat_models", chat_models)
    monkeypatch.setitem(sys.modules, "langchain_community.embeddings", embeddings)


def _force_ragas_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ragas" or name.startswith("ragas.") or name == "datasets" or name.startswith("datasets."):
            raise ImportError("no ragas")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_evaluate_extracts_scores(monkeypatch):
    _install_fake_ragas(monkeypatch)
    ev = RagasEvaluator()
    result = ev.evaluate([EvalSample(question="q", answer="a", contexts=["c"], ground_truth="g")])
    assert result.scores == FAKE_SCORES
    assert result.details["evaluated"] == 1


def test_empty_dataset_short_circuits():
    ev = RagasEvaluator()
    result = ev.evaluate([])
    assert result.scores == {}
    assert result.details["evaluated"] == 0


def test_missing_ragas_raises_config_error(monkeypatch):
    _force_ragas_missing(monkeypatch)
    ev = RagasEvaluator()
    with pytest.raises(ConfigError):
        ev.evaluate([EvalSample(question="q", answer="a", contexts=["c"])])


def test_unknown_metric_raises_config_error():
    with pytest.raises(ConfigError, match="未知 RAGAS 指标"):
        RagasEvaluator(metrics=["nope"])


def test_metric_names_default_all_four():
    ev = RagasEvaluator()
    assert set(ev.metric_names) == {
        "faithfulness", "answer_relevancy", "context_recall", "context_precision"
    }


def test_factory_registers_ragas():
    from legal_rag.libs.evaluator.factory import EvaluatorFactory

    assert "ragas" in EvaluatorFactory._registry
