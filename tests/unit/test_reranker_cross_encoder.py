"""B7.9 CrossEncoderReranker 测试（mock CrossEncoder）。"""

from __future__ import annotations

import os
import sys
import types

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import RetrievalResult
from legal_rag.libs.reranker import RerankerFactory
from legal_rag.libs.reranker.cross_encoder import CrossEncoderReranker


class _FakeCrossEncoder:
    last_init: dict = {}

    def __init__(self, model, device=None, max_length=None, **kwargs) -> None:
        type(self).last_init = {"model": model, "device": device, "max_length": max_length, **kwargs}

    def predict(self, pairs, **kwargs):
        # 以候选内容长度作为相关性分数，便于确定性断言
        return [float(len(p[1])) for p in pairs]


@pytest.fixture
def fake_ce(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(CrossEncoder=_FakeCrossEncoder),
    )
    return _FakeCrossEncoder


def _cand(cid: str, content: str) -> RetrievalResult:
    return RetrievalResult(chunk_id=cid, doc_id="d", content=content, score=1.0)


def test_factory_creates_cross_encoder(fake_ce):
    r = RerankerFactory.create({"provider": "cross_encoder", "model": "BAAI/bge-reranker-v2-m3"})
    assert isinstance(r, CrossEncoderReranker)
    assert _FakeCrossEncoder.last_init["model"] == "BAAI/bge-reranker-v2-m3"


def test_rerank_orders_by_score_and_truncates(fake_ce):
    r = CrossEncoderReranker()
    cands = [
        _cand("c1", "短"),
        _cand("c2", "这是比较长的候选内容"),
        _cand("c3", "中等长度内容"),
    ]
    out = r.rerank("query", cands, top_n=2)
    # 按内容长度降序，截断到 2
    assert [c.chunk_id for c in out] == ["c2", "c3"]
    # 分数被重排分数覆盖
    assert out[0].score == float(len("这是比较长的候选内容"))


def test_rerank_empty_candidates(fake_ce):
    r = CrossEncoderReranker()
    assert r.rerank("q", [], top_n=5) == []


def test_missing_sdk_raises_config_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ConfigError):
        CrossEncoderReranker()


def test_default_sets_offline_env(fake_ce, monkeypatch):
    """本地精排默认置离线环境变量 + local_files_only——内网下不卡 huggingface 网络重试。"""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    CrossEncoderReranker(model="BAAI/bge-reranker-v2-m3")
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    assert _FakeCrossEncoder.last_init["local_files_only"] is True


def test_offline_false_skips_env(fake_ce, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    CrossEncoderReranker(model="BAAI/bge-reranker-v2-m3", offline=False)
    assert "HF_HUB_OFFLINE" not in os.environ
    assert "TRANSFORMERS_OFFLINE" not in os.environ
    assert _FakeCrossEncoder.last_init["local_files_only"] is False
