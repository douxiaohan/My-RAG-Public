"""B7.3 LocalBGEEmbedding 测试（mock sentence-transformers，不加载真实模型）。"""

from __future__ import annotations

import sys
import types

import pytest

import os

from legal_rag.core.errors import ConfigError
from legal_rag.libs.embedding import EmbeddingFactory
from legal_rag.libs.embedding.local_bge import LocalBGEEmbedding
from legal_rag.libs.hf_offline import ensure_hf_offline, offline_from


class _Arr(list):
    """模拟 numpy 数组的容器，仅提供 ``tolist``。"""

    def tolist(self) -> list[float]:
        return list(self)


class _FakeSentenceTransformer:
    last_init_kwargs: dict = {}

    def __init__(self, model: str, device: str | None = None, **kwargs) -> None:
        type(self).last_init_kwargs = {"model": model, "device": device, **kwargs}
        self.encode_calls: list[dict] = []

    def get_sentence_embedding_dimension(self) -> int:
        return 4

    def encode(self, texts, normalize_embeddings: bool = True, **kwargs):
        self.encode_calls.append({"normalize_embeddings": normalize_embeddings, **kwargs})
        return [_Arr([1.0] * 4) for _ in list(texts)]


@pytest.fixture
def fake_st(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        types.SimpleNamespace(SentenceTransformer=_FakeSentenceTransformer),
    )
    return _FakeSentenceTransformer


def test_factory_creates_local_bge(fake_st):
    emb = EmbeddingFactory.create(
        {"provider": "local_bge", "model": "BAAI/bge-m3", "device": "cuda"}
    )
    assert isinstance(emb, LocalBGEEmbedding)
    assert emb.dimension == 4
    assert _FakeSentenceTransformer.last_init_kwargs["model"] == "BAAI/bge-m3"
    assert _FakeSentenceTransformer.last_init_kwargs["device"] == "cuda"
    # 本地模型默认 local_files_only=True（内网离线，不碰 huggingface 网络）
    assert _FakeSentenceTransformer.last_init_kwargs["local_files_only"] is True


def test_embed_texts_shape_and_normalize(fake_st):
    emb = LocalBGEEmbedding(model="BAAI/bge-m3")
    vecs = emb.embed_texts(["a", "b", "c"])
    assert len(vecs) == 3
    assert all(len(v) == 4 for v in vecs)
    assert emb._model.encode_calls[0]["normalize_embeddings"] is True  # noqa: SLF001


def test_embed_query_inherited(fake_st):
    emb = LocalBGEEmbedding()
    v = emb.embed_query("查询")
    assert len(v) == 4


def test_missing_sdk_raises_config_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    with pytest.raises(ConfigError):
        LocalBGEEmbedding()


def test_default_sets_offline_env(fake_st, monkeypatch):
    """本地 provider 默认置离线环境变量——内网下不卡 huggingface 网络重试。"""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    LocalBGEEmbedding(model="BAAI/bge-m3")
    assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"
    assert _FakeSentenceTransformer.last_init_kwargs["local_files_only"] is True


def test_offline_false_skips_env(fake_st, monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    LocalBGEEmbedding(model="BAAI/bge-m3", offline=False)
    assert "HF_HUB_OFFLINE" not in os.environ
    assert "TRANSFORMERS_OFFLINE" not in os.environ
    assert _FakeSentenceTransformer.last_init_kwargs["local_files_only"] is False


def test_ensure_hf_offline_respects_existing_env(monkeypatch):
    """setdefault 语义：进程已显式设过（如启动带 HF_HUB_OFFLINE=1）则不覆盖。"""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("TRANSFORMERS_OFFLINE", raising=False)
    ensure_hf_offline(True)
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"


def test_offline_from_coerces_values():
    assert offline_from(None) is True
    assert offline_from(True) is True
    assert offline_from(False) is False
    assert offline_from("false") is False
    assert offline_from("1") is True
    assert offline_from("yes") is True
