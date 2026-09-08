"""B7.4 OpenAI / Azure / Ollama Embedding 测试（mock 对应 SDK）。"""

from __future__ import annotations

import sys
import types

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.libs.embedding import EmbeddingFactory
from legal_rag.libs.embedding.azure import AzureEmbedding
from legal_rag.libs.embedding.ollama import OllamaEmbedding
from legal_rag.libs.embedding.openai import OpenAIEmbedding


class _FakeEmbeddings:
    def __init__(self, dim: int = 4) -> None:
        self._dim = dim
        self.last_kwargs: dict = {}

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        data = [types.SimpleNamespace(embedding=[1.0] * self._dim) for _ in kwargs["input"]]
        return types.SimpleNamespace(data=data)


class _FakeOpenAI:
    def __init__(self, **kwargs) -> None:
        self.embeddings = _FakeEmbeddings()


class _FakeAzureOpenAI:
    def __init__(self, **kwargs) -> None:
        self.embeddings = _FakeEmbeddings()


class _FakeOllamaClient:
    last_host: str | None = None

    def __init__(self, host: str | None = None, **kwargs) -> None:
        type(self).last_host = host
        self.last_kwargs: dict = {}

    def embed(self, **kwargs):
        self.last_kwargs = kwargs
        return {"embeddings": [[1.0] * 4 for _ in kwargs["input"]]}


@pytest.fixture
def fake_openai_sdk(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "openai",
        types.SimpleNamespace(OpenAI=_FakeOpenAI, AzureOpenAI=_FakeAzureOpenAI),
    )
    monkeypatch.setenv("OPENAI_API_KEY", "sk-open")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")
    return _FakeOpenAI


@pytest.fixture
def fake_ollama_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "ollama", types.SimpleNamespace(Client=_FakeOllamaClient))
    return _FakeOllamaClient


# ---------- OpenAI ----------

def test_openai_factory_creates_and_dimension(fake_openai_sdk):
    emb = EmbeddingFactory.create(
        {"provider": "openai", "model": "text-embedding-3-small", "dimension": 1536}
    )
    assert isinstance(emb, OpenAIEmbedding)
    assert emb.dimension == 1536


def test_openai_embed_texts(fake_openai_sdk):
    emb = OpenAIEmbedding(api_key_env="OPENAI_API_KEY", dimension=4)
    vecs = emb.embed_texts(["a", "b"])
    assert len(vecs) == 2
    assert all(len(v) == 4 for v in vecs)


def test_openai_missing_key(fake_openai_sdk, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        OpenAIEmbedding(api_key_env="OPENAI_API_KEY")


# ---------- Azure ----------

def test_azure_factory_creates(fake_openai_sdk):
    emb = EmbeddingFactory.create(
        {
            "provider": "azure",
            "deployment": "emb-deploy",
            "azure_endpoint": "https://x",
            "dimension": 1536,
        }
    )
    assert isinstance(emb, AzureEmbedding)
    assert emb.deployment == "emb-deploy"
    assert emb.dimension == 1536


def test_azure_requires_deployment(fake_openai_sdk):
    with pytest.raises(ConfigError):
        AzureEmbedding(azure_endpoint="https://x")


def test_azure_requires_endpoint(fake_openai_sdk):
    with pytest.raises(ConfigError):
        AzureEmbedding(deployment="d")


# ---------- Ollama ----------

def test_ollama_factory_creates_and_embeds(fake_ollama_sdk):
    emb = EmbeddingFactory.create(
        {"provider": "ollama", "model": "bge-m3", "host": "http://h:11434", "dimension": 4}
    )
    assert isinstance(emb, OllamaEmbedding)
    assert emb.dimension == 4
    vecs = emb.embed_texts(["a", "b"])
    assert len(vecs) == 2
    assert _FakeOllamaClient.last_host == "http://h:11434"


def test_ollama_missing_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "ollama", None)
    with pytest.raises(ConfigError):
        OllamaEmbedding()
