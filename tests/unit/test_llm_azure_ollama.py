"""B7.2 AzureLLM / OllamaLLM 测试（mock 对应 SDK，不依赖真实服务）。"""

from __future__ import annotations

import sys
import types

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.libs.llm import LLMFactory
from legal_rag.libs.llm.azure import AzureLLM
from legal_rag.libs.llm.ollama import OllamaLLM


# ---------- Azure fakes ----------

class _FakeAzureCompletions:
    def __init__(self, content: str = "azure-ok") -> None:
        self._content = content
        self.last_kwargs: dict = {}

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=self._content))]
        )


class _FakeAzureOpenAI:
    last_init_kwargs: dict = {}

    def __init__(self, **kwargs) -> None:
        type(self).last_init_kwargs = kwargs
        self.chat = types.SimpleNamespace(completions=_FakeAzureCompletions())


@pytest.fixture
def fake_azure(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "openai", types.SimpleNamespace(AzureOpenAI=_FakeAzureOpenAI)
    )
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "az-key")
    return _FakeAzureOpenAI


# ---------- Ollama fakes ----------

class _FakeOllamaClient:
    last_host: str | None = None

    def __init__(self, host: str | None = None, **kwargs) -> None:
        type(self).last_host = host
        self.last_kwargs: dict = {}

    def chat(self, **kwargs):
        self.last_kwargs = kwargs
        return {"message": {"content": "ollama-ok"}}


@pytest.fixture
def fake_ollama(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "ollama", types.SimpleNamespace(Client=_FakeOllamaClient)
    )
    return _FakeOllamaClient


# ---------- Azure tests ----------

def test_azure_factory_creates(fake_azure):
    llm = LLMFactory.create(
        {
            "provider": "azure",
            "deployment": "gpt-deploy",
            "azure_endpoint": "https://x.openai.azure.com/",
            "api_key_env": "AZURE_OPENAI_API_KEY",
        }
    )
    assert isinstance(llm, AzureLLM)
    assert llm.deployment == "gpt-deploy"
    assert _FakeAzureOpenAI.last_init_kwargs["api_key"] == "az-key"
    assert _FakeAzureOpenAI.last_init_kwargs["api_version"] == "2024-06-01"


def test_azure_complete(fake_azure):
    llm = AzureLLM(
        deployment="d", azure_endpoint="https://x", api_key_env="AZURE_OPENAI_API_KEY"
    )
    assert llm.complete([{"role": "user", "content": "hi"}]) == "azure-ok"


def test_azure_requires_deployment(fake_azure):
    with pytest.raises(ConfigError):
        AzureLLM(azure_endpoint="https://x", api_key_env="AZURE_OPENAI_API_KEY")


def test_azure_requires_endpoint(fake_azure):
    with pytest.raises(ConfigError):
        AzureLLM(deployment="d", api_key_env="AZURE_OPENAI_API_KEY")


def test_azure_requires_api_key(fake_azure, monkeypatch):
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        AzureLLM(deployment="d", azure_endpoint="https://x", api_key_env="AZURE_OPENAI_API_KEY")


# ---------- Ollama tests ----------

def test_ollama_factory_creates(fake_ollama):
    llm = LLMFactory.create({"provider": "ollama", "model": "qwen2.5:7b", "host": "http://h:11434"})
    assert isinstance(llm, OllamaLLM)
    assert llm.model == "qwen2.5:7b"
    assert _FakeOllamaClient.last_host == "http://h:11434"


def test_ollama_complete_maps_max_tokens_to_num_predict(fake_ollama):
    llm = OllamaLLM(model="qwen2.5:7b", temperature=0.2, max_tokens=512)
    out = llm.complete([{"role": "user", "content": "hi"}])
    assert out == "ollama-ok"
    assert llm._client.last_kwargs["options"]["num_predict"] == 512  # noqa: SLF001
    assert llm._client.last_kwargs["options"]["temperature"] == 0.2  # noqa: SLF001


def test_ollama_missing_sdk_raises_config_error(monkeypatch):
    # 置 None 使 `import ollama` 抛出 ImportError，模拟未安装
    monkeypatch.setitem(sys.modules, "ollama", None)
    with pytest.raises(ConfigError):
        OllamaLLM()
