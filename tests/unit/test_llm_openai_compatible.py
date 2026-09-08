"""B7.1 OpenAICompatibleLLM 测试（mock openai SDK，不依赖真实网络/密钥）。"""

from __future__ import annotations

import sys
import types

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.libs.llm import LLMFactory
from legal_rag.libs.llm.openai_compatible import OpenAICompatibleLLM


class _FakeChatCompletions:
    def __init__(self, content: str = "你好") -> None:
        self._content = content
        self.last_kwargs: dict = {}

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        msg = types.SimpleNamespace(content=self._content)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)])


class _FakeOpenAI:
    """替身 openai.OpenAI：记录初始化参数并暴露 chat.completions.create。"""

    last_init_kwargs: dict = {}

    def __init__(self, **kwargs) -> None:
        type(self).last_init_kwargs = kwargs
        self.chat = types.SimpleNamespace(completions=_FakeChatCompletions())


@pytest.fixture
def fake_openai(monkeypatch):
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=_FakeOpenAI))
    monkeypatch.setenv("TEST_API_KEY", "sk-test")
    return _FakeOpenAI


def test_factory_creates_openai_compatible(fake_openai):
    llm = LLMFactory.create(
        {
            "provider": "openai_compatible",
            "model": "deepseek-chat",
            "base_url": "https://api.deepseek.com/v1",
            "api_key_env": "TEST_API_KEY",
        }
    )
    assert isinstance(llm, OpenAICompatibleLLM)
    assert llm.model == "deepseek-chat"
    # 密钥从环境变量读取，base_url 传给客户端
    assert _FakeOpenAI.last_init_kwargs["api_key"] == "sk-test"
    assert _FakeOpenAI.last_init_kwargs["base_url"] == "https://api.deepseek.com/v1"


def test_complete_returns_content(fake_openai):
    llm = OpenAICompatibleLLM(model="deepseek-chat", api_key_env="TEST_API_KEY")
    out = llm.complete([{"role": "user", "content": "你好"}])
    assert out == "你好"


def test_complete_forwards_model_and_generation_params(fake_openai):
    llm = OpenAICompatibleLLM(
        model="qwen", api_key_env="TEST_API_KEY", temperature=0.3, max_tokens=512
    )
    llm.complete([{"role": "user", "content": "x"}])
    call = _FakeOpenAI.last_init_kwargs  # client 仅创建一次
    # 从 complete 实际调用参数断言
    comps = llm._client.chat.completions  # noqa: SLF001
    assert comps.last_kwargs["model"] == "qwen"
    assert comps.last_kwargs["temperature"] == 0.3
    assert comps.last_kwargs["max_tokens"] == 512


def test_missing_api_key_raises_config_error(fake_openai, monkeypatch):
    monkeypatch.delenv("TEST_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        OpenAICompatibleLLM(api_key_env="TEST_API_KEY")
