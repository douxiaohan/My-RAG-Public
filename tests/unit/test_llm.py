"""B1 LLM 抽象接口与工厂测试。"""

from __future__ import annotations

import pytest

from legal_rag.core.errors import UnknownProviderError
from legal_rag.libs.llm import BaseLLM, LLMFactory
from legal_rag.libs.llm.mock import MockLLM


def test_base_llm_is_abstract():
    with pytest.raises(TypeError):
        BaseLLM()  # 抽象类不可实例化


def test_factory_creates_mock():
    llm = LLMFactory.create({"provider": "mock"})
    assert isinstance(llm, MockLLM)


def test_factory_default_provider_is_mock():
    llm = LLMFactory.create({})
    assert isinstance(llm, MockLLM)


def test_factory_unknown_provider_raises():
    with pytest.raises(UnknownProviderError) as exc:
        LLMFactory.create({"provider": "nonexistent"})
    msg = str(exc.value)
    assert "nonexistent" in msg
    assert "llm" in msg


def test_factory_passes_config_to_impl():
    llm = LLMFactory.create({"provider": "mock", "model": "my-model"})
    assert isinstance(llm, MockLLM)
    assert llm.model == "my-model"


def test_mock_complete_echoes_last_user_message():
    llm = MockLLM()
    out = llm.complete([
        {"role": "system", "content": "你是法务助手"},
        {"role": "user", "content": "什么是违约责任？"},
    ])
    assert "什么是违约责任？" in out


def test_mock_complete_is_deterministic():
    llm = MockLLM()
    msgs = [{"role": "user", "content": "问题 A"}]
    assert llm.complete(msgs) == llm.complete(msgs)


def test_mock_complete_uses_last_user_message_only():
    llm = MockLLM()
    out = llm.complete([
        {"role": "user", "content": "第一个问题"},
        {"role": "user", "content": "第二个问题"},
    ])
    assert "第二个问题" in out
    assert "第一个问题" not in out
