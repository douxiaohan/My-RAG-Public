"""A3 Settings 配置加载与校验测试。"""

from __future__ import annotations

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.core.settings import Settings, _validate, load_settings


def test_get_dot_path(settings):
    assert settings.get("llm.model") == "mock-model"


def test_get_missing_returns_default(settings):
    assert settings.get("llm.nonexistent") is None
    assert settings.get("llm.nonexistent", "fallback") == "fallback"


def test_section_returns_dict(settings):
    llm = settings.section("llm")
    assert llm["provider"] == "mock"


def test_section_missing_returns_empty(settings):
    assert settings.section("nonexistent") == {}


def test_require_raises_on_missing(settings):
    with pytest.raises(ConfigError):
        settings.require("nope.missing")


def test_require_returns_value(settings):
    assert settings.require("llm.provider") == "mock"


def test_from_yaml_roundtrip(tmp_path):
    path = tmp_path / "s.yaml"
    path.write_text("llm:\n  provider: mock\n", encoding="utf-8")
    s = Settings.from_yaml(path)
    assert s.get("llm.provider") == "mock"


def test_from_yaml_missing_file_raises(tmp_path):
    with pytest.raises(ConfigError):
        Settings.from_yaml(tmp_path / "none.yaml")


def test_from_yaml_non_mapping_root_raises(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        Settings.from_yaml(path)


def test_load_settings_uses_default_config():
    # 项目根存在 config/settings.yaml，应能成功加载
    s = load_settings()
    assert s.get("app.name") == "legal-rag"
    assert s.get("llm.provider") is not None


def test_validate_rejects_missing_section():
    data = {
        "llm": {"provider": "x"},
        "embedding": {"provider": "x"},
        "reranker": {"provider": "x"},
        "vectorstore": {"provider": "x"},
        "splitter": {"provider": "x"},
        # 缺少 evaluator 节
    }
    with pytest.raises(ConfigError):
        _validate(Settings(data))


def test_validate_rejects_missing_provider():
    data = {
        "llm": {},  # 缺 provider
        "embedding": {"provider": "x"},
        "reranker": {"provider": "x"},
        "vectorstore": {"provider": "x"},
        "splitter": {"provider": "x"},
        "evaluator": {"provider": "x"},
    }
    with pytest.raises(ConfigError):
        _validate(Settings(data))


def test_validate_accepts_valid(sample_settings_data):
    _validate(Settings(sample_settings_data))  # 不抛异常即通过
