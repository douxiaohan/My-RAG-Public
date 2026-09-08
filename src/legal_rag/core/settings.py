"""配置加载与校验（Settings）。

从 ``config/settings.yaml`` 加载配置，支持环境变量覆盖（通过 ``api_key_env`` 引用），
提供类型化访问与默认值，非法配置在启动时快速失败（fail-fast）。

约定：
- 所有后端选型、超参、路径一律从配置读取，禁止在业务代码中硬编码。
- 敏感凭据只存 ``.env``，``settings.yaml`` 用 ``api_key_env`` 引用环境变量名。
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from legal_rag.core.errors import ConfigError

DEFAULT_CONFIG_NAME = "settings.yaml"

# 六类可插拔组件的配置节名（用于校验，保证与 DEV_SPEC 5.5 一致）
REQUIRED_SECTIONS = ("llm", "embedding", "reranker", "vectorstore", "splitter", "evaluator")


class Settings:
    """应用配置的只读访问器。

    支持点号路径访问（如 ``settings.get("llm.model")``）；惰性校验由
    :func:`load_settings` 统一触发。
    """

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Settings":
        path = Path(path)
        if not path.exists():
            raise ConfigError(f"配置文件不存在: {path}")
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ConfigError(f"配置文件根节点必须是映射: {path}")
        return cls(data)

    def get(self, key: str, default: Any = None) -> Any:
        """按点号路径取值，如 ``get("llm.model")``；缺失返回 ``default``。"""
        node: Any = self._data
        for part in key.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def section(self, name: str) -> dict[str, Any]:
        """取某个子配置节；缺失返回空 dict，类型不符抛 ConfigError。"""
        value = self.get(name)
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ConfigError(f"配置节 {name!r} 必须是映射")
        return value

    def require(self, key: str) -> Any:
        """取必填配置项，缺失抛 ConfigError。"""
        value = self.get(key)
        if value is None:
            raise ConfigError(f"缺少必填配置项: {key}")
        return value

    def as_dict(self) -> dict[str, Any]:
        return self._data


def _find_config_path() -> Path:
    """定位配置文件。

    优先级：环境变量 ``LEGAL_RAG_CONFIG`` > 从模块位置向上查找 ``config/settings.yaml``。
    """
    env_path = os.environ.get("LEGAL_RAG_CONFIG")
    if env_path:
        return Path(env_path)
    here = Path(__file__).resolve().parent  # .../src/legal_rag/core
    for parent in [here, *here.parents]:
        candidate = parent / "config" / DEFAULT_CONFIG_NAME
        if candidate.exists():
            return candidate
    raise ConfigError(f"未找到 {DEFAULT_CONFIG_NAME}（可设置 LEGAL_RAG_CONFIG 指定路径）")


def load_settings(path: str | Path | None = None) -> Settings:
    """加载并校验配置。"""
    load_dotenv()  # 加载 .env，供 api_key_env 引用
    config_path = Path(path) if path else _find_config_path()
    settings = Settings.from_yaml(config_path)
    _validate(settings)
    return settings


def _validate(settings: Settings) -> None:
    """最小校验：六类组件配置节必须存在且声明 ``provider``。"""
    for sec in REQUIRED_SECTIONS:
        if not settings.section(sec):
            raise ConfigError(f"缺少配置节: {sec}")
        if "provider" not in settings.section(sec):
            raise ConfigError(f"配置节 {sec} 缺少 provider")
