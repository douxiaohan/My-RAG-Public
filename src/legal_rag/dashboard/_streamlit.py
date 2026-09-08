"""streamlit 延迟加载（dashboard 各页面共用）。"""

from __future__ import annotations

from legal_rag.core.errors import ConfigError


def load_streamlit():
    """延迟导入 streamlit；缺失抛 ConfigError。

    保证 dashboard 包顶层不依赖 streamlit，可被测试 / 脚本轻量导入。
    """
    try:
        import streamlit as st
    except ImportError as e:
        raise ConfigError(
            "缺少 streamlit，请安装 dashboard 依赖: pip install -e '.[dashboard]'"
        ) from e
    return st
