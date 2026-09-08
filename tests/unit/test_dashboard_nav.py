"""H1 Dashboard 骨架 + 导航 测试。"""

from __future__ import annotations

import builtins
import sys
from pathlib import Path

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.dashboard import nav

EXPECTED_SLUGS = {"overview", "data", "query_trace", "ingestion_trace", "eval", "qa"}
EXPECTED_MODULES = {
    "overview": "01_overview",
    "data": "02_data",
    "query_trace": "03_query_trace",
    "ingestion_trace": "04_ingestion_trace",
    "eval": "05_eval",
    "qa": "06_qa",
}
EXPECTED_ORDER = ["overview", "data", "query_trace", "ingestion_trace", "eval", "qa"]


def _force_streamlit_missing(monkeypatch):
    """无论 streamlit 是否已安装，都令其 import 失败。"""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "streamlit" or name.startswith("streamlit."):
            raise ImportError("no streamlit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def test_registry_has_six_pages():
    assert len(nav.PAGES) == 6
    assert {p.slug for p in nav.PAGES} == EXPECTED_SLUGS


def test_pages_sorted_by_order():
    pages = nav.get_pages()
    orders = [p.order for p in pages]
    assert orders == sorted(orders)
    assert [p.slug for p in pages] == EXPECTED_ORDER


def test_page_modules_match_spec():
    for slug, module_name in EXPECTED_MODULES.items():
        page = nav.get_page(slug)
        assert page is not None
        assert page.module == module_name


def test_get_page_unknown_returns_none():
    assert nav.get_page("nope") is None


def test_load_page_module_imports_each_page():
    for slug in EXPECTED_SLUGS:
        module = nav.load_page_module(slug)
        assert callable(module.main)


def test_load_streamlit_raises_config_error_when_missing(monkeypatch):
    _force_streamlit_missing(monkeypatch)
    from legal_rag.dashboard._streamlit import load_streamlit

    with pytest.raises(ConfigError):
        load_streamlit()


def test_app_main_raises_config_error_when_streamlit_missing(monkeypatch):
    _force_streamlit_missing(monkeypatch)
    from legal_rag.dashboard import app

    with pytest.raises(ConfigError):
        app.main()


def test_app_title_constant():
    from legal_rag.dashboard import app

    assert app.APP_TITLE


def test_run_dashboard_build_command():
    # scripts/ 在项目根，不在 src/，故手动加入根路径后按命名空间包导入
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from scripts.run_dashboard import build_command

    cmd = build_command(port=8600, host="0.0.0.0")
    assert cmd[0]  # 解释器路径非空
    assert cmd[1:3] == ["-m", "streamlit"]
    assert cmd[3] == "run"
    assert "--server.port" in cmd and "8600" in cmd
    assert "--server.address" in cmd and "0.0.0.0" in cmd
