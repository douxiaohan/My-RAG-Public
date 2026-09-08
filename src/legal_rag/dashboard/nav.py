"""Dashboard 页面导航注册表（纯 Python，不依赖 streamlit）。

六页面固定注册（见 DEV_SPEC 2.3）：

    ==================  =================  ==================
    页面                 slug               实现模块
    ==================  =================  ==================
    系统总览             overview           01_overview
    数据浏览             data               02_data
    Query 追踪           query_trace        03_query_trace
    Ingestion 追踪       ingestion_trace    04_ingestion_trace
    评估面板             eval               05_eval
    智能问答             qa                 06_qa
    ==================  =================  ==================

本模块刻意不 import streamlit，保证包可被测试 / 脚本轻量导入；
streamlit 的延迟加载见 :mod:`legal_rag.dashboard._streamlit`。
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module


@dataclass(frozen=True)
class PageSpec:
    """单个 dashboard 页面的注册信息。"""

    slug: str          # 稳定标识，如 "overview"
    title: str         # 页面标题
    icon: str          # emoji 图标（侧边栏展示）
    module: str        # 页面实现模块名（相对 dashboard.pages 包）
    order: int         # 侧边栏排序权重（升序）


PAGES: tuple[PageSpec, ...] = (
    PageSpec("overview", "系统总览", "🏠", "01_overview", 1),
    PageSpec("data", "数据浏览", "🗂️", "02_data", 2),
    PageSpec("query_trace", "Query 追踪", "🔍", "03_query_trace", 3),
    PageSpec("ingestion_trace", "Ingestion 追踪", "📥", "04_ingestion_trace", 4),
    PageSpec("eval", "评估面板", "📊", "05_eval", 5),
    PageSpec("qa", "智能问答", "💬", "06_qa", 6),
)


def get_pages() -> list[PageSpec]:
    """按 ``order`` 升序返回全部页面。"""
    return sorted(PAGES, key=lambda p: p.order)


def get_page(slug: str) -> PageSpec | None:
    """按 slug 查页面；不存在返回 None。"""
    for page in PAGES:
        if page.slug == slug:
            return page
    return None


def load_page_module(slug: str):
    """按 slug 加载页面实现模块（模块顶层不得 import streamlit）。"""
    page = get_page(slug)
    if page is None:
        raise KeyError(f"未知 dashboard 页面: {slug!r}")
    return import_module(f"legal_rag.dashboard.pages.{page.module}")
