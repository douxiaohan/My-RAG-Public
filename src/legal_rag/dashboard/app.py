"""Dashboard 主入口（Streamlit 多页面导航）。

用法::

    streamlit run src/legal_rag/dashboard/app.py

或一键启动::

    python scripts/run_dashboard.py
"""

from __future__ import annotations

from legal_rag.core.settings import load_settings
from legal_rag.dashboard import nav
from legal_rag.dashboard._streamlit import load_streamlit
from legal_rag.observability.store import sqlite_span_sink
from legal_rag.observability.trace import set_default_sink

APP_TITLE = "法务文档 RAG 管理平台"


def _attach_trace_sink() -> None:
    """把本进程产出的 trace span 落 SQLite（Query/Ingestion 追踪页读取同一库）。

    只读 settings；失败（配置缺失/路径不可写）时不阻塞 UI。
    """
    try:
        settings = load_settings()
        db_path = settings.get("observability.db_path", "runs/trace.db")
        set_default_sink(sqlite_span_sink(db_path))
    except Exception:  # noqa: BLE001 - 观测落库失败不应阻塞看板
        pass


def main() -> None:
    st = load_streamlit()
    st.set_page_config(page_title=APP_TITLE, page_icon="⚖️", layout="wide")
    _attach_trace_sink()

    pages = nav.get_pages()

    # 用侧边栏 radio 模拟多页面导航（避免 st.Page 的版本差异）
    st.sidebar.title(APP_TITLE)
    choice = st.sidebar.radio(
        "页面",
        options=[p.slug for p in pages],
        format_func=lambda slug: (
            f"{nav.get_page(slug).icon} {nav.get_page(slug).title}"
        ),
    )

    page = nav.get_page(choice)
    nav.load_page_module(page.slug).main()


if __name__ == "__main__":
    main()
