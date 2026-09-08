"""02 数据浏览页（文档 / 分块 / 元数据浏览，按权限与版本筛选）。

从 VectorStore 全量列出 chunk，内存聚合为文档视图，并支持：
- 版本筛选（下拉）。
- 废止版本开关。
- 权限视角（部门 + 涉密阈值），留空则管理员视角不过滤。
"""

from __future__ import annotations

from typing import Any

from legal_rag.core.settings import load_settings
from legal_rag.core.types import ChunkRecord
from legal_rag.dashboard._streamlit import load_streamlit
from legal_rag.dashboard.data import all_versions, filter_records, list_documents
from legal_rag.security.user import User

TITLE = "数据浏览"


def _load_records() -> list[ChunkRecord]:
    from legal_rag.libs.vectorstore import VectorStoreFactory

    settings = load_settings()
    store = VectorStoreFactory.create(settings.section("vectorstore"))
    return store.list_chunks()


def render(st: Any, records: list[ChunkRecord]) -> None:
    st.header(f"🗂️ {TITLE}")

    versions = all_versions(records)

    with st.sidebar:
        st.subheader("筛选")
        version = st.selectbox("版本", ["（全部）"] + versions)
        include_invalid = st.checkbox("包含废止版本", value=True)
        department = st.text_input("权限部门（留空=不按权限过滤）", value="")
        clearance = st.number_input("涉密阈值 clearance_level", min_value=0, max_value=3, value=3)

    user = None
    if department.strip():
        user = User(
            user_id="dashboard",
            departments=[department.strip()],
            clearance_level=int(clearance),
        )

    filtered = filter_records(
        records,
        user=user,
        version=None if version == "（全部）" else version,
        include_invalid=include_invalid,
    )
    docs = list_documents(filtered)

    col1, col2 = st.columns(2)
    col1.metric("文档数", len(docs))
    col2.metric("分块数", len(filtered))

    if not docs:
        st.info("无匹配数据（可先运行 scripts/ingest.py 摄取文档）。")
        return

    st.dataframe([d.to_dict() for d in docs])


def main() -> None:
    st = load_streamlit()
    render(st, _load_records())
