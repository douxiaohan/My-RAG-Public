"""04 Ingestion 追踪页（摄取进度 / 各阶段耗时 / 失败重试）。

从 SQLite trace 库列出全部摄取运行，选中一条后展示分文件摄取明细与各阶段耗时；
失败文件以 error 状态高亮。
"""

from __future__ import annotations

from typing import Any

from legal_rag.core.settings import load_settings
from legal_rag.dashboard._streamlit import load_streamlit
from legal_rag.dashboard.ingestion_view import ingestion_files, list_ingestion_runs
from legal_rag.dashboard.metrics import load_spans

TITLE = "Ingestion 追踪"


def render(st: Any, spans: list[dict[str, Any]]) -> None:
    st.header(f"📥 {TITLE}")

    runs = list_ingestion_runs(spans)
    if not runs:
        st.info("暂无摄取 trace（可先运行 scripts/ingest.py 摄取文档）。")
        return

    options = {f"{r.start_ts}  {r.trace_id[:8]}…  {r.files} 文件": r.trace_id for r in runs}
    choice = st.selectbox("选择一次摄取", list(options))
    trace_id = options[choice]

    files = ingestion_files(spans, trace_id)
    if not files:
        st.warning("该运行无文件摄取记录。")
        return

    failed = sum(1 for f in files if f.status == "error")
    c1, c2, c3 = st.columns(3)
    c1.metric("文件数", len(files))
    c2.metric("成功", len(files) - failed)
    c3.metric("失败", failed)

    st.subheader("分文件明细")
    st.dataframe(
        [
            {"文件": f.file, "状态": f.status, "总耗时(ms)": f.elapsed_ms,
             "阶段数": len(f.stages)}
            for f in files
        ]
    )

    st.subheader("阶段耗时")
    rows = []
    for f in files:
        for s in f.stages:
            rows.append({
                "文件": f.file,
                "阶段": s.name,
                "耗时(ms)": s.elapsed_ms,
                "状态": s.status,
                "输出": " ".join(f"{k}={v}" for k, v in s.outputs.items()),
            })
    st.dataframe(rows)


def main() -> None:
    st = load_streamlit()
    settings = load_settings()
    spans = load_spans(settings.get("observability.db_path", "runs/trace.db"))
    render(st, spans)
