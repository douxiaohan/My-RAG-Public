"""05 评估面板页（RAGAS + 法务扩展指标展示与回归对比）。

读取 I 阶段 EvalRunner 写入的 ``runs/eval/summary.json``（及可选 ``baseline.json``），
分组展示指标并做基线对比；无评估结果时优雅降级。
"""

from __future__ import annotations

from typing import Any

from legal_rag.dashboard._streamlit import load_streamlit
from legal_rag.dashboard.eval_view import (
    DEFAULT_BASELINE_PATH,
    DEFAULT_EVAL_PATH,
    compare_baseline,
    format_metrics,
    load_eval_summary,
    normalize_scores,
)
from legal_rag.dashboard.metrics import format_rate

TITLE = "评估面板"


def render(st: Any) -> None:
    st.header(f"📊 {TITLE}")

    summary = load_eval_summary(DEFAULT_EVAL_PATH)
    if summary is None:
        st.info("暂无评估结果。I 阶段完成评估后可运行 scripts/eval.py 生成 runs/eval/summary.json。")
        return

    scores = normalize_scores(summary)

    st.subheader("指标总览")
    rows = [
        {"分组": r.group, "指标": r.label, "值": format_rate(r.value)}
        for r in format_metrics(scores)
    ]
    st.dataframe(rows)

    baseline = load_eval_summary(DEFAULT_BASELINE_PATH)
    if baseline is not None:
        base_scores = normalize_scores(baseline)
        st.subheader("回归对比（当前 vs 基线）")
        comp = compare_baseline(scores, base_scores)
        st.dataframe(
            [
                {
                    "分组": r["group"],
                    "指标": r["label"],
                    "当前": format_rate(r["current"]),
                    "基线": format_rate(r["baseline"]),
                    "Δ": "" if r["delta"] is None else f"{r['delta']:+.1%}",
                }
                for r in comp
            ]
        )


def main() -> None:
    st = load_streamlit()
    render(st)
