"""H6 评估面板页（指标展示与对比）测试。"""

from __future__ import annotations

import builtins
import json

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.dashboard.eval_view import (
    compare_baseline,
    format_metrics,
    load_eval_summary,
    normalize_scores,
)


def test_load_eval_summary_reads_json(tmp_path):
    p = tmp_path / "summary.json"
    p.write_text(json.dumps({"scores": {"faithfulness": 0.9}}), encoding="utf-8")
    assert load_eval_summary(p) == {"scores": {"faithfulness": 0.9}}


def test_load_eval_summary_missing_returns_none(tmp_path):
    assert load_eval_summary(tmp_path / "nope.json") is None


def test_load_eval_summary_corrupt_returns_none(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    assert load_eval_summary(p) is None


def test_normalize_scores_flat_and_nested():
    assert normalize_scores({"faithfulness": 0.9}) == {"faithfulness": 0.9}
    assert normalize_scores({"scores": {"faithfulness": 0.9}}) == {"faithfulness": 0.9}
    assert normalize_scores({"metrics": {"faithfulness": 0.9}}) == {"faithfulness": 0.9}


def test_normalize_scores_ignores_non_numeric():
    assert normalize_scores({"faithfulness": 0.9, "note": "ok", "flag": True}) == {
        "faithfulness": 0.9
    }


def test_format_metrics_groups_and_missing():
    rows = format_metrics({"faithfulness": 0.9, "citation_rate": 0.8})
    assert len(rows) == 7
    by_key = {r.key: r for r in rows}
    assert by_key["faithfulness"].group == "RAGAS"
    assert by_key["faithfulness"].label == "忠实度"
    assert by_key["citation_rate"].group == "法务扩展"
    assert by_key["hallucination_rate"].value is None  # 未提供 → None


def test_compare_baseline_delta():
    cur = {"faithfulness": 0.9, "citation_rate": 0.8}
    base = {"faithfulness": 0.85, "citation_rate": 0.8}
    rows = compare_baseline(cur, base)
    by_label = {r["label"]: r for r in rows}
    assert by_label["忠实度"]["delta"] == pytest.approx(0.05)
    assert by_label["引用率"]["delta"] == 0.0
    # 基线缺失的指标 delta 为 None
    assert by_label["幻觉率"]["delta"] is None


def test_page_main_raises_config_error_when_streamlit_missing(monkeypatch):
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "streamlit" or name.startswith("streamlit."):
            raise ImportError("no streamlit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    from legal_rag.dashboard import nav

    module = nav.load_page_module("eval")
    with pytest.raises(ConfigError):
        module.main()
