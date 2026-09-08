"""I4 EvalRunner + 报告生成 测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.core.settings import Settings
from legal_rag.libs.evaluator.base import BaseEvaluator, EvalResult
from legal_rag.libs.evaluator.legal_evaluator import LegalEvaluator
from legal_rag.libs.evaluator.mock import MockEvaluator
from legal_rag.libs.evaluator.runner import (
    DEFAULT_REPORT_DIR,
    EvalReport,
    EvalRunner,
    merge_scores,
    render_report,
    write_report,
    write_summary,
)


class _Boom(BaseEvaluator):
    """模拟缺重依赖的评测器（跑时抛 ConfigError）。"""

    def evaluate(self, dataset):
        raise ConfigError("缺少依赖")


def _report(**kwargs):
    base = dict(
        generated_at="t",
        evaluated=0,
        categories={"合同": 0, "制度": 0, "风控": 0, "案例": 0, "反例": 0},
        scores={},
    )
    base.update(kwargs)
    return EvalReport(**base)


def test_merge_scores_merges_and_overwrites():
    a = EvalResult(scores={"x": 0.5, "y": 0.6})
    b = EvalResult(scores={"y": 0.9, "z": 0.7})
    assert merge_scores([a, b]) == {"x": 0.5, "y": 0.9, "z": 0.7}


def test_run_merges_and_counts():
    runner = EvalRunner([MockEvaluator(), LegalEvaluator()])
    report = runner.run()
    assert report.evaluated == 30
    assert report.categories == {"合同": 7, "制度": 6, "风控": 6, "案例": 6, "反例": 5}
    assert set(report.scores) >= {"citation_rate", "hallucination_rate", "clause_hit_rate"}
    assert report.details.get("errors") == {}


def test_run_records_config_error_and_continues():
    runner = EvalRunner([_Boom(), LegalEvaluator()])
    report = runner.run()
    assert "citation_rate" in report.scores  # legal 仍产出
    assert report.details["errors"] == {"_Boom": "缺少依赖"}


def test_run_and_save_writes_summary_and_report(tmp_path):
    runner = EvalRunner([LegalEvaluator()])
    report = runner.run_and_save(report_dir=tmp_path)
    summary = tmp_path / "summary.json"
    md = tmp_path / "report.md"
    assert summary.exists() and md.exists()

    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["evaluated"] == 30
    assert "scores" in data and data["scores"]["citation_rate"] == report.scores["citation_rate"]
    assert "法务文档 RAG 评测报告" in md.read_text(encoding="utf-8")


def test_render_report_lists_metrics_and_categories():
    report = _report(
        evaluated=3,
        categories={"合同": 3, "制度": 0, "风控": 0, "案例": 0, "反例": 0},
        scores={"citation_rate": 0.5},
        per_category={"合同": {"citation_rate": 0.5}},
    )
    md = render_report(report)
    assert "引用率" in md
    assert "0.5000" in md
    assert "合同 3" in md
    assert "分类明细" in md


def test_render_report_shows_errors_section():
    report = _report(details={"errors": {"RagasEvaluator": "未安装 ragas"}})
    md = render_report(report)
    assert "评测错误" in md
    assert "RagasEvaluator" in md


def test_write_summary_creates_parent_dirs(tmp_path):
    path = tmp_path / "nested" / "dir" / "summary.json"
    write_summary(_report(evaluated=1), path)
    assert path.exists()


def test_write_report_creates_parent_dirs(tmp_path):
    path = tmp_path / "nested" / "report.md"
    write_report(_report(), path)
    assert path.exists()


def test_default_report_dir_constant():
    assert DEFAULT_REPORT_DIR == "runs/eval"


def test_build_evaluators_respects_providers():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from scripts.eval import build_evaluators  # noqa: E402

    settings = Settings(
        {"evaluator": {"provider": "ragas", "llm_judge": "deepseek-chat", "providers": ["mock", "legal"]}}
    )
    evals = build_evaluators(settings)
    assert [type(e).__name__ for e in evals] == ["MockEvaluator", "LegalEvaluator"]


def test_build_evaluators_defaults_to_ragas_legal():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from scripts.eval import build_evaluators  # noqa: E402

    settings = Settings({"evaluator": {"provider": "ragas"}})
    evals = build_evaluators(settings)
    assert [type(e).__name__ for e in evals] == ["RagasEvaluator", "LegalEvaluator"]
