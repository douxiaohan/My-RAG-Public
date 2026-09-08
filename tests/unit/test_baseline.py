"""I5 回归基线（建立 + 防回归比对）测试。"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from legal_rag.libs.evaluator.baseline import (
    DEFAULT_BASELINE_PATH,
    Regression,
    check_regression,
    load_baseline_scores,
    regressed_metrics,
    save_baseline,
)
from legal_rag.libs.evaluator.runner import EvalReport


def _report(scores: dict) -> EvalReport:
    return EvalReport(
        generated_at="t",
        evaluated=15,
        categories={"合同": 3, "制度": 3, "风控": 3, "案例": 3, "反例": 3},
        scores=scores,
    )


def test_save_baseline_writes_scores(tmp_path):
    path = tmp_path / "baseline.json"
    save_baseline(_report({"citation_rate": 0.7}), path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["scores"]["citation_rate"] == 0.7


def test_load_baseline_scores_reads_scores_key(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"scores": {"citation_rate": 0.7}}), encoding="utf-8")
    assert load_baseline_scores(p) == {"citation_rate": 0.7}


def test_load_baseline_scores_reads_flat_dict(tmp_path):
    p = tmp_path / "b.json"
    p.write_text(json.dumps({"citation_rate": 0.7, "note": "x"}), encoding="utf-8")
    assert load_baseline_scores(p) == {"citation_rate": 0.7}


def test_load_baseline_scores_missing_returns_none(tmp_path):
    assert load_baseline_scores(tmp_path / "nope.json") is None


def test_load_baseline_scores_corrupt_returns_none(tmp_path):
    p = tmp_path / "b.json"
    p.write_text("{not json", encoding="utf-8")
    assert load_baseline_scores(p) is None


def test_check_regression_flags_drop_on_higher_is_better():
    checks = check_regression({"citation_rate": 0.6}, {"citation_rate": 0.8}, threshold=0.05)
    assert checks[0].regressed is True
    assert checks[0].delta == -0.2


def test_check_regression_flags_rise_on_lower_is_better():
    # hallucination_rate 越低越好：上升 0.2 越线
    checks = check_regression({"hallucination_rate": 0.3}, {"hallucination_rate": 0.1}, threshold=0.05)
    assert checks[0].regressed is True
    assert checks[0].delta == 0.2


def test_check_regression_within_threshold_not_regressed():
    checks = check_regression({"citation_rate": 0.79}, {"citation_rate": 0.8}, threshold=0.05)
    assert checks[0].regressed is False


def test_check_regression_missing_metric_regressed():
    checks = check_regression({}, {"citation_rate": 0.8})
    assert checks[0].regressed is True
    assert checks[0].current is None
    assert checks[0].delta is None


def test_check_regression_orders_by_metric_order():
    checks = check_regression(
        {"hallucination_rate": 0.1, "citation_rate": 0.5},
        {"citation_rate": 0.5, "hallucination_rate": 0.1},
    )
    # METRIC_ORDER: citation_rate 在 hallucination_rate 之前
    assert [c.metric for c in checks] == ["citation_rate", "hallucination_rate"]


def test_regressed_metrics_filters():
    a = Regression("citation_rate", "引用率", 0.6, 0.8, -0.2, True)
    b = Regression("hallucination_rate", "幻觉率", 0.1, 0.1, 0.0, False)
    assert regressed_metrics([a, b]) == [a]


def test_default_baseline_path():
    assert DEFAULT_BASELINE_PATH == "runs/eval/baseline.json"


def test_cli_save_and_check_baseline_roundtrip(tmp_path):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from scripts.eval import main  # noqa: E402

    baseline = tmp_path / "baseline.json"
    rc = main(
        [
            "--providers", "legal",
            "--report-dir", str(tmp_path / "runs"),
            "--save-baseline", "--baseline", str(baseline),
        ]
    )
    assert rc == 0
    assert baseline.exists()

    rc2 = main(
        [
            "--providers", "legal",
            "--report-dir", str(tmp_path / "runs"),
            "--check-baseline", "--baseline", str(baseline),
        ]
    )
    assert rc2 == 0  # 基线 == 当前，无回归


def test_cli_check_baseline_detects_regression(tmp_path):
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root))
    from scripts.eval import main  # noqa: E402

    baseline = tmp_path / "baseline.json"
    baseline.write_text(
        json.dumps(
            {"scores": {"citation_rate": 1.0, "hallucination_rate": 0.0, "clause_hit_rate": 1.0}},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    rc = main(
        [
            "--providers", "legal",
            "--report-dir", str(tmp_path / "runs"),
            "--check-baseline", "--baseline", str(baseline),
        ]
    )
    assert rc == 1  # 当前分数低于完美基线 → 回归
