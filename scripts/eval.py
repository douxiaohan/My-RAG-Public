"""eval.py：离线评测脚本入口（CLI）。

用法示例::

    python scripts/eval.py
    python scripts/eval.py --providers legal
    python scripts/eval.py --golden tests/fixtures/golden/golden.json --report-dir runs/eval
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 让脚本可独立运行：把 src 加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_rag.core.settings import Settings, load_settings  # noqa: E402
from legal_rag.libs.evaluator import EvaluatorFactory  # noqa: E402
from legal_rag.libs.evaluator.base import BaseEvaluator  # noqa: E402
from legal_rag.libs.evaluator.golden import DEFAULT_GOLDEN_PATH  # noqa: E402
from legal_rag.libs.evaluator.baseline import (  # noqa: E402
    DEFAULT_BASELINE_PATH,
    DEFAULT_REGRESSION_THRESHOLD,
    check_regression,
    load_baseline_scores,
    regressed_metrics,
    save_baseline,
)
from legal_rag.libs.evaluator.runner import (  # noqa: E402
    DEFAULT_REPORT_DIR,
    METRIC_LABELS,
    METRIC_ORDER,
    EvalRunner,
)

# 默认评测器列表（RAGAS 四指标 + 法务扩展三指标）
DEFAULT_PROVIDERS = ["ragas", "legal"]

# evaluator 段里会透传给评测器构造器的键（judge / embedding 配置）
_EVALUATOR_KEYS = (
    "llm_judge",
    "judge_provider",
    "judge_base_url",
    "judge_api_key_env",
    "judge_host",
    "embedding_model",
    "embedding_host",
)


def _evaluator_cfg(sec: dict, provider: str) -> dict:
    """按 provider 拼装配置，透传 judge/embedding 离线配置键。"""
    cfg = {"provider": provider}
    for key in _EVALUATOR_KEYS:
        if sec.get(key) is not None:
            cfg[key] = sec[key]
    return cfg


def build_evaluators(settings: Settings) -> list[BaseEvaluator]:
    """按配置组装评测器列表（``evaluator.providers``，缺省 RAGAS + 法务扩展）。"""
    sec = settings.section("evaluator")
    providers = sec.get("providers", DEFAULT_PROVIDERS)
    if isinstance(providers, str):
        providers = [p.strip() for p in providers.split(",") if p.strip()]
    return [EvaluatorFactory.create(_evaluator_cfg(sec, p)) for p in providers]


def _print_report(report) -> None:
    print(f"评测完成：{report.evaluated} 个样本")
    for key in METRIC_ORDER:
        if key in report.scores:
            print(f"  {METRIC_LABELS.get(key, key)}: {report.scores[key]:.4f}")
    if report.details.get("errors"):
        print("  以下评测器因缺少依赖被跳过：")
        for name, err in report.details["errors"].items():
            print(f"    [{name}] {err}")


def _check_baseline(current: dict, path: str, threshold: float) -> int:
    """与基线比对，打印回归明细；有回归返回 1，无基线返回 1，通过返回 0。"""
    baseline = load_baseline_scores(path)
    if baseline is None:
        print(f"无基线可比对：{path}（请先 --save-baseline）")
        return 1

    checks = check_regression(current, baseline, threshold=threshold)
    bad = regressed_metrics(checks)
    print("回归检查（当前 vs 基线）：")
    for c in checks:
        cur = "缺失" if c.current is None else f"{c.current:.4f}"
        delta = "—" if c.delta is None else f"{c.delta:+.4f}"
        flag = "  ⚠ 回归" if c.regressed else ""
        print(f"  {c.label}: 当前 {cur} / 基线 {c.baseline:.4f} (Δ {delta}){flag}")
    if bad:
        print(f"发现 {len(bad)} 项回归，请检查本次改动")
        return 1
    print("无回归")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="法务文档 RAG 离线评测")
    parser.add_argument("--config", default=None, help="配置文件路径（默认自动定位）")
    parser.add_argument("--golden", default=None, help="Golden 测试集路径（覆盖配置）")
    parser.add_argument("--report-dir", default=None, help="报告输出目录（覆盖配置）")
    parser.add_argument(
        "--providers", default=None, help="评测器 provider 列表，逗号分隔（覆盖配置）"
    )
    parser.add_argument("--baseline", default=None, help="基线文件路径（覆盖配置）")
    parser.add_argument("--save-baseline", action="store_true", help="把本次分数存为基线")
    parser.add_argument(
        "--check-baseline", action="store_true", help="与基线比对，有回归时退出码 1"
    )
    parser.add_argument("--threshold", type=float, default=None, help="回归阈值（覆盖配置）")
    args = parser.parse_args(argv)

    settings = load_settings(args.config)
    sec = settings.section("evaluator")

    golden = args.golden or sec.get("golden_path", DEFAULT_GOLDEN_PATH)
    report_dir = args.report_dir or sec.get("report_dir", DEFAULT_REPORT_DIR)
    baseline_path = args.baseline or sec.get("baseline_path", DEFAULT_BASELINE_PATH)
    threshold = (
        args.threshold
        if args.threshold is not None
        else float(sec.get("regression_threshold", DEFAULT_REGRESSION_THRESHOLD))
    )

    if args.providers:
        evaluators = [
            EvaluatorFactory.create(_evaluator_cfg(sec, p))
            for p in [x.strip() for x in args.providers.split(",") if x.strip()]
        ]
    else:
        evaluators = build_evaluators(settings)

    runner = EvalRunner(evaluators, golden_path=golden)
    report = runner.run_and_save(report_dir=report_dir)
    _print_report(report)
    print(f"报告已写入：{report_dir}/summary.json、{report_dir}/report.md")

    if args.save_baseline:
        save_baseline(report, baseline_path)
        print(f"基线已保存：{baseline_path}")

    if args.check_baseline:
        return _check_baseline(report.scores, baseline_path, threshold)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
