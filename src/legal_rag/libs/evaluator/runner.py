"""EvalRunner：离线评测编排 + 报告生成（I4）。

职责：

1. 加载 Golden 测试集（``golden.load_golden_set``）并转为 ``EvalSample``。
2. 依次运行一组 Evaluator（RAGAS 四指标 + 法务扩展三指标），合并分数。
3. 生成结构化 summary（``runs/eval/summary.json``，与 Dashboard ``eval_view`` 契约对齐）
   与 Markdown 报告（``runs/eval/report.md``）。

评测器缺失重依赖（如未装 ``ragas``）时抛 ``ConfigError``：本模块**不中断**，记入
``details.errors`` 后继续跑其余评测器，保证离线环境仍能产出法务扩展三指标与报告。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from legal_rag.core.errors import ConfigError
from legal_rag.libs.evaluator.base import BaseEvaluator, EvalResult, EvalSample
from legal_rag.libs.evaluator.golden import (
    CATEGORIES,
    DEFAULT_GOLDEN_PATH,
    GoldenSample,
    categories_of,
    load_golden_set,
)

DEFAULT_REPORT_DIR = "runs/eval"
SUMMARY_FILENAME = "summary.json"
REPORT_FILENAME = "report.md"

# 指标显示名（报告用，key 与 EvalResult.scores / dashboard eval_view.METRIC_GROUPS 对齐）
METRIC_LABELS: dict[str, str] = {
    "faithfulness": "忠实度",
    "answer_relevancy": "答案相关性",
    "context_recall": "召回率",
    "context_precision": "精确率",
    "citation_rate": "引用率",
    "clause_hit_rate": "条款命中率",
    "hallucination_rate": "幻觉率",
}

# 报告展示顺序（RAGAS 四指标在前，法务扩展三指标在后）
METRIC_ORDER: list[str] = [
    "faithfulness",
    "answer_relevancy",
    "context_recall",
    "context_precision",
    "citation_rate",
    "clause_hit_rate",
    "hallucination_rate",
]


def merge_scores(results: list[EvalResult]) -> dict[str, float]:
    """合并多个 EvalResult 的分数（同键后写覆盖）。"""
    merged: dict[str, float] = {}
    for r in results:
        merged.update(r.scores)
    return merged


def _now_iso() -> str:
    """本地时区 ISO 时间戳（秒级精度）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


@dataclass
class EvalReport:
    """一次评测的完整结果（内存态，序列化见 :meth:`to_dict`）。"""

    generated_at: str
    evaluated: int
    categories: dict[str, int]
    scores: dict[str, float]
    per_category: dict[str, dict[str, float]] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": self.generated_at,
            "evaluated": self.evaluated,
            "categories": self.categories,
            "scores": self.scores,
            "per_category": self.per_category,
            "details": self.details,
        }


class EvalRunner:
    """离线评测编排器：加载 Golden 集 → 跑评测器 → 汇总 + 报告。"""

    def __init__(
        self,
        evaluators: list[BaseEvaluator] | None = None,
        golden_path: str | Path = DEFAULT_GOLDEN_PATH,
    ) -> None:
        self.evaluators = list(evaluators or [])
        self.golden_path = Path(golden_path)

    def load_samples(self) -> list[GoldenSample]:
        return load_golden_set(self.golden_path)

    def run(self, evaluators: list[BaseEvaluator] | None = None) -> EvalReport:
        """跑评测，返回 EvalReport（纯内存，不落盘）。"""
        samples = self.load_samples()
        evals = list(evaluators) if evaluators is not None else self.evaluators
        dataset = [s.to_eval_sample() for s in samples]

        results, errors = self._run_evaluators(evals, dataset)
        per_category = self._per_category(samples, evals)
        return EvalReport(
            generated_at=_now_iso(),
            evaluated=len(samples),
            categories=categories_of(samples),
            scores=merge_scores(results),
            per_category=per_category,
            details={"errors": errors},
        )

    def run_and_save(
        self,
        report_dir: str | Path = DEFAULT_REPORT_DIR,
        evaluators: list[BaseEvaluator] | None = None,
    ) -> EvalReport:
        """跑评测并落盘 summary.json + report.md，返回 EvalReport。"""
        report = self.run(evaluators=evaluators)
        base = Path(report_dir)
        write_summary(report, base / SUMMARY_FILENAME)
        write_report(report, base / REPORT_FILENAME)
        return report

    # ---- 内部 ----

    def _run_evaluators(
        self, evaluators: list[BaseEvaluator], dataset: list[EvalSample]
    ) -> tuple[list[EvalResult], dict[str, str]]:
        """逐个跑评测器；ConfigError（缺重依赖）记入 errors 并继续。"""
        results: list[EvalResult] = []
        errors: dict[str, str] = {}
        for ev in evaluators:
            try:
                results.append(ev.evaluate(dataset))
            except ConfigError as exc:
                errors[type(ev).__name__] = str(exc)
        return results, errors

    def _per_category(
        self, samples: list[GoldenSample], evaluators: list[BaseEvaluator]
    ) -> dict[str, dict[str, float]]:
        """按分类拆分样本，各自跑评测器，返回 {分类: {指标: 分数}}。"""
        by_cat: dict[str, list[GoldenSample]] = {c: [] for c in CATEGORIES}
        for s in samples:
            by_cat.setdefault(s.category, []).append(s)

        out: dict[str, dict[str, float]] = {}
        for cat, items in by_cat.items():
            if not items:
                continue
            ds = [s.to_eval_sample() for s in items]
            scores: dict[str, float] = {}
            for ev in evaluators:
                try:
                    scores.update(ev.evaluate(ds).scores)
                except ConfigError:
                    continue
            if scores:
                out[cat] = scores
        return out


def write_summary(report: EvalReport, path: str | Path) -> Path:
    """把报告序列化为 JSON（自动建父目录）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def write_report(report: EvalReport, path: str | Path) -> Path:
    """把报告渲染为 Markdown（自动建父目录）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(report), encoding="utf-8")
    return path


def _cell(scores: dict[str, float], key: str) -> str:
    return f"{scores[key]:.4f}" if key in scores else " - "


def render_report(report: EvalReport) -> str:
    """渲染 Markdown 报告文本。"""
    lines: list[str] = ["# 法务文档 RAG 评测报告", ""]
    lines.append(f"- 生成时间：{report.generated_at}")
    lines.append(f"- 样本数：{report.evaluated}")
    lines.append(
        "- 分类分布：" + "、".join(f"{c} {report.categories.get(c, 0)}" for c in CATEGORIES)
    )
    lines += ["", "## 总体指标", "", "| 指标 | 得分 |", "|------|------|"]
    for key in METRIC_ORDER:
        if key in report.scores:
            lines.append(f"| {METRIC_LABELS.get(key, key)} | {report.scores[key]:.4f} |")
    if not report.scores:
        lines.append("| （无指标） | - |")

    errors = report.details.get("errors") or {}
    if errors:
        lines += ["", "## 评测错误", ""]
        for name, err in errors.items():
            lines.append(f"- `{name}`: {err}")

    if report.per_category:
        cols = [k for k in METRIC_ORDER if any(k in sc for sc in report.per_category.values())]
        if cols:
            lines += ["", "## 分类明细", ""]
            header = "| 分类 | " + " | ".join(METRIC_LABELS.get(k, k) for k in cols) + " |"
            sep = "|------|" + "------|" * len(cols)
            lines += [header, sep]
            for cat in CATEGORIES:
                if cat not in report.per_category:
                    continue
                row = " | ".join(_cell(report.per_category[cat], k) for k in cols)
                lines.append(f"| {cat} | {row} |")
    lines.append("")
    return "\n".join(lines)
