"""回归基线（I5）：建立基线快照 + 防回归比对。

- ``save_baseline``：把一次评测的分数落为基线（``runs/eval/baseline.json``），
  形状与 summary.json 一致，可被 Dashboard ``eval_view`` 直接读取做回归对比。
- ``check_regression``：当前分数 vs 基线分数，按指标方向判断劣化，返回
  :class:`Regression` 列表（``regressed=True`` 表示越线）。

指标方向默认「越高越好」；``LOWER_IS_BETTER`` 集合内的指标（如幻觉率）「越低越好」，
其劣化方向相反（上升越线）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from legal_rag.libs.evaluator.runner import METRIC_LABELS, METRIC_ORDER, EvalReport

DEFAULT_BASELINE_PATH = "runs/eval/baseline.json"
DEFAULT_REGRESSION_THRESHOLD = 0.05

# 指标方向：默认「越高越好」；集合内为「越低越好」（劣化方向相反）
LOWER_IS_BETTER: frozenset[str] = frozenset({"hallucination_rate"})


@dataclass
class Regression:
    """单条指标的基线对比结果。"""

    metric: str
    label: str
    current: float | None
    baseline: float
    delta: float | None
    regressed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def save_baseline(report: EvalReport, path: str | Path = DEFAULT_BASELINE_PATH) -> Path:
    """把报告分数落为基线（与 summary.json 同构，供 Dashboard 读取）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_baseline_scores(path: str | Path = DEFAULT_BASELINE_PATH) -> dict[str, float] | None:
    """读取基线分数；缺失/损坏返回 None。兼容 ``{"scores": {...}}`` 与扁平 ``{k: v}``。"""
    p = Path(path)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None
    scores = data.get("scores")
    source = scores if isinstance(scores, dict) else data
    out: dict[str, float] = {}
    for k, v in source.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[str(k)] = float(v)
    return out


def _is_regressed(metric: str, cur: float, base: float, threshold: float) -> bool:
    if metric in LOWER_IS_BETTER:
        return (cur - base) > threshold  # 越低越好：上升越线 = 劣化
    return (cur - base) < -threshold  # 越高越好：下降越线 = 劣化


def check_regression(
    current: dict[str, float],
    baseline: dict[str, float],
    threshold: float = DEFAULT_REGRESSION_THRESHOLD,
) -> list[Regression]:
    """比对当前 vs 基线，返回全部指标的对比结果（``regressed`` 标记是否越线）。"""
    checks: list[Regression] = []
    for metric, base in baseline.items():
        cur = current.get(metric)
        if cur is None:
            # 基线有、当前缺失 → 指标丢失，视为回归
            checks.append(
                Regression(
                    metric=metric,
                    label=METRIC_LABELS.get(metric, metric),
                    current=None,
                    baseline=base,
                    delta=None,
                    regressed=True,
                )
            )
            continue
        delta = round(cur - base, 4)
        checks.append(
            Regression(
                metric=metric,
                label=METRIC_LABELS.get(metric, metric),
                current=cur,
                baseline=base,
                delta=delta,
                regressed=_is_regressed(metric, cur, base, threshold),
            )
        )
    # 按固定展示顺序排序（未知指标靠后）
    order = {m: i for i, m in enumerate(METRIC_ORDER)}
    checks.sort(key=lambda r: order.get(r.metric, len(order)))
    return checks


def regressed_metrics(checks: list[Regression]) -> list[Regression]:
    """过滤出越线的指标（regressed=True）。"""
    return [c for c in checks if c.regressed]
