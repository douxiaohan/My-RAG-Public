"""Dashboard 评估面板（纯函数，不依赖 streamlit）。

展示 RAGAS + 法务扩展指标与回归对比（DEV_SPEC 2.3 评估面板页）。评估结果由
I 阶段 ``EvalRunner`` 写入 ``runs/eval/summary.json`` / ``runs/eval/baseline.json``；
本模块只做读取与结构化，缺文件时优雅降级（返回 None / 空视图）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# 指标分组（组名 -> [(key, 显示名)]），key 与 EvalResult.scores 对齐
METRIC_GROUPS: dict[str, list[tuple[str, str]]] = {
    "RAGAS": [
        ("faithfulness", "忠实度"),
        ("answer_relevancy", "答案相关性"),
        ("context_recall", "召回率"),
        ("context_precision", "精确率"),
    ],
    "法务扩展": [
        ("citation_rate", "引用率"),
        ("clause_hit_rate", "条款命中率"),
        ("hallucination_rate", "幻觉率"),
    ],
}

DEFAULT_EVAL_PATH = "runs/eval/summary.json"
DEFAULT_BASELINE_PATH = "runs/eval/baseline.json"


@dataclass
class MetricRow:
    """单条指标展示行（value=None 表示缺失）。"""

    group: str
    key: str
    label: str
    value: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_eval_summary(path: str | Path) -> dict[str, Any] | None:
    """读取评估结果 JSON；缺失/损坏返回 None（页面优雅降级）。"""
    path = Path(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return data if isinstance(data, dict) else None


def normalize_scores(summary: dict[str, Any]) -> dict[str, float]:
    """从 summary 提取指标分数（兼容 ``{k:v}`` / ``{"scores":{}}`` / ``{"metrics":{}}``）。"""
    data = summary
    for key in ("scores", "metrics"):
        if isinstance(data.get(key), dict):
            data = data[key]
    out: dict[str, float] = {}
    for k, v in data.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out[str(k)] = float(v)
    return out


def format_metrics(scores: dict[str, float]) -> list[MetricRow]:
    """把分数按分组展开为展示行（缺失指标 value=None）。"""
    rows: list[MetricRow] = []
    for group, items in METRIC_GROUPS.items():
        for key, label in items:
            rows.append(MetricRow(group=group, key=key, label=label, value=scores.get(key)))
    return rows


def compare_baseline(
    current: dict[str, float], baseline: dict[str, float]
) -> list[dict[str, Any]]:
    """当前 vs 基线对比（delta = current - baseline）。"""
    rows: list[dict[str, Any]] = []
    for group, items in METRIC_GROUPS.items():
        for key, label in items:
            cur = current.get(key)
            base = baseline.get(key)
            delta = None
            if isinstance(cur, (int, float)) and isinstance(base, (int, float)):
                delta = round(cur - base, 4)
            rows.append(
                {"group": group, "label": label, "current": cur, "baseline": base, "delta": delta}
            )
    return rows
