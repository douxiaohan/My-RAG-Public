"""Golden 测试集：法务问答标注集（合同 / 制度 / 风控 / 案例 / 反例）。

I1 任务：建立可回归的评测集，供 EvalRunner（I4）驱动 RAGAS + 法务扩展指标。
数据存 ``tests/fixtures/golden/golden.json``；本模块提供 :func:`load_golden_set`
读取与校验，并给出 :class:`GoldenSample` → :class:`EvalSample` 的转换。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from legal_rag.libs.evaluator.base import EvalSample

# 五大分类（与 DEV_SPEC I1 一致）
CATEGORIES = ("合同", "制度", "风控", "案例", "反例")

DEFAULT_GOLDEN_PATH = "tests/fixtures/golden/golden.json"


@dataclass
class GoldenSample:
    """单条标注样本（在 EvalSample 之上增加 id / category）。"""

    id: str
    category: str
    question: str
    answer: str
    contexts: list[str] = field(default_factory=list)
    ground_truth: str | None = None

    def to_eval_sample(self) -> EvalSample:
        """转为评估器契约样本。"""
        return EvalSample(
            question=self.question,
            answer=self.answer,
            contexts=list(self.contexts),
            ground_truth=self.ground_truth,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_golden_set(path: str | Path = DEFAULT_GOLDEN_PATH) -> list[GoldenSample]:
    """读取并校验 Golden 测试集，返回样本列表（校验失败抛 ``ValueError``）。"""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Golden 测试集根节点必须是数组: {path}")
    return [_parse(item, i, path) for i, item in enumerate(raw)]


def categories_of(samples: list[GoldenSample]) -> dict[str, int]:
    """统计各分类样本数（缺失分类记 0）。"""
    out = {c: 0 for c in CATEGORIES}
    for s in samples:
        out[s.category] = out.get(s.category, 0) + 1
    return out


def _parse(item: Any, i: int, path: Path) -> GoldenSample:
    if not isinstance(item, dict):
        raise ValueError(f"第 {i} 条必须是对象: {path}")
    category = str(item.get("category", ""))
    if category not in CATEGORIES:
        raise ValueError(f"第 {i} 条 category 非法: {category!r}（可选: {CATEGORIES}）")
    question = str(item.get("question", "")).strip()
    if not question:
        raise ValueError(f"第 {i} 条缺少非空 question")
    return GoldenSample(
        id=str(item.get("id", f"{category}-{i}")),
        category=category,
        question=question,
        answer=str(item.get("answer", "")),
        contexts=[str(c) for c in (item.get("contexts") or [])],
        ground_truth=item.get("ground_truth"),
    )
