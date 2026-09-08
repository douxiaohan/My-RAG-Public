"""LegalEvaluator：法务扩展指标（引用率 / 条款命中率 / 幻觉率）。

规则代理（无需 LLM judge，离线确定性可复现）：

- **引用率 citation_rate**：回答含引用标记（``[n]`` 编号 / ``第X条`` 条款号 / ``《…》``
  书名号）的样本占比。
- **条款命中率 clause_hit_rate**：``ground_truth``（关键事实/条款）出现在回答中的
  样本占比（分母 = 有 ground_truth 的样本；无则省略该指标）。
- **幻觉率 hallucination_rate**：有回答但无证据 ``contexts`` 的样本占比
  （无证据作答 = 幻觉风险；反例的「正确拒绝」回答为空，不计为幻觉）。

真实幻觉检测需 LLM judge（I4 可叠加），此处为可回归的规则基线。
"""

from __future__ import annotations

import re
from typing import Any

from legal_rag.libs.evaluator.base import BaseEvaluator, EvalResult, EvalSample
from legal_rag.libs.evaluator.factory import EvaluatorFactory

# 引用标记：编号引用 [1] / 条款号 第X条 / 书名号 《…》
_CITATION_RE = re.compile(r"\[\d+\]|第[一二三四五六七八九十百千\d]+条|《[^》]+》")

_WS_RE = re.compile(r"\s+")


def normalize(text: str | None) -> str:
    """去空白归一（用于 ground_truth 命中比对）。"""
    return _WS_RE.sub("", text or "")


def has_citation(text: str | None) -> bool:
    """文本是否含引用标记。"""
    return bool(text and _CITATION_RE.search(text))


@EvaluatorFactory.register("legal")
class LegalEvaluator(BaseEvaluator):
    """法务扩展三指标（规则基线）。"""

    def __init__(self, **kwargs: Any) -> None:
        self.options = kwargs

    def evaluate(self, dataset: list[EvalSample]) -> EvalResult:
        n = len(dataset)
        if n == 0:
            return EvalResult(scores={}, details={"evaluated": 0})

        cited = 0
        clause_hit = 0
        clause_denom = 0
        halluc = 0
        for s in dataset:
            if has_citation(s.answer):
                cited += 1

            gt = normalize(s.ground_truth)
            if gt:
                clause_denom += 1
                if gt in normalize(s.answer):
                    clause_hit += 1

            if s.answer.strip() and not s.contexts:
                halluc += 1

        scores: dict[str, float] = {
            "citation_rate": round(cited / n, 4),
            "hallucination_rate": round(halluc / n, 4),
        }
        if clause_denom:
            scores["clause_hit_rate"] = round(clause_hit / clause_denom, 4)
        return EvalResult(
            scores=scores,
            details={"evaluated": n, "clause_denom": clause_denom, "cited": cited},
        )
