"""RRF（Reciprocal Rank Fusion）：多路召回加权融合，确定性输出。"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from legal_rag.core.types import RetrievalResult


class RRFFusion:
    """将多路已排序候选按 RRF 融合为单一路候选。

    - 分数：``score(d) = Σ_list w_list / (k + rank(d, list))``，``k`` 可配。
    - 同分时按 ``chunk_id`` 升序打破平局，保证**确定性输出**。
    - 融合结果 ``source="hybrid"``；content/doc_id/metadata 取首次出现的候选。
    """

    def __init__(self, k: float = 60) -> None:
        self.k = k

    def fuse(
        self,
        result_lists: list[list[RetrievalResult]],
        top_k: int | None = None,
        weights: list[float] | None = None,
        **kwargs: Any,
    ) -> list[RetrievalResult]:
        if weights is not None and len(weights) != len(result_lists):
            raise ValueError("weights 长度须与 result_lists 一致")

        scores: dict[str, float] = {}
        lookup: dict[str, RetrievalResult] = {}
        for li, results in enumerate(result_lists):
            w = weights[li] if weights else 1.0
            for rank, r in enumerate(results, start=1):
                scores[r.chunk_id] = scores.get(r.chunk_id, 0.0) + w / (self.k + rank)
                if r.chunk_id not in lookup:
                    lookup[r.chunk_id] = r

        ranked = sorted(scores.keys(), key=lambda cid: (-scores[cid], cid))
        if top_k is not None:
            ranked = ranked[:top_k]

        return [
            replace(lookup[cid], score=scores[cid], source="hybrid") for cid in ranked
        ]
