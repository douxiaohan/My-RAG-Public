"""AnswerGenerator：LLM 生成四段式回答（证据对齐 + 引用注入）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from legal_rag.core.types import RetrievalResult
from legal_rag.generation.aligner import Evidence, EvidenceAligner
from legal_rag.generation.prompts import PromptTemplate, split_sections
from legal_rag.libs.llm.base import BaseLLM
from legal_rag.libs.llm.factory import LLMFactory


@dataclass
class Answer:
    """四段式回答结果。

    - ``conclusion / basis / evidence_sources / uncertainty``：四段正文（对应
      结论/依据/证据来源/不确定性说明）。
    - ``raw``：LLM 原始输出。
    - ``citations``：注入的引用（对齐后的 :class:`Evidence` 列表）。
    - ``error``：LLM 调用失败时的降级信息（成功为 ``None``）。
    """

    query: str
    conclusion: str = ""
    basis: str = ""
    evidence_sources: str = ""
    uncertainty: str = ""
    raw: str = ""
    citations: list[Evidence] = field(default_factory=list)
    error: str | None = None

    def sections(self) -> dict[str, str]:
        """以四段标题为键返回各段正文（供 FastAPI 四段式返回）。"""
        return {
            "结论": self.conclusion,
            "依据": self.basis,
            "证据来源": self.evidence_sources,
            "不确定性说明": self.uncertainty,
        }


class AnswerGenerator:
    """生成四段式回答：对齐证据 → 渲染 Prompt → LLM 生成 → 拆段。

    参数：
    - ``llm``：``BaseLLM`` 实例。
    - ``template``：``PromptTemplate``，缺省用内置四段式模板。
    - ``aligner``：``EvidenceAligner``，缺省内置。
    - ``swallow_errors``：LLM 调用异常时是否降级返回（携带 ``error``），默认 True。
    """

    def __init__(
        self,
        llm: BaseLLM,
        template: PromptTemplate | None = None,
        aligner: EvidenceAligner | None = None,
        swallow_errors: bool = True,
    ) -> None:
        self._llm = llm
        self._template = template or PromptTemplate()
        self._aligner = aligner or EvidenceAligner()
        self._swallow_errors = swallow_errors

    @classmethod
    def from_settings(cls, settings: Any = None, llm: BaseLLM | None = None) -> "AnswerGenerator":
        """从配置构建生成器：模板走 ``generation`` 配置，LLM 走 ``llm`` 工厂。"""
        template = PromptTemplate.from_settings(settings)
        if llm is None:
            cfg = settings.section("llm") if hasattr(settings, "section") else {}
            llm = LLMFactory.create(cfg)
        return cls(llm=llm, template=template)

    def generate(
        self,
        query: str,
        candidates: list[RetrievalResult],
        top_k: int | None = None,
        **llm_kwargs: Any,
    ) -> Answer:
        """生成回答。``candidates`` 为检索结果，内部先做证据对齐再注入 Prompt。"""
        evidence = self._aligner.align(candidates)
        if top_k is not None:
            evidence = evidence[:top_k]
        messages = self._template.render(query, evidence)
        try:
            raw = self._llm.complete(messages, **llm_kwargs)
        except Exception as exc:  # noqa: BLE001 - 生成层优雅降级
            if self._swallow_errors:
                return Answer(query=query, citations=evidence, error=str(exc))
            raise
        sections = split_sections(raw)
        return Answer(
            query=query,
            conclusion=sections["结论"],
            basis=sections["依据"],
            evidence_sources=sections["证据来源"],
            uncertainty=sections["不确定性说明"],
            raw=raw,
            citations=evidence,
        )
