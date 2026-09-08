"""SecureQueryService：Query 链路安全接线（F5）。

把权限（三层纵深防御）、脱敏、审计接入完整问答链路：:

    QueryProcessor → Dense+Sparse 召回（①pre-filter）→ ②post-filter（D6）→ Rerank
    → 证据对齐（③pre-generation）→ 生成 → 脱敏 → 审计落库 → 四段式返回

三个拦截点（见 DEV_SPEC 5.8.2）：
1. **检索前**——:meth:`PermissionFilter.build_filter` 合并进向量库 metadata filter。
2. **召回后**——CoreReranker 的 ``permission_filter``（拦截 BM25 绕过）。
3. **生成前**——EvidenceAligner 的 ``permission_check``（对每条引用最终校验）。

审计落点（见 5.8.4）：block（越权拦截）/ access（检索了哪些 chunk）/ redaction（脱敏）/
query（问题+答案+引用），通过 ``trace_id`` 打通。
"""

from __future__ import annotations

import uuid
from typing import Any, Callable

from legal_rag.core.types import RetrievalResult
from legal_rag.generation.aligner import EvidenceAligner
from legal_rag.generation.generator import Answer, AnswerGenerator
from legal_rag.generation.prompts import PromptTemplate
from legal_rag.libs.llm.base import BaseLLM
from legal_rag.observability.trace import TraceContext
from legal_rag.retrieval.rerank import CoreReranker
from legal_rag.router.rules import RouteDecision
from legal_rag.security.audit import AuditLogger
from legal_rag.security.permission import PermissionFilter
from legal_rag.security.redactor import Redactor
from legal_rag.security.user import User

# 版本/有效性过滤器：candidates -> candidates（丢弃无效版本）
CandidateFilter = Callable[[list[RetrievalResult]], list[RetrievalResult]]


def default_version_filter(candidates: list[RetrievalResult]) -> list[RetrievalResult]:
    """默认版本过滤：丢弃标记为失效（``valid is False`` 或 ``status=废止``）的候选。"""
    kept: list[RetrievalResult] = []
    for c in candidates:
        meta = c.metadata or {}
        if meta.get("valid", True) is False or meta.get("status") == "废止":
            continue
        kept.append(c)
    return kept


def merge_filters(a: dict[str, Any] | None, b: dict[str, Any] | None) -> dict[str, Any]:
    """合并两个 metadata filter（拍平 ``$and``），生成 ``$and`` 组合。"""
    conds: list[dict[str, Any]] = []
    for f in (a, b):
        if not f:
            continue
        if set(f) == {"$and"} and isinstance(f["$and"], list):
            conds.extend(f["$and"])
        else:
            conds.append(f)
    if not conds:
        return {}
    return conds[0] if len(conds) == 1 else {"$and": conds}


class SecureQueryService:
    """安全问答服务：编排检索 + 权限 + 生成 + 脱敏 + 审计。

    组件均可注入（单测用 fake），``permission`` / ``redactor`` / ``audit`` 默认用
    真实实现（F2/F3/F4）。
    """

    def __init__(
        self,
        *,
        processor: Any,
        retriever: Any,
        reranker: Any,             # 底层 BaseReranker（不含权限过滤）
        llm: BaseLLM,
        template: PromptTemplate | None = None,
        router: Any = None,
        permission: PermissionFilter | None = None,
        version_filter: CandidateFilter | None = None,
        redactor: Redactor | None = None,
        audit: AuditLogger | None = None,
        recall_k: int = 50,
        rerank_n: int = 10,
        final_k: int = 5,
    ) -> None:
        self.processor = processor
        self.retriever = retriever
        self.reranker = reranker
        self.llm = llm
        self.template = template if template is not None else PromptTemplate()
        self.router = router
        self.permission = permission if permission is not None else PermissionFilter()
        self.version_filter = version_filter
        self.redactor = redactor if redactor is not None else Redactor()
        self.audit = audit if audit is not None else AuditLogger()
        self.recall_k = recall_k
        self.rerank_n = rerank_n
        self.final_k = final_k

    def query(
        self,
        user: User,
        query: str,
        filter_spec: str | dict | None = None,
        top_k: int | None = None,
        trace_id: str | None = None,
    ) -> dict[str, Any]:
        """执行完整安全问答链路，返回四段式 dict（已脱敏）。

        G4 打点：root ``query`` span 下挂 5 个阶段 span——process / recall / rrf
        （recall 与 rrf 由 HybridSearch 内部打点）/ filter+rerank / generate。
        """
        trace_id = trace_id or uuid.uuid4().hex
        with TraceContext("query", "query", trace_id=trace_id, inputs={"query": query}):
            with TraceContext("process", "query") as proc:
                pq = self.processor.process(query, filter_spec=filter_spec)
                proc.set_output("filters", pq.filters)
                proc.add_event("keywords", getattr(pq, "keywords", None))

            # ① 检索前 pre-filter
            merged = merge_filters(pq.filters, self.permission.build_filter(user))
            recalled = self.retriever.search(query, top_k=self.recall_k, filters=merged)

            # ② 召回后 post-filter（拦截 BM25 绕过；记录被拦截内容）
            blocked = [c for c in recalled if not self.permission.is_allowed(c.metadata, user)]
            if blocked:
                self.audit.log_block(
                    user, reason="越权内容已拦截: " + ",".join(c.chunk_id for c in blocked), trace_id=trace_id
                )

            with TraceContext("filter+rerank", "query") as fr:
                reranker = CoreReranker(
                    reranker=self.reranker,
                    permission_filter=lambda cands: self.permission.filter(cands, user),
                    version_filter=self.version_filter,
                    top_n=self.rerank_n,
                )
                reranked = reranker.rerank(query, recalled, self.rerank_n)
                final = reranked[: top_k or self.final_k]
                fr.add_event("blocked", len(blocked))
                fr.set_output("candidates", len(final))

            # 访问审计：检索了哪些 chunk
            self.audit.log_access(user, [c.chunk_id for c in final], action="retrieve", trace_id=trace_id)

            # ③ 生成前 pre-generation（对齐时对每条引用做最终 is_allowed 校验）
            aligner = EvidenceAligner(
                permission_check=lambda r: self.permission.is_allowed(r.metadata, user)
            )
            generator = AnswerGenerator(llm=self.llm, template=self.template, aligner=aligner)
            decision = self.router.route(query) if self.router else RouteDecision()
            with TraceContext("generate", "query") as gen:
                answer = generator.generate(query, final, top_k=len(final))
                gen.set_output("citations", len(answer.citations))

            # 生成脱敏（输出层）
            redacted_sections, red_records = self._redact_sections(answer)
            if red_records:
                self.audit.log_redaction(user, red_records, trace_id=trace_id)

            # 查询审计
            self.audit.log_query(
                user, query, redacted_sections, [c.to_dict() for c in answer.citations], trace_id=trace_id
            )

            return self._build_response(query, answer, redacted_sections, decision, trace_id)

    # ---- 内部实现 ----

    def _redact_sections(self, answer: Answer) -> tuple[dict[str, str], list[Any]]:
        sections: dict[str, str] = {}
        records: list[Any] = []
        for key, text in answer.sections().items():
            redacted, recs = self.redactor.redact(text)
            sections[key] = redacted
            records.extend(recs)
        return sections, records

    @staticmethod
    def _build_response(
        query: str,
        answer: Answer,
        sections: dict[str, str],
        decision: RouteDecision,
        trace_id: str,
    ) -> dict[str, Any]:
        return {
            "query": query,
            "conclusion": sections["结论"],
            "basis": sections["依据"],
            "evidence_sources": sections["证据来源"],
            "uncertainty": sections["不确定性说明"],
            "citations": [c.to_dict() for c in answer.citations],
            "route": decision.to_dict(),
            "trace_id": trace_id,
            "error": answer.error,
        }
