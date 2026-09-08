"""E2 EvidenceAligner（证据对齐：chunk → 条款/章节映射）测试。"""

from __future__ import annotations

from legal_rag.core.types import RetrievalResult
from legal_rag.generation.aligner import Evidence, EvidenceAligner
from legal_rag.generation.prompts import format_evidence


def _r(cid: str, content: str, score: float, **meta) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=cid, doc_id="d1", content=content, score=score, metadata=meta
    )


def test_maps_clause_from_metadata():
    aligner = EvidenceAligner()
    ev = aligner.align(
        [_r("c1", "试用期工资不得低于约定工资的80%。", 0.9, title="劳动合同法", clause_no="20")]
    )
    assert len(ev) == 1
    assert ev[0].ref == "《劳动合同法》第20"
    assert ev[0].chunk_ids == ["c1"]


def test_extracts_clause_from_content_when_metadata_missing():
    aligner = EvidenceAligner()
    ev = aligner.align([_r("c1", "第二十条 试用期工资不得低于约定工资的80%。", 0.9)])
    assert ev[0].metadata["clause_no"] == "二十"
    assert "第二十" in ev[0].ref


def test_groups_same_clause_merges_content():
    aligner = EvidenceAligner()
    results = [
        _r("c1", "第20条 试用期工资不得低于约定工资的80%。", 0.9, title="劳动合同法"),
        _r("c2", "第20条 试用期不得低于本单位相同岗位最低档工资。", 0.8, title="劳动合同法"),
    ]
    ev = aligner.align(results)
    assert len(ev) == 1
    assert set(ev[0].chunk_ids) == {"c1", "c2"}
    assert "不得低于约定工资的80%" in ev[0].content
    assert "最低档工资" in ev[0].content
    assert ev[0].score == 0.9  # 最高分


def test_keeps_different_clauses_separate():
    aligner = EvidenceAligner()
    results = [
        _r("c1", "第20条 试用期工资。", 0.9, title="劳动合同法"),
        _r("c2", "第24条 竞业限制。", 0.8, title="劳动合同法"),
    ]
    ev = aligner.align(results)
    assert [e.metadata["clause_no"] for e in ev] == ["20", "24"]


def test_unresolved_chunks_not_merged():
    aligner = EvidenceAligner()
    results = [
        _r("c1", "普通段落A。", 0.9),
        _r("c2", "普通段落B。", 0.8),
    ]
    ev = aligner.align(results)
    assert len(ev) == 2  # 无条款信息 → 各自独立


def test_permission_check_filters_pre_generation():
    def check(r):
        return r.metadata.get("department") == "法务部"

    aligner = EvidenceAligner(permission_check=check)
    results = [
        _r("c1", "第20条 保密。", 0.9, department="法务部"),
        _r("c2", "第21条 涉密。", 0.8, department="财务部"),
    ]
    ev = aligner.align(results)
    assert [e.chunk_ids for e in ev] == [["c1"]]


def test_align_empty():
    assert EvidenceAligner().align([]) == []


def test_evidence_renders_via_format_evidence():
    aligner = EvidenceAligner()
    ev = aligner.align([_r("c1", "第20条 试用期工资。", 0.9, title="劳动合同法")])
    out = format_evidence(ev)
    assert out == "[1] 《劳动合同法》第20 第20条 试用期工资。"
