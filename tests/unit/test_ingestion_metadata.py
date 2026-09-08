"""C7 元数据增强测试。"""

from __future__ import annotations

from legal_rag.core.types import Chunk
from legal_rag.ingestion.metadata import MetadataEnricher


def _chunk(content: str = "第一条 内容", metadata: dict | None = None) -> Chunk:
    return Chunk(chunk_id="d-0000", doc_id="d", content=content, metadata=metadata or {})


def test_enrich_injects_unified_defaults():
    c = MetadataEnricher(defaults={"department": "法务部", "version": "v2"}).enrich(_chunk())
    assert c.metadata["department"] == "法务部"
    assert c.metadata["version"] == "v2"
    assert c.metadata["sensitive_level"] == 0  # 默认
    assert c.metadata["access_policy"] == ""
    assert c.metadata["related_terms"] == []


def test_enrich_preserves_chunk_metadata():
    c = MetadataEnricher().enrich(_chunk(metadata={"chapter": "第一章", "clause_no": "第一条"}))
    assert c.metadata["chapter"] == "第一章"
    assert c.metadata["clause_no"] == "第一条"


def test_enrich_sets_doc_id_in_metadata():
    c = MetadataEnricher().enrich(_chunk())
    assert c.metadata["doc_id"] == "d"


def test_enrich_all():
    out = MetadataEnricher().enrich_all([_chunk(), _chunk()])
    assert len(out) == 2
    assert all("sensitive_level" in c.metadata for c in out)


def test_sensitive_level_inference():
    e = MetadataEnricher(infer_sensitive=True)
    assert e.enrich(_chunk("此文件属机密")).metadata["sensitive_level"] == 3
    assert e.enrich(_chunk("内部资料，仅供内部使用")).metadata["sensitive_level"] == 2
    assert e.enrich(_chunk("含个人隐私与身份证号")).metadata["sensitive_level"] == 1
    assert e.enrich(_chunk("普通条款")).metadata["sensitive_level"] == 0


def test_no_inference_when_disabled():
    e = MetadataEnricher(infer_sensitive=False)
    assert e.enrich(_chunk("此文件属机密")).metadata["sensitive_level"] == 0


def test_existing_sensitive_level_not_overridden_by_inference():
    e = MetadataEnricher(infer_sensitive=True)
    c = e.enrich(_chunk("此文件属机密", metadata={"sensitive_level": 1}))
    assert c.metadata["sensitive_level"] == 1
