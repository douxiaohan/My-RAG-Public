"""B7.5 StructureSplitter 测试。"""

from __future__ import annotations

from legal_rag.core.types import Document
from legal_rag.libs.splitter import BaseSplitter, SplitterFactory


SAMPLE = """第一章 总则
第一条 为了保障公民合法权益，制定本法。
第二条 本法所称法律，是指由全国人民代表大会及其常务委员会制定。
第二章 具体规定
第一节 一般规定
第三条 任何组织和个人都应当遵守法律。
第四条 国家保护公民的合法权益。"""


def _doc(content: str, doc_id: str = "d1") -> Document:
    return Document(doc_id=doc_id, file_type="pdf", title="t", content=content)


def test_factory_creates_structure():
    s = SplitterFactory.create({"provider": "structure"})
    assert isinstance(s, BaseSplitter)


def test_split_by_clause_with_hierarchy():
    s = SplitterFactory.create({"provider": "structure"})
    chunks = s.split(_doc(SAMPLE))

    # 四条各成一个 chunk
    assert [c.metadata["clause_no"] for c in chunks] == [
        "第一条",
        "第二条",
        "第三条",
        "第四条",
    ]
    assert chunks[0].metadata["chapter"] == "第一章 总则"
    assert chunks[2].metadata["chapter"] == "第二章 具体规定"
    assert chunks[2].metadata["section"] == "第一节 一般规定"


def test_content_includes_clause_heading():
    s = SplitterFactory.create({"provider": "structure"})
    chunks = s.split(_doc(SAMPLE))
    assert chunks[0].content.startswith("第一条")


def test_chunk_id_stable_and_reproducible():
    s = SplitterFactory.create({"provider": "structure"})
    ids1 = [c.chunk_id for c in s.split(_doc(SAMPLE))]
    ids2 = [c.chunk_id for c in s.split(_doc(SAMPLE))]
    assert ids1 == ["d1-0000", "d1-0001", "d1-0002", "d1-0003"]
    assert ids1 == ids2


def test_oversized_clause_is_split_sharing_clause_no():
    s = SplitterFactory.create({"provider": "structure", "chunk_size": 20, "chunk_overlap": 0})
    long_body = "甲" * 80
    chunks = s.split(_doc(f"第一条 {long_body}\n第二条 短条款。"))
    # 第一条超长被拆为多块，且共享同一条款号；第二条独立
    assert len(chunks) > 2
    assert all(c.metadata["clause_no"] == "第一条" for c in chunks[:-1])
    assert chunks[-1].metadata["clause_no"] == "第二条"
    assert all(len(c.content) <= 20 for c in chunks)


def test_no_structure_yields_single_chunk():
    s = SplitterFactory.create({"provider": "structure"})
    chunks = s.split(_doc("这是一段没有条号结构的一般文本。"))
    assert len(chunks) == 1
    assert chunks[0].metadata["clause_no"] == ""
