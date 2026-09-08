"""C6 DocumentChunker（Splitter 集成）测试。"""

from __future__ import annotations

from legal_rag.core.types import Chunk, Document
from legal_rag.ingestion.chunker import DocumentChunker, _partition_blocks


def _doc(content: str, doc_id: str = "doc1") -> Document:
    return Document(doc_id=doc_id, file_type="pdf", title="t", content=content)


def test_partition_blocks_separates_table_and_text():
    text = "第一条 甲\n\n| 条款 | 内容 |\n| --- | --- |\n\n第二条 乙"
    blocks = _partition_blocks(text)
    assert blocks[0][1] is False  # 文本
    assert blocks[1][1] is True  # 表格
    assert blocks[2][1] is False


def test_chunk_structure_splits_clauses():
    doc = _doc("第一章 总则\n第一条 内容甲\n第二条 内容乙")
    chunks = DocumentChunker().chunk(doc)
    clauses = {c.metadata.get("clause_no") for c in chunks}
    assert "第一条" in clauses
    assert "第二条" in clauses


def test_chunk_table_marks_chunk_type():
    doc = _doc("第一条 甲\n\n| 条款 | 内容 |\n| --- | --- |")
    chunks = DocumentChunker().chunk(doc)
    types = {c.metadata.get("chunk_type") for c in chunks}
    assert "table" in types


def test_chunk_falls_back_to_recursive_without_structure():
    doc = _doc("这是一段没有任何法律结构的普通文本。")
    chunks = DocumentChunker().chunk(doc)
    assert chunks
    # 无结构文本不走 structure，chunk 不携带 clause_no
    assert all("clause_no" not in c.metadata for c in chunks)


def test_chunk_ids_unique_and_sequential_across_blocks():
    doc = _doc("第一条 甲\n\n| a | b |\n| - | - |\n\n第二条 乙")
    chunks = DocumentChunker().chunk(doc)
    ids = [c.chunk_id for c in chunks]
    assert ids == [f"doc1-{i:04d}" for i in range(len(chunks))]
    assert len(set(ids)) == len(ids)


def test_chunk_dispatches_to_injected_splitters():
    class _Fake:
        def __init__(self):
            self.calls: list[str] = []

        def split(self, document):
            self.calls.append(document.content)
            return [Chunk(chunk_id="x", doc_id=document.doc_id, content=document.content)]

    structure, table, fallback = _Fake(), _Fake(), _Fake()
    chunker = DocumentChunker(
        structure_splitter=structure,
        table_splitter=table,
        fallback_splitter=fallback,
    )
    chunker.chunk(_doc("第一章 总则\n第一条 甲\n\n| a | b |"))
    assert structure.calls  # 结构块走了 structure
    assert table.calls  # 表格块走了 table
    assert not fallback.calls  # 无结构文本块不存在，未走 fallback
