"""B7.6 RecursiveSplitter / TableSplitter / FixedSplitter 测试。"""

from __future__ import annotations

from legal_rag.core.types import Document
from legal_rag.libs.splitter import BaseSplitter, SplitterFactory


def _doc(content: str, doc_id: str = "d1") -> Document:
    return Document(doc_id=doc_id, file_type="pdf", title="t", content=content)


# ---------- Recursive ----------

def test_recursive_factory_creates():
    s = SplitterFactory.create({"provider": "recursive"})
    assert isinstance(s, BaseSplitter)


def test_recursive_all_chunks_within_size():
    s = SplitterFactory.create({"provider": "recursive", "chunk_size": 30, "chunk_overlap": 5})
    text = "甲" * 25 + "\n" + "乙" * 25 + "\n" + "丙" * 25 + "\n" + "丁" * 25
    chunks = s.split(_doc(text))
    assert len(chunks) >= 4
    assert all(len(c.content) <= 30 for c in chunks)


def test_recursive_deterministic():
    s = SplitterFactory.create({"provider": "recursive", "chunk_size": 20, "chunk_overlap": 5})
    text = "这是第一段。\n这是第二段。\n这是第三段。"
    c1 = [c.content for c in s.split(_doc(text))]
    c2 = [c.content for c in s.split(_doc(text))]
    assert c1 == c2


def test_recursive_char_fallback_with_overlap():
    s = SplitterFactory.create(
        {"provider": "recursive", "chunk_size": 5, "chunk_overlap": 2, "separators": ["\n"]}
    )
    # 无换行的纯字符串 → 走字符兜底，重叠 2
    chunks = s.split(_doc("abcdefghijklmno"))
    assert chunks[0].content == "abcde"
    assert chunks[1].content == "defgh"  # 与上一 chunk 重叠 "de"


# ---------- Fixed ----------

def test_fixed_exact_size_and_overlap():
    s = SplitterFactory.create({"provider": "fixed", "chunk_size": 5, "chunk_overlap": 2})
    chunks = s.split(_doc("abcdefghij"))
    assert [c.content for c in chunks] == ["abcde", "defgh", "ghij"]


# ---------- Table ----------

TABLE_DOC = """说明段落一。

| 序号 | 项目 | 金额 |
| --- | --- | --- |
| 1 | 甲 | 100 |
| 2 | 乙 | 200 |

说明段落二。"""


def test_table_keeps_table_intact():
    s = SplitterFactory.create({"provider": "table"})
    chunks = s.split(_doc(TABLE_DOC))
    table_chunks = [c for c in chunks if c.metadata.get("chunk_type") == "table"]
    assert len(table_chunks) == 1
    assert table_chunks[0].content.startswith("| 序号")
    assert "| 2 | 乙 | 200 |" in table_chunks[0].content


def test_table_text_parts_split_separately():
    s = SplitterFactory.create({"provider": "table"})
    chunks = s.split(_doc(TABLE_DOC))
    kinds = [c.metadata.get("chunk_type") for c in chunks]
    assert "table" in kinds
    assert "text" in kinds
