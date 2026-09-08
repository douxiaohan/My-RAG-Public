"""C5 文档清洗测试。"""

from __future__ import annotations

from legal_rag.core.types import Document
from legal_rag.ingestion.cleaner import DocumentCleaner


def _doc(content: str) -> Document:
    return Document(doc_id="d", file_type="pdf", title="t", content=content)


def test_removes_page_number_lines():
    c = DocumentCleaner()
    out = c.clean_text("第一条 内容\n12\n第 3 页\n- 45 -\n第二条 内容")
    assert "第一条 内容" in out
    assert "第二条 内容" in out
    assert "12" not in out.splitlines()
    assert "第 3 页" not in out
    assert "- 45 -" not in out


def test_removes_navigation_and_copyright():
    c = DocumentCleaner()
    out = c.clean_text("返回目录\n版权所有 某某公司\nwww.example.com\n正文条款")
    assert "返回目录" not in out
    assert "版权所有" not in out
    assert "www.example.com" not in out
    assert "正文条款" in out


def test_preserves_clause_numbers_and_tables():
    c = DocumentCleaner()
    text = "第一条 甲\n| 条款 | 内容 |\n| --- | --- |\n| 第一条 | 甲 |"
    out = c.clean_text(text)
    assert "第一条 甲" in out
    assert "| 条款 | 内容 |" in out
    assert "| --- | --- |" in out


def test_collapses_blank_lines():
    c = DocumentCleaner()
    out = c.clean_text("a\n\n\n\nb")
    assert out == "a\n\nb"


def test_normalizes_whitespace():
    c = DocumentCleaner()
    assert "甲　乙 丙" not in c.clean_text("甲　乙  丙")


def test_clean_returns_document_with_cleaner_metadata():
    c = DocumentCleaner()
    d = c.clean(_doc("12\n第一条 内容"))
    assert isinstance(d, Document)
    assert d.metadata["cleaner"] == "rule"
    assert d.doc_id == "d"
    assert "第一条 内容" in d.content
    assert "12" not in d.content


def test_custom_noise_patterns_override():
    c = DocumentCleaner(noise_patterns=[r"^REMOVE.*$"])
    out = c.clean_text("REMOVE me\nKEEP me\n12")
    assert "REMOVE" not in out
    assert "KEEP me" in out
    assert "12" in out  # 默认页码规则已被覆盖
