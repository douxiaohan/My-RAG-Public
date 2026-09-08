"""C4 Word/Excel/PPT/HTML Loader 测试（注入 fake 依赖）。"""

from __future__ import annotations

import sys
import types

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.ingestion.loader import (
    HtmlLoader,
    WordLoader,
    ExcelLoader,
    PptLoader,
    PdfLoader,
    get_loader,
)


# ---- Word (.docx) ----

def test_word_loader_paragraphs_and_tables(tmp_path, monkeypatch):
    p = tmp_path / "a.docx"
    p.write_bytes(b"x")

    para1 = types.SimpleNamespace(text="总则", style=types.SimpleNamespace(name="Heading 1"))
    para2 = types.SimpleNamespace(text="普通段落", style=types.SimpleNamespace(name="Normal"))
    cell = lambda t: types.SimpleNamespace(text=t)
    row = lambda cells: types.SimpleNamespace(cells=cells)
    table = types.SimpleNamespace(rows=[row([cell("甲"), cell("乙")])])
    fake_doc = types.SimpleNamespace(paragraphs=[para1, para2], tables=[table])

    monkeypatch.setitem(
        sys.modules, "docx",
        types.SimpleNamespace(Document=lambda path: fake_doc),
    )

    doc = WordLoader().load(p)
    assert doc.file_type == "docx"
    assert "# 总则" in doc.content
    assert "普通段落" in doc.content
    assert "| 甲 | 乙 |" in doc.content


def test_word_loader_missing_dependency(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "docx", raising=False)
    monkeypatch.setitem(sys.modules, "docx", None)  # 模拟 import 失败
    p = tmp_path / "a.docx"
    p.write_bytes(b"x")
    with pytest.raises((ConfigError, ImportError, TypeError, ModuleNotFoundError)):
        WordLoader().load(p)


# ---- Excel (.xlsx) ----

def test_excel_loader_sheets(tmp_path, monkeypatch):
    p = tmp_path / "a.xlsx"
    p.write_bytes(b"x")

    ws = types.SimpleNamespace(
        title="条款表",
        iter_rows=lambda values_only=False: iter([["条款", "内容"], ["第一条", "甲"]]),
    )
    wb = types.SimpleNamespace(worksheets=[ws])
    monkeypatch.setitem(
        sys.modules, "openpyxl",
        types.SimpleNamespace(load_workbook=lambda path, **kw: wb),
    )

    doc = ExcelLoader().load(p)
    assert doc.file_type == "xlsx"
    assert doc.title == "条款表"
    assert "## 条款表" in doc.content
    assert "| 条款 | 内容 |" in doc.content


# ---- PPT (.pptx) ----

def test_ppt_loader_slides(tmp_path, monkeypatch):
    p = tmp_path / "a.pptx"
    p.write_bytes(b"x")

    para = types.SimpleNamespace(runs=[types.SimpleNamespace(text="条款正文")])
    shape = types.SimpleNamespace(
        has_text_frame=True,
        text_frame=types.SimpleNamespace(paragraphs=[para]),
    )
    slide = types.SimpleNamespace(shapes=[shape])
    prs = types.SimpleNamespace(slides=[slide])
    monkeypatch.setitem(
        sys.modules, "pptx",
        types.SimpleNamespace(Presentation=lambda path: prs),
    )

    doc = PptLoader().load(p)
    assert doc.file_type == "pptx"
    assert "# 幻灯片 1" in doc.content
    assert "条款正文" in doc.content


# ---- HTML (.html) ----

def test_html_loader_extracts_structure(tmp_path):
    p = tmp_path / "a.html"
    p.write_text(
        "<html><head><title>示例合同</title></head><body>"
        "<h1>第一章</h1><p>正文段落</p>"
        "<table><tr><td>甲</td><td>乙</td></tr></table>"
        "<ul><li>项目一</li></ul>"
        "</body></html>",
        encoding="utf-8",
    )
    doc = HtmlLoader().load(p)
    assert doc.file_type == "html"
    assert doc.title == "示例合同"
    assert "# 第一章" in doc.content
    assert "正文段落" in doc.content
    assert "| 甲 | 乙 |" in doc.content
    assert "- 项目一" in doc.content


# ---- 分发 ----

def test_get_loader_dispatches_and_rejects_unknown():
    assert isinstance(get_loader("pdf"), PdfLoader)
    assert isinstance(get_loader("docx"), WordLoader)
    assert isinstance(get_loader("xlsx"), ExcelLoader)
    assert isinstance(get_loader("pptx"), PptLoader)
    assert isinstance(get_loader("html"), HtmlLoader)
    with pytest.raises(ConfigError):
        get_loader("unknown")
