"""C3 PDF Loader（MinerU，无 OCR）测试。"""

from __future__ import annotations

import subprocess

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import Document
from legal_rag.ingestion.loader import BaseLoader, PdfLoader


def test_base_loader_is_abstract():
    with pytest.raises(TypeError):
        BaseLoader()  # type: ignore[abstract]


def test_load_with_injected_parse_fn(tmp_path):
    pdf = tmp_path / "合同.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake content")

    def fake_parse(path: str) -> tuple[str, dict]:
        return (
            "# 第一章 总则\n\n**第一条** 内容",
            {"title": "示例合同", "page_count": 3},
        )

    doc = PdfLoader(parse_fn=fake_parse).load(pdf)
    assert isinstance(doc, Document)
    assert doc.file_type == "pdf"
    assert doc.title == "示例合同"
    assert doc.content.startswith("# 第一章")
    assert doc.page_count == 3
    assert doc.metadata["source"] == str(pdf)
    assert doc.metadata["parser"] == "mineru"


def test_doc_id_is_content_addressed(tmp_path):
    a = tmp_path / "a.pdf"
    a.write_bytes(b"same-bytes")
    d1 = PdfLoader(parse_fn=lambda p: ("md", {})).load(a).doc_id
    d2 = PdfLoader(parse_fn=lambda p: ("md", {})).load(a).doc_id
    assert d1 == d2
    assert len(d1) == 64  # SHA256 hex


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        PdfLoader(parse_fn=lambda p: ("md", {})).load(tmp_path / "nope.pdf")


def test_load_unknown_method_raises(tmp_path):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"x")
    with pytest.raises(ConfigError):
        PdfLoader(method="ocr", parse_fn=lambda p: ("md", {})).load(pdf)


def test_run_mineru_missing_cli_raises(tmp_path, monkeypatch):
    monkeypatch.setattr("shutil.which", lambda _name: None)
    with pytest.raises(ConfigError):
        PdfLoader._run_mineru(tmp_path / "a.pdf")


def test_run_mineru_collects_markdown(tmp_path, monkeypatch):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF")

    monkeypatch.setattr("shutil.which", lambda _name: "/fake/mineru")

    def fake_run(args, **kwargs):
        # args: ["mineru", "-p", <pdf>, "-o", <outdir>]
        outdir = args[args.index("-o") + 1]
        import pathlib

        md = pathlib.Path(outdir) / "a" / "auto" / "a_auto.md"
        md.parent.mkdir(parents=True)
        md.write_text("# 第一条 内容", encoding="utf-8")

    monkeypatch.setattr(subprocess, "run", fake_run)

    markdown, meta = PdfLoader._run_mineru(pdf)
    assert "# 第一条" in markdown
    assert meta["parser"] == "mineru"
