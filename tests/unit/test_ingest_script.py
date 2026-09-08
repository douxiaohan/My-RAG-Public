"""C12 ingest.py 脚本入口测试（通过 importlib 加载 scripts/ingest.py）。"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from legal_rag.core.settings import Settings
from legal_rag.ingestion.pipeline import IngestionPipeline

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ingest.py"


def _load_ingest():
    spec = importlib.util.spec_from_file_location("legal_rag_ingest_script", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_discover_files_supported_and_filtered(tmp_path):
    mod = _load_ingest()
    a = tmp_path / "a.pdf"
    b = tmp_path / "b.txt"
    c = tmp_path / "c.html"
    for f in (a, b, c):
        f.write_bytes(b"x")
    found = mod.discover_files([str(tmp_path)])
    names = {f.name for f in found}
    assert names == {"a.pdf", "c.html"}


def test_discover_files_recursive_flag(tmp_path):
    mod = _load_ingest()
    sub = tmp_path / "sub"
    sub.mkdir()
    top = tmp_path / "top.docx"
    deep = sub / "deep.docx"
    top.write_bytes(b"x")
    deep.write_bytes(b"x")
    assert {f.name for f in mod.discover_files([str(tmp_path)], recursive=False)} == {"top.docx"}
    assert {f.name for f in mod.discover_files([str(tmp_path)], recursive=True)} == {
        "top.docx",
        "deep.docx",
    }


def test_build_pipeline_from_mock_settings():
    mod = _load_ingest()
    settings = Settings(
        {
            "embedding": {"provider": "mock", "dimension": 8},
            "vectorstore": {"provider": "memory", "collection": "c"},
            "splitter": {"provider": "structure", "chunk_size": 100, "chunk_overlap": 10},
        }
    )
    pipeline = mod.build_pipeline(settings, manifest_path=None)
    assert isinstance(pipeline, IngestionPipeline)
    assert pipeline.upserter.count() == 0
