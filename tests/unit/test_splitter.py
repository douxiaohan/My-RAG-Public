"""B3 Splitter 抽象接口与工厂测试。"""

from __future__ import annotations

import pytest

from legal_rag.core.errors import UnknownProviderError
from legal_rag.core.types import Document
from legal_rag.libs.splitter import BaseSplitter, SplitterFactory


def test_base_splitter_is_abstract():
    with pytest.raises(TypeError):
        BaseSplitter()


def test_factory_creates_mock():
    s = SplitterFactory.create({"provider": "mock"})
    assert isinstance(s, BaseSplitter)


def test_factory_unknown_provider_raises():
    with pytest.raises(UnknownProviderError) as exc:
        SplitterFactory.create({"provider": "nope"})
    assert "splitter" in str(exc.value)


def test_mock_splitter_whole_doc_single_chunk():
    s = SplitterFactory.create({"provider": "mock"})
    doc = Document(doc_id="d1", file_type="pdf", title="t", content="全文", metadata={"version": "v1"})
    chunks = s.split(doc)
    assert len(chunks) == 1
    assert chunks[0].doc_id == "d1"
    assert chunks[0].content == "全文"
    assert chunks[0].metadata["version"] == "v1"
