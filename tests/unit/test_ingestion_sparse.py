"""C9 SparseEncoder 测试。"""

from __future__ import annotations

import sys

import pytest

from legal_rag.core.errors import ConfigError
from legal_rag.core.types import Chunk
from legal_rag.ingestion.encoder import SparseEncoder, jieba_tokenize


def _chunk(i: int, content: str) -> Chunk:
    return Chunk(chunk_id=f"d-{i:04d}", doc_id="d", content=content)


def test_encode_tf_counts():
    enc = SparseEncoder(tokenizer=lambda s: s.split())
    records = enc.encode([_chunk(0, "甲 乙 甲")])
    vec = records[0].sparse_vector
    assert vec == {0: 2.0, 1: 1.0}  # 甲→id0 tf=2, 乙→id1 tf=1


def test_vocab_shared_across_chunks():
    enc = SparseEncoder(tokenizer=lambda s: s.split())
    r0, r1 = enc.encode([_chunk(0, "甲 乙"), _chunk(1, "乙 丙")])
    # 乙 在两个 chunk 中应是同一 term_id
    yi_id = enc._vocab["乙"]
    assert r0.sparse_vector[yi_id] == 1.0
    assert r1.sparse_vector[yi_id] == 1.0


def test_empty_chunk_sparse_vector_empty():
    enc = SparseEncoder(tokenizer=lambda s: s.split())
    r = enc.encode([_chunk(0, "")])[0]
    assert r.sparse_vector == {}


def test_default_tokenizer_raises_when_jieba_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "jieba", None)
    with pytest.raises(ConfigError):
        jieba_tokenize("你好")
