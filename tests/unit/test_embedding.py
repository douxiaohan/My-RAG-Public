"""B2 Embedding 抽象接口与工厂测试。"""

from __future__ import annotations

import pytest

from legal_rag.core.errors import UnknownProviderError
from legal_rag.libs.embedding import BaseEmbedding, EmbeddingFactory
from legal_rag.libs.embedding.mock import MockEmbedding


def test_base_embedding_is_abstract():
    with pytest.raises(TypeError):
        BaseEmbedding()


def test_factory_creates_mock():
    emb = EmbeddingFactory.create({"provider": "mock", "dimension": 16})
    assert isinstance(emb, MockEmbedding)
    assert emb.dimension == 16


def test_factory_default_provider_is_mock():
    emb = EmbeddingFactory.create({})
    assert isinstance(emb, MockEmbedding)


def test_factory_unknown_provider_raises():
    with pytest.raises(UnknownProviderError) as exc:
        EmbeddingFactory.create({"provider": "nope"})
    assert "embedding" in str(exc.value)


def test_mock_embedding_deterministic_and_dimension_consistent():
    emb = MockEmbedding(dimension=8)
    v1 = emb.embed_texts(["文本 A"])
    v2 = emb.embed_texts(["文本 A"])
    assert v1 == v2
    assert len(v1) == 1
    assert len(v1[0]) == 8


def test_mock_embedding_batch_shape():
    emb = MockEmbedding(dimension=4)
    vecs = emb.embed_texts(["a", "b", "c"])
    assert len(vecs) == 3
    assert all(len(v) == 4 for v in vecs)


def test_embed_query_equals_first():
    emb = MockEmbedding(dimension=4)
    assert emb.embed_query("x") == emb.embed_texts(["x"])[0]
