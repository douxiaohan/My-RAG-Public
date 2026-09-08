"""D7 query.py 脚本入口测试（importlib 加载 scripts/query.py）。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from legal_rag.core.settings import Settings
from legal_rag.core.types import RetrievalResult
from legal_rag.retrieval.hybrid import HybridSearch
from legal_rag.retrieval.query_processor import QueryProcessor
from legal_rag.retrieval.rerank import CoreReranker

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "query.py"


def _load_query():
    spec = importlib.util.spec_from_file_location("legal_rag_query_script", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _mock_settings() -> Settings:
    return Settings(
        {
            "embedding": {"provider": "mock", "dimension": 8},
            "vectorstore": {"provider": "memory", "collection": "c"},
            "reranker": {"provider": "none"},
            "retrieval": {"top_k_recall": 50, "top_k_rerank": 10, "top_k_final": 5, "rrf_k": 60},
        }
    )


def test_build_processor():
    mod = _load_query()
    assert isinstance(mod.build_processor(), QueryProcessor)


def test_build_retriever_and_reranker():
    mod = _load_query()
    s = _mock_settings()
    assert isinstance(mod.build_retriever(s), HybridSearch)
    assert isinstance(mod.build_reranker(s), CoreReranker)


def test_query_returns_empty_gracefully_with_empty_store():
    mod = _load_query()
    s = _mock_settings()
    out = mod.query(s, "合同违约", processor=QueryProcessor(tokenizer=lambda t: t.split()))
    assert out == []


def test_query_with_injected_components():
    mod = _load_query()
    s = _mock_settings()

    class _Proc:
        def process(self, text, filter_spec=None):
            return type("PQ", (), {"filters": {}})()

    class _Retriever:
        def search(self, text, top_k, filters=None):
            return [RetrievalResult(chunk_id=f"c{i}", doc_id="d", content=str(i),
                                    score=1.0, metadata={}) for i in range(top_k)]

    class _Reranker:
        def rerank(self, text, candidates, top_n):
            return candidates[:top_n]

    out = mod.query(s, "查询", processor=_Proc(), retriever=_Retriever(), reranker=_Reranker())
    # final_k = top_k_final = 5
    assert [r.chunk_id for r in out] == ["c0", "c1", "c2", "c3", "c4"]
