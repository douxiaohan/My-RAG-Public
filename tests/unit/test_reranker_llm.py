"""B7.10 LLMReranker 测试（注入 fake LLM，验证 prompt 构建与分数解析）。"""

from __future__ import annotations

from legal_rag.core.types import RetrievalResult
from legal_rag.libs.reranker import RerankerFactory
from legal_rag.libs.reranker.llm_reranker import LLMReranker


class _FakeLLM:
    def __init__(self, response: str) -> None:
        self.response = response
        self.last_messages: list = []

    def complete(self, messages, **kwargs) -> str:
        self.last_messages = messages
        return self.response


def _cand(cid: str, content: str) -> RetrievalResult:
    return RetrievalResult(chunk_id=cid, doc_id="d", content=content, score=1.0)


def test_factory_creates_llm_reranker():
    r = RerankerFactory.create({"provider": "llm"})
    assert isinstance(r, LLMReranker)


def test_rerank_parses_json_and_orders():
    llm = _FakeLLM('{"scores": {"1": 0.2, "2": 0.9, "3": 0.5}}')
    r = LLMReranker(llm=llm)
    cands = [_cand("c1", "甲"), _cand("c2", "乙"), _cand("c3", "丙")]
    out = r.rerank("问题", cands, top_n=2)
    assert [c.chunk_id for c in out] == ["c2", "c3"]
    assert out[0].score == 0.9


def test_rerank_regex_fallback_parses():
    llm = _FakeLLM("1: 0.1\n2: 0.8\n3: 0.4")
    r = LLMReranker(llm=llm)
    cands = [_cand("c1", "甲"), _cand("c2", "乙"), _cand("c3", "丙")]
    out = r.rerank("问题", cands, top_n=3)
    assert [c.chunk_id for c in out] == ["c2", "c3", "c1"]


def test_rerank_parse_failure_falls_back_to_original_order():
    llm = _FakeLLM("无法解析的乱码输出")
    r = LLMReranker(llm=llm)
    cands = [_cand("c1", "甲"), _cand("c2", "乙"), _cand("c3", "丙")]
    out = r.rerank("问题", cands, top_n=2)
    assert [c.chunk_id for c in out] == ["c1", "c2"]


def test_prompt_contains_query_and_candidates():
    llm = _FakeLLM('{"scores": {}}')
    r = LLMReranker(llm=llm)
    cands = [_cand("c1", "第一条 内容甲"), _cand("c2", "第二条 内容乙")]
    r.rerank("什么是甲", cands, top_n=2)
    prompt = llm.last_messages[0]["content"]
    assert "什么是甲" in prompt
    assert "[1] 第一条 内容甲" in prompt
    assert "[2] 第二条 内容乙" in prompt
