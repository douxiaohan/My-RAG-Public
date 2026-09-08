"""E3 AnswerGenerator（LLM 生成 + 引用注入）测试。"""

from __future__ import annotations

from legal_rag.core.types import RetrievalResult
from legal_rag.generation.generator import Answer, AnswerGenerator
from legal_rag.generation.prompts import split_sections


def _r(cid: str, content: str, score: float, **meta) -> RetrievalResult:
    return RetrievalResult(
        chunk_id=cid, doc_id="d1", content=content, score=score, metadata=meta
    )


def _four_section_raw() -> str:
    return (
        "好的，回答如下：\n"
        "## 结论\n可以约定竞业限制。\n"
        "## 依据\n第24条 竞业限制期限不得超过二年。\n"
        "## 证据来源\n[1] 《劳动合同法》第24\n"
        "## 不确定性说明\n需以最新版本为准。\n"
    )


class _FakeLLM:
    def __init__(self, raw: str = "", error: bool = False):
        self.raw = raw
        self.error = error
        self.messages = None

    def complete(self, messages, **kwargs):
        self.messages = messages
        if self.error:
            raise RuntimeError("llm down")
        return self.raw


def test_split_sections_parses_four_parts():
    s = split_sections(_four_section_raw())
    assert s["结论"] == "可以约定竞业限制。"
    assert s["依据"] == "第24条 竞业限制期限不得超过二年。"
    assert s["证据来源"] == "[1] 《劳动合同法》第24"
    assert s["不确定性说明"] == "需以最新版本为准。"


def test_split_sections_handles_inline_colon_and_missing_sections():
    s = split_sections("结论：可以。\n依据：第3条。\n")
    assert s["结论"] == "可以。"
    assert s["依据"] == "第3条。"
    assert s["证据来源"] == ""
    assert s["不确定性说明"] == ""


def test_split_sections_ignores_conclusion_in_body():
    # 「结论是…」不作为标题误判
    s = split_sections("## 依据\n结论是：不能解除。\n")
    assert s["依据"] == "结论是：不能解除。"


def test_generate_injects_citations_and_splits_answer():
    llm = _FakeLLM(raw=_four_section_raw())
    gen = AnswerGenerator(llm=llm)
    ans = gen.generate(
        "竞业限制多久？",
        [_r("c1", "第24条 竞业限制期限不得超过二年。", 0.9, title="劳动合同法")],
    )
    assert isinstance(ans, Answer)
    assert ans.conclusion == "可以约定竞业限制。"
    assert ans.uncertainty == "需以最新版本为准。"
    # 引用注入：prompt 含对齐证据，且 citations 回填
    assert len(ans.citations) == 1
    assert ans.citations[0].ref == "《劳动合同法》第24"
    assert "竞业限制多久？" in llm.messages[1]["content"]
    assert "[1]" in llm.messages[1]["content"]


def test_generate_top_k_limits_citations():
    llm = _FakeLLM(raw="## 结论\nok\n## 依据\nok\n## 证据来源\n[1] x\n## 不确定性说明\nok")
    gen = AnswerGenerator(llm=llm)
    cands = [
        _r("c1", "第20条 甲。", 0.9, title="劳动合同法"),
        _r("c2", "第24条 乙。", 0.8, title="劳动合同法"),
    ]
    ans = gen.generate("q", cands, top_k=1)
    assert len(ans.citations) == 1


def test_generate_swallows_llm_error():
    llm = _FakeLLM(error=True)
    gen = AnswerGenerator(llm=llm)
    ans = gen.generate("q", [_r("c1", "第20条 x", 0.9)])
    assert ans.error == "llm down"
    assert ans.conclusion == ""
    assert len(ans.citations) == 1  # 证据已对齐，仅生成失败


def test_generate_reraises_when_not_swallowing():
    gen = AnswerGenerator(llm=_FakeLLM(error=True), swallow_errors=False)
    try:
        gen.generate("q", [_r("c1", "第20条 x", 0.9)])
    except RuntimeError as e:
        assert str(e) == "llm down"
    else:
        raise AssertionError("应当抛出异常")


def test_answer_sections_mapping():
    ans = Answer(query="q", conclusion="c", basis="b", evidence_sources="s", uncertainty="u")
    assert ans.sections() == {
        "结论": "c",
        "依据": "b",
        "证据来源": "s",
        "不确定性说明": "u",
    }


def test_from_settings_builds_generator():
    class _Settings:
        def section(self, name):
            return {"llm": {"provider": "mock"}}.get(name, {})

    gen = AnswerGenerator.from_settings(_Settings())
    ans = gen.generate("q", [_r("c1", "第20条 x", 0.9)])
    assert ans.raw.startswith("[mock:")
