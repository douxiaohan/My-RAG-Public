"""E1 四段式 Prompt 模板测试。"""

from __future__ import annotations

from legal_rag.core.types import RetrievalResult
from legal_rag.generation.prompts import (
    DEFAULT_USER_TEMPLATE,
    FOUR_SECTIONS,
    SYSTEM_PROMPT,
    PromptTemplate,
    build_prompt,
    format_evidence,
)


def test_four_sections_fixed_order():
    assert FOUR_SECTIONS == ("结论", "依据", "证据来源", "不确定性说明")


def test_system_prompt_names_all_sections():
    for sec in FOUR_SECTIONS:
        assert f"## {sec}" in SYSTEM_PROMPT


def test_format_evidence_strings():
    assert format_evidence(["第一条内容", "第二条内容"]) == (
        "[1] 第一条内容\n[2] 第二条内容"
    )


def test_format_evidence_empty():
    assert format_evidence([]) == ""


def test_format_evidence_retrieval_results():
    ev = [
        RetrievalResult(
            chunk_id="d1-0001",
            doc_id="d1",
            content="试用期工资不得低于约定工资的80%。",
            score=0.9,
            metadata={"title": "劳动合同法", "clause_no": "20"},
        ),
        RetrievalResult(
            chunk_id="d2-0002",
            doc_id="d2",
            content="竞业限制期限不得超过二年。",
            score=0.8,
            metadata={"title": "劳动合同法", "clause_no": "24"},
        ),
    ]
    out = format_evidence(ev)
    assert "[1] 《劳动合同法》第20 试用期工资不得低于约定工资的80%。" in out
    assert "[2] 《劳动合同法》第24 竞业限制期限不得超过二年。" in out


def test_format_evidence_dict_and_mixed():
    out = format_evidence(
        [
            {"content": "保密条款", "title": "保密制度", "clause_no": "3"},
            "纯文本依据",
        ]
    )
    assert "[1] 《保密制度》第3 保密条款" in out
    assert "[2] 纯文本依据" in out


def test_build_prompt_returns_system_and_user_messages():
    messages = build_prompt("竞业限制多久？", ["竞业限制期限不得超过二年。"])
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert "竞业限制多久？" in messages[1]["content"]
    assert "[1]" in messages[1]["content"]
    assert "竞业限制期限不得超过二年" in messages[1]["content"]


def test_custom_template_override():
    msgs = build_prompt(
        "Q",
        ["A"],
        system_prompt="SYS",
        user_template="问:{query} 据:{evidence}",
    )
    assert msgs == [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "问:Q 据:[1] A"},
    ]


def test_prompttemplate_from_settings_overrides():
    class _Settings:
        def section(self, name):
            return (
                {
                    "system_prompt": "定制系统词",
                    "user_template": "定制模板 {query} / {evidence}",
                }
                if name == "generation"
                else {}
            )

    tpl = PromptTemplate.from_settings(_Settings())
    assert tpl.system_prompt == "定制系统词"
    msgs = tpl.render("问题", ["证据"])
    assert msgs[1]["content"] == "定制模板 问题 / [1] 证据"


def test_prompttemplate_from_settings_defaults_when_absent():
    tpl = PromptTemplate.from_settings(None)
    assert tpl.system_prompt == SYSTEM_PROMPT
    assert tpl.user_template == DEFAULT_USER_TEMPLATE
