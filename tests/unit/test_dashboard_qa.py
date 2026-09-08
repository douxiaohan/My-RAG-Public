"""Dashboard「智能问答」页测试（fake streamlit，不加载模型）。

覆盖：无服务（冒烟）只渲染不查询、未点「提问」不查询、空问题提示、
正常提交 → 调用 ``service.query`` 并按 User 构造、四段式结果渲染。
"""

from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import MagicMock

from legal_rag.dashboard import nav

# 数字开头模块名不能标准 import → 经导航注册表加载
QA_MOD = nav.load_page_module("qa")


def _fake_st(submitted: bool, question: str) -> MagicMock:
    st = MagicMock()
    st.text_input.return_value = ""
    st.number_input.return_value = 3
    st.text_area.return_value = question
    st.button.return_value = submitted
    # 真实 nullcontext：MagicMock 的 __exit__ 默认返回真值会吞掉 with 内异常
    st.spinner.return_value = nullcontext()
    return st


def _fake_service() -> MagicMock:
    svc = MagicMock()
    svc.query.return_value = {
        "query": "q",
        "conclusion": "结论正文",
        "basis": "依据正文",
        "evidence_sources": "证据正文",
        "uncertainty": "说明正文",
        "citations": [{"ref": "[1] 第二条", "content": "条文正文", "chunk_ids": ["c1"], "score": 0.9}],
        "route": {"question_type": "其他"},
        "trace_id": "trace-abc",
        "error": None,
    }
    return svc


def test_render_without_service_does_not_query():
    """冒烟模式：service=None 只渲染输入区，绝不触发查询。"""
    st = _fake_st(submitted=True, question="耕地保护")
    QA_MOD.render(st, None)
    assert st.text_area.called
    assert st.button.called


def test_render_no_submit_does_not_query():
    svc = _fake_service()
    st = _fake_st(submitted=False, question="耕地保护")
    QA_MOD.render(st, svc)
    svc.query.assert_not_called()


def test_render_empty_question_shows_info_not_query():
    svc = _fake_service()
    st = _fake_st(submitted=True, question="   ")
    QA_MOD.render(st, svc)
    svc.query.assert_not_called()
    assert st.info.called


def test_render_submit_queries_with_user_and_renders_answer():
    svc = _fake_service()
    st = _fake_st(submitted=True, question=" 耕地保护由哪个部门负责 ")
    QA_MOD.render(st, svc)
    svc.query.assert_called_once()
    user, q = svc.query.call_args[0]
    assert user.user_id == "dashboard-user"
    assert user.departments == []  # 部门留空 → 仅公开
    assert user.clearance_level == 3
    assert q == "耕地保护由哪个部门负责"

    # 四段式结果被渲染
    rendered = [str(c.args[0]) for c in st.markdown.call_args_list]
    assert any("结论" in r for r in rendered)
    assert any("法律依据" in r for r in rendered)
    # trace_id 展示
    captions = [str(c.args[0]) for c in st.caption.call_args_list]
    assert any("trace-abc" in r for r in captions)


def test_render_submit_query_error_shows_error():
    svc = _fake_service()
    svc.query.side_effect = RuntimeError("boom")
    st = _fake_st(submitted=True, question="耕地保护")
    QA_MOD.render(st, svc)
    assert st.error.called
    assert any("boom" in str(c.args[0]) for c in st.error.call_args_list)
