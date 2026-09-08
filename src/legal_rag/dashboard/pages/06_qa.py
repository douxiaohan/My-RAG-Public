"""06 问答页（人机交互入口：打字提问 → 四段式答案 + 引用溯源）。

走 :class:`SecureQueryService` 完整链（检索 + 三层权限 + 版本过滤 + 脱敏 + 审计），
身份在页面内模拟（部门 + 涉密阈值，默认不限 = 对公开语料全可见）。

页面约定：顶层不 import streamlit（用 :func:`load_streamlit` 延迟加载）；
提供 ``render(st, service=None)`` 与 ``main()``。``service`` 为 None 时只渲染输入区，
不触发查询（冒烟测试以 None 渲染验证布局）。
"""

from __future__ import annotations

from typing import Any

from legal_rag.core.settings import load_settings
from legal_rag.dashboard._streamlit import load_streamlit
from legal_rag.security.user import User

TITLE = "智能问答"


def _build_user(st: Any) -> User:
    """从页面控件构造当前用户（用于权限过滤 / 审计）。"""
    dept = (st.text_input("部门（留空 = 仅公开内容）", value="") or "").strip()
    clearance = int(st.number_input("涉密阈值 clearance_level", min_value=0, max_value=3, value=3))
    user_id = (st.text_input("user_id", value="dashboard-user") or "").strip() or "dashboard-user"
    return User(
        user_id=user_id,
        departments=[dept] if dept else [],
        clearance_level=clearance,
    )


def _render_sections(st: Any, resp: dict[str, Any]) -> None:
    """渲染四段式答案 + 引用列表 + trace_id。"""
    st.subheader("答案")
    if resp.get("error"):
        st.error(f"生成阶段出错：{resp['error']}")
    st.markdown(f"**结论**\n\n{resp.get('conclusion') or ''}")
    st.markdown(f"**法律依据**\n\n{resp.get('basis') or ''}")
    st.markdown(f"**证据来源**\n\n{resp.get('evidence_sources') or ''}")
    st.markdown(f"**不确定性说明**\n\n{resp.get('uncertainty') or ''}")

    citations = resp.get("citations") or []
    st.subheader(f"引用依据（{len(citations)} 条）")
    for i, c in enumerate(citations, 1):
        with st.expander(f"[{i}] {c.get('ref') or c.get('chunk_ids') or c.get('content', '')[:20]}…"):
            st.write(c.get("content", ""))
            st.caption(f"score={c.get('score', 0):.4f}  chunk_ids={c.get('chunk_ids', [])}")

    trace_id = resp.get("trace_id")
    if trace_id:
        st.caption(f"trace_id: {trace_id}（可到「Query 追踪」页查看本条链路）")


def render(st: Any, service: Any = None) -> None:
    """渲染问答页。``service`` 为 None 时仅渲染输入区（不查询、不加载模型）。"""
    st.header(f"💬 {TITLE}")

    with st.expander("当前用户身份（权限 / 审计演示，默认全公开可见）", expanded=False):
        user = _build_user(st)

    question = st.text_area(
        "输入你的法律问题",
        placeholder="例如：耕地保护由哪个部门负责？",
        height=90,
    )
    submitted = st.button("提问", type="primary")

    # 短路守卫：无服务（冒烟测试）或未点「提问」时不触发查询
    if not (submitted and service is not None):
        return
    q = (question or "").strip()
    if not q:
        st.info("请先输入问题。")
        return

    try:
        with st.spinner("正在检索证据并生成答案（首次约 30s，模型已缓存后更快）…"):
            resp = service.query(user, q)
    except Exception as exc:  # 网络 / 凭据 / 模型等运行错误 → 界面兜底
        st.error(f"问答失败：{type(exc).__name__}: {exc}")
        return
    _render_sections(st, resp)


def main() -> None:
    """页面入口：缓存装配好的服务（模型只加载一次），再渲染。"""
    from legal_rag.app import build_secure_query_service

    st = load_streamlit()
    if "qa_service" not in st.session_state:
        with st.spinner("加载模型与组件（首次约 10~60s）…"):
            st.session_state["qa_service"] = build_secure_query_service(load_settings())
    render(st, st.session_state["qa_service"])


if __name__ == "__main__":
    main()
