"""四段式回答 Prompt 模板。

生成阶段的核心输出约束：LLM 必须按四段式作答——

    结论 / 依据 / 证据来源 / 不确定性说明

设计原则：
- **防幻觉**：系统提示词强制「仅依据提供的参考依据回答，不臆造、不超出依据范围推断」。
- **可追溯**：证据来源段用 ``[编号]`` 指向参考依据，配合 EvidenceAligner（E2）映射到条款/章节。
- **可配置**：模板默认值内置于代码，但可通过 ``generation.system_prompt`` /
  ``generation.user_template`` 覆盖（见 :class:`PromptTemplate.from_settings`）。
"""

from __future__ import annotations

import re
from typing import Any

# 四段式结构标题（顺序固定：生成解析与评测依赖该顺序）
FOUR_SECTIONS = ("结论", "依据", "证据来源", "不确定性说明")

SYSTEM_PROMPT = (
    "你是企业法务知识库的问答助手。请严格依据提供的「参考依据」回答，"
    "不得臆造、不得超出依据范围做法律推断。\n"
    "回答必须严格按以下四段式结构输出，每段都不可省略：\n"
    "## 结论\n"
    "（一句话直接、明确地回答，不做展开推断）\n"
    "## 依据\n"
    "（逐条列出支撑结论的具体条款/条文原文）\n"
    "## 证据来源\n"
    "（用 [编号] 列出实际引用的依据出处，未引用的依据不得列出）\n"
    "## 不确定性说明\n"
    "（说明本回答的局限：如依据缺失、版本不确定、需法务人工复核等）"
)

DEFAULT_USER_TEMPLATE = (
    "问题：{query}\n\n"
    "参考依据：\n{evidence}\n\n"
    "请严格按「结论 / 依据 / 证据来源 / 不确定性说明」四段式作答；"
    "若参考依据为空或不足以回答问题，请如实说明并建议人工复核。"
)


def _meta_of(item: Any) -> dict[str, Any]:
    """从证据项提取元数据字典（dict 直接返回，对象取 ``metadata`` 属性）。"""
    if isinstance(item, dict):
        return item
    meta = getattr(item, "metadata", None)
    return meta if isinstance(meta, dict) else {}


def _content_of(item: Any) -> str:
    """从证据项提取正文文本（str / dict / 对象统一处理）。"""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return str(item.get("content", item.get("text", "")))
    return str(getattr(item, "content", ""))


def _evidence_ref(item: Any) -> str:
    """构造可追溯出处，如 ``《劳动合同法》第12条 版本2024``。

    若对象自带 ``ref`` 属性（如 :class:`~legal_rag.generation.aligner.Evidence`），
    优先使用它，保证对齐后的引用与原出处一致。
    """
    ref = getattr(item, "ref", None)
    if ref:
        return str(ref)
    meta = _meta_of(item)
    if not meta:
        return ""
    parts: list[str] = []
    title = meta.get("title")
    if title:
        parts.append(f"《{title}》")
    clause = meta.get("clause_no") or meta.get("chapter") or meta.get("section")
    if clause:
        parts.append(f"第{clause}")
    version = meta.get("version")
    if version:
        parts.append(f"版本{version}")
    if not parts:
        parts.append(str(meta.get("doc_id") or getattr(item, "chunk_id", "")))
    return "".join(parts)


def format_evidence(evidence: list[Any]) -> str:
    """把证据项列表渲染为编号引用文本。

    每个证据项可以是：
    - ``str``：直接作为正文；
    - ``dict``：取 ``content``（或 ``text``）为正文，``title/clause_no/...`` 为出处；
    - 含 ``content`` / ``metadata`` 属性的对象（如 ``RetrievalResult``）。

    返回形如 ``[1] 《XX》第X条 正文...`` 的多行文本；空列表返回空串。
    """
    lines: list[str] = []
    for i, item in enumerate(evidence, 1):
        ref = _evidence_ref(item)
        content = _content_of(item).strip().replace("\n", " ")
        prefix = f"[{i}]"
        if ref:
            prefix += f" {ref}"
        line = f"{prefix} {content}".strip()
        if content or ref:
            lines.append(line)
    return "\n".join(lines)


class PromptTemplate:
    """四段式 Prompt 模板（系统提示词 + 用户模板）。

    参数：
    - ``system_prompt``：系统提示词，缺省用 :data:`SYSTEM_PROMPT`。
    - ``user_template``：用户模板，含 ``{query}`` / ``{evidence}`` 占位符，
      缺省用 :data:`DEFAULT_USER_TEMPLATE`。
    """

    def __init__(
        self,
        system_prompt: str | None = None,
        user_template: str | None = None,
    ) -> None:
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        self.user_template = user_template or DEFAULT_USER_TEMPLATE

    @classmethod
    def from_settings(cls, settings: Any = None) -> "PromptTemplate":
        """从配置构建模板。

        ``settings`` 可为 ``Settings``（含 ``.section``）、普通 dict 或 ``None``。
        读取 ``generation.system_prompt`` / ``generation.user_template``，
        未配置则回退到内置默认值。
        """
        if settings is None:
            return cls()
        if hasattr(settings, "section"):
            gen = settings.section("generation") or {}
        elif isinstance(settings, dict):
            gen = settings.get("generation") or {}
        else:
            gen = {}
        if not isinstance(gen, dict):
            gen = {}
        return cls(
            system_prompt=gen.get("system_prompt") or SYSTEM_PROMPT,
            user_template=gen.get("user_template") or DEFAULT_USER_TEMPLATE,
        )

    def render(self, query: str, evidence: list[Any]) -> list[dict[str, str]]:
        """渲染为 ``BaseLLM.complete`` 的消息列表。

        返回 ``[{"role": "system", ...}, {"role": "user", ...}]``。
        """
        user_content = self.user_template.format(
            query=query, evidence=format_evidence(evidence)
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_content},
        ]


def build_prompt(
    query: str,
    evidence: list[Any],
    *,
    system_prompt: str | None = None,
    user_template: str | None = None,
) -> list[dict[str, str]]:
    """便捷函数：用默认（或覆盖）模板渲染消息列表。"""
    return PromptTemplate(
        system_prompt=system_prompt, user_template=user_template
    ).render(query, evidence)


# 四段式标题行：允许 `## 结论` / `结论` / `结论：` 等形式，
# 且标题后不得紧跟 CJK 字符（避免把正文里的「结论是…」误判为标题）。
_SECTION_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(结论|依据|证据来源|不确定性说明)(?![一-鿿])\s*[:：]?\s*",
    re.MULTILINE,
)


def split_sections(text: str) -> dict[str, str]:
    """把 LLM 输出按四段式标题拆分为 ``{结论: .., 依据: .., 证据来源: .., 不确定性说明: ..}``。

    - 标题可在行首带 ``##``/``#``、可带 ``:``/``：``，正文可在标题后同行或后续行。
    - 首个标题前的引言、末尾空白均被忽略；缺失的段返回空串。
    """
    result = {s: "" for s in FOUR_SECTIONS}
    if not text:
        return result
    matches = list(_SECTION_HEADER_RE.finditer(text))
    for i, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        result[name] = text[start:end].strip()
    return result
