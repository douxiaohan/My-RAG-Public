"""文档完整性：README / 部署文档存在、无断链、覆盖关键命令与安全约束（J2）。"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
README = ROOT / "README.md"
DEPLOY = ROOT / "docs" / "deployment.md"

_LINK = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def _links(text: str) -> list[str]:
    return _LINK.findall(text)


def test_readme_exists_and_describes_quickstart():
    assert README.exists()
    text = README.read_text(encoding="utf-8")
    assert "快速开始" in text
    assert "python -m legal_rag" in text
    assert "pytest" in text


def test_deploy_doc_exists_and_covers_reproducibility():
    assert DEPLOY.exists()
    text = DEPLOY.read_text(encoding="utf-8")
    assert "开箱即用" in text
    assert "可复现" in text
    # 安全约束：敏感凭据只存 .env，settings.yaml 用 api_key_env 引用
    assert ".env" in text and "api_key_env" in text


def test_readme_links_resolve():
    _assert_no_broken_links(README)


def test_deploy_doc_links_resolve():
    _assert_no_broken_links(DEPLOY)


def _assert_no_broken_links(md: Path) -> None:
    """每个相对链接指向的文件都必须存在（防文档断链）。"""
    for target in _links(md.read_text(encoding="utf-8")):
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        path = target.split("#", 1)[0].strip()
        if not path:
            continue
        resolved = (md.parent / path).resolve()
        assert resolved.exists(), f"断链：{md.name} -> {target}"
