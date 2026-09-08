"""A2 冒烟测试：包可导入、核心模块可导入、版本号合法。"""

from __future__ import annotations

import legal_rag


def test_package_importable():
    assert legal_rag.__version__


def test_core_modules_importable():
    from legal_rag.core import settings as settings_mod
    from legal_rag.core import errors
    from legal_rag.core.errors import ConfigError, LegalRagError, UnknownProviderError

    assert settings_mod is not None
    assert errors is not None
    assert issubclass(ConfigError, LegalRagError)
    assert issubclass(UnknownProviderError, LegalRagError)


def test_version_is_semver():
    parts = legal_rag.__version__.split(".")
    assert len(parts) == 3
    assert all(p.isdigit() for p in parts)


def test_entrypoint_main_runs(capsys):
    from legal_rag.__main__ import main

    main()
    out = capsys.readouterr().out
    assert "legal-rag v" in out
