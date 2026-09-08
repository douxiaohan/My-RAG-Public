"""acceptance.py 脚本入口测试（J3）：离线全链路验收 main() 退出码 0。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "acceptance.py"


def _load_acceptance():
    spec = importlib.util.spec_from_file_location("legal_rag_acceptance_script", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_acceptance_main_returns_zero():
    mod = _load_acceptance()
    assert mod.main() == 0


def test_check_swappable_registries():
    mod = _load_acceptance()
    # 直接调用不抛错即通过（注册表完整 + 未知 provider 快速失败）
    mod._check_swappable_registries()
