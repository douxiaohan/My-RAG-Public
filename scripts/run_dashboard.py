"""run_dashboard.py：一键启动 Streamlit Dashboard。

用法示例::

    python scripts/run_dashboard.py
    python scripts/run_dashboard.py --port 8600 --host 0.0.0.0
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

# 让脚本可独立运行：把 src 加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_rag.core.settings import load_settings  # noqa: E402
from legal_rag.dashboard._streamlit import load_streamlit  # noqa: E402

APP_PATH = Path(__file__).resolve().parents[1] / "src" / "legal_rag" / "dashboard" / "app.py"


def build_command(port: int = 8501, host: str | None = None) -> list[str]:
    """构造 streamlit 启动命令（纯函数，便于测试）。"""
    cmd = [
        sys.executable, "-m", "streamlit", "run", str(APP_PATH),
        "--server.port", str(port),
        "--server.headless", "true",
    ]
    if host:
        cmd += ["--server.address", host]
    return cmd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="启动法务 RAG Dashboard")
    parser.add_argument("--config", default=None, help="配置文件路径（默认自动定位）")
    parser.add_argument("--port", type=int, default=None, help="监听端口（覆盖配置）")
    parser.add_argument("--host", default=None, help="监听地址（默认 127.0.0.1；内网可设 0.0.0.0）")
    args = parser.parse_args(argv)

    load_streamlit()  # 缺失 streamlit 时快速失败
    settings = load_settings(args.config)
    port = args.port or int(settings.get("observability.dashboard_port", 8501))
    return subprocess.call(build_command(port=port, host=args.host))


if __name__ == "__main__":
    raise SystemExit(main())
