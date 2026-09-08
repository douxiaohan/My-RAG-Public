"""最小可运行入口：``python -m legal_rag`` 验证配置加载。"""

from __future__ import annotations

from legal_rag import __version__
from legal_rag.core.settings import load_settings


def main() -> None:
    settings = load_settings()
    print(f"legal-rag v{__version__}")
    print(f"  app.name          = {settings.get('app.name')}")
    print(f"  app.env           = {settings.get('app.env')}")
    print(f"  llm.provider      = {settings.get('llm.provider')}")
    print(f"  embedding.provider= {settings.get('embedding.provider')}")
    print(f"  reranker.provider = {settings.get('reranker.provider')}")
    print(f"  vectorstore.provider = {settings.get('vectorstore.provider')}")
    print(f"  splitter.provider = {settings.get('splitter.provider')}")
    print(f"  evaluator.provider = {settings.get('evaluator.provider')}")


if __name__ == "__main__":
    main()
