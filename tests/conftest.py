"""pytest 全局夹具。

按 DEV_SPEC_test.md §8 提供可复用的 mock 工厂组件与轻量后端夹具，供单元/集成
测试共享（provider pattern：一律经 Factory 从 provider 名创建，避免各测试文件重复
手写 fake）。
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest

# 确保 src/ 在 sys.path（与 pyproject 的 pythonpath 配置双保险）
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from legal_rag.core.settings import Settings  # noqa: E402
from legal_rag.libs.embedding import EmbeddingFactory  # noqa: E402
from legal_rag.libs.llm import LLMFactory  # noqa: E402
from legal_rag.libs.reranker import RerankerFactory  # noqa: E402
from legal_rag.libs.vectorstore import VectorStoreFactory  # noqa: E402
from legal_rag.observability.store import TraceStore  # noqa: E402


@pytest.fixture
def sample_settings_data() -> dict:
    """最小的合法配置数据（六类组件齐备）。"""
    return {
        "app": {"name": "legal-rag", "env": "dev"},
        "llm": {"provider": "mock", "model": "mock-model"},
        "embedding": {"provider": "mock", "dimension": 8},
        "reranker": {"provider": "none"},
        "vectorstore": {"provider": "chromadb"},
        "splitter": {"provider": "structure"},
        "evaluator": {"provider": "custom"},
    }


@pytest.fixture
def settings(sample_settings_data) -> Settings:
    return Settings(sample_settings_data)


# ---- 可插拔 mock 组件（provider pattern，DEV_SPEC_test.md §8） ----


@pytest.fixture
def mock_llm():
    """确定性的 mock LLM（回显最后一条 user 消息），不联网。"""
    return LLMFactory.create({"provider": "mock"})


@pytest.fixture
def mock_embedding():
    """确定性的 mock embedding（MD5 → 向量），不下载模型。"""
    return EmbeddingFactory.create({"provider": "mock", "dimension": 8})


@pytest.fixture
def mock_reranker():
    """不重排的 NoneReranker（保持原序截断）。"""
    return RerankerFactory.create({"provider": "none"})


@pytest.fixture
def mock_vectorstore():
    """内存向量库（单测/集成默认，无需外部服务）。"""
    return VectorStoreFactory.create({"provider": "memory", "collection": "test"})


# ---- 轻量后端夹具（DEV_SPEC_test.md §8） ----


@pytest.fixture
def trace_db(tmp_path) -> TraceStore:
    """临时 SQLite trace store（写入审计/查询 span），yield 后关闭。"""
    store = TraceStore(tmp_path / "trace.db")
    yield store
    store.close()


@pytest.fixture
def chromadb_local():
    """真实 ChromaDB 本地实例（临时目录），yield 后尽力清理。

    使用 ``tempfile.mkdtemp`` 而非 pytest ``tmp_path``：Chroma 在 Windows 上会持有
    SQLite 文件句柄，导致 ``tmp_path`` teardown 的 ``rmtree`` 报错；改用独立临时目录
    并在 teardown 中 ``ignore_errors`` 尽力清理，泄漏目录交由系统临时目录回收。
    """
    from legal_rag.libs.vectorstore.chroma import ChromaStore

    persist_dir = tempfile.mkdtemp(prefix="legal-rag-chroma-")
    store = ChromaStore(collection="test_collection", persist_dir=persist_dir)
    try:
        yield store
    finally:
        # 关闭 Chroma 底层系统（释放 SQLite 句柄）后删除临时目录，避免 Windows 泄漏
        try:
            store._client._system.stop()  # noqa: SLF001
        except Exception:  # noqa: BLE001 - 尽力清理
            pass
        del store
        shutil.rmtree(persist_dir, ignore_errors=True)


@pytest.fixture
def test_settings() -> Settings:
    """加载全 mock 测试配置（默认 ``tests/settings/test_settings.yaml``）。

    CI 可通过 ``TEST_SETTINGS_PATH`` 环境变量覆盖路径（见 DEV_SPEC_test.md §8）。
    """
    env_path = os.environ.get("TEST_SETTINGS_PATH")
    if env_path:
        return Settings.from_yaml(env_path)
    yaml_path = Path(__file__).resolve().parent / "settings" / "test_settings.yaml"
    return Settings.from_yaml(yaml_path)
