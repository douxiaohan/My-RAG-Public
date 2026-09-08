"""核心数据契约（Document / Chunk / ChunkRecord / RetrievalResult）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Document:
    """原始文档（解析前的输入单元）。"""

    doc_id: str
    file_type: str            # pdf / docx / xlsx / pptx / html / md
    title: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    page_count: int | None = None


@dataclass
class Chunk:
    """分块后的知识单元。

    ``metadata`` 透传统一元数据（doc_id/file_type/title/chapter/section/clause_no/
    page_no/version/effective_date/source_type/department/owner/access_policy/
    sensitive_level/related_terms 等）。
    """

    chunk_id: str             # 稳定可复现（doc_id + 序号 + 结构路径 hash）
    doc_id: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ChunkRecord:
    """写入向量库/索引的完整记录：chunk + 稠密向量 + 稀疏向量。"""

    chunk: Chunk
    dense_vector: list[float] | None = None
    sparse_vector: dict[int, float] | None = None


@dataclass
class RetrievalResult:
    """检索返回的候选结果。"""

    chunk_id: str
    doc_id: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = "dense"     # dense / sparse / hybrid
