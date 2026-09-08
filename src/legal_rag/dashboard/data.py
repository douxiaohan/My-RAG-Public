"""Dashboard 数据浏览（纯函数，不依赖 streamlit）。

从 VectorStore 的 chunk 记录聚合「文档视图」并按权限 / 版本筛选（见 DEV_SPEC 2.3
数据浏览页：文档/分块/元数据浏览，按权限与版本筛选）。

本模块只做内存内聚合与过滤，不读写任何后端；数据来源由页面经
``BaseVectorStore.list_chunks`` 注入。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from legal_rag.core.types import ChunkRecord
from legal_rag.security.permission import PermissionFilter
from legal_rag.security.user import User


@dataclass
class DocumentSummary:
    """文档级汇总（由同 doc_id 的 chunk 元数据聚合而来）。"""

    doc_id: str
    title: str
    chunk_count: int
    version: str
    department: str
    sensitive_level: int
    status: str          # 有效 / 废止

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _is_invalid(meta: dict[str, Any]) -> bool:
    return meta.get("valid") is False or meta.get("status") == "废止"


def list_documents(records: list[ChunkRecord]) -> list[DocumentSummary]:
    """按 doc_id 聚合 chunk，返回文档级汇总（按 doc_id 排序）。"""
    groups: dict[str, list[ChunkRecord]] = {}
    for r in records:
        groups.setdefault(r.chunk.doc_id, []).append(r)

    out: list[DocumentSummary] = []
    for doc_id in sorted(groups):
        chunks = groups[doc_id]
        meta = dict(chunks[0].chunk.metadata or {})
        out.append(
            DocumentSummary(
                doc_id=doc_id,
                title=meta.get("title", doc_id),
                chunk_count=len(chunks),
                version=str(meta.get("version", "")),
                department=str(meta.get("department", "")),
                sensitive_level=int(meta.get("sensitive_level", 0)),
                status="废止" if _is_invalid(meta) else "有效",
            )
        )
    return out


def filter_records(
    records: list[ChunkRecord],
    *,
    user: User | None = None,
    version: str | None = None,
    include_invalid: bool = True,
) -> list[ChunkRecord]:
    """按权限（user）与版本筛选 chunk 记录。

    - ``user``：非 None 时用 :class:`PermissionFilter.is_allowed` 按部门/敏感级过滤。
    - ``version``：非 None 时仅保留该版本号的 chunk。
    - ``include_invalid``：False 时剔除废止版本（``valid is False`` / ``status=废止``）。
    """
    out = list(records)
    if user is not None:
        pf = PermissionFilter()
        out = [r for r in out if pf.is_allowed(r.chunk.metadata, user)]
    if not include_invalid:
        out = [r for r in out if not _is_invalid(r.chunk.metadata or {})]
    if version:
        out = [r for r in out if (r.chunk.metadata or {}).get("version") == version]
    return out


def all_versions(records: list[ChunkRecord]) -> list[str]:
    """收集全部不同版本号（去重排序，供筛选下拉）。"""
    versions = {str((r.chunk.metadata or {}).get("version", "")) for r in records}
    return sorted(versions)
