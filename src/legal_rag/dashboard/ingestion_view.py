"""Dashboard Ingestion 追踪（纯函数，不依赖 streamlit）。

从 trace span 提取摄取运行与分文件阶段明细（见 DEV_SPEC 2.3 Ingestion 追踪页：
文档摄取进度 / 各阶段耗时 / 失败重试）。只做内存内结构化，不读写后端。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

INGESTION_RUN_NAME = "ingestion"
INGESTION_TYPE = "ingestion"
INGEST_FILE_NAME = "ingest"


@dataclass
class IngestionRunSummary:
    """一次摄取运行的摘要（根 ``ingestion`` span 聚合）。"""

    trace_id: str
    files: int          # 计划摄取文件数（metadata.files）
    elapsed_ms: float
    status: str
    start_ts: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StageView:
    """单个摄取阶段（load/split/enrich/encode/upsert）。"""

    name: str
    elapsed_ms: float
    status: str
    outputs: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FileIngestion:
    """单个文件的摄取明细。"""

    file: str
    status: str
    elapsed_ms: float
    stages: list[StageView]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def list_ingestion_runs(spans: list[dict[str, Any]]) -> list[IngestionRunSummary]:
    """按根 ``ingestion`` span 汇总摄取运行（按 start_ts 倒序）。"""
    out: list[IngestionRunSummary] = []
    for s in spans:
        if (
            s.get("name") == INGESTION_RUN_NAME
            and s.get("type") == INGESTION_TYPE
            and not s.get("parent_id")
        ):
            meta = s.get("metadata") or {}
            out.append(
                IngestionRunSummary(
                    trace_id=s.get("trace_id", ""),
                    files=int(meta.get("files", 0)),
                    elapsed_ms=float(s.get("elapsed_ms") or 0.0),
                    status=s.get("status", "ok"),
                    start_ts=s.get("start_ts", ""),
                )
            )
    out.sort(key=lambda r: r.start_ts, reverse=True)
    return out


def ingestion_files(spans: list[dict[str, Any]], trace_id: str) -> list[FileIngestion]:
    """某次摄取运行的分文件阶段明细（按执行顺序）。"""
    scoped = sorted(
        [s for s in spans if s.get("trace_id") == trace_id],
        key=lambda s: s.get("start_ts", ""),
    )
    files: list[FileIngestion] = []
    for s in scoped:
        if s.get("name") != INGEST_FILE_NAME:
            continue
        stages = [
            StageView(
                name=child.get("name", ""),
                elapsed_ms=float(child.get("elapsed_ms") or 0.0),
                status=child.get("status", "ok"),
                outputs=child.get("outputs") or {},
            )
            for child in scoped
            if child.get("parent_id") == s.get("span_id")
        ]
        files.append(
            FileIngestion(
                file=str((s.get("metadata") or {}).get("file", "")),
                status=s.get("status", "ok"),
                elapsed_ms=float(s.get("elapsed_ms") or 0.0),
                stages=stages,
            )
        )
    return files
