"""IngestionPipeline：完整摄取链路编排（Load → Clean → Split → Enrich → Encode → Upsert）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from legal_rag.core.types import Chunk, ChunkRecord, Document
from legal_rag.ingestion.bm25_indexer import BM25Indexer
from legal_rag.ingestion.chunker import DocumentChunker
from legal_rag.ingestion.cleaner import DocumentCleaner
from legal_rag.ingestion.dedup import FileDeduper
from legal_rag.ingestion.encoder import DenseEncoder, SparseEncoder
from legal_rag.ingestion.loader import get_loader
from legal_rag.ingestion.metadata import MetadataEnricher
from legal_rag.ingestion.upsert import VectorUpserter
from legal_rag.observability.trace import TraceContext


@dataclass
class IngestionReport:
    """一次摄取运行的汇总结果。"""

    ingested: list[str] = field(default_factory=list)  # 成功摄取的 doc_id
    skipped: list[str] = field(default_factory=list)  # 去重跳过的文件路径
    errors: list[tuple[str, str]] = field(default_factory=list)  # (路径, 错误)
    chunks: int = 0


class IngestionPipeline:
    """按 ``Load → Clean → Split → Enrich → Encode(dense+sparse) → Upsert`` 编排。

    - 各阶段组件均可注入（默认构建轻量实现），便于单测与替换后端。
    - ``run`` 逐个文件处理：内容寻址去重 → 摄取 → 累积 chunk → 最后重建 BM25 索引。
    """

    def __init__(
        self,
        loader: Callable[[str], Document] | None = None,
        cleaner: DocumentCleaner | None = None,
        chunker: DocumentChunker | None = None,
        enricher: MetadataEnricher | None = None,
        dense: DenseEncoder | None = None,
        sparse: SparseEncoder | None = None,
        bm25: BM25Indexer | None = None,
        upserter: VectorUpserter | None = None,
        deduper: FileDeduper | None = None,
        **kwargs: Any,
    ) -> None:
        self.loader = loader
        self.cleaner = cleaner or DocumentCleaner()
        self.chunker = chunker or DocumentChunker()
        self.enricher = enricher or MetadataEnricher()
        self.dense = dense or DenseEncoder()
        self.sparse = sparse or SparseEncoder()
        self.bm25 = bm25 or BM25Indexer()
        self.upserter = upserter or VectorUpserter()
        self.deduper = deduper or FileDeduper()
        self.options = kwargs

    # ---- 单文件摄取 ----

    def load_document(self, path: str | Path) -> Document:
        if self.loader is not None:
            return self.loader(str(path))
        ext = Path(path).suffix.lower().lstrip(".")
        return get_loader(ext).load(path)

    def ingest_file(self, path: str | Path) -> tuple[str, list[Chunk]]:
        """摄取单个文件（不做去重判断），返回 ``(doc_id, chunks)``。

        G5 打点：root ``ingest`` span 下挂 5 个阶段 span——load / split / enrich /
        encode / upsert。
        """
        with TraceContext("ingest", "ingestion", file=str(path)):
            with TraceContext("load", "ingestion") as load_span:
                document = self.load_document(path)
                load_span.set_output("doc_id", document.doc_id)
            with TraceContext("split", "ingestion") as split_span:
                document = self.cleaner.clean(document)
                chunks = self.chunker.chunk(document)
                split_span.set_output("chunks", len(chunks))
            with TraceContext("enrich", "ingestion") as enrich_span:
                chunks = self.enricher.enrich_all(chunks)
                enrich_span.set_output("chunks", len(chunks))
            with TraceContext("encode", "ingestion") as encode_span:
                records = self._encode(chunks)
                encode_span.set_output("records", len(records))
            with TraceContext("upsert", "ingestion"):
                self.upserter.upsert_document(document.doc_id, records)
        return document.doc_id, chunks

    def run(self, paths: list[str | Path]) -> IngestionReport:
        with TraceContext("ingestion", "ingestion", files=len(paths)):
            report = IngestionReport()
            all_chunks: list[Chunk] = []
            for p in paths:
                p = str(p)
                try:
                    digest = self.deduper.hash_file(p)
                    if self.deduper.is_duplicate(digest):
                        report.skipped.append(p)
                        continue
                    doc_id, chunks = self.ingest_file(p)
                    self.deduper.mark_seen(digest, p)
                    report.ingested.append(doc_id)
                    all_chunks.extend(chunks)
                except Exception as e:  # noqa: BLE001 - 摄取失败不中断整批
                    report.errors.append((p, str(e)))
            if all_chunks:
                self.bm25.index(all_chunks)
            self.deduper.save()
            report.chunks = len(all_chunks)
            return report

    # ---- 内部实现 ----

    def _encode(self, chunks: list[Chunk]) -> list[ChunkRecord]:
        dense_records = self.dense.encode(chunks)
        sparse_records = self.sparse.encode(chunks)
        return [
            ChunkRecord(
                chunk=d.chunk,
                dense_vector=d.dense_vector,
                sparse_vector=s.sparse_vector,
            )
            for d, s in zip(dense_records, sparse_records)
        ]
