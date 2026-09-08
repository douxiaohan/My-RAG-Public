"""ingest.py：摄取脚本入口（CLI + 文件发现 + skip）。

用法示例：:

    python scripts/ingest.py data/raw -r --skip
    python scripts/ingest.py a.pdf b.docx --config config/settings.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 让脚本可独立运行：把 src 加入 sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from legal_rag.core.settings import Settings, load_settings  # noqa: E402
from legal_rag.ingestion.pipeline import IngestionPipeline, IngestionReport  # noqa: E402
from legal_rag.observability.store import sqlite_span_sink  # noqa: E402
from legal_rag.observability.trace import set_default_sink  # noqa: E402

# 支持的文档扩展名（与 loader.py 的 LOADERS 保持一致）
SUPPORTED_EXTENSIONS = (".pdf", ".docx", ".xlsx", ".pptx", ".html")

DEFAULT_MANIFEST = "data/ingest_manifest.json"


def discover_files(paths: list[str], recursive: bool = True) -> list[Path]:
    """发现受支持的文件：给定文件或目录，返回扩展名受支持的路径列表。"""
    found: list[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_file():
            if p.suffix.lower() in SUPPORTED_EXTENSIONS:
                found.append(p)
        elif p.is_dir():
            it = p.rglob("*") if recursive else p.glob("*")
            found.extend(
                f for f in sorted(it) if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
            )
    return found


def build_pipeline(
    settings: Settings, manifest_path: str | None = None
) -> IngestionPipeline:
    """按配置组装摄取管道（embedding/vectorstore/splitter 等均从 settings 读取）。"""
    from legal_rag.ingestion.bm25_indexer import BM25Indexer
    from legal_rag.ingestion.chunker import DocumentChunker
    from legal_rag.ingestion.cleaner import DocumentCleaner
    from legal_rag.ingestion.dedup import FileDeduper
    from legal_rag.ingestion.encoder import DenseEncoder, SparseEncoder
    from legal_rag.ingestion.metadata import MetadataEnricher
    from legal_rag.ingestion.upsert import VectorUpserter
    from legal_rag.libs.embedding import EmbeddingFactory
    from legal_rag.libs.vectorstore import VectorStoreFactory

    embedding = EmbeddingFactory.create(settings.section("embedding"))
    store = VectorStoreFactory.create(settings.section("vectorstore"))
    splitter_cfg = settings.section("splitter")
    chunk_kwargs = {k: v for k, v in splitter_cfg.items() if k != "provider"}

    return IngestionPipeline(
        cleaner=DocumentCleaner(),
        chunker=DocumentChunker(**chunk_kwargs),
        enricher=MetadataEnricher(),
        dense=DenseEncoder(embedding=embedding),
        sparse=SparseEncoder(),
        bm25=BM25Indexer(),
        upserter=VectorUpserter(store=store),
        deduper=FileDeduper(manifest_path=manifest_path),
    )


def _print_report(report: IngestionReport) -> None:
    print(f"摄取完成：{len(report.ingested)} 个文档，{report.chunks} 个分块，"
          f"跳过 {len(report.skipped)} 个，错误 {len(report.errors)} 个")
    for path, err in report.errors:
        print(f"  [错误] {path}: {err}")
    for path in report.skipped:
        print(f"  [跳过] {path}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="法务文档摄取脚本")
    parser.add_argument("paths", nargs="*", help="文件或目录路径")
    parser.add_argument("--config", default=None, help="配置文件路径（默认自动定位）")
    parser.add_argument("-r", "--recursive", action="store_true", help="递归遍历目录")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, help="去重 manifest 路径")
    parser.add_argument("--skip", action="store_true", help="跳过已摄取文件（复用 manifest）")
    args = parser.parse_args(argv)

    if not args.paths:
        parser.error("请提供至少一个文件或目录路径")

    settings = load_settings(args.config)
    # 让本次摄取 span 落 SQLite（Dashboard「Ingestion 追踪」页读取同一库）
    set_default_sink(sqlite_span_sink(settings.get("observability.db_path", "runs/trace.db")))
    files = discover_files(args.paths, recursive=args.recursive)
    if not files:
        print("未发现受支持的文件（pdf/docx/xlsx/pptx/html）")
        return 1

    manifest = args.manifest if args.skip else None
    pipeline = build_pipeline(settings, manifest_path=manifest)
    report = pipeline.run([str(f) for f in files])
    _print_report(report)
    return 2 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
