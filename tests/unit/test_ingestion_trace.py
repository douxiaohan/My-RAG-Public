"""G5 Ingestion 链路打点（五阶段 trace 注入）测试。"""

from __future__ import annotations

from pathlib import Path

from legal_rag.core.types import Document
from legal_rag.ingestion.bm25_indexer import BM25Indexer
from legal_rag.ingestion.encoder import DenseEncoder, SparseEncoder
from legal_rag.ingestion.pipeline import IngestionPipeline
from legal_rag.ingestion.upsert import VectorUpserter
from legal_rag.libs.vectorstore.memory import InMemoryVectorStore
from legal_rag.observability.trace import set_default_sink


class _FakeEmbedding:
    dimension = 4

    def embed_texts(self, texts):
        return [[1.0] * self.dimension for _ in texts]


def _loader(path: str) -> Document:
    return Document(
        doc_id="doc1", file_type="md", title="t", content=Path(path).read_text(encoding="utf-8")
    )


def _make_pipeline() -> IngestionPipeline:
    return IngestionPipeline(
        loader=_loader,
        dense=DenseEncoder(embedding=_FakeEmbedding()),
        sparse=SparseEncoder(tokenizer=lambda s: s.split()),
        bm25=BM25Indexer(tokenizer=lambda s: s.split()),
        upserter=VectorUpserter(store=InMemoryVectorStore()),
    )


def _collect(fn):
    collector: list[dict] = []
    set_default_sink(collector.append)
    try:
        fn()
    finally:
        set_default_sink(None)
    return collector


def test_run_emits_ingestion_stage_spans(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("第一条 内容甲\n第二条 内容乙", encoding="utf-8")
    pipe = _make_pipeline()

    def run():
        pipe.run([str(p)])

    collector = _collect(run)
    names = {s["name"] for s in collector}
    assert names == {"ingestion", "ingest", "load", "split", "enrich", "encode", "upsert"}

    by_name = {s["name"]: s for s in collector}
    assert by_name["ingestion"]["parent_id"] == ""
    assert by_name["ingest"]["parent_id"] == by_name["ingestion"]["span_id"]
    for stage in ("load", "split", "enrich", "encode", "upsert"):
        assert by_name[stage]["parent_id"] == by_name["ingest"]["span_id"]


def test_spans_share_trace_id(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("第一条 内容甲", encoding="utf-8")
    pipe = _make_pipeline()

    def run():
        pipe.run([str(p)])

    collector = _collect(run)
    trace_ids = {s["trace_id"] for s in collector}
    assert len(trace_ids) == 1


def test_stage_outputs_populated(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("第一条 内容甲\n第二条 内容乙", encoding="utf-8")
    pipe = _make_pipeline()

    def run():
        pipe.run([str(p)])

    collector = _collect(run)
    by_name = {s["name"]: s for s in collector}
    assert by_name["load"]["outputs"]["doc_id"] == "doc1"
    assert by_name["split"]["outputs"]["chunks"] > 0
    assert by_name["enrich"]["outputs"]["chunks"] > 0
    assert by_name["encode"]["outputs"]["records"] > 0


def test_ingest_file_standalone_emits_five_stages(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("第一条 内容甲", encoding="utf-8")
    pipe = _make_pipeline()

    def run():
        pipe.ingest_file(str(p))

    collector = _collect(run)
    names = {s["name"] for s in collector}
    assert names == {"ingest", "load", "split", "enrich", "encode", "upsert"}
