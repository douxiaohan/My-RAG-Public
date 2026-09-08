"""C11 IngestionPipeline（编排）测试。"""

from __future__ import annotations

from pathlib import Path

from legal_rag.core.types import Chunk, ChunkRecord, Document
from legal_rag.ingestion.bm25_indexer import BM25Indexer
from legal_rag.ingestion.encoder import DenseEncoder, SparseEncoder
from legal_rag.ingestion.pipeline import IngestionPipeline, IngestionReport
from legal_rag.ingestion.upsert import VectorUpserter
from legal_rag.libs.vectorstore.memory import InMemoryVectorStore


class _FakeEmbedding:
    dimension = 4

    def embed_texts(self, texts):
        return [[1.0] * self.dimension for _ in texts]


def _make_pipeline() -> IngestionPipeline:
    def loader(path: str) -> Document:
        content = Path(path).read_text(encoding="utf-8")
        return Document(doc_id="doc1", file_type="md", title="t", content=content)

    store = InMemoryVectorStore()
    return IngestionPipeline(
        loader=loader,
        dense=DenseEncoder(embedding=_FakeEmbedding()),
        sparse=SparseEncoder(tokenizer=lambda s: s.split()),
        bm25=BM25Indexer(tokenizer=lambda s: s.split()),
        upserter=VectorUpserter(store=store),
    )


def test_run_end_to_end_single_file(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("第一条 内容甲\n第二条 内容乙", encoding="utf-8")
    pipe = _make_pipeline()
    report = pipe.run([str(p)])
    assert report.errors == []
    assert len(report.ingested) == 1
    assert report.chunks > 0
    assert pipe.upserter.count() == report.chunks
    assert pipe.bm25.search("内容甲", top_k=3)


def test_run_is_idempotent(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("第一条 内容甲", encoding="utf-8")
    pipe = _make_pipeline()
    pipe.run([str(p)])
    count1 = pipe.upserter.count()
    pipe.run([str(p)])
    assert pipe.upserter.count() == count1
    assert pipe.deduper.is_duplicate(pipe.deduper.hash_file(str(p)))


def test_run_skips_duplicate_content(tmp_path):
    a = tmp_path / "a.md"
    b = tmp_path / "b.md"
    a.write_text("相同内容", encoding="utf-8")
    b.write_text("相同内容", encoding="utf-8")
    pipe = _make_pipeline()
    report = pipe.run([str(a), str(b)])
    assert len(report.ingested) == 1
    assert len(report.skipped) == 1


def test_run_collects_errors(tmp_path):
    p = tmp_path / "a.md"
    p.write_text("内容", encoding="utf-8")

    def bad_loader(path: str) -> Document:
        raise RuntimeError("boom")

    pipe = _make_pipeline()
    pipe.loader = bad_loader
    report = pipe.run([str(p)])
    assert report.ingested == []
    assert report.errors and report.errors[0][1] == "boom"


def test_encode_merges_dense_and_sparse():
    chunks = [Chunk(chunk_id="d-0000", doc_id="d", content="甲 乙")]
    pipe = IngestionPipeline(
        dense=DenseEncoder(embedding=_FakeEmbedding()),
        sparse=SparseEncoder(tokenizer=lambda s: s.split()),
    )
    records = pipe._encode(chunks)
    assert isinstance(records[0], ChunkRecord)
    assert records[0].dense_vector == [1.0] * 4
    assert records[0].sparse_vector is not None
