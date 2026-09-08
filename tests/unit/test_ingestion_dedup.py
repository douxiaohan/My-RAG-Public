"""C2 文件完整性检查与去重（SHA256）测试。"""

from __future__ import annotations

from legal_rag.ingestion.dedup import FileDeduper


def test_hash_bytes_known_value():
    # SHA256("abc") 的公认值
    assert (
        FileDeduper.hash_bytes(b"abc")
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )


def test_hash_file_matches_hash_bytes(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"hello world")
    assert FileDeduper.hash_file(p) == FileDeduper.hash_bytes(b"hello world")


def test_dedupe_skips_duplicates_within_batch(tmp_path):
    a = tmp_path / "a.txt"
    b = tmp_path / "b.txt"
    a.write_text("相同内容", encoding="utf-8")
    b.write_text("相同内容", encoding="utf-8")
    out = FileDeduper().dedupe([str(a), str(b)])
    assert len(out) == 1
    assert out[0][0] == str(a)


def test_dedupe_returns_digest(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("内容", encoding="utf-8")
    out = FileDeduper().dedupe([str(p)])
    assert out[0][1] == FileDeduper.hash_bytes("内容".encode("utf-8"))


def test_manifest_persists_across_runs(tmp_path):
    manifest = tmp_path / "manifest.json"
    p = tmp_path / "a.txt"
    p.write_text("内容", encoding="utf-8")

    d1 = FileDeduper(manifest_path=str(manifest))
    assert len(d1.dedupe([str(p)])) == 1
    d1.save()
    assert manifest.exists()

    # 第二次运行：同一文件应被去重跳过
    d2 = FileDeduper(manifest_path=str(manifest))
    assert d2.dedupe([str(p)]) == []


def test_save_without_manifest_is_noop(tmp_path, monkeypatch):
    d = FileDeduper(manifest_path=None)
    d.mark_seen("deadbeef", "x")
    d.save()  # 不应抛异常，也不写任何文件
