"""F4 AuditLogger（append-only + 哈希链）测试。"""

from __future__ import annotations

from legal_rag.security.audit import AuditLogger, AuditRecord
from legal_rag.security.redactor import RedactionRecord
from legal_rag.security.user import User


def _u(uid="u1") -> User:
    return User(user_id=uid, departments=["法务部"], clearance_level=2)


def test_genesis_prev_hash_is_empty():
    logger = AuditLogger()
    rec = logger.log("u1", "query", target="q")
    assert rec.prev_hash == ""
    assert rec.record_hash


def test_chain_links_prev_hash_to_previous_record():
    logger = AuditLogger()
    r1 = logger.log("u1", "query")
    r2 = logger.log("u1", "access")
    r3 = logger.log("u1", "block")
    assert r2.prev_hash == r1.record_hash
    assert r3.prev_hash == r2.record_hash
    assert logger.verify_chain() is True


def test_verify_chain_detects_tampering():
    logger = AuditLogger()
    logger.log("u1", "query", target="q")
    logger.log("u1", "access", target="c1,c2")
    # 篡改中间记录字段
    logger._records[0].reason = "被篡改"
    assert logger.verify_chain() is False


def test_verify_chain_detects_hash_tampering():
    logger = AuditLogger()
    logger.log("u1", "query")
    logger._records[0].record_hash = "0" * 64
    assert logger.verify_chain() is False


def test_event_methods_record_correct_actions():
    logger = AuditLogger()
    logger.log_query("u1", "问题", {"结论": "x"}, [{"ref": "《A》"}], trace_id="t1")
    logger.log_access("u1", ["c1", "c2"])
    logger.log_block("u1", "无权访问", trace_id="t1")
    logger.log_redaction("u1", [RedactionRecord(type="phone", start=0, end=11, matched="13812345678", replacement="138****5678")], trace_id="t1")
    assert [r.action for r in logger] == ["query", "access", "block", "redaction"]
    assert logger.records()[1].target == '["c1", "c2"]'
    assert logger.records()[2].reason == "无权访问"


def test_jsonl_roundtrip_preserves_chain():
    logger = AuditLogger()
    logger.log_query("u1", "问题", {"结论": "x"}, [])
    logger.log_access("u1", ["c1"])
    restored = AuditLogger.from_jsonl(logger.to_jsonl())
    assert len(restored) == 2
    assert restored.records()[0].record_hash == logger.records()[0].record_hash
    assert restored.verify_chain() is True


def test_save_and_load_append_only(tmp_path):
    path = tmp_path / "audit.jsonl"
    logger = AuditLogger()
    logger.log("u1", "query", target="q1")
    assert logger.save(path) == 1  # 先写 1 条
    logger.log("u1", "query", target="q2")
    assert logger.save(path) == 1  # 只追加 1 条

    loaded = AuditLogger.load(path)
    assert len(loaded) == 2
    assert loaded.verify_chain() is True


def test_load_missing_file_returns_empty():
    logger = AuditLogger.load("__nonexistent__.jsonl")
    assert len(logger) == 0


def test_uid_accepts_user_object_and_string():
    assert AuditLogger._uid(_u("u1")) == "u1"
    assert AuditLogger._uid("plain-id") == "plain-id"
