"""F3 Redactor 识别与脱敏测试（正则 + 关键词 + 可选 NER）。"""

from __future__ import annotations

from legal_rag.security.redactor import RedactionRecord, Redactor


def test_redact_phone():
    text, recs = Redactor().redact("联系电话 13812345678 请核实")
    assert "13812345678" not in text
    assert "138****5678" in text
    assert recs[0].type == "phone"
    assert recs[0].matched == "13812345678"


def test_redact_id_card_and_bank():
    text, recs = Redactor().redact("身份证 110101199001011234，卡号 6222021234567890")
    assert "110101********1234" in text
    assert "6222021234567890" not in text
    assert {r.type for r in recs} == {"id_card", "bank"}


def test_redact_email():
    text, recs = Redactor().redact("邮箱 zhangsan@company.com")
    assert "zhangsan@company.com" not in text
    assert "z***@company.com" in text
    assert recs[0].type == "email"


def test_redact_keyword():
    text, recs = Redactor().redact("本合同的成本价与报价见附件")
    assert "成本价" not in text
    assert "报价" not in text
    assert text.count("[已脱敏]") == 2
    assert {r.type for r in recs} == {"keyword"}


def test_redact_no_matches():
    text, recs = Redactor().redact("普通文本，无敏感信息")
    assert text == "普通文本，无敏感信息"
    assert recs == []


def test_redact_returns_original_positions():
    # 位置区间指向「原文」坐标（脱敏后文本已变短），供审计回溯
    text, recs = Redactor().redact("电话：13812345678")
    r = recs[0]
    assert r.start == 3  # "电话：" 为 3 个字符
    assert r.end == 14
    assert r.matched == "13812345678"
    assert text == "电话：138****5678"


def test_detect_returns_records():
    recs = Redactor().detect("电话 13812345678")
    assert isinstance(recs[0], RedactionRecord)
    assert recs[0].start == 3
    assert recs[0].end == 14


def test_ner_injection():
    def fake_ner(text):
        # 找到 "张三" 的位置
        idx = text.find("张三")
        return [("name", idx, idx + 2, "张三")] if idx != -1 else []

    text, recs = Redactor(ner=fake_ner).redact("经办人：张三")
    assert "张三" not in text
    assert "张*" in text
    assert recs[0].type == "name"


def test_overlap_resolution_keeps_longer_match():
    r = Redactor(patterns={"long": r"\d{11}", "short": r"\d{3}"}, keywords=[])
    recs = r.detect("12345678901")
    assert len(recs) == 1
    assert recs[0].type == "long"


def test_redaction_record_to_dict():
    rec = RedactionRecord(type="phone", start=0, end=11, matched="13812345678", replacement="138****5678")
    assert rec.to_dict() == {
        "type": "phone",
        "start": 0,
        "end": 11,
        "matched": "13812345678",
        "replacement": "138****5678",
    }
