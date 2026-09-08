"""D1 QueryProcessor 测试。"""

from __future__ import annotations

from legal_rag.retrieval.query_processor import ProcessedQuery, QueryProcessor


def _qp() -> QueryProcessor:
    return QueryProcessor(tokenizer=lambda s: s.split())


def test_tokenize_delegates():
    qp = _qp()
    assert qp.tokenize("甲 乙 丙") == ["甲", "乙", "丙"]


def test_extract_keywords_filters_stopwords_and_numbers():
    qp = _qp()
    # 的/了 是停用词，123 是数字，重复项去重
    kws = qp.extract_keywords("合同 违约 的 责任 违约 123")
    assert kws == ["合同", "违约", "责任"]


def test_extract_keywords_respects_max():
    qp = QueryProcessor(tokenizer=lambda s: s.split(), max_keywords=2)
    assert qp.extract_keywords("甲 乙 丙 丁") == ["甲", "乙"]


def test_parse_filter_none_and_dict():
    qp = _qp()
    assert qp.parse_filter(None) == {}
    assert qp.parse_filter({"department": "法务部"}) == {"department": "法务部"}


def test_parse_filter_single_condition():
    qp = _qp()
    assert qp.parse_filter("department=法务部") == {"department": {"$eq": "法务部"}}
    assert qp.parse_filter("sensitive_level<=3") == {"sensitive_level": {"$lte": 3}}
    assert qp.parse_filter("version!=v1") == {"version": {"$ne": "v1"}}


def test_parse_filter_value_coercion():
    qp = _qp()
    assert qp.parse_filter("x>=2") == {"x": {"$gte": 2}}
    assert qp.parse_filter("y<3.5") == {"y": {"$lt": 3.5}}


def test_parse_filter_multiple_conditions_and():
    qp = _qp()
    f = qp.parse_filter("department=法务部, sensitive_level<=3")
    assert f == {
        "$and": [
            {"department": {"$eq": "法务部"}},
            {"sensitive_level": {"$lte": 3}},
        ]
    }


def test_parse_filter_invalid_condition_skipped():
    qp = _qp()
    assert qp.parse_filter("   ") == {}
    assert qp.parse_filter("department=法务部, 无操作符") == {"department": {"$eq": "法务部"}}


def test_process_returns_full_result():
    qp = _qp()
    r = qp.process("合同 违约 责任", filter_spec="department=法务部")
    assert isinstance(r, ProcessedQuery)
    assert r.original == "合同 违约 责任"
    assert r.tokens == ["合同", "违约", "责任"]
    assert r.keywords == ["合同", "违约", "责任"]
    assert r.filters == {"department": {"$eq": "法务部"}}
