"""I1 Golden 测试集（合同/制度/风控/案例/反例）测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from legal_rag.libs.evaluator.base import EvalSample
from legal_rag.libs.evaluator.golden import (
    CATEGORIES,
    GoldenSample,
    categories_of,
    load_golden_set,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "golden" / "golden.json"


def test_golden_set_loads_fixture():
    samples = load_golden_set(FIXTURE)
    assert len(samples) == 30


def test_golden_set_covers_all_categories():
    counts = categories_of(load_golden_set(FIXTURE))
    assert set(counts) == set(CATEGORIES)
    assert all(counts[c] >= 1 for c in CATEGORIES)
    assert counts["合同"] == 7
    assert counts["反例"] == 5


def test_every_sample_has_nonempty_question_and_valid_category():
    for s in load_golden_set(FIXTURE):
        assert s.question.strip()
        assert s.category in CATEGORIES
        assert s.id


def test_sample_converts_to_eval_sample():
    samples = load_golden_set(FIXTURE)
    es = samples[0].to_eval_sample()
    assert isinstance(es, EvalSample)
    assert es.question == samples[0].question
    assert es.answer == samples[0].answer
    assert es.contexts == samples[0].contexts


def test_load_rejects_non_list_root(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps({"not": "list"}), encoding="utf-8")
    with pytest.raises(ValueError, match="根节点必须是数组"):
        load_golden_set(p)


def test_load_rejects_invalid_category(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps([{"category": "未知", "question": "x"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="category 非法"):
        load_golden_set(p)


def test_load_rejects_missing_question(tmp_path):
    p = tmp_path / "g.json"
    p.write_text(json.dumps([{"category": "合同", "question": ""}]), encoding="utf-8")
    with pytest.raises(ValueError, match="缺少非空 question"):
        load_golden_set(p)


def test_golden_sample_to_dict_roundtrip():
    s = GoldenSample(id="x", category="合同", question="q", answer="a", contexts=["c"], ground_truth="g")
    assert s.to_dict()["category"] == "合同"
