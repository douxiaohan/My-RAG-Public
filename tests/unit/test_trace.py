"""G1 TraceContext（span + 耗时 + 状态）测试。"""

from __future__ import annotations

import pytest

from legal_rag.observability.trace import TraceContext, set_default_sink


def test_span_basic_fields():
    spans: list[dict] = []
    with TraceContext("process", "query", sink=spans.append):
        pass
    s = spans[0]
    assert s["name"] == "process"
    assert s["type"] == "query"
    assert s["trace_id"] and s["span_id"]
    assert s["parent_id"] == ""
    assert s["start_ts"] and s["end_ts"]
    assert s["elapsed_ms"] >= 0
    assert s["status"] == "ok"
    assert s["error"] == ""


def test_span_elapsed_ms_is_number():
    spans: list[dict] = []
    with TraceContext("process", sink=spans.append):
        pass
    assert isinstance(spans[0]["elapsed_ms"], (int, float))


def test_nested_spans_inherit_trace_and_parent():
    spans: list[dict] = []
    with TraceContext("root", sink=spans.append):
        with TraceContext("child", sink=spans.append):
            pass
    by_name = {s["name"]: s for s in spans}
    root, child = by_name["root"], by_name["child"]
    assert child["trace_id"] == root["trace_id"]
    assert child["parent_id"] == root["span_id"]
    assert root["parent_id"] == ""


def test_manual_trace_id_and_parent():
    spans: list[dict] = []
    with TraceContext(
        "child", trace_id="T1", parent_id="P1", span_id="S1", sink=spans.append
    ):
        pass
    s = spans[0]
    assert s["trace_id"] == "T1"
    assert s["parent_id"] == "P1"
    assert s["span_id"] == "S1"


def test_sink_receives_exactly_one_span():
    spans: list[dict] = []
    with TraceContext("process", sink=spans.append):
        pass
    assert len(spans) == 1


def test_finish_is_idempotent():
    spans: list[dict] = []
    with TraceContext("process", sink=spans.append) as ctx:
        first = ctx.finish()
        second = ctx.finish()
    assert first == second
    assert len(spans) == 1


def test_error_status_on_exception():
    spans: list[dict] = []
    with pytest.raises(ValueError):
        with TraceContext("gen", sink=spans.append):
            raise ValueError("boom")
    assert spans[0]["status"] == "error"
    assert "ValueError" in spans[0]["error"]


def test_add_event_and_set_output():
    spans: list[dict] = []
    with TraceContext("recall", sink=spans.append) as ctx:
        ctx.add_event("dense_top", 20)
        ctx.add_event("sparse_top", 15, engine="bm25")
        ctx.set_output("candidates", 35)
    s = spans[0]
    assert s["events"][0]["key"] == "dense_top"
    assert s["events"][1]["engine"] == "bm25"
    assert s["outputs"]["candidates"] == 35


def test_inputs_and_metadata():
    spans: list[dict] = []
    with TraceContext("process", inputs={"query": "q"}, user_id="u1", sink=spans.append):
        pass
    s = spans[0]
    assert s["inputs"] == {"query": "q"}
    assert s["metadata"]["user_id"] == "u1"


def test_default_sink():
    spans: list[dict] = []
    set_default_sink(spans.append)
    try:
        with TraceContext("process"):
            pass
    finally:
        set_default_sink(None)
    assert len(spans) == 1
    assert spans[0]["name"] == "process"
