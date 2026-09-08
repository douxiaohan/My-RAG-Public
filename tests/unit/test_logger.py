"""G2 JSONL 结构化日志（自定义 Formatter）测试。"""

from __future__ import annotations

import io
import json
import logging
import uuid

from legal_rag.observability.logger import (
    JsonLineFormatter,
    get_json_logger,
    span_sink,
)


def _emit(level="info", msg="hello", **extra) -> dict:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLineFormatter())
    logger = logging.getLogger(f"t_{uuid.uuid4().hex}")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    getattr(logger, level)(msg, extra=extra)
    return json.loads(stream.getvalue().strip())


def test_outputs_valid_json_line():
    payload = _emit()
    assert payload["level"] == "INFO"
    assert payload["message"] == "hello"
    assert payload["logger"].startswith("t_")
    assert payload["ts"]


def test_trace_id_included_by_default_empty():
    assert _emit()["trace_id"] == ""


def test_trace_id_from_extra():
    assert _emit(trace_id="t1")["trace_id"] == "t1"


def test_extra_fields_captured():
    payload = _emit(span_id="s1", foo=123)
    assert payload["span_id"] == "s1"
    assert payload["foo"] == 123


def test_level_and_message_reflected():
    payload = _emit(level="warning", msg="注意")
    assert payload["level"] == "WARNING"
    assert payload["message"] == "注意"


def test_non_serializable_falls_back_to_str():
    payload = _emit(obj={1, 2, 3})
    assert payload["obj"] == str({1, 2, 3})


def test_exc_info_captured():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLineFormatter())
    logger = logging.getLogger(f"t_{uuid.uuid4().hex}")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    try:
        1 / 0
    except ZeroDivisionError:
        logger.error("boom", exc_info=True)
    payload = json.loads(stream.getvalue().strip())
    assert "ZeroDivisionError" in payload["exc_info"]


def test_get_json_logger_writes_file(tmp_path):
    path = tmp_path / "logs" / "trace.log"
    logger = get_json_logger(f"t_{uuid.uuid4().hex}", path=path)
    logger.info("event", extra={"trace_id": "t9"})
    lines = [l for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(lines) == 1
    assert json.loads(lines[0])["trace_id"] == "t9"


def test_get_json_logger_reuses_handler():
    name = f"t_{uuid.uuid4().hex}"
    l1 = get_json_logger(name)
    l2 = get_json_logger(name)
    assert l1 is l2
    assert len(l1.handlers) == 1


def test_span_sink_bridges_span_to_logging():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonLineFormatter())
    logger = logging.getLogger(f"t_{uuid.uuid4().hex}")
    logger.handlers = [handler]
    logger.propagate = False
    logger.setLevel(logging.DEBUG)

    sink = span_sink(logger)
    sink({"trace_id": "T", "span_id": "S", "name": "recall", "type": "query", "elapsed_ms": 1.2})

    payload = json.loads(stream.getvalue().strip())
    assert payload["trace_id"] == "T"
    assert payload["span"]["span_id"] == "S"
    assert payload["span"]["name"] == "recall"
