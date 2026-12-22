from __future__ import annotations

import json
import logging
import sys

import pytest

from src.logging import AllowlistFormatter, configure_logging, log_event


def test_message_text_is_never_logged(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info", stream=sys.stdout)
    try:
        log_event(
            logging.getLogger("test"),
            "chat_request",
            request_id="r1",
            intent="fact_lookup",
            message="PAN ABCDE1234F",
            question="expense ratio of flexi cap",
            answer="secret answer text",
        )
        output = capsys.readouterr().out.strip()
    finally:
        configure_logging("info")

    assert "ABCDE1234F" not in output
    assert "secret answer text" not in output
    assert "expense ratio" not in output
    payload = json.loads(output)
    assert payload["event"] == "chat_request"
    assert payload["request_id"] == "r1"
    assert payload["intent"] == "fact_lookup"
    assert "message" not in payload
    assert "question" not in payload


def test_pii_log_has_only_allowed_fields(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("info", stream=sys.stdout)
    try:
        log_event(
            logging.getLogger("test"),
            "pii_blocked",
            pattern_type="pan",
            request_id="r2",
        )
        output = capsys.readouterr().out.strip()
    finally:
        configure_logging("info")

    payload = json.loads(output)
    assert payload["event"] == "pii_blocked"
    assert payload["pattern_type"] == "pan"
    assert payload["request_id"] == "r2"
    assert set(payload) == {"ts", "level", "event", "pattern_type", "request_id"}


def test_formatter_drops_extra_attributes_from_record() -> None:
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="chat_request",
        args=(),
        exc_info=None,
    )
    record.event = "chat_request"  # type: ignore[attr-defined]
    record.question = "phone 9876543210"  # type: ignore[attr-defined]
    payload = json.loads(AllowlistFormatter().format(record))
    assert "question" not in payload
