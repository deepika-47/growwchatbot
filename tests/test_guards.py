from __future__ import annotations

import pytest

from src.config import Settings
from src.errors import BadRequestError
from src.rag.guards import RateLimiter, check_body_size, check_message, scan
from src.rag.types import GuardResult


@pytest.mark.parametrize(
    ("message", "pattern_type"),
    [
        ("my PAN is ABCDE1234F", "pan"),
        ("Aadhaar 1234 5678 9012", "aadhaar"),
        ("IFSC HDFC0001234", "ifsc"),
        ("email me at deepak@example.com", "email"),
        ("call 9876543210", "phone_in"),
        ("my OTP is 123456", "otp_context"),
        ("account 1234567890123", "account_long"),
    ],
)
def test_scan_returns_only_the_pattern_type(message: str, pattern_type: str) -> None:
    result = scan(message)

    assert result == GuardResult(blocked=True, pattern_type=pattern_type)
    assert pattern_type in repr(result)
    # The matched value must never be part of the guard result.
    for secret in (
        "ABCDE1234F",
        "1234 5678 9012",
        "HDFC0001234",
        "deepak@example.com",
        "9876543210",
        "123456",
        "1234567890123",
    ):
        assert secret not in repr(result)


def test_scan_allows_ordinary_fact_question() -> None:
    assert scan("exit load of flexi cap?") == GuardResult(
        blocked=False, pattern_type=None
    )


def test_check_message_enforces_bounds() -> None:
    settings = Settings(groq_api_key="test-key")

    assert check_message("  exit load  ", settings) == "exit load"
    with pytest.raises(BadRequestError):
        check_message("   ", settings)
    with pytest.raises(BadRequestError):
        check_message("x" * 501, settings)
    with pytest.raises(BadRequestError):
        check_message(123, settings)


def test_check_body_size_enforces_8kb() -> None:
    settings = Settings(groq_api_key="test-key")
    check_body_size(b"x" * 8192, settings)
    with pytest.raises(BadRequestError):
        check_body_size(b"x" * 8193, settings)


def test_rate_limiter_refills_after_one_minute() -> None:
    clock = [0.0]
    limiter = RateLimiter(2, 10, clock=lambda: clock[0])

    assert limiter.allow("1.2.3.4") is True
    assert limiter.allow("1.2.3.4") is True
    assert limiter.allow("1.2.3.4") is False
    clock[0] += 60.0
    assert limiter.allow("1.2.3.4") is True


def test_rate_limiter_evicts_least_recently_used_key() -> None:
    limiter = RateLimiter(1, 2, clock=lambda: 0.0)

    assert limiter.allow("a") is True
    assert limiter.allow("b") is True
    assert limiter.allow("c") is True
    # "a" was evicted, so its bucket starts fresh instead of staying exhausted.
    assert limiter.allow("a") is True
