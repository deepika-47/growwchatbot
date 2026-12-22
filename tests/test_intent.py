from __future__ import annotations

import pytest

from src.rag.intent import Intent, classify


@pytest.mark.parametrize(
    "message",
    [
        "should I buy ELSS for the lock-in?",
        "recommend flexi cap based on its expense ratio",
        "is HDFC Mid Cap worth it?",
        "sell my ELSS",
        "what should my portfolio be?",
    ],
)
def test_advice_wins_over_fact_and_other_signals(message: str) -> None:
    assert classify(message) is Intent.ADVICE


@pytest.mark.parametrize(
    ("message", "intent"),
    [
        ("which fund gave the best 5Y return?", Intent.PERFORMANCE),
        ("compare CAGR of flexi cap and ELSS", Intent.PERFORMANCE),
        ("how do I download my capital gains statement?", Intent.STATEMENT_HELP),
        ("expense ratio of flexi cap", Intent.FACT_LOOKUP),
        ("exit load of ELSS", Intent.FACT_LOOKUP),
        ("minimum lumpsum mid cap", Intent.FACT_LOOKUP),
        ("hi", Intent.GREETING),
        ("hello there", Intent.GREETING),
        ("what is the expense ratio, hello?", Intent.FACT_LOOKUP),
        ("what's the weather?", Intent.OUT_OF_SCOPE),
    ],
)
def test_ordered_rules_classify_without_a_model(message: str, intent: Intent) -> None:
    assert classify(message) is intent


def test_intent_values_match_the_contract() -> None:
    assert {item.value for item in Intent} == {
        "fact_lookup",
        "statement_help",
        "advice",
        "performance",
        "out_of_scope",
        "greeting",
        "clarify",
        "pii_blocked",
    }
