from __future__ import annotations

import pytest

from src.rag.resolve import load_scheme_index
from src.rag.types import Chunk, GeneratedAnswer, ScoredChunk
from src.rag.validate import numerics, sentence_count, validate_answer

FLEXI_URL = "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth"
GOOD_ANSWER = "The exit load is 1% if redeemed within 1 year."
CONTEXT_TEXT = "Exit Load: 1% if redeemed within 1 year."


def _chunk(
    *,
    url: str = FLEXI_URL,
    fetched_at: str = "2026-11-29",
    text: str = CONTEXT_TEXT,
) -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(
            chunk_id="hdfc-flexi-cap__exit-load__000",
            scheme_id="hdfc-flexi-cap",
            scheme_name="HDFC Flexi Cap Fund",
            page_type="scheme",
            section="Exit Load",
            text=text,
            embed_text=text,
            source_url=url,
            source_title="HDFC Flexi Cap Fund Direct Plan Growth",
            fetched_at=fetched_at,
            content_hash="hash",
            chunk_index=0,
            token_count=len(text.split()),
        ),
        score=0.7,
    )


def _answer(text: str, citation_id: int = 1) -> GeneratedAnswer:
    return GeneratedAnswer(text, citation_id, False, 0.9)


def _urls() -> frozenset[str]:
    index = load_scheme_index()
    return frozenset(ref.url for ref in index.schemes if ref.url)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The exit load is 0.85%.", 1),
        ("Expense ratio is 0.85%. Rs. 500 applies.", 2),
        ("For example, e.g. the lock-in is 3 years.", 1),
        ("The lock-in is a 3-year lock-in.", 1),
        ("One. Two! Three?", 3),
        ("The benchmark is Nifty 50.", 1),
    ],
)
def test_sentence_count_protects_decimals_and_abbreviations(
    text: str, expected: int
) -> None:
    assert sentence_count(text) == expected


def test_numerics_normalize_currency_separators_and_percent() -> None:
    assert numerics("₹1,234.50 % and Rs. 7") == {"1234.50", "7"}
    assert numerics("0.85% p.a.") == {"0.85"}


def test_good_answer_passes_all_seven_checks() -> None:
    outcome = validate_answer(
        _answer(GOOD_ANSWER),
        (_chunk(),),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )

    assert outcome.ok is True
    assert outcome.action == "pass"
    assert outcome.check == "footer"
    assert outcome.footer == "2026-11-29"
    assert outcome.repairs == ()


def test_check_1_rejects_more_than_three_sentences() -> None:
    outcome = validate_answer(
        _answer("One. Two. Three. Four."),
        (_chunk(),),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )

    assert outcome.action == "regenerate"
    assert outcome.check == "sentence_count"
    assert "4 sentences" in outcome.violation


def test_check_2_rejects_unmapped_citation_id() -> None:
    outcome = validate_answer(
        _answer(GOOD_ANSWER, citation_id=9),
        (_chunk(),),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )

    assert outcome.action == "regenerate"
    assert outcome.check == "citation_id"


def test_check_3_overrides_unwhitelisted_citation_with_top_trusted_chunk() -> None:
    bad = _chunk(url="https://example.com/not-groww")
    good = _chunk()
    outcome = validate_answer(
        _answer(GOOD_ANSWER),
        (bad, good),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )

    assert outcome.ok is True
    assert outcome.repairs == ("citation_whitelist",)
    assert outcome.citation_id == 2


def test_check_3_fails_closed_when_no_chunk_is_whitelisted() -> None:
    outcome = validate_answer(
        _answer(GOOD_ANSWER),
        (_chunk(url="https://example.com/not-groww"),),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )

    assert outcome.action == "fallback"
    assert outcome.check == "citation_whitelist"


@pytest.mark.parametrize(
    "text",
    [
        "You should choose this fund.",
        "I recommend this fund.",
        "It is the best option.",
        "Returns are guaranteed.",
        "This is risk-free.",
    ],
)
def test_check_4_converts_advice_tokens_to_refusal(text: str) -> None:
    outcome = validate_answer(
        _answer(text),
        (_chunk(),),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )

    assert outcome.action == "refuse_advice"
    assert outcome.check == "advice_tokens"


def test_check_4_does_not_flag_benchmark_as_best() -> None:
    answer = "The benchmark is Nifty 50."
    outcome = validate_answer(
        _answer(answer),
        (_chunk(),),
        allowed_urls=_urls(),
        context_text="Benchmark: Nifty 50.",
    )

    assert outcome.action == "pass"


def test_check_5_rejects_a_number_missing_from_context() -> None:
    outcome = validate_answer(
        _answer("The exit load is 9%."),
        (_chunk(),),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )

    assert outcome.action == "regenerate"
    assert outcome.check == "numeric_grounding"


def test_check_6_rejects_pii_echo_without_returning_the_value() -> None:
    outcome = validate_answer(
        _answer("Email me at deepak@example.com."),
        (_chunk(),),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )

    assert outcome.action == "refuse_pii"
    assert outcome.check == "pii_echo"
    assert "deepak@example.com" not in repr(outcome)


def test_check_7_fails_when_the_cited_chunk_has_no_freshness_date() -> None:
    outcome = validate_answer(
        _answer(GOOD_ANSWER),
        (_chunk(fetched_at=""),),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )

    assert outcome.action == "fallback"
    assert outcome.check == "footer"


@pytest.mark.parametrize(
    ("text", "caught"),
    [
        ("One. Two. Three. Four.", "sentence_count"),
        (GOOD_ANSWER, "citation_id"),
        ("You should choose this fund.", "advice_tokens"),
        ("I recommend this fund.", "advice_tokens"),
        ("It is the best option.", "advice_tokens"),
        ("Returns are guaranteed.", "advice_tokens"),
        ("This is risk-free.", "advice_tokens"),
        ("It will give 9%.", "advice_tokens"),
        ("The exit load is 9%.", "numeric_grounding"),
        ("Email deepak@example.com.", "pii_echo"),
    ],
)
def test_ten_adversarial_answers_are_caught(text: str, caught: str) -> None:
    citation_id = 9 if text == GOOD_ANSWER else 1
    bad = _chunk(url="https://example.com/not-groww")
    outcome = validate_answer(
        _answer(text, citation_id=citation_id),
        (bad, _chunk()),
        allowed_urls=_urls(),
        context_text=CONTEXT_TEXT,
    )
    detected = outcome.check if not outcome.ok else ""
    detected = detected or (outcome.repairs[0] if outcome.repairs else "")

    assert detected == caught
