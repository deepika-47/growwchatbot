from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any

import pytest

from src.api.sse import frame
from src.config import Settings
from src.errors import LLMTimeoutError
from src.rag.cache import AnswerCache
from src.rag.generate import GroqGenerator
from src.rag.guards import RateLimiter
from src.rag.pipeline import RAGPipeline, sentence_count
from src.rag.resolve import load_scheme_index
from src.rag.session import SessionStore
from src.rag.types import Chunk, GeneratedAnswer, ScoredChunk, StreamEvent

FLEXI_URL = "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth"
GOOD_ANSWER = "The exit load is 1% if redeemed within 1 year."
QUESTION = "exit load of flexi cap?"
FACT_CARD_TEXT = (
    "Scheme: HDFC Flexi Cap Fund - Direct Plan Growth\n"
    "Name: HDFC Flexi Cap Fund - Direct Plan Growth\n"
    f"Source URL: {FLEXI_URL}\n"
    "Page Type: scheme\n"
    "Expense Ratio: 0.85%\n"
    "Exit Load: 1% if redeemed within 1 year.\n"
    "Benchmark: Nifty 500 TRI\n"
)


def _settings() -> Settings:
    return Settings(groq_api_key="test-key", llm_retries=1)


def _chunk(
    *,
    text: str = "Exit load of 1% is applicable if redeemed within 1 year.",
    section: str = "Exit Load",
    chunk_id: str = "hdfc-flexi-cap__exit-load__000",
) -> ScoredChunk:
    return ScoredChunk(
        chunk=Chunk(
            chunk_id=chunk_id,
            scheme_id="hdfc-flexi-cap",
            scheme_name="HDFC Flexi Cap Fund",
            page_type="scheme",
            section=section,
            text=text,
            embed_text=text,
            source_url=FLEXI_URL,
            source_title="HDFC Flexi Cap Fund Direct Plan Growth",
            fetched_at="2026-11-29",
            content_hash="hash",
            chunk_index=0,
            token_count=len(text.split()),
        ),
        score=0.72,
    )


def _fact_card() -> ScoredChunk:
    return _chunk(
        text=FACT_CARD_TEXT,
        section="Fact Card",
        chunk_id="hdfc-flexi-cap__fact-card__000",
    )


class FakeRetriever:
    def __init__(self, chunks: list[ScoredChunk]) -> None:
        self.chunks = chunks
        self.calls = 0

    def retrieve(
        self, query: str, scheme_id: str | None = None, k: int = 4
    ) -> list[ScoredChunk]:
        self.calls += 1
        return list(self.chunks[:k])


class FakeGenerator:
    def __init__(
        self,
        answers: list[GeneratedAnswer] | None = None,
        tokens: list[str] | None = None,
        *,
        generate_error: Exception | None = None,
        stream_error: BaseException | None = None,
    ) -> None:
        self.answers = answers or []
        self.tokens = tokens or [GOOD_ANSWER]
        self.generate_error = generate_error
        self.stream_error = stream_error
        self.generate_calls = 0
        self.stream_calls = 0

    async def generate(self, prompt: Any) -> GeneratedAnswer:
        self.generate_calls += 1
        if self.generate_error is not None:
            raise self.generate_error
        if self.answers:
            return self.answers.pop(0)
        return GeneratedAnswer(GOOD_ANSWER, 1, False, 0.9)

    async def stream(self, prompt: Any) -> Any:
        self.stream_calls += 1
        for token in self.tokens:
            yield token
        if self.stream_error is not None:
            raise self.stream_error


class FakeCompletions:
    def __init__(self, responses: list[Any]) -> None:
        self.responses = responses
        self.calls = 0

    async def create(self, **kwargs: Any) -> Any:
        self.calls += 1
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _client(completions: FakeCompletions) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=completions))


def _pipeline(
    retriever: FakeRetriever,
    generator: Any,
    *,
    settings: Settings | None = None,
    sessions: SessionStore | None = None,
    answer_cache: AnswerCache | None = None,
) -> RAGPipeline:
    return RAGPipeline(
        settings if settings is not None else _settings(),
        retriever=retriever,
        generator=generator,
        scheme_index=load_scheme_index(),
        rate_limiter=RateLimiter(100, 100),
        sessions=sessions,
        answer_cache=answer_cache,
    )


def _frames(text: str) -> list[tuple[str, dict[str, Any]]]:
    result: list[tuple[str, dict[str, Any]]] = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        name, data = block.splitlines()[:2]
        result.append(
            (name.removeprefix("event: "), json.loads(data.removeprefix("data: ")))
        )
    return result


@pytest.mark.asyncio
async def test_groq_timeout_retries_then_uses_fact_card_fallback() -> None:
    settings = _settings()
    completions = FakeCompletions([TimeoutError(), TimeoutError()])
    generator = GroqGenerator(settings, client=_client(completions))
    pipeline = _pipeline(
        FakeRetriever([_fact_card(), _chunk()]), generator, settings=settings
    )

    response = await pipeline.chat(QUESTION)

    assert completions.calls == 2
    assert response.type == "answer"
    assert "exit load" in response.answer.lower()
    assert "1%" in response.answer
    assert response.citation is not None
    assert response.citation.url == FLEXI_URL
    assert response.last_updated == "2026-11-29"
    assert sentence_count(response.answer) <= 3
    assert response.meta is not None
    assert response.meta["validator"] == "fallback_fact_card"


@pytest.mark.asyncio
async def test_timeout_without_fact_card_uses_static_notice() -> None:
    generator = FakeGenerator(generate_error=LLMTimeoutError("timed out"))
    pipeline = _pipeline(FakeRetriever([_chunk()]), generator)

    response = await pipeline.chat(QUESTION)

    assert response.type == "not_found"
    assert response.citation is not None
    assert response.citation.url == FLEXI_URL
    assert response.meta is not None
    assert response.meta["validator"] == "fallback_static"
    assert generator.generate_calls == 1


@pytest.mark.asyncio
async def test_cache_hit_avoids_retrieval_and_groq() -> None:
    retriever = FakeRetriever([_chunk()])
    generator = FakeGenerator()
    pipeline = _pipeline(retriever, generator)

    first = await pipeline.chat(QUESTION)
    await asyncio.sleep(0)
    second = await pipeline.chat("  Exit load of Flexi Cap?  ")

    assert first.type == "answer"
    assert second.type == "answer"
    assert second.answer == first.answer
    assert second.meta is not None
    assert second.meta["cache"] == "hit"
    assert retriever.calls == 1
    assert generator.generate_calls == 1


@pytest.mark.asyncio
async def test_pii_question_is_never_cached_or_sent_to_groq() -> None:
    retriever = FakeRetriever([_chunk()])
    generator = FakeGenerator()
    pipeline = _pipeline(retriever, generator)

    response = await pipeline.chat("my PAN is ABCDE1234F")

    assert response.type == "pii_blocked"
    assert len(pipeline.cache) == 0
    assert retriever.calls == 0
    assert generator.generate_calls == 0


@pytest.mark.asyncio
async def test_session_stores_only_continuity_fields() -> None:
    pipeline = _pipeline(FakeRetriever([_chunk()]), FakeGenerator())

    await pipeline.chat(QUESTION, session_id="session-1")
    state = pipeline.sessions.get("session-1")

    assert state is not None
    fields = asdict(state)
    assert set(fields) == {
        "session_id",
        "last_scheme_id",
        "last_intent",
        "turn_count",
        "last_seen",
    }
    assert fields["last_scheme_id"] == "hdfc-flexi-cap"
    assert fields["turn_count"] == 1
    assert QUESTION not in repr(fields)


@pytest.mark.asyncio
async def test_session_scheme_resolves_a_follow_up_without_a_scheme_name() -> None:
    retriever = FakeRetriever([_chunk()])
    pipeline = _pipeline(retriever, FakeGenerator())

    await pipeline.chat(QUESTION, session_id="session-2")
    follow_up = await pipeline.chat(
        "what about its expense ratio?", session_id="session-2"
    )

    assert follow_up.type == "answer"
    assert follow_up.meta is not None
    assert follow_up.meta["scheme_id"] == "hdfc-flexi-cap"
    assert retriever.calls == 2


@pytest.mark.asyncio
async def test_no_log_event_contains_the_question_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs: list[tuple[str, dict[str, Any]]] = []

    def capture(logger: Any, event: str, *args: Any, **fields: Any) -> None:
        logs.append((event, fields))

    monkeypatch.setattr("src.rag.pipeline.log_event", capture)
    question = "expense ratio of flexi cap?"

    await _pipeline(FakeRetriever([_chunk()]), FakeGenerator()).chat(question)

    assert logs
    assert question not in repr(logs)


@pytest.mark.asyncio
async def test_advice_token_leak_converts_to_refusal_without_retry() -> None:
    leaking = GeneratedAnswer(
        "You should buy this fund. The exit load is 1%.", 1, False, 0.9
    )
    generator = FakeGenerator([leaking])
    pipeline = _pipeline(FakeRetriever([_chunk()]), generator)

    response = await pipeline.chat(QUESTION)

    assert response.type == "refusal"
    assert "https://investor.sebi.gov.in/" in response.answer
    assert generator.generate_calls == 1


@pytest.mark.asyncio
async def test_ungrounded_number_regenerates_once() -> None:
    generator = FakeGenerator(
        [
            GeneratedAnswer("The exit load is 9%.", 1, False, 0.9),
            GeneratedAnswer(GOOD_ANSWER, 1, False, 0.9),
        ]
    )
    pipeline = _pipeline(FakeRetriever([_chunk()]), generator)

    response = await pipeline.chat(QUESTION)

    assert response.type == "answer"
    assert response.answer == GOOD_ANSWER
    assert generator.generate_calls == 2


@pytest.mark.asyncio
async def test_validator_exception_fails_closed_to_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def explode(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("validator broke")

    monkeypatch.setattr("src.rag.pipeline.validate_answer", explode)
    pipeline = _pipeline(FakeRetriever([_fact_card()]), FakeGenerator())

    response = await pipeline.chat(QUESTION)

    assert response.type == "answer"
    assert response.meta is not None
    assert response.meta["validator"] == "fallback_fact_card"


@pytest.mark.asyncio
async def test_stream_emits_one_replace_event_for_late_validation_failure() -> None:
    generator = FakeGenerator(
        answers=[GeneratedAnswer(GOOD_ANSWER, 1, False, 0.9)],
        tokens=["One. Two. Three. Four."],
    )
    pipeline = _pipeline(FakeRetriever([_chunk()]), generator)

    chunks = [chunk async for chunk in frame(pipeline.stream(QUESTION))]
    events = _frames("".join(chunks))
    names = [name for name, _ in events]
    replace_index = names.index("replace")
    token_indices = [index for index, name in enumerate(names) if name == "token"]

    assert names.count("replace") == 1
    assert names[-1] == "done"
    assert max(token_indices) < replace_index < names.index("citation")
    assert dict(events[replace_index][1])["answer"] == GOOD_ANSWER
    assert generator.stream_calls == 1
    assert generator.generate_calls == 1


@pytest.mark.asyncio
async def test_frame_rejects_a_second_replace_event() -> None:
    async def events() -> Any:
        yield StreamEvent("meta", {})
        yield StreamEvent("replace", {})
        yield StreamEvent("replace", {})
        yield StreamEvent("done", {})

    with pytest.raises(RuntimeError, match="more than one replace"):
        [chunk async for chunk in frame(events())]


@pytest.mark.asyncio
async def test_client_disconnect_propagates_cancellation() -> None:
    generator = FakeGenerator(tokens=["partial"], stream_error=asyncio.CancelledError())
    pipeline = _pipeline(FakeRetriever([_chunk()]), generator)

    with pytest.raises(asyncio.CancelledError):
        [event async for event in pipeline.stream(QUESTION)]
