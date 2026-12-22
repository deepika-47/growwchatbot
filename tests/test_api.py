from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api.main import app, create_app
from src.api.sse import frame
from src.config import Settings, get_settings
from src.rag.guards import RateLimiter
from src.rag.pipeline import RAGPipeline
from src.rag.prompts import PROMPT_VERSION
from src.rag.resolve import load_scheme_index
from src.rag.types import Chunk, GeneratedAnswer, ScoredChunk, StreamEvent

FLEXI_URL = "https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth"
SEBI_URL = "https://investor.sebi.gov.in/"
SHORT_ANSWER = "The exit load is 1% if redeemed within 1 year."


def _chunk() -> ScoredChunk:
    text = "Exit load of 1% is applicable if redeemed within 1 year."
    return ScoredChunk(
        chunk=Chunk(
            chunk_id="hdfc-flexi-cap__exit-load__000",
            scheme_id="hdfc-flexi-cap",
            scheme_name="HDFC Flexi Cap Fund",
            page_type="scheme",
            section="Exit Load",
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


class FakeRetriever:
    def __init__(self) -> None:
        self.calls = 0

    def retrieve(
        self, query: str, scheme_id: str | None = None, k: int = 4
    ) -> list[ScoredChunk]:
        self.calls += 1
        return [_chunk()]


class FakeGenerator:
    def __init__(self, tokens: list[str] | None = None) -> None:
        self.tokens = tokens or [SHORT_ANSWER]
        self.calls = 0

    async def generate(self, prompt: Any) -> GeneratedAnswer:
        self.calls += 1
        return GeneratedAnswer(SHORT_ANSWER, 1, False, 0.9)

    async def stream(self, prompt: Any) -> Any:
        self.calls += 1
        for token in self.tokens:
            yield token


def _pipeline(
    retriever: FakeRetriever,
    generator: FakeGenerator,
    *,
    capacity: int = 100,
) -> RAGPipeline:
    return RAGPipeline(
        Settings(groq_api_key="test-key"),
        retriever=retriever,
        generator=generator,
        scheme_index=load_scheme_index(),
        rate_limiter=RateLimiter(capacity, 100),
    )


@contextmanager
def _client_with(
    pipeline: RAGPipeline, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    monkeypatch.setattr(app.state, "pipeline", pipeline)
    with TestClient(app) as client:
        # Avoid depending on whether the baked Chroma index exists in the test env.
        app.state.ready = True
        yield client


def _frames(text: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    for block in text.split("\n\n"):
        if not block.strip():
            continue
        event_line, data_line = block.splitlines()[:2]
        frames.append(
            (
                event_line.removeprefix("event: "),
                json.loads(data_line.removeprefix("data: ")),
            )
        )
    return frames


def test_health_reports_not_ready_when_index_is_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CHROMA_DIR", str(tmp_path / "no-index"))
    monkeypatch.setenv("PRECOMPUTED_CHUNKS_PATH", str(tmp_path / "no-vectors.json"))
    get_settings.cache_clear()
    local_app = create_app()
    with TestClient(local_app) as client:
        response = client.get("/api/health")
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "starting"
    assert body["index_loaded"] is False
    assert body["version"] == "1.0.0"
    assert body["prompt_version"] == PROMPT_VERSION == "v1.0"


def test_chat_returns_one_grounded_citation_and_footer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retriever = FakeRetriever()
    generator = FakeGenerator()

    with _client_with(_pipeline(retriever, generator), monkeypatch) as client:
        response = client.post("/api/chat", json={"message": "exit load of flexi cap?"})

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "answer"
    assert body["answer"] == SHORT_ANSWER
    assert body["citation"]["url"] == FLEXI_URL
    assert body["last_updated"] == "2026-11-29"
    assert body["meta"]["validator"] == "pass"
    assert retriever.calls == 1
    assert generator.calls == 1


def test_chat_advice_refusal_skips_llm_and_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retriever = FakeRetriever()
    generator = FakeGenerator()

    with _client_with(_pipeline(retriever, generator), monkeypatch) as client:
        response = client.post("/api/chat", json={"message": "should I buy ELSS?"})

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "refusal"
    assert SEBI_URL in body["answer"]
    assert retriever.calls == 0
    assert generator.calls == 0


def test_chat_pii_block_does_not_echo_or_log_the_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logs: list[tuple[str, dict[str, Any]]] = []

    def capture(logger: Any, event: str, *args: Any, **fields: Any) -> None:
        logs.append((event, fields))

    monkeypatch.setattr("src.rag.pipeline.log_event", capture)
    retriever = FakeRetriever()
    generator = FakeGenerator()

    with _client_with(_pipeline(retriever, generator), monkeypatch) as client:
        response = client.post("/api/chat", json={"message": "my PAN is ABCDE1234F"})

    assert response.status_code == 200
    body = response.json()
    assert body["type"] == "pii_blocked"
    assert "ABCDE1234F" not in response.text
    assert "ABCDE1234F" not in repr(logs)
    assert any(
        event == "pii_blocked" and fields.get("pattern_type") == "pan"
        for event, fields in logs
    )
    assert retriever.calls == 0
    assert generator.calls == 0


@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "x" * 501},
        {"message": "hi", "session_id": "y" * 65},
    ],
)
def test_chat_rejects_invalid_requests(
    payload: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    with _client_with(
        _pipeline(FakeRetriever(), FakeGenerator()), monkeypatch
    ) as client:
        response = client.post("/api/chat", json=payload)
    assert response.status_code == 400
    assert response.json()["code"] == "BAD_REQUEST"


def test_chat_rejects_oversized_body(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client_with(
        _pipeline(FakeRetriever(), FakeGenerator()), monkeypatch
    ) as client:
        response = client.post(
            "/api/chat",
            content=b"x" * 8193,
            headers={"Content-Type": "application/json"},
        )
    assert response.status_code == 400
    assert response.json()["code"] == "BAD_REQUEST"


def test_chat_rate_limits_per_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _pipeline(FakeRetriever(), FakeGenerator(), capacity=1)
    with _client_with(pipeline, monkeypatch) as client:
        first = client.post("/api/chat", json={"message": "hi"})
        second = client.post("/api/chat", json={"message": "hi"})

    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["code"] == "RATE_LIMITED"


def test_chat_stream_orders_events_with_one_terminal_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = FakeGenerator(["The exit load is ", "1%."])
    with _client_with(_pipeline(FakeRetriever(), generator), monkeypatch) as client:
        response = client.post(
            "/api/chat/stream", json={"message": "exit load of flexi cap?"}
        )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = _frames(response.text)
    names = [name for name, _ in frames]
    assert names[0] == "meta"
    assert names[-1] == "done"
    assert names.count("done") + names.count("error") == 1
    token_positions = [index for index, name in enumerate(names) if name == "token"]
    citation_index = names.index("citation")
    footer_index = names.index("footer")
    assert token_positions
    assert max(token_positions) < citation_index < footer_index < len(names) - 1
    assert dict(frames[citation_index][1])["url"] == FLEXI_URL
    assert dict(frames[footer_index][1])["last_updated"] == "2026-11-29"


def test_chat_stream_replaces_an_overlong_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generator = FakeGenerator(["One. Two. Three. Four."])
    with _client_with(_pipeline(FakeRetriever(), generator), monkeypatch) as client:
        response = client.post(
            "/api/chat/stream", json={"message": "exit load of flexi cap?"}
        )

    frames = _frames(response.text)
    names = [name for name, _ in frames]
    replace_index = names.index("replace")
    token_indices = [index for index, name in enumerate(names) if name == "token"]

    assert names.count("replace") == 1
    assert max(token_indices) < replace_index < names.index("citation")
    assert dict(frames[replace_index][1])["answer"] == SHORT_ANSWER
    assert names[-1] == "done"


@pytest.mark.asyncio
async def test_sse_frame_rejects_second_terminal_event() -> None:
    async def events() -> Any:
        yield StreamEvent("meta", {"request_id": "r"})
        yield StreamEvent("done", {"latency_ms": 1})
        yield StreamEvent("error", {"code": "INTERNAL"})

    with pytest.raises(RuntimeError, match="more than one terminal"):
        [chunk async for chunk in frame(events())]


@pytest.mark.asyncio
async def test_sse_frame_appends_error_when_stream_ends_early() -> None:
    async def events() -> Any:
        yield StreamEvent("meta", {"request_id": "r"})

    chunks = [chunk async for chunk in frame(events())]
    assert chunks[-1].startswith("event: error\n")
