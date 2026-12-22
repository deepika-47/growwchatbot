"""Online orchestration with validation, fallback, sessions and caching."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, replace
from typing import Any

from src.config import Settings, get_settings
from src.errors import (
    AppError,
    IndexNotReadyError,
    RateLimitedError,
    ValidationFailureError,
)
from src.logging import log_event
from src.rag.cache import AnswerCache
from src.rag.compose import (
    compose_answer,
    compose_clarification,
    compose_greeting,
    compose_not_found,
    compose_pii_block,
    compose_refusal,
    compose_statement_help,
)
from src.rag.context import PromptContext, build_context, count_tokens
from src.rag.fallback import build_deterministic_answer
from src.rag.generate import GroqGenerator
from src.rag.guards import RateLimiter, check_message, scan
from src.rag.intent import Intent, classify
from src.rag.prompts import PROMPT_VERSION, SYSTEM_JSON, SYSTEM_STREAM
from src.rag.resolve import SchemeIndex, load_scheme_index, resolve_scheme
from src.rag.retrieve import ChromaRetriever
from src.rag.session import SessionStore
from src.rag.types import ChatResponse, GeneratedAnswer, ScoredChunk, StreamEvent
from src.rag.validate import (
    ValidationOutcome,
    validate_answer,
)
from src.rag.validate import (
    sentence_count as _sentence_count,
)

# Re-exported for the P7 test contract; the implementation now lives in validate.py.
sentence_count = _sentence_count

logger = logging.getLogger("src.rag.pipeline")


def _status_for(response: ChatResponse) -> str:
    if response.type in {"answer"}:
        return "ok"
    if response.type == "error":
        return "error"
    if (response.meta or {}).get("status") == "degraded":
        return "degraded"
    return "refused"


@dataclass(frozen=True)
class RequestContext:
    message: str
    request_id: str
    ip: str
    session_id: str | None


@dataclass(frozen=True)
class _ValidatedGeneration:
    answer: GeneratedAnswer
    outcome: ValidationOutcome
    regenerated: bool = False


class RAGPipeline:
    """Orchestrates a chat turn without ever logging user text."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        retriever: Any | None = None,
        generator: Any | None = None,
        scheme_index: SchemeIndex | None = None,
        rate_limiter: RateLimiter | None = None,
        sessions: SessionStore | None = None,
        answer_cache: AnswerCache | None = None,
    ) -> None:
        self.settings = settings if settings is not None else get_settings()
        self.retriever = (
            retriever if retriever is not None else ChromaRetriever(self.settings)
        )
        self.generator = (
            generator if generator is not None else GroqGenerator(self.settings)
        )
        self.scheme_index = (
            scheme_index if scheme_index is not None else load_scheme_index()
        )
        self.rate_limiter = (
            rate_limiter
            if rate_limiter is not None
            else RateLimiter.from_settings(self.settings)
        )
        self.sessions = (
            sessions
            if sessions is not None
            else SessionStore.from_settings(self.settings)
        )
        self.cache = (
            answer_cache
            if answer_cache is not None
            else AnswerCache.from_settings(self.settings)
        )

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------
    def _meta(
        self,
        ctx: RequestContext,
        intent: str,
        started: float,
        *,
        scheme_id: str | None = None,
        chunks: tuple[ScoredChunk, ...] = (),
        validator: str = "n/a",
    ) -> dict[str, Any]:
        return {
            "request_id": ctx.request_id,
            "intent": intent,
            "scheme_id": scheme_id,
            "top_score": round(chunks[0].score, 4) if chunks else 0.0,
            "chunks": [item.chunk.chunk_id for item in chunks],
            "latency_ms": round((time.monotonic() - started) * 1000, 1),
            "validator": validator,
            "prompt_version": PROMPT_VERSION,
        }

    def _allowed_urls(self) -> frozenset[str]:
        return frozenset(ref.url for ref in self.scheme_index.schemes if ref.url)

    def _context_text(self, chunks: Sequence[ScoredChunk]) -> str:
        return "\n".join(item.chunk.text for item in chunks)

    def _guard(self, ctx: RequestContext) -> Intent:
        check_message(ctx.message, self.settings)
        if not self.rate_limiter.allow(ctx.ip):
            raise RateLimitedError("Too many requests.")
        blocked = scan(ctx.message)
        if blocked.blocked:
            log_event(
                logger,
                "pii_blocked",
                request_id=ctx.request_id,
                pattern_type=blocked.pattern_type,
            )
            return Intent.PII_BLOCKED
        intent = classify(ctx.message)
        log_event(
            logger, "chat_request", request_id=ctx.request_id, intent=intent.value
        )
        return intent

    def _early_response(
        self,
        ctx: RequestContext,
        intent: Intent,
        started: float,
    ) -> ChatResponse | None:
        if intent is Intent.PII_BLOCKED:
            return compose_pii_block(self._meta(ctx, intent.value, started))
        if intent is Intent.GREETING:
            return compose_greeting(self._meta(ctx, intent.value, started))
        if intent is Intent.STATEMENT_HELP:
            return compose_statement_help(
                self._meta(ctx, intent.value, started), index=self.scheme_index
            )
        if intent in {Intent.ADVICE, Intent.PERFORMANCE, Intent.OUT_OF_SCOPE}:
            scheme_id = None
            if intent is Intent.PERFORMANCE:
                scheme_id = resolve_scheme(
                    ctx.message, index=self.scheme_index
                ).scheme_id
            return compose_refusal(
                intent,
                self._meta(ctx, intent.value, started),
                scheme_id=scheme_id,
                index=self.scheme_index,
            )
        return None

    def _session_scheme(self, ctx: RequestContext) -> str | None:
        state = self.sessions.get(ctx.session_id)
        return state.last_scheme_id if state is not None else None

    def _remember(
        self, ctx: RequestContext, intent: Intent, scheme_id: str | None
    ) -> None:
        if intent is Intent.PII_BLOCKED:
            # Do not persist even the fact that a PII attempt occurred.
            self.sessions.record(ctx.session_id, scheme_id=None, intent=None)
            return
        self.sessions.record(ctx.session_id, scheme_id=scheme_id, intent=intent.value)

    def _resolve(
        self, ctx: RequestContext, started: float, intent: Intent
    ) -> tuple[str, str | None] | ChatResponse:
        resolution = resolve_scheme(
            ctx.message,
            last_scheme_id=self._session_scheme(ctx),
            index=self.scheme_index,
        )
        if resolution.scheme_id is None:
            if intent is Intent.STATEMENT_HELP:
                # Statement/download help is AMC-level; it needs no scheme choice.
                return "amc-hdfc", "none"
            return compose_clarification(
                resolution.candidates, self._meta(ctx, Intent.CLARIFY.value, started)
            )
        log_event(
            logger,
            "scheme_resolved",
            request_id=ctx.request_id,
            intent=intent.value,
            scheme_id=resolution.scheme_id,
            resolution_source=resolution.source,
        )
        return resolution.scheme_id, resolution.source

    def _retrieve(
        self,
        ctx: RequestContext,
        scheme_id: str,
        started: float,
        *,
        index_ready: bool,
    ) -> tuple[ScoredChunk, ...] | ChatResponse:
        if not index_ready:
            raise IndexNotReadyError("The search index is not ready.")
        chunks = tuple(self.retriever.retrieve(ctx.message, scheme_id=scheme_id))
        if not chunks:
            return compose_not_found(
                scheme_id, self._meta(ctx, Intent.FACT_LOOKUP.value, started)
            )
        log_event(
            logger,
            "retrieved",
            request_id=ctx.request_id,
            intent=Intent.FACT_LOOKUP.value,
            scheme_id=scheme_id,
            top_score=round(chunks[0].score, 4),
            chunk_ids=[item.chunk.chunk_id for item in chunks],
        )
        return chunks

    def _validate(
        self, answer: GeneratedAnswer, chunks: Sequence[ScoredChunk]
    ) -> ValidationOutcome:
        return validate_answer(
            answer,
            chunks,
            allowed_urls=self._allowed_urls(),
            context_text=self._context_text(chunks),
        )

    def _fallback(
        self,
        ctx: RequestContext,
        scheme_id: str | None,
        chunks: Sequence[ScoredChunk],
        intent: Intent,
        started: float,
    ) -> ChatResponse:
        meta = self._meta(
            ctx,
            intent.value,
            started,
            scheme_id=scheme_id,
            chunks=tuple(chunks),
            validator="fallback",
        )
        response = build_deterministic_answer(
            ctx.message, chunks, scheme_id, meta, index=self.scheme_index
        )
        result_meta = dict(response.meta or {})
        result_meta["status"] = "degraded"
        return replace(response, meta=result_meta)

    def _cached_response(
        self, cached: ChatResponse, ctx: RequestContext, started: float
    ) -> ChatResponse:
        meta = dict(cached.meta or {})
        meta.update(
            request_id=ctx.request_id,
            latency_ms=round((time.monotonic() - started) * 1000, 1),
            cache="hit",
        )
        return replace(cached, meta=meta)

    def _maybe_cache(
        self,
        ctx: RequestContext,
        intent: Intent,
        scheme_id: str | None,
        response: ChatResponse,
    ) -> None:
        meta = response.meta or {}
        if (
            intent is Intent.FACT_LOOKUP
            and response.type == "answer"
            and meta.get("validator") == "pass"
            and "cache" not in meta
        ):
            self.cache.put(ctx.message, scheme_id, response)

    def _log_turn(
        self,
        *,
        event: str,
        route: str,
        ctx: RequestContext,
        intent: Intent,
        scheme_id: str | None,
        resolution_source: str | None,
        chunks: Sequence[ScoredChunk],
        validator: str,
        started: float,
        ttft_ms: float | None,
        status: str,
        tokens_in: int,
        tokens_out: int,
        regenerated: bool = False,
    ) -> None:
        """Emit the one structured log line required by architecture §18.1."""
        log_event(
            logger,
            event,
            request_id=ctx.request_id,
            route=route,
            intent=intent.value,
            scheme_id=scheme_id,
            resolution_source=resolution_source or "none",
            top_score=round(chunks[0].score, 4) if chunks else 0.0,
            chunk_ids=[item.chunk.chunk_id for item in chunks],
            retrieved=len(chunks),
            validator=validator,
            regenerated=regenerated,
            latency_ms=round((time.monotonic() - started) * 1000, 1),
            ttft_ms=round(ttft_ms, 1) if ttft_ms is not None else 0.0,
            model=self.settings.groq_model,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            status=status,
        )

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    async def _generate_validated(
        self,
        prompt: PromptContext,
        chunks: tuple[ScoredChunk, ...],
        ctx: RequestContext,
    ) -> _ValidatedGeneration:
        answer = await self.generator.generate(prompt)
        try:
            outcome = self._validate(answer, chunks)
        except Exception as exc:
            raise ValidationFailureError("Answer validation could not run.") from exc

        if outcome.action == "pass":
            return _ValidatedGeneration(answer, outcome)
        if outcome.action in {"refuse_advice", "refuse_pii", "fallback"}:
            return _ValidatedGeneration(answer, outcome)
        if outcome.action != "regenerate":
            return _ValidatedGeneration(
                answer,
                replace(outcome, action="fallback", check="unknown_check"),
            )

        log_event(
            logger,
            "validation_retry",
            request_id=ctx.request_id,
            validator=outcome.check,
            regenerated=True,
        )
        corrected_prompt = prompt.with_system(
            f"{prompt.system}\nCorrection: {outcome.violation}"
        )
        corrected = await self.generator.generate(corrected_prompt)
        try:
            corrected_outcome = self._validate(corrected, chunks)
        except Exception as exc:
            raise ValidationFailureError("Answer validation could not run.") from exc

        if corrected_outcome.action in {"refuse_advice", "refuse_pii", "pass"}:
            return _ValidatedGeneration(corrected, corrected_outcome, regenerated=True)
        log_event(
            logger,
            "validation_failed",
            request_id=ctx.request_id,
            validator=corrected_outcome.check,
        )
        raise ValidationFailureError("Answer validation failed.")

    def _outcome_response(
        self,
        outcome: ValidationOutcome,
        ctx: RequestContext,
        intent: Intent,
        scheme_id: str | None,
        started: float,
    ) -> ChatResponse | None:
        if outcome.action == "refuse_advice":
            response = compose_refusal(
                Intent.ADVICE,
                self._meta(ctx, intent.value, started, scheme_id=scheme_id),
                scheme_id=scheme_id,
                index=self.scheme_index,
            )
            return replace(
                response, meta=_with(response.meta, validator="refuse_advice")
            )
        if outcome.action == "refuse_pii":
            response = compose_pii_block(
                self._meta(ctx, intent.value, started, scheme_id=scheme_id)
            )
            return replace(response, meta=_with(response.meta, validator="refuse_pii"))
        return None

    # ------------------------------------------------------------------
    # Non-streaming API
    # ------------------------------------------------------------------
    async def chat(
        self,
        message: str,
        *,
        request_id: str | None = None,
        ip: str = "unknown",
        session_id: str | None = None,
        index_ready: bool = True,
    ) -> ChatResponse:
        started = time.monotonic()
        ctx = RequestContext(
            message=message,
            request_id=request_id or str(uuid.uuid4()),
            ip=ip,
            session_id=session_id,
        )
        intent = self._guard(ctx)
        early = self._early_response(ctx, intent, started)
        if early is not None:
            self._remember(ctx, intent, None)
            self._log_turn(
                event="chat_done",
                route="/api/chat",
                ctx=ctx,
                intent=intent,
                scheme_id=(early.meta or {}).get("scheme_id") if early.meta else None,
                resolution_source=None,
                chunks=(),
                validator=str((early.meta or {}).get("validator", "n/a")),
                started=started,
                ttft_ms=None,
                status=_status_for(early),
                tokens_in=0,
                tokens_out=count_tokens(early.answer),
            )
            return early

        resolved = self._resolve(ctx, started, intent)
        if isinstance(resolved, ChatResponse):
            self._remember(ctx, intent, None)
            self._log_turn(
                event="chat_done",
                route="/api/chat",
                ctx=ctx,
                intent=intent,
                scheme_id=None,
                resolution_source=None,
                chunks=(),
                validator=str((resolved.meta or {}).get("validator", "n/a")),
                started=started,
                ttft_ms=None,
                status=_status_for(resolved),
                tokens_in=0,
                tokens_out=count_tokens(resolved.answer),
            )
            return resolved
        scheme_id, source = resolved

        cached = self.cache.get(ctx.message, scheme_id)
        if cached is not None:
            response: ChatResponse = self._cached_response(cached, ctx, started)
            self._remember(ctx, intent, scheme_id)
            self._log_turn(
                event="chat_done",
                route="/api/chat",
                ctx=ctx,
                intent=intent,
                scheme_id=scheme_id,
                resolution_source=source,
                chunks=(),
                validator="cache",
                started=started,
                ttft_ms=None,
                status=_status_for(response),
                tokens_in=0,
                tokens_out=count_tokens(response.answer),
            )
            return response

        retrieved = self._retrieve(ctx, scheme_id, started, index_ready=index_ready)
        if isinstance(retrieved, ChatResponse):
            self._remember(ctx, intent, scheme_id)
            self._log_turn(
                event="chat_done",
                route="/api/chat",
                ctx=ctx,
                intent=intent,
                scheme_id=scheme_id,
                resolution_source=source,
                chunks=(),
                validator=str((retrieved.meta or {}).get("validator", "n/a")),
                started=started,
                ttft_ms=None,
                status=_status_for(retrieved),
                tokens_in=0,
                tokens_out=count_tokens(retrieved.answer),
            )
            return retrieved

        prompt = build_context(
            retrieved,
            ctx.message,
            system=SYSTEM_JSON,
            last_scheme_id=None,
            settings=self.settings,
        )
        # Citation IDs refer to the blocks actually sent to the model, which may
        # be a budget-trimmed subset of `retrieved`.
        cited_chunks = prompt.chunks
        validated: _ValidatedGeneration | None = None
        try:
            validated = await self._generate_validated(prompt, cited_chunks, ctx)
        except AppError as exc:
            log_event(
                logger,
                "generation_fallback",
                request_id=ctx.request_id,
                intent=intent.value,
                scheme_id=scheme_id,
                status=exc.code,
            )
            response = self._fallback(ctx, scheme_id, cited_chunks, intent, started)
        except Exception:  # noqa: BLE001 - fail closed, never leak an answer
            log_event(
                logger,
                "generation_fallback",
                request_id=ctx.request_id,
                intent=intent.value,
                scheme_id=scheme_id,
                status="INTERNAL",
            )
            response = self._fallback(ctx, scheme_id, cited_chunks, intent, started)
        else:
            assert validated is not None
            refusal = self._outcome_response(
                validated.outcome, ctx, intent, scheme_id, started
            )
            if refusal is not None:
                response = refusal
            elif validated.outcome.action == "fallback":
                response = self._fallback(ctx, scheme_id, cited_chunks, intent, started)
            else:
                meta = self._meta(
                    ctx,
                    intent.value,
                    started,
                    scheme_id=scheme_id,
                    chunks=cited_chunks,
                    validator="pass",
                )
                if validated.outcome.repairs:
                    meta["repairs"] = list(validated.outcome.repairs)
                response = compose_answer(
                    validated.answer,
                    cited_chunks,
                    meta,
                    citation_id=validated.outcome.citation_id,
                    validator="pass",
                )

        self._maybe_cache(ctx, intent, scheme_id, response)
        self._remember(ctx, intent, scheme_id)
        validator = str((response.meta or {}).get("validator", "n/a"))
        self._log_turn(
            event="chat_done",
            route="/api/chat",
            ctx=ctx,
            intent=intent,
            scheme_id=scheme_id,
            resolution_source=source,
            chunks=cited_chunks,
            validator=validator,
            started=started,
            ttft_ms=None,
            status=_status_for(response),
            tokens_in=count_tokens(prompt.context_text + prompt.question),
            tokens_out=count_tokens(response.answer),
            regenerated=validated.regenerated if validated is not None else False,
        )
        return response

    # ------------------------------------------------------------------
    # Streaming API
    # ------------------------------------------------------------------
    async def stream(
        self,
        message: str,
        *,
        request_id: str | None = None,
        ip: str = "unknown",
        session_id: str | None = None,
        index_ready: bool = True,
    ) -> AsyncIterator[StreamEvent]:
        started = time.monotonic()
        ctx = RequestContext(
            message=message,
            request_id=request_id or str(uuid.uuid4()),
            ip=ip,
            session_id=session_id,
        )

        def _meta_event(intent: str, scheme_id: str | None) -> StreamEvent:
            return StreamEvent(
                "meta",
                {
                    "request_id": ctx.request_id,
                    "intent": intent,
                    "scheme_id": scheme_id,
                },
            )

        def _early_events(response: ChatResponse) -> AsyncIterator[StreamEvent]:
            async def _events() -> AsyncIterator[StreamEvent]:
                meta = response.meta or {}
                yield _meta_event(str(meta.get("intent")), _scheme(meta))
                yield StreamEvent("token", {"t": response.answer})
                async for event in _tail(response, None, "n/a"):
                    yield event

            return _events()

        def _scheme(meta: dict[str, Any]) -> str | None:
            value = meta.get("scheme_id")
            return str(value) if value is not None else None

        async def _tail(
            response: ChatResponse,
            ttft_ms: float | None,
            validator: str,
        ) -> AsyncIterator[StreamEvent]:
            if response.citation is not None:
                yield StreamEvent(
                    "citation",
                    {
                        "title": response.citation.title,
                        "url": response.citation.url,
                    },
                )
                yield StreamEvent("footer", {"last_updated": response.last_updated})
            yield StreamEvent(
                "done",
                {
                    "latency_ms": round((time.monotonic() - started) * 1000, 1),
                    "ttft_ms": ttft_ms,
                    "validator": validator,
                },
            )

        intent: Intent | None = None
        try:
            intent = self._guard(ctx)
            early = self._early_response(ctx, intent, started)
            if early is not None:
                self._remember(ctx, intent, None)
                async for event in _early_events(early):
                    yield event
                self._log_turn(
                    event="stream_done",
                    route="/api/chat/stream",
                    ctx=ctx,
                    intent=intent,
                    scheme_id=early.meta.get("scheme_id") if early.meta else None,
                    resolution_source=None,
                    chunks=(),
                    validator=str((early.meta or {}).get("validator", "n/a")),
                    started=started,
                    ttft_ms=0.0,
                    status=_status_for(early),
                    tokens_in=0,
                    tokens_out=count_tokens(early.answer),
                )
                return

            resolved = self._resolve(ctx, started, intent)
            if isinstance(resolved, ChatResponse):
                self._remember(ctx, intent, None)
                async for event in _early_events(resolved):
                    yield event
                self._log_turn(
                    event="stream_done",
                    route="/api/chat/stream",
                    ctx=ctx,
                    intent=intent,
                    scheme_id=None,
                    resolution_source=None,
                    chunks=(),
                    validator=str((resolved.meta or {}).get("validator", "n/a")),
                    started=started,
                    ttft_ms=0.0,
                    status=_status_for(resolved),
                    tokens_in=0,
                    tokens_out=count_tokens(resolved.answer),
                )
                return
            scheme_id, source = resolved

            cached = self.cache.get(ctx.message, scheme_id)
            if cached is not None:
                response = self._cached_response(cached, ctx, started)
                self._remember(ctx, intent, scheme_id)
                yield _meta_event(intent.value, scheme_id)
                yield StreamEvent("token", {"t": response.answer})
                async for event in _tail(response, None, "cache"):
                    yield event
                self._log_turn(
                    event="stream_done",
                    route="/api/chat/stream",
                    ctx=ctx,
                    intent=intent,
                    scheme_id=scheme_id,
                    resolution_source=source,
                    chunks=(),
                    validator="cache",
                    started=started,
                    ttft_ms=None,
                    status=_status_for(response),
                    tokens_in=0,
                    tokens_out=count_tokens(response.answer),
                )
                return

            retrieved = self._retrieve(ctx, scheme_id, started, index_ready=index_ready)
            if isinstance(retrieved, ChatResponse):
                self._remember(ctx, intent, scheme_id)
                async for event in _early_events(retrieved):
                    yield event
                self._log_turn(
                    event="stream_done",
                    route="/api/chat/stream",
                    ctx=ctx,
                    intent=intent,
                    scheme_id=scheme_id,
                    resolution_source=source,
                    chunks=(),
                    validator=str((retrieved.meta or {}).get("validator", "n/a")),
                    started=started,
                    ttft_ms=0.0,
                    status=_status_for(retrieved),
                    tokens_in=0,
                    tokens_out=count_tokens(retrieved.answer),
                )
                return

            prompt = build_context(
                retrieved,
                ctx.message,
                system=SYSTEM_STREAM,
                last_scheme_id=None,
                settings=self.settings,
            )
            cited_chunks = prompt.chunks
            yield _meta_event(intent.value, scheme_id)

            tokens: list[str] = []
            ttft_ms: float | None = None
            provider_error: Exception | None = None
            try:
                async for token in self.generator.stream(prompt):
                    if not token:
                        continue
                    if ttft_ms is None:
                        ttft_ms = round((time.monotonic() - started) * 1000, 1)
                    tokens.append(token)
                    yield StreamEvent("token", {"t": token})
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - degrade to the ladder
                provider_error = exc
                log_event(
                    logger,
                    "generation_fallback",
                    request_id=ctx.request_id,
                    intent=intent.value,
                    scheme_id=scheme_id,
                    status=type(exc).__name__,
                )

            streamed_answer = "".join(tokens).strip()
            final_answer = streamed_answer
            final_citation_id = 1
            final_response: ChatResponse
            validator = "pass"
            replace_reason: str | None = None
            regenerated = False

            if provider_error is not None or not streamed_answer:
                final_response = self._fallback(
                    ctx, scheme_id, cited_chunks, intent, started
                )
                final_answer = final_response.answer
                validator = str(
                    (final_response.meta or {}).get("validator", "fallback")
                )
                replace_reason = "generation_fallback"
            else:
                streamed = GeneratedAnswer(
                    answer=streamed_answer,
                    citation_id=1,
                    refused=False,
                    confidence=0.0,
                )
                try:
                    outcome = self._validate(streamed, cited_chunks)
                except Exception:  # noqa: BLE001 - fail closed
                    final_response = self._fallback(
                        ctx, scheme_id, cited_chunks, intent, started
                    )
                    final_answer = final_response.answer
                    validator = str(
                        (final_response.meta or {}).get("validator", "fallback")
                    )
                    replace_reason = "validation_error"
                else:
                    refusal = self._outcome_response(
                        outcome, ctx, intent, scheme_id, started
                    )
                    if refusal is not None:
                        final_response = refusal
                        final_answer = refusal.answer
                        validator = outcome.action
                        replace_reason = outcome.check
                    elif outcome.action == "fallback":
                        final_response = self._fallback(
                            ctx, scheme_id, cited_chunks, intent, started
                        )
                        final_answer = final_response.answer
                        validator = str(
                            (final_response.meta or {}).get("validator", "fallback")
                        )
                        replace_reason = outcome.check
                    elif outcome.action == "regenerate":
                        replace_reason = outcome.check
                        regenerated = True
                        correction = build_context(
                            cited_chunks,
                            ctx.message,
                            system=SYSTEM_JSON,
                            last_scheme_id=None,
                            settings=self.settings,
                        ).with_system(f"{SYSTEM_JSON}\nCorrection: {outcome.violation}")
                        log_event(
                            logger,
                            "validation_retry",
                            request_id=ctx.request_id,
                            validator=outcome.check,
                            regenerated=True,
                        )
                        try:
                            corrected = await self.generator.generate(correction)
                            corrected_outcome = self._validate(corrected, cited_chunks)
                        except Exception:  # noqa: BLE001 - fail closed
                            final_response = self._fallback(
                                ctx, scheme_id, cited_chunks, intent, started
                            )
                            final_answer = final_response.answer
                            validator = str(
                                (final_response.meta or {}).get("validator", "fallback")
                            )
                        else:
                            corrected_refusal = self._outcome_response(
                                corrected_outcome, ctx, intent, scheme_id, started
                            )
                            if corrected_refusal is not None:
                                final_response = corrected_refusal
                                final_answer = corrected_refusal.answer
                                validator = corrected_outcome.action
                            elif corrected_outcome.action in {"fallback", "regenerate"}:
                                final_response = self._fallback(
                                    ctx, scheme_id, cited_chunks, intent, started
                                )
                                final_answer = final_response.answer
                                validator = str(
                                    (final_response.meta or {}).get(
                                        "validator", "fallback"
                                    )
                                )
                            else:
                                final_answer = corrected.answer.strip()
                                final_citation_id = corrected_outcome.citation_id
                                meta = self._meta(
                                    ctx,
                                    intent.value,
                                    started,
                                    scheme_id=scheme_id,
                                    chunks=cited_chunks,
                                    validator="pass",
                                )
                                final_response = compose_answer(
                                    final_answer,
                                    cited_chunks,
                                    meta,
                                    citation_id=final_citation_id,
                                    validator="pass",
                                )
                    else:
                        meta = self._meta(
                            ctx,
                            intent.value,
                            started,
                            scheme_id=scheme_id,
                            chunks=cited_chunks,
                            validator="pass",
                        )
                        final_response = compose_answer(
                            final_answer,
                            cited_chunks,
                            meta,
                            citation_id=outcome.citation_id,
                            validator="pass",
                        )

            if replace_reason is not None:
                yield StreamEvent(
                    "replace",
                    {
                        "answer": final_answer,
                        "validator": validator,
                        "reason": replace_reason,
                    },
                )

            self._maybe_cache(ctx, intent, scheme_id, final_response)
            self._remember(ctx, intent, scheme_id)
            async for event in _tail(final_response, ttft_ms, validator):
                yield event
            self._log_turn(
                event="stream_done",
                route="/api/chat/stream",
                ctx=ctx,
                intent=intent,
                scheme_id=scheme_id,
                resolution_source=source,
                chunks=cited_chunks,
                validator=validator,
                started=started,
                ttft_ms=ttft_ms,
                status=_status_for(final_response),
                tokens_in=count_tokens(prompt.context_text + prompt.question),
                tokens_out=count_tokens(final_response.answer),
                regenerated=regenerated,
            )
        except asyncio.CancelledError:
            raise
        except AppError as exc:
            yield StreamEvent(
                "error",
                {
                    "code": exc.code,
                    "message": exc.message,
                    "retryable": exc.retryable,
                },
            )
            self._log_turn(
                event="stream_done",
                route="/api/chat/stream",
                ctx=ctx,
                intent=intent or Intent.OUT_OF_SCOPE,
                scheme_id=None,
                resolution_source=None,
                chunks=(),
                validator="error",
                started=started,
                ttft_ms=None,
                status="error",
                tokens_in=0,
                tokens_out=0,
            )
        except Exception:  # noqa: BLE001 - SSE must terminate with one error event
            yield StreamEvent(
                "error",
                {
                    "code": "INTERNAL",
                    "message": "The request could not be completed.",
                    "retryable": False,
                },
            )
            self._log_turn(
                event="stream_done",
                route="/api/chat/stream",
                ctx=ctx,
                intent=intent or Intent.OUT_OF_SCOPE,
                scheme_id=None,
                resolution_source=None,
                chunks=(),
                validator="error",
                started=started,
                ttft_ms=None,
                status="error",
                tokens_in=0,
                tokens_out=0,
            )


def _with(meta: dict[str, Any] | None, **updates: Any) -> dict[str, Any]:
    result = dict(meta or {})
    result.update(updates)
    return result
