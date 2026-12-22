"""Token-budgeted context assembly with numbered, untrusted data blocks."""

from __future__ import annotations

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import lru_cache

import tiktoken

from src.config import Settings, get_settings
from src.rag.prompts import render_user
from src.rag.types import ScoredChunk


@lru_cache(maxsize=1)
def _encoder() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text))


def _truncate(text: str, limit: int) -> str:
    tokens = _encoder().encode(text)
    if len(tokens) <= limit:
        return text
    return _encoder().decode(tokens[:limit])


def _block(
    chunk: ScoredChunk,
    block_id: int,
    max_tokens: int,
    *,
    body_limit: int | None = None,
) -> str:
    data = chunk.chunk
    scheme = html.escape(data.scheme_name or data.scheme_id, quote=True)
    section = html.escape(data.section, quote=True)
    prefix = f'<context id="{block_id}" scheme="{scheme}" section="{section}">\n'
    suffix = "\n</context>"
    overhead = count_tokens(prefix + suffix)
    available = max(1, max_tokens - overhead) if body_limit is None else body_limit
    body = _truncate(html.escape(data.text, quote=False), available)
    return prefix + body + suffix


def _render(chunks: Sequence[ScoredChunk], budget: int) -> str:
    return "\n\n".join(
        _block(chunk, block_id, budget)
        for block_id, chunk in enumerate(chunks, start=1)
    )


@dataclass(frozen=True)
class PromptContext:
    system: str
    context_text: str
    question: str
    last_scheme_id: str | None
    chunks: tuple[ScoredChunk, ...]

    def with_system(self, system: str) -> PromptContext:
        return replace(self, system=system)

    def messages(self) -> list[dict[str, str]]:
        user = render_user(self.question, self.last_scheme_id)
        if self.context_text:
            user = f"{self.context_text}\n\n{user}"
        return [
            {"role": "system", "content": self.system},
            {"role": "user", "content": user},
        ]


def _question_relevance(question: str, text: str) -> int:
    q = question.lower()
    hay = text.lower()
    q_tokens = {t for t in re.findall(r"[a-z0-9%]+", q) if len(t) > 2}
    if not q_tokens:
        return 0
    score = 0
    for token in q_tokens:
        if token in hay:
            score += 1
            continue
        # light prefix match for inflections (incorporated/incorporation, schemes/scheme)
        prefix = token[:5]
        if len(prefix) >= 4 and prefix in hay:
            score += 1
    # domain boosts for common AMC/fact intents
    boosts = [
        (("incorporat", "when was", "founded"), ("incorporation date",)),
        (
            ("how many schemes", "number of schemes", "schemes offer", "schemes does"),
            ("no of schemes", "schemes"),
        ),
        (("old", "age"), ("amc age", "years")),
        (("aum", "asset"), ("aum", "asset")),
        (("sponsor",), ("sponsor",)),
        (("benchmark",), ("benchmark",)),
        (
            ("riskometer", "risk level", "riskometer level"),
            ("riskometer", "very high", "moderate", "low risk"),
        ),
        (("expense ratio", "ter"), ("expense ratio",)),
        (("exit load",), ("exit load",)),
        (("minimum sip", "min sip"), ("minimum sip", "min sip")),
        (("minimum lump", "min lump"), ("minimum lumpsum", "min lumpsum", "lumpsum")),
        (("lock in", "lock-in"), ("lock-in", "lock in")),
    ]
    for needles, hay_needles in boosts:
        if any(n in q for n in needles) and any(n in hay for n in hay_needles):
            score += 3
    return score


def build_context(
    chunks: Sequence[ScoredChunk],
    question: str,
    *,
    system: str,
    last_scheme_id: str | None = None,
    settings: Settings | None = None,
) -> PromptContext:
    """Assemble a prompt within budget, dropping least question-relevant blocks first."""
    config = settings if settings is not None else get_settings()
    system = _truncate(system, config.system_token_budget)
    question_text = question.strip()
    question = _truncate(question_text, config.question_token_budget)

    kept = list(chunks)
    context_text = _render(kept, config.context_token_budget)
    while kept and count_tokens(context_text) > config.context_token_budget:
        if len(kept) > 1:
            # Preserve fact card; otherwise drop least relevant, tie-break by oldest first.
            candidates = list(range(len(kept)))
            non_fact = [i for i in candidates if kept[i].chunk.section != "Fact Card"]
            pool = non_fact if non_fact else candidates
            drop_index = min(
                pool,
                key=lambda i: (
                    _question_relevance(question_text, kept[i].chunk.text),
                    i,
                ),
            )
            kept.pop(drop_index)
            context_text = _render(kept, config.context_token_budget)
            continue
        # A single oversized block still has to fit: shrink just its body.
        data = kept[0].chunk
        scheme = html.escape(data.scheme_name or data.scheme_id, quote=True)
        section = html.escape(data.section, quote=True)
        prefix = f'<context id="1" scheme="{scheme}" section="{section}">\n'
        overhead = count_tokens(prefix + "\n</context>")
        body_limit = max(1, config.context_token_budget - overhead - 1)
        while True:
            context_text = _block(
                kept[0], 1, config.context_token_budget, body_limit=body_limit
            )
            if count_tokens(context_text) <= config.context_token_budget:
                break
            if body_limit <= 1:
                context_text = _truncate(context_text, config.context_token_budget)
                break
            body_limit -= 1

    return PromptContext(
        system=system,
        context_text=context_text,
        question=question,
        last_scheme_id=last_scheme_id,
        chunks=tuple(kept),
    )
