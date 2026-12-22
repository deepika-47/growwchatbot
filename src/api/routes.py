from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from http import HTTPStatus
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from src.api.sse import frame
from src.config import Settings
from src.errors import BadRequestError
from src.rag.guards import check_body_size, check_message
from src.rag.pipeline import RAGPipeline
from src.rag.prompts import PROMPT_VERSION
from src.registry import load_registry

router = APIRouter()

MAX_SESSION_ID_CHARS = 64


def _settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def _pipeline(request: Request) -> RAGPipeline:
    pipeline: RAGPipeline = request.app.state.pipeline
    return pipeline


def _client_ip(request: Request) -> str:
    return request.client.host if request.client else "unknown"


async def _parse_chat_request(request: Request) -> tuple[str, str | None]:
    settings = _settings(request)
    raw = await request.body()
    check_body_size(raw, settings)
    try:
        payload: Any = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BadRequestError("Request body is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise BadRequestError("Request body must be a JSON object.")

    message = check_message(payload.get("message"), settings)
    session_id = payload.get("session_id")
    if session_id is not None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise BadRequestError("session_id must be a non-empty string.")
        session_id = session_id.strip()
        if len(session_id) > MAX_SESSION_ID_CHARS:
            raise BadRequestError("session_id is too long.")
    return message, session_id


@router.get("/api/health")
async def health(request: Request) -> JSONResponse:
    settings = _settings(request)
    ready: bool = bool(getattr(request.app.state, "ready", False))
    started_at: float = float(
        getattr(request.app.state, "started_at", time.monotonic())
    )
    body: dict[str, object] = {
        "status": "ok" if ready else "starting",
        "index_loaded": ready,
        "chunks": int(getattr(request.app.state, "chunk_count", 0)),
        "model": settings.embed_model,
        "llm": settings.groq_model,
        "prompt_version": PROMPT_VERSION,
        "uptime_s": round(time.monotonic() - started_at, 1),
        "version": "1.0.0",
    }
    status = HTTPStatus.OK if ready else HTTPStatus.SERVICE_UNAVAILABLE
    return JSONResponse(status_code=int(status), content=body)


@router.get("/api/schemes")
async def schemes() -> JSONResponse:
    registry = load_registry()
    return JSONResponse(
        content={"schemes": [asdict(scheme) for scheme in registry.schemes]}
    )


@router.get("/api/sources")
async def sources() -> JSONResponse:
    registry = load_registry()
    return JSONResponse(
        content={
            "sources": [
                {
                    "url": scheme.url,
                    "title": scheme.display_name,
                    "scheme_id": scheme.scheme_id,
                }
                for scheme in registry.schemes
            ]
        }
    )


@router.post("/api/chat")
async def chat(request: Request) -> JSONResponse:
    message, session_id = await _parse_chat_request(request)
    response = await _pipeline(request).chat(
        message,
        request_id=str(uuid.uuid4()),
        ip=_client_ip(request),
        session_id=session_id,
        index_ready=bool(getattr(request.app.state, "ready", False)),
    )
    return JSONResponse(status_code=int(HTTPStatus.OK), content=response.to_dict())


@router.post("/api/chat/stream")
async def chat_stream(request: Request) -> StreamingResponse:
    message, session_id = await _parse_chat_request(request)
    events = _pipeline(request).stream(
        message,
        request_id=str(uuid.uuid4()),
        ip=_client_ip(request),
        session_id=session_id,
        index_ready=bool(getattr(request.app.state, "ready", False)),
    )
    return StreamingResponse(
        frame(events),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
